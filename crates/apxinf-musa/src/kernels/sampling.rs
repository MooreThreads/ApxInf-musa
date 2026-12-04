//! Greedy token selection, for PI0-FAST's FAST-vocabulary decode.

use apxinf_core::{DType, Error, Result, Tensor};

use crate::context::MusaContext;
#[cfg(apxinf_musa_available)]
use crate::ffi;
#[cfg(apxinf_musa_available)]
use crate::kernels::contracts::{checked_i32, optional_tensor_ptr, tensor_ptr};
#[cfg(apxinf_musa_available)]
use crate::kernels::check_native;
#[cfg(not(apxinf_musa_available))]
use crate::kernels::native_unavailable;

/// Write the greedy index of one row of BF16 logits into `out`, mapped through
/// `remap` (column -> global token id) when present.
///
/// `logits` is BF16 `[rows, cols]` with `rows == 1`; `remap`, when present, is
/// an int32 tensor of `cols` elements; `out` is a one-element int32 tensor.
pub fn argmax_remap_bf16(
    ctx: &MusaContext,
    logits: &Tensor,
    remap: Option<&Tensor>,
    out: &mut Tensor,
) -> Result<()> {
    let expected = apxinf_core::Device::Musa(ctx.device_id());
    let logits_dims = logits.shape().dims();
    let [rows, cols] = logits_dims else {
        return Err(Error::Other(format!(
            "MUSA argmax expects 2-D logits, got {logits_dims:?}"
        )));
    };
    if *rows != 1 || logits.dtype() != DType::BF16 || logits.device() != expected {
        return Err(Error::Other(format!(
            "MUSA argmax expects BF16 [1, cols] logits on {expected}, got {} {:?} on {}",
            logits.dtype(),
            logits_dims,
            logits.device()
        )));
    }
    if let Some(remap) = remap {
        let remap_dims = remap.shape().dims();
        if remap.dtype() != DType::I32
            || remap.device() != expected
            || remap.numel() != *cols
        {
            return Err(Error::Other(format!(
                "MUSA argmax expects an I32 {cols}-element remap on {expected}, got {} {:?} on {}",
                remap.dtype(),
                remap_dims,
                remap.device()
            )));
        }
    }
    let out_dims = out.shape().dims();
    if out.dtype() != DType::I32 || out.device() != expected || out.numel() != 1 {
        return Err(Error::Other(format!(
            "MUSA argmax expects a one-element I32 output on {expected}, got {} {:?} on {}",
            out.dtype(),
            out_dims,
            out.device()
        )));
    }
    // A tensor view can be narrower than the shape it advertises. Compare the
    // required byte counts with the backing storage before taking pointers:
    // a mismatch here would become an out-of-bounds device read, not a Rust
    // slice panic.
    #[cfg(apxinf_musa_available)]
    {
        check_storage(logits, *cols * DType::BF16.size_in_bytes(), "logits")?;
        if let Some(remap) = remap {
            check_storage(remap, *cols * DType::I32.size_in_bytes(), "remap")?;
        }
        check_storage(out, DType::I32.size_in_bytes(), "output")?;
    }
    launch(ctx, logits, remap, out, *cols)
}

#[cfg(apxinf_musa_available)]
fn check_storage(tensor: &Tensor, needed: usize, what: &str) -> Result<()> {
    let buffer = crate::MusaBuffer::from_tensor(tensor).map_err(Error::Other)?;
    if buffer.len() < needed {
        return Err(Error::Other(format!(
            "MUSA argmax {what} storage holds {} bytes but {needed} are required",
            buffer.len()
        )));
    }
    Ok(())
}

#[cfg(apxinf_musa_available)]
fn launch(
    ctx: &MusaContext,
    logits: &Tensor,
    remap: Option<&Tensor>,
    out: &Tensor,
    cols: usize,
) -> Result<()> {
    let cols = checked_i32("argmax", "cols", cols)?;
    // SAFETY: logits is a BF16 [1, cols] allocation, remap (when present) an
    // int32 tensor of the same extent, and out a one-element int32 allocation,
    // all on this context's device; all outlive the asynchronous launch.
    unsafe {
        check_native(
            ffi::custom::apxinf_musa_argmax_remap_bf16(
                tensor_ptr(logits)?,
                cols,
                optional_tensor_ptr(remap)?,
                tensor_ptr(out)?,
                ctx.stream().handle(),
            ),
            "sampling::argmax",
        )
    }
}

#[cfg(not(apxinf_musa_available))]
fn launch(
    _ctx: &MusaContext,
    _logits: &Tensor,
    _remap: Option<&Tensor>,
    _out: &Tensor,
    _cols: usize,
) -> Result<()> {
    Err(native_unavailable("sampling::argmax"))
}

/// Write two one-element int32 device tensors.
///
/// Part of the bookkeeping a recorded greedy decode loop does on the device;
/// see [`decode_publish`].
pub fn set_i32_pair(
    ctx: &MusaContext,
    first: &Tensor,
    first_value: i32,
    second: &Tensor,
    second_value: i32,
) -> Result<()> {
    require_i32_word(ctx, first, "first")?;
    require_i32_word(ctx, second, "second")?;
    #[cfg(apxinf_musa_available)]
    // SAFETY: both pointers are one-element I32 tensors on this device, and
    // the caller's tensors outlive the asynchronous launch.
    unsafe {
        check_native(
            ffi::custom::apxinf_musa_i32_set2(
                tensor_ptr(first)?,
                first_value,
                tensor_ptr(second)?,
                second_value,
                ctx.stream().handle(),
            ),
            "i32_set2",
        )
    }
    #[cfg(not(apxinf_musa_available))]
    {
        let _ = (ctx, first, first_value, second, second_value);
        Err(native_unavailable("sampling::set_i32_pair"))
    }
}

/// Append the token in `slot` to `tokens`, advance `step`, and publish the
/// KV length of the step that follows.
///
/// `tokens[*step + 1] = *slot`, then `*step += 1`, then `*kv_len = *step +
/// kv_base`; `slot`, `step` and `kv_len` are one-element int32 tensors. An
/// autoregressive loop recorded as a one-step graph cannot let the host keep
/// its own step counter, so the counter lives on the device and this is what
/// moves it. The caller owns the invariant that `*step + 1` indexes `tokens`
/// and that `*step + kv_base` is a valid KV length.
pub fn decode_publish(
    ctx: &MusaContext,
    slot: &Tensor,
    tokens: &Tensor,
    step: &Tensor,
    kv_len: &Tensor,
    kv_base: i32,
) -> Result<()> {
    for (what, tensor) in [("slot", slot), ("step", step), ("kv_len", kv_len)] {
        require_i32_word(ctx, tensor, what)?;
    }
    let tokens_dims = tokens.shape().dims();
    if tokens.dtype() != DType::I32
        || tokens.device() != apxinf_core::Device::Musa(ctx.device_id())
        || tokens_dims.len() != 1
        || tokens.numel() == 0
    {
        return Err(Error::Other(format!(
            "MUSA decode publish expects a non-empty I32 [n] token buffer on MUSA{}, got {} {:?} on {}",
            ctx.device_id(),
            tokens.dtype(),
            tokens_dims,
            tokens.device()
        )));
    }
    #[cfg(apxinf_musa_available)]
    // SAFETY: every argument was checked above to be an I32 tensor on this
    // device; the device-side `*step + 1` index is the caller's invariant.
    unsafe {
        check_native(
            ffi::custom::apxinf_musa_decode_publish(
                tensor_ptr(slot)?,
                tensor_ptr(tokens)?,
                tensor_ptr(step)?,
                tensor_ptr(kv_len)?,
                kv_base,
                ctx.stream().handle(),
            ),
            "decode_publish",
        )
    }
    #[cfg(not(apxinf_musa_available))]
    {
        let _ = (ctx, kv_base);
        Err(native_unavailable("sampling::decode_publish"))
    }
}

/// One one-element int32 tensor on this device.
fn require_i32_word(ctx: &MusaContext, tensor: &Tensor, what: &str) -> Result<()> {
    let expected = apxinf_core::Device::Musa(ctx.device_id());
    if tensor.dtype() != DType::I32 || tensor.device() != expected || tensor.numel() != 1 {
        return Err(Error::Other(format!(
            "MUSA decode publish expects a one-element I32 {what} on {expected}, got {} {:?} on {}",
            tensor.dtype(),
            tensor.shape().dims(),
            tensor.device()
        )));
    }
    #[cfg(apxinf_musa_available)]
    check_storage(tensor, DType::I32.size_in_bytes(), what)?;
    Ok(())
}

#[cfg(all(test, apxinf_musa_available))]
mod tests {
    //! Device tests for the greedy selector.
    //!
    //! The kernel's contract is entirely integer/order based, so the reference
    //! below is the same scan written on the host and the comparison is exact:
    //! a wrong thread reduction or a missing remap shows up as a different id,
    //! not as a rounding difference.
    //!
    //! Needs a MUSA device, so every case is `#[ignore]`d:
    //! `cargo test -p apxinf-musa --lib -- --ignored --nocapture`.

    use apxinf_core::{DType, Shape};

    use crate::buffer::MusaBuffer;
    use crate::context::MusaContext;
    use crate::kernels::sampling::argmax_remap_bf16;
    use crate::kernels::test_support::{from_bf16_bits, to_bf16_bits, upload, values};

    fn i32_buffer(ctx: &MusaContext, entries: &[i32]) -> MusaBuffer {
        let bytes: Vec<u8> = entries.iter().flat_map(|v| v.to_le_bytes()).collect();
        let buffer = MusaBuffer::alloc_on(ctx, bytes.len()).expect("allocate int32 buffer");
        buffer.copy_from_host(&bytes).expect("upload int32 buffer");
        buffer
    }

    fn i32_tensor(buffer: &MusaBuffer, len: usize) -> apxinf_core::Tensor {
        buffer
            .as_tensor(Shape::new(vec![len]), DType::I32)
            .expect("view as int32")
    }

    fn read_i32(tensor: &apxinf_core::Tensor) -> i32 {
        let buffer = MusaBuffer::from_tensor(tensor).expect("device tensor");
        let mut bytes = [0u8; 4];
        buffer.copy_to_host(&mut bytes).expect("read back");
        i32::from_le_bytes(bytes)
    }

    /// Ties resolve to the **last** index attaining the maximum: each thread
    /// keeps the first max in its own strided subsequence, and the reduction
    /// compares `(ordered(value), index)`, so the higher index wins.
    fn reference(logits: &[f32], remap: Option<&[i32]>) -> i32 {
        let mut best = f32::NEG_INFINITY;
        let mut index = 0usize;
        for (position, value) in logits.iter().enumerate() {
            if *value >= best {
                best = *value;
                index = position;
            }
        }
        match remap {
            Some(table) => table[index],
            None => index as i32,
        }
    }

    fn rounded(values: &[f32]) -> Vec<f32> {
        values
            .iter()
            .map(|value| from_bf16_bits(to_bf16_bits(*value)))
            .collect()
    }

    fn select(
        ctx: &MusaContext,
        logits: &apxinf_core::Tensor,
        remap: Option<&apxinf_core::Tensor>,
    ) -> i32 {
        let output_buffer = MusaBuffer::alloc_zeros(4, ctx.device_id()).expect("allocate output");
        let mut output = i32_tensor(&output_buffer, 1);
        argmax_remap_bf16(ctx, logits, remap, &mut output).expect("native argmax");
        ctx.stream().synchronize().expect("synchronise");
        read_i32(&output)
    }

    #[test]
    #[ignore = "needs a MUSA device"]
    fn argmax_remap_bf16_matches_the_reference_and_remaps() {
        let ctx = MusaContext::new(0).expect("MUSA device 0");
        // The FAST vocabulary's full width, so the single-block grid-stride
        // loop is exercised at the size the model actually runs.
        let cols = 2112usize;
        let host = rounded(&values(cols, 0x51ee_d123));
        let logits = upload(&ctx, &host, Shape::new(vec![1, cols]));
        assert_eq!(select(&ctx, &logits, None), reference(&host, None));

        let table: Vec<i32> = (0..cols as i32).map(|column| 255_000 + column).collect();
        let table_buffer = i32_buffer(&ctx, &table);
        let table_tensor = i32_tensor(&table_buffer, cols);
        assert_eq!(
            select(&ctx, &logits, Some(&table_tensor)),
            reference(&host, Some(&table)),
            "the remap table must replace the column index"
        );
    }

    #[test]
    #[ignore = "needs a MUSA device"]
    fn argmax_remap_bf16_breaks_ties_on_the_higher_index() {
        let ctx = MusaContext::new(0).expect("MUSA device 0");
        let cols = 2112usize;
        let mut host = rounded(&values(cols, 0x0bad_cafe));
        for value in host.iter_mut() {
            *value = value.min(0.5);
        }
        // Two columns share the maximum; the kernel keeps the later one.
        host[7] = 1.0;
        host[1200] = 1.0;
        let logits = upload(&ctx, &host, Shape::new(vec![1, cols]));
        assert_eq!(select(&ctx, &logits, None), 1200);
    }
}
