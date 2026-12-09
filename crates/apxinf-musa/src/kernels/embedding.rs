//! Embedding operator contracts.

use apxinf_core::{DType, Error, Result, Tensor};

use super::contracts::{
    bf16_output, matrix_tensor, require_matrix_bf16, require_optional_vector_bf16,
    require_output_matrix};
#[cfg(apxinf_musa_available)]
use super::contracts::{checked_i32, optional_tensor_ptr, tensor_ptr};
use crate::buffer::MusaBuffer;
use crate::context::MusaContext;
#[cfg(apxinf_musa_available)]
use crate::ffi;
#[cfg(apxinf_musa_available)]
use crate::kernels::check_native;
#[cfg(not(apxinf_musa_available))]
use crate::kernels::native_unavailable;
use crate::kernels::not_ported;

/// Unscaled BF16 embedding gather with token ranges validated by the caller.
pub fn lookup(
    ctx: &MusaContext,
    table: &Tensor,
    ids: &MusaBuffer,
    tokens: usize,
) -> Result<Tensor> {
    let (_, width) = require_matrix_bf16(ctx, table, "embedding lookup", "table")?;
    if tokens == 0 || ids.device() != ctx.device_id() || ids.len() < tokens * 4 {
        return Err(Error::Other(
            "MUSA embedding lookup has invalid token ids".into(),
        ));
    }
    let output = matrix_tensor(ctx, tokens, width, bf16_output(ctx, tokens, width)?);
    #[cfg(apxinf_musa_available)]
    unsafe {
        check_native(
            ffi::custom::apxinf_musa_embedding_bf16_scaled(
                tensor_ptr(table)?,
                ids.ptr(),
                tensor_ptr(&output)?,
                checked_i32("embedding lookup", "tokens", tokens)?,
                checked_i32("embedding lookup", "width", width)?,
                1.0,
                ctx.stream().handle(),
            ),
            "embedding lookup",
        )?;
    }
    #[cfg(not(apxinf_musa_available))]
    return Err(native_unavailable("embedding::lookup"));
    Ok(output)
}

/// Gather rows from a BF16 embedding table by device-resident ids.
///
/// `ids` is a raw device buffer of `u32` token ids, not a typed tensor: the
/// runtime keeps token ids in a mapped buffer so a caller can publish a new
/// token without a copy, and that address is what reaches here.
///
/// Native: `kernels/custom/embedding.cuh`'s scaled gather, through
/// `adapters/custom_kernels.mu`.
pub fn lookup_bf16(
    ctx: &MusaContext,
    table: &Tensor,
    ids: &MusaBuffer,
    tokens: usize,
) -> Result<Tensor> {
    let (_, width) = require_matrix_bf16(ctx, table, "embedding lookup", "table")?;
    let mut output = matrix_tensor(ctx, tokens, width, bf16_output(ctx, tokens, width)?);
    lookup_bf16_into(ctx, table, ids, &mut output, tokens)?;
    Ok(output)
}

/// Write a scaled token-embedding gather into a caller-provided output.
pub fn lookup_bf16_into(
    ctx: &MusaContext,
    table: &Tensor,
    ids: &MusaBuffer,
    output: &mut Tensor,
    tokens: usize,
) -> Result<()> {
    lookup_bf16_into_impl(ctx, table, ids, output, tokens, true)
}

/// Same gather for ids this crate produced itself.
///
/// The π0-FAST decode loop feeds its own argmax output -- already remapped into
/// the table's rows -- straight back in. Re-reading those ids to host-check them
/// would put a device-to-host round trip inside every generated token, which
/// dominates an m=1 step, so this entry point skips the check.
///
/// # Safety
///
/// Every id in the first `tokens` entries of `ids` must be `< table.rows`. The
/// kernel indexes `table[ids[token] * width + col]` without a bounds check, so
/// an out-of-range id is an out-of-bounds device read.
pub unsafe fn lookup_bf16_into_trusted(
    ctx: &MusaContext,
    table: &Tensor,
    ids: &MusaBuffer,
    output: &mut Tensor,
    tokens: usize,
) -> Result<()> {
    lookup_bf16_into_impl(ctx, table, ids, output, tokens, false)
}

fn lookup_bf16_into_impl(
    ctx: &MusaContext,
    table: &Tensor,
    ids: &MusaBuffer,
    output: &mut Tensor,
    tokens: usize,
    check_ids: bool,
) -> Result<()> {
    let (vocab, width) = require_matrix_bf16(ctx, table, "embedding lookup", "table")?;
    if tokens == 0 {
        return Err(Error::Other(
            "MUSA embedding lookup needs a non-zero token count".into(),
        ));
    }
    if ids.device() != ctx.device_id() {
        return Err(Error::DeviceMismatch {
            expected: apxinf_core::Device::Musa(ctx.device_id()),
            got: apxinf_core::Device::Musa(ids.device()),
        });
    }
    let required = tokens
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or_else(|| Error::Other("MUSA embedding lookup id size overflow".into()))?;
    if ids.len() < required {
        return Err(Error::Other(format!(
            "MUSA embedding lookup needs {required} bytes of ids, has {}",
            ids.len()
        )));
    }
    require_output_matrix(ctx, output, tokens, width, "embedding lookup", "out")?;
    launch_lookup(ctx, table, ids, output, tokens, width, vocab, check_ids)
}

/// The bf16 value `sqrtf(width)` rounds to, as an f32.
///
/// Part of the operator's contract rather than a detail of it: the reference
/// multiplies the looked-up row by `bf16(sqrt(width))`, and for width 2048 that
/// is 45.25 rather than `sqrtf`'s 45.254833. Rounding the scalar before the
/// multiply is what makes the result independent of operand promotion -- see
/// `_lookup_bf16` in the torch eager bridge that recorded the reference (it is
/// not part of this tree), which carries the measurement.
fn scaled_sqrt_bf16(width: usize) -> f32 {
    let root = (width as f32).sqrt();
    let bits = root.to_bits();
    // Round-to-nearest-even into bf16 and back, which is exact in f32.
    let round = 0x7fff + ((bits >> 16) & 1);
    f32::from_bits(bits.wrapping_add(round) & 0xffff_0000)
}

/// The launch, split by whether this build has a MUSA toolkit.
///
/// # Out-of-range ids
/// The bridge raised on them (`index_select` checks its indices), and the CUDA
/// kernel writes zeros for them. This follows the bridge: the ids are read back
/// and checked first, and a bad one is reported with its position and the
/// table's size. The read is `tokens` integers -- once per inference, on the
/// prefill path, next to a gather over a gigabyte of table -- so it costs
/// nothing worth weighing against a silent zero that would look like a valid
/// embedding row downstream.
///
/// # Why the check is conditional
/// The `is_capturing()` term belongs to the **PI0.5 shared path**, not to a
/// graph mode π0-FAST once had: π0-FAST is eager-only and enters through
/// [`lookup_bf16_into_trusted`], so for it `check_ids` is always false and the
/// guard is never reached. PI0.5 calls [`lookup_bf16_into`] (`check_ids` true)
/// and still captures, so it is the only reason this branch exists.
///
/// The check is a **host round trip inside the model's execution**, which
/// `doc/model-execution-wiring.md`'s residency gate forbids between the public
/// inputs and the outputs, and a synchronous device-to-host copy cannot appear
/// inside a capture region at all. PI0.5 therefore runs the check during
/// preparation -- before `musaStreamBeginCapture`, on the same stream and
/// buffers -- so its prepared plan does validate the ids the buffers hold.
///
/// A plan is replayed only by those PI0.5 models, and the validity of its ids
/// is checked by the model layer where it publishes them
/// (`pi05/model_runner/runner.rs::validate_token_ids` and the π0-FAST frontend's
/// `device_tokens`), on every request. That check -- not this one -- is what
/// keeps a prepared plan safe. `graph::is_capturing()` is the seam: it is set
/// only between `musaStreamBeginCapture` and `musaStreamEndCapture`.
#[cfg(apxinf_musa_available)]
fn launch_lookup(
    ctx: &MusaContext,
    table: &Tensor,
    ids: &MusaBuffer,
    output: &Tensor,
    tokens: usize,
    width: usize,
    vocab: usize,
    check_ids: bool,
) -> Result<()> {
    // PI0.5 capture seam (see the doc above); π0-FAST always arrives through
    // `lookup_bf16_into_trusted`, i.e. with `check_ids == false`.
    if check_ids && !crate::workspace::is_capturing() {
        let mut raw = vec![0u8; tokens * std::mem::size_of::<u32>()];
        ids.copy_to_host(&mut raw)
            .map_err(|message| Error::Other(format!("MUSA embedding lookup ids: {message}")))?;
        for (position, chunk) in raw.chunks_exact(4).enumerate() {
            let id = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if id as usize >= vocab {
                return Err(Error::Other(format!(
                "MUSA embedding lookup id {id} at {position} is outside the table's {vocab} rows"
            )));
            }
        }
    }
    let normalizer = scaled_sqrt_bf16(width);
    let tokens = checked_i32("embedding lookup", "tokens", tokens)?;
    let width = checked_i32("embedding lookup", "width", width)?;
    // SAFETY: the table and the output are BF16 allocations on this device of
    // the shapes `require_matrix_bf16` and `matrix_tensor` established, the ids
    // are a device buffer of at least `tokens` u32 (checked above) whose every
    // value is inside the table, and both outlive the asynchronous launch.
    unsafe {
        check_native(
            ffi::custom::apxinf_musa_embedding_bf16_scaled(
                tensor_ptr(table)?,
                ids.ptr(),
                tensor_ptr(output)?,
                tokens,
                width,
                normalizer,
                ctx.stream().handle(),
            ),
            "embedding lookup",
        )
    }
}

#[cfg(not(apxinf_musa_available))]
fn launch_lookup(
    _ctx: &MusaContext,
    _table: &Tensor,
    _ids: &MusaBuffer,
    _output: &Tensor,
    _tokens: usize,
    _width: usize,
    _vocab: usize,
    _check_ids: bool,
) -> Result<()> {
    Err(native_unavailable("embedding::lookup_bf16"))
}

/// Add a per-position bias to a projection, tiled across views.
///
/// `position` is BF16 `[tokens_per_view, cols]` or `[1, tokens_per_view, cols]`
/// and `projection` has a row count that is a multiple of `tokens_per_view`.
pub fn add_position_bf16(
    ctx: &MusaContext,
    projection: &Tensor,
    bias: Option<&Tensor>,
    position: &Tensor,
    tokens_per_view: usize,
) -> Result<Tensor> {
    let (rows, cols) = require_matrix_bf16(ctx, projection, "position embedding", "projection")?;
    let mut output = matrix_tensor(ctx, rows, cols, bf16_output(ctx, rows, cols)?);
    add_position_bf16_into(ctx, projection, bias, position, &mut output, tokens_per_view)?;
    Ok(output)
}

/// Write the position-added projection into a caller-provided output.
pub fn add_position_bf16_into(
    ctx: &MusaContext,
    projection: &Tensor,
    bias: Option<&Tensor>,
    position: &Tensor,
    output: &mut Tensor,
    tokens_per_view: usize,
) -> Result<()> {
    let (rows, cols) = require_matrix_bf16(ctx, projection, "position embedding", "projection")?;
    if tokens_per_view == 0 || rows % tokens_per_view != 0 {
        return Err(Error::Other(format!(
            "MUSA position embedding needs tokens_per_view dividing {rows} rows, got {tokens_per_view}"
        )));
    }
    let position_dims = position.shape().dims();
    let position_ok = match position_dims {
        [tokens, width] => *tokens == tokens_per_view && *width == cols,
        [one, tokens, width] => *one == 1 && *tokens == tokens_per_view && *width == cols,
        _ => false,
    };
    // The device is checked here rather than by `require_matrix_bf16`, because
    // this operand is allowed two ranks: a same-shaped tensor living on another
    // device would pass a shape check and then be dereferenced by the kernel.
    if position.dtype() != apxinf_core::DType::BF16
        || position.device() != apxinf_core::Device::Musa(ctx.device_id())
        || !position_ok
    {
        return Err(Error::Other(format!(
            "MUSA position embedding expects a BF16 [{tokens_per_view}, {cols}] or \
             [1, {tokens_per_view}, {cols}] position table on MUSA{}, got {} {:?} on {}",
            ctx.device_id(),
            position.dtype(),
            position_dims,
            position.device()
        )));
    }
    require_optional_vector_bf16(ctx, bias, cols, "position embedding", "bias")?;
    require_output_matrix(ctx, output, rows, cols, "position embedding", "out")?;
    launch_position(ctx, projection, bias, position, output, rows, cols, tokens_per_view)
}

/// The launch, split by whether this build has a MUSA toolkit.
#[cfg(apxinf_musa_available)]
#[allow(clippy::too_many_arguments)]
fn launch_position(
    ctx: &MusaContext,
    projection: &Tensor,
    bias: Option<&Tensor>,
    position: &Tensor,
    output: &Tensor,
    rows: usize,
    cols: usize,
    tokens_per_view: usize,
) -> Result<()> {
    let rows = checked_i32("position embedding", "rows", rows)?;
    let cols = checked_i32("position embedding", "cols", cols)?;
    let tokens_per_view = checked_i32("position embedding", "tokens_per_view", tokens_per_view)?;
    let bias_pointer = optional_tensor_ptr(bias)?;
    // SAFETY: shapes, dtypes and one device are established above; `position`
    // holds exactly `tokens_per_view * cols` contiguous elements of the same
    // width as the projection (checked by shape), and every buffer outlives the
    // asynchronous launch on `ctx.stream()`.
    unsafe {
        check_native(
            ffi::custom::apxinf_musa_add_position_bf16(
                tensor_ptr(projection)?,
                bias_pointer,
                tensor_ptr(position)?,
                tensor_ptr(output)?,
                rows,
                cols,
                tokens_per_view,
                ctx.stream().handle(),
            ),
            "position embedding",
        )
    }
}

#[cfg(not(apxinf_musa_available))]
#[allow(clippy::too_many_arguments)]
fn launch_position(
    _ctx: &MusaContext,
    _projection: &Tensor,
    _bias: Option<&Tensor>,
    _position: &Tensor,
    _output: &Tensor,
    _rows: usize,
    _cols: usize,
    _tokens_per_view: usize,
) -> Result<()> {
    Err(native_unavailable("embedding::add_position_bf16"))
}

/// Add a per-position bias to an FP32 projection, rounding to BF16 once.
///
/// PI0-FAST's SigLIP patch embedding is FP32 end to end: the projection is the
/// raw `[-1, 1]` pixels against the checkpoint's FP32 patch weights, and the
/// position table and bias stay FP32 too. Only the result is BF16, because the
/// vision tower that consumes it is BF16. This is that epilogue: `projection +
/// position[row % tokens_per_view] + bias`, all in f32, rounded once.
pub fn add_position_f32_bf16(
    ctx: &MusaContext,
    projection: &Tensor,
    bias: Option<&Tensor>,
    position: &Tensor,
    tokens_per_view: usize,
) -> Result<Tensor> {
    let dims = projection.shape().dims();
    let [rows, cols] = dims else {
        return Err(Error::Other(format!(
            "MUSA FP32 position embedding expects a 2-D projection, got {dims:?}"
        )));
    };
    let mut output = matrix_tensor(ctx, *rows, *cols, bf16_output(ctx, *rows, *cols)?);
    add_position_f32_bf16_into(ctx, projection, bias, position, &mut output, tokens_per_view)?;
    Ok(output)
}

/// Write the FP32 position-added projection into a caller-provided BF16 output.
pub fn add_position_f32_bf16_into(
    ctx: &MusaContext,
    projection: &Tensor,
    bias: Option<&Tensor>,
    position: &Tensor,
    output: &mut Tensor,
    tokens_per_view: usize,
) -> Result<()> {
    let dims = projection.shape().dims();
    let expected = apxinf_core::Device::Musa(ctx.device_id());
    if projection.dtype() != DType::F32 || dims.len() != 2 || projection.device() != expected {
        return Err(Error::Other(format!(
            "MUSA FP32 position embedding expects an FP32 [rows, cols] projection on {expected}, \
             got {} {:?} on {}",
            projection.dtype(),
            dims,
            projection.device()
        )));
    }
    let (rows, cols) = (dims[0], dims[1]);
    if tokens_per_view == 0 || rows % tokens_per_view != 0 {
        return Err(Error::Other(format!(
            "MUSA FP32 position embedding needs tokens_per_view dividing {rows} rows, got \
             {tokens_per_view}"
        )));
    }
    let position_dims = position.shape().dims();
    let position_ok = match position_dims {
        [tokens, width] => *tokens == tokens_per_view && *width == cols,
        [one, tokens, width] => *one == 1 && *tokens == tokens_per_view && *width == cols,
        _ => false,
    };
    if position.dtype() != DType::F32 || position.device() != expected || !position_ok {
        return Err(Error::Other(format!(
            "MUSA FP32 position embedding expects an F32 [{tokens_per_view}, {cols}] or \
             [1, {tokens_per_view}, {cols}] position table on {expected}, got {} {:?} on {}",
            position.dtype(),
            position_dims,
            position.device()
        )));
    }
    if let Some(bias) = bias {
        let bias_dims = bias.shape().dims();
        if bias.dtype() != DType::F32 || bias.device() != expected || bias_dims != [cols] {
            return Err(Error::Other(format!(
                "MUSA FP32 position embedding expects an F32 [{cols}] bias on {expected}, got {} \
                 {:?} on {}",
                bias.dtype(),
                bias_dims,
                bias.device()
            )));
        }
    }
    require_output_matrix(ctx, output, rows, cols, "FP32 position embedding", "out")?;
    launch_position_f32_bf16(
        ctx,
        projection,
        bias,
        position,
        output,
        rows,
        cols,
        tokens_per_view,
    )
}

#[cfg(apxinf_musa_available)]
#[allow(clippy::too_many_arguments)]
fn launch_position_f32_bf16(
    ctx: &MusaContext,
    projection: &Tensor,
    bias: Option<&Tensor>,
    position: &Tensor,
    output: &Tensor,
    rows: usize,
    cols: usize,
    tokens_per_view: usize,
) -> Result<()> {
    let rows = checked_i32("FP32 position embedding", "rows", rows)?;
    let cols = checked_i32("FP32 position embedding", "cols", cols)?;
    let tokens_per_view =
        checked_i32("FP32 position embedding", "tokens_per_view", tokens_per_view)?;
    // SAFETY: shapes, dtypes and one device are established by the caller; the
    // buffers outlive the asynchronous launch on `ctx.stream()`.
    unsafe {
        check_native(
            ffi::custom::apxinf_musa_add_position_f32_bf16(
                tensor_ptr(projection)?,
                optional_tensor_ptr(bias)?,
                tensor_ptr(position)?,
                tensor_ptr(output)?,
                rows,
                cols,
                tokens_per_view,
                ctx.stream().handle(),
            ),
            "FP32 position embedding",
        )
    }
}

#[cfg(not(apxinf_musa_available))]
#[allow(clippy::too_many_arguments)]
fn launch_position_f32_bf16(
    _ctx: &MusaContext,
    _projection: &Tensor,
    _bias: Option<&Tensor>,
    _position: &Tensor,
    _output: &Tensor,
    _rows: usize,
    _cols: usize,
    _tokens_per_view: usize,
) -> Result<()> {
    Err(native_unavailable("embedding::add_position_f32_bf16"))
}

// ── FP16 embedding (not ported) ──────────────────────────────────────────

/// Gather rows from an FP16 embedding table by device-resident ids.
pub fn lookup_f16(
    ctx: &MusaContext,
    table: &Tensor,
    ids: &MusaBuffer,
    tokens: usize,
) -> Result<Tensor> {
    let _ = (ctx, table, ids, tokens);
    Err(not_ported("embedding::lookup_f16"))
}

/// Add a per-position bias to an FP16 projection.
pub fn add_position_f16(
    ctx: &MusaContext,
    projection: &Tensor,
    bias: Option<&Tensor>,
    position: &Tensor,
    tokens_per_view: usize,
) -> Result<Tensor> {
    let _ = (ctx, projection, bias, position, tokens_per_view);
    Err(not_ported("embedding::add_position_f16"))
}

#[cfg(all(test, apxinf_musa_available))]
mod tests {
    //! Device tests for the embedding kernels.
    //!
    //! The eager π0-FAST device test runs `embedding.lookup_bf16` against the
    //! real 1.05 GB table with the checkpoint's weights, and the result is
    //! bit-identical over all 20480 recorded elements -- the strongest
    //! statement available about the multiplier, since `sqrtf(width)` instead
    //! of `bf16(sqrt(width))` would move 542 of them (the kernel source records
    //! that measurement in `kernels/custom/embedding.cuh`). What that path
    //! cannot reach is the **refusal**:
    //! every id the model emits is inside the table, so the branch that rejects
    //! an out-of-range one has no reference to be compared against. That is what
    //! this checks, along with the gather itself on a table small enough to
    //! write down.
    //!
    //! `add_position_bf16` gets the same treatment from the other side: its
    //! `position` operand is checked by hand (two ranks, so `require_matrix_bf16`
    //! does not reach it) and a tensor from another device is the failure that
    //! check exists to prevent.
    //!
    //! Needs a MUSA device, so they are `#[ignore]`d:
    //! `cargo test -p apxinf-musa --lib -- --ignored --nocapture`.

    use apxinf_core::{DType, Shape, Tensor};

    use crate::buffer::MusaBuffer;
    use crate::context::MusaContext;
    use crate::kernels::embedding::{add_position_bf16, lookup_bf16, scaled_sqrt_bf16};
    use crate::kernels::test_support::{from_bf16_bits, read_back, to_bf16_bits, upload, values};

    fn ids_buffer(ctx: &MusaContext, ids: &[u32]) -> MusaBuffer {
        let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        let buffer = MusaBuffer::alloc_on(ctx, bytes.len()).expect("allocate ids");
        buffer.copy_from_host(&bytes).expect("upload ids");
        buffer
    }

    #[test]
    #[ignore = "needs a MUSA device"]
    fn unscaled_lookup_gathers_validated_rows() {
        let ctx = MusaContext::new(0).expect("MUSA device 0");
        let (vocab, width) = (16usize, 8usize);
        let table_values = values(vocab * width, 0x5eed_1234);
        let table = upload(&ctx, &table_values, Shape::new(vec![vocab, width]));
        let ids = [3u32, 0, 15, 3];
        let output = super::lookup(&ctx, &table, &ids_buffer(&ctx, &ids), ids.len())
            .expect("unscaled embedding lookup");
        ctx.stream().synchronize().expect("synchronise");
        let mut expected = Vec::new();
        for id in ids {
            for col in 0..width {
                expected.push(from_bf16_bits(to_bf16_bits(
                    table_values[id as usize * width + col],
                )));
            }
        }
        assert_eq!(read_back(&output), expected);
    }

    #[test]
    #[ignore = "needs a MUSA device"]
    fn unscaled_lookup_rejects_invalid_token_buffer_lengths() {
        let ctx = MusaContext::new(0).expect("MUSA device 0");
        let table = upload(&ctx, &values(32, 0x5eed_1234), Shape::new(vec![4, 8]));
        let ids = ids_buffer(&ctx, &[0]);
        for tokens in [0, 2] {
            let error = super::lookup(&ctx, &table, &ids, tokens)
                .expect_err("invalid token buffer length");
            assert!(error.to_string().contains("invalid token ids"));
        }
    }

    #[test]
    #[ignore = "needs a MUSA device"]
    fn lookup_gathers_the_selected_rows_scaled_once() {
        let ctx = MusaContext::new(0).expect("MUSA device 0");
        let (vocab, width) = (16usize, 8usize);
        let table_values = values(vocab * width, 0x5eed_1234);
        let table = upload(&ctx, &table_values, Shape::new(vec![vocab, width]));
        let ids = [3u32, 0, 15, 3];

        let out = lookup_bf16(&ctx, &table, &ids_buffer(&ctx, &ids), ids.len())
            .expect("native embedding lookup");
        ctx.stream().synchronize().expect("synchronise");
        let got = read_back(&out);

        // A gather and one rounded multiply: no reduction, so nothing to
        // accumulate and nothing to gate. Bit equality is the right assertion,
        // and it is what a wrong row or a dropped scale fails.
        let scale = scaled_sqrt_bf16(width);
        let mut expected = Vec::new();
        for id in ids {
            for col in 0..width {
                let value = from_bf16_bits(to_bf16_bits(table_values[id as usize * width + col]));
                expected.push(from_bf16_bits(to_bf16_bits(value * scale)));
            }
        }
        assert_eq!(got, expected, "lookup must gather exactly the named rows");
        println!(
            "  lookup {vocab}x{width}, ids {ids:?}, scale {scale}: bit-identical over {} elements",
            got.len()
        );
    }

    #[test]
    #[ignore = "needs a MUSA device"]
    fn lookup_refuses_an_id_outside_the_table() {
        let ctx = MusaContext::new(0).expect("MUSA device 0");
        let (vocab, width) = (4usize, 8usize);
        let table = upload(
            &ctx,
            &values(vocab * width, 0x0bad_c0de),
            Shape::new(vec![vocab, width]),
        );
        let ids = [1u32, 4];

        // The bridge raised on this through `index_select`; the CUDA kernel
        // writes zeros. Following the bridge is only defensible if the refusal
        // actually happens, and names what was wrong -- which is what this pins
        // down. A silent zero would look like a valid embedding row downstream.
        let error = lookup_bf16(&ctx, &table, &ids_buffer(&ctx, &ids), ids.len())
            .expect_err("an id past the end of the table must be refused");
        let message = error.to_string();
        assert!(
            message.contains("id 4") && message.contains("at 1") && message.contains("4 rows"),
            "unhelpful refusal: {message}"
        );
        println!("  lookup refused: {message}");
    }

    #[test]
    #[ignore = "needs a MUSA device"]
    fn position_embedding_refuses_a_position_table_on_another_device() {
        let ctx = MusaContext::new(0).expect("MUSA device 0");
        let projection = upload(&ctx, &values(15 * 7, 0x5eed_1234), Shape::new(vec![15, 7]));

        // The kernel dereferences `position` through a raw pointer, so an
        // operand of the right shape on the wrong device is a fault rather than
        // a wrong answer. `position` is checked by hand for exactly this reason
        // -- it is the one operand `require_matrix_bf16` cannot reach, because
        // it accepts two ranks.
        let position = Tensor::zeros(Shape::new(vec![5, 7]), DType::BF16);
        let error = add_position_bf16(&ctx, &projection, None, &position, 5)
            .expect_err("a host operand must be refused");
        assert!(
            error.to_string().contains("position table on MUSA0"),
            "unhelpful refusal: {error}"
        );
        println!("  position embedding refused: {error}");
    }

    fn upload_f32(ctx: &MusaContext, host: &[f32], dims: &[usize]) -> Tensor {
        let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
        let buffer = MusaBuffer::alloc_on(ctx, bytes.len()).expect("allocate f32 operand");
        buffer.copy_from_host(&bytes).expect("upload f32 operand");
        buffer
            .as_tensor(Shape::new(dims.to_vec()), DType::F32)
            .expect("view as f32")
    }

    /// `add_position_f32_bf16`: FP32 projection plus a per-view position row
    /// and an optional bias, rounded once to BF16 per element.
    #[test]
    #[ignore = "needs a MUSA device"]
    fn add_position_f32_bf16_adds_both_tables_and_rounds_once() {
        let ctx = MusaContext::new(0).expect("MUSA device 0");
        let (tokens_per_view, views, cols) = (4usize, 2usize, 6usize);
        let rows = tokens_per_view * views;
        let projection = values(rows * cols, 0x1234_5678);
        let position = values(tokens_per_view * cols, 0x0f0f_2222);
        let bias = values(cols, 0x7777_1234);
        let projection_device = upload_f32(&ctx, &projection, &[rows, cols]);
        let position_device = upload_f32(&ctx, &position, &[tokens_per_view, cols]);
        let bias_device = upload_f32(&ctx, &bias, &[cols]);

        for use_bias in [false, true] {
            let output = super::add_position_f32_bf16(
                &ctx,
                &projection_device,
                use_bias.then_some(&bias_device),
                &position_device,
                tokens_per_view,
            )
            .expect("native FP32 position embedding");
            ctx.stream().synchronize().expect("synchronise");

            let mut expected = Vec::with_capacity(rows * cols);
            for row in 0..rows {
                for col in 0..cols {
                    let mut value =
                        projection[row * cols + col] + position[(row % tokens_per_view) * cols + col];
                    if use_bias {
                        value += bias[col];
                    }
                    expected.push(from_bf16_bits(to_bf16_bits(value)));
                }
            }
            assert_eq!(read_back(&output), expected, "use_bias={use_bias}");
        }
    }
}
