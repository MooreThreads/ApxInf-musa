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
    launch(ctx, logits, remap, out, *cols)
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
