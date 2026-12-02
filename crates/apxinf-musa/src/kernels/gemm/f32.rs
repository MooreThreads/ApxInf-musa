//! FP32 matrix multiply, for the one contraction that cannot be narrowed.
//!
//! PI0-FAST's SigLIP patch embedding is FP32 in the reference: the projection
//! is the raw `[-1, 1]` pixels against the checkpoint's FP32 patch weights. The
//! rest of the port is BF16, so this is the only FP32 GEMM the model asks for,
//! and it runs on cuBLAS/MUBLAS's f32 path rather than a tile kernel.
//!
//! Nothing here is new device code: the backend already exposes a strided
//! batched f32 GEMM for the vision attention's scores. This wraps it as a plain
//! row-major `A @ W` by reading the three operands as their column-major
//! transposes, which is exact -- the bytes of a row-major `[m, k]` matrix *are*
//! a column-major `[k, m]` one, with the leading dimension naming the row count
//! either way.

use apxinf_core::{DType, Error, Result, Tensor};

use crate::context::MusaContext;
#[cfg(apxinf_musa_available)]
use crate::ffi;
#[cfg(apxinf_musa_available)]
use crate::ffi::mublas::check_mublas;
#[cfg(apxinf_musa_available)]
use crate::kernels::contracts::{checked_i32, tensor_ptr};
#[cfg(not(apxinf_musa_available))]
use crate::kernels::native_unavailable;

/// `out = a @ weight`, all FP32 and row-major: `a` is `[rows, k]`, `weight` is
/// `[k, cols]`, `out` is `[rows, cols]`.
pub fn matmul_f32_into(
    ctx: &MusaContext,
    a: &Tensor,
    weight: &Tensor,
    out: &Tensor,
) -> Result<()> {
    let (rows, k) = require_f32_matrix(ctx, a, "matmul_f32", "a")?;
    let (weight_rows, cols) = require_f32_matrix(ctx, weight, "matmul_f32", "weight")?;
    if weight_rows != k {
        return Err(Error::Other(format!(
            "MUSA matmul_f32 contracts {rows}x{k} with {weight_rows}x{cols}"
        )));
    }
    let out_dims = out.shape().dims();
    if out.dtype() != DType::F32
        || out.device() != apxinf_core::Device::Musa(ctx.device_id())
        || out_dims != [rows, cols]
    {
        return Err(Error::Other(format!(
            "MUSA matmul_f32 expects an F32 [{rows}, {cols}] output, got {} {:?} on {}",
            out.dtype(),
            out_dims,
            out.device()
        )));
    }
    launch(ctx, a, weight, out, rows, cols, k)
}

fn require_f32_matrix(
    ctx: &MusaContext,
    tensor: &Tensor,
    operation: &str,
    name: &str,
) -> Result<(usize, usize)> {
    let dims = tensor.shape().dims();
    let [rows, cols] = dims else {
        return Err(Error::Other(format!(
            "MUSA {operation} {name} expects a 2-D tensor, got {dims:?}"
        )));
    };
    if tensor.dtype() != DType::F32
        || tensor.device() != apxinf_core::Device::Musa(ctx.device_id())
    {
        return Err(Error::Other(format!(
            "MUSA {operation} {name} expects F32 on MUSA{}, got {} on {}",
            ctx.device_id(),
            tensor.dtype(),
            tensor.device()
        )));
    }
    Ok((*rows, *cols))
}

#[cfg(apxinf_musa_available)]
fn launch(
    ctx: &MusaContext,
    a: &Tensor,
    weight: &Tensor,
    out: &Tensor,
    rows: usize,
    cols: usize,
    k: usize,
) -> Result<()> {
    let rows = checked_i32("matmul_f32", "rows", rows)?;
    let cols = checked_i32("matmul_f32", "cols", cols)?;
    let k = checked_i32("matmul_f32", "k", k)?;
    // `W^T @ A^T` in column-major: `weight` (`[k, cols]` row-major) is the
    // column-major `[cols, k]`, `a` (`[rows, k]` row-major) is the column-major
    // `[k, rows]`, and the result is the column-major `[cols, rows]` whose bytes
    // are `out`'s row-major `[rows, cols]`. So the MUBLAS `m` is our `cols`, its
    // `n` is our `rows`, and every leading dimension is the row count of the
    // column-major matrix it belongs to.
    //
    // SAFETY: all three operands are contiguous F32 allocations on this device
    // with the extents checked above and outlive the asynchronous launch.
    unsafe {
        check_mublas(ffi::mublas::apxinf_musa_f32_gemm_batched_colmajor(
            tensor_ptr(weight)?,
            tensor_ptr(a)?,
            tensor_ptr(out)?,
            cols,
            rows,
            k,
            0, // TRANSA: `weight` is already [cols, k] in column-major
            0, // TRANSB: `a` is already [k, rows] in column-major
            cols,
            k,
            cols,
            0,
            0,
            0,
            1,
            1.0,
            ctx.stream().handle(),
        ))
        .map_err(|message| crate::error::musa_error(format!("matmul_f32: {message}")))
    }
}

#[cfg(not(apxinf_musa_available))]
fn launch(
    _ctx: &MusaContext,
    _a: &Tensor,
    _weight: &Tensor,
    _out: &Tensor,
    _rows: usize,
    _cols: usize,
    _k: usize,
) -> Result<()> {
    Err(native_unavailable("gemm::matmul_f32"))
}
