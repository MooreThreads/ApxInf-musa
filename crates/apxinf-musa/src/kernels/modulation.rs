//! Device modulation and rotation with token- or head-specific parameters.
use super::contracts::{require_matrix_bf16, require_output_dtype_tensor};
use crate::MusaContext;
use apxinf_core::{DType, Error, Result, Tensor};

#[cfg(apxinf_musa_available)]
use {
    super::{
        check_native,
        contracts::{bf16_tensor, checked_i32, checked_i64, tensor_ptr},
    },
    crate::ffi::custom,
};

/// Given base [groups, width] and step [tokens or 1, groups, width], select
/// the shift/scale at `offset`, or a single gate if a residual is supplied.
/// A split selects one of two compact modulation rows at each token index.
pub fn token_modulation_split_bf16(
    ctx: &MusaContext, input: &Tensor, base: &Tensor, step: &Tensor,
    split: Option<usize>, offset: usize, residual: Option<&Tensor>,
) -> Result<Tensor> {
    let op = "token_modulation";
    let (rows, width) = require_matrix_bf16(ctx, input, op, "input")?;
    let (groups, cols) = require_matrix_bf16(ctx, base, op, "base")?;
    let step_rows = *step.shape().dims().first().unwrap_or(&0);
    if rows == 0
        || width == 0
        || cols != width
        || offset >= groups
        || (residual.is_none() && offset == groups - 1)
        || match split { Some(cut) => step_rows != 2 || cut > rows || cut >= i32::MAX as usize, None => step_rows != 1 && step_rows != rows }
    {
        return Err(Error::Other(
            "invalid token modulation shape or offset".into(),
        ));
    }
    require_output_dtype_tensor(
        ctx,
        step,
        &[step_rows, groups, width],
        DType::BF16,
        op,
        "step",
    )?;
    if let Some(r) = residual {
        require_output_dtype_tensor(ctx, r, &[rows, width], DType::BF16, op, "residual")?;
    }
    #[cfg(apxinf_musa_available)]
    {
        let out = bf16_tensor(ctx, &[rows, width])?;
        // SAFETY: size, device, broadcasting and both group offsets are checked above.
        unsafe {
            check_native(
                custom::apxinf_musa_token_modulation_bf16(
                    tensor_ptr(input)?,
                    residual
                        .map(tensor_ptr)
                        .transpose()?
                        .unwrap_or(std::ptr::null_mut()),
                    tensor_ptr(base)?,
                    tensor_ptr(step)?,
                    tensor_ptr(&out)?,
                    checked_i32(op, "rows", rows)?,
                    checked_i32(op, "width", width)?,
                    checked_i32(op, "groups", groups)?,
                    checked_i32(op, "offset", offset)?,
                    split.map_or(i32::from(step_rows != 1), |cut| -(cut as i32) - 1),
                    ctx.stream().handle(),
                ),
                op,
            )?;
        }
        Ok(out)
    }
    #[cfg(not(apxinf_musa_available))]
    Err(super::native_unavailable(op))
}

/// Apply adjacent-channel rotations to each head of a [tokens, heads * dim] matrix.
/// The FP32 [tokens, dim] table contains interleaved cosine and sine pairs.
pub fn interleaved_rope_bf16(
    ctx: &MusaContext,
    input: &Tensor,
    table: &Tensor,
    heads: usize,
) -> Result<Tensor> {
    let op = "interleaved_rope";
    let (rows, width) = require_matrix_bf16(ctx, input, op, "input")?;
    if rows == 0 || width == 0 || heads == 0 || width % heads != 0 || (width / heads) % 2 != 0 {
        return Err(Error::Other(
            "invalid interleaved RoPE head dimensions".into(),
        ));
    }
    let dim = width / heads;
    require_output_dtype_tensor(ctx, table, &[rows, dim], DType::F32, op, "frequencies")?;
    #[cfg(apxinf_musa_available)]
    {
        let out = bf16_tensor(ctx, &[rows, width])?;
        // SAFETY: both contiguous matrices are on the context device and each pair fits its row.
        unsafe {
            check_native(
                custom::apxinf_musa_interleaved_rope_bf16(
                    tensor_ptr(input)?,
                    tensor_ptr(table)?,
                    tensor_ptr(&out)?,
                    checked_i32(op, "rows", rows)?,
                    checked_i32(op, "heads", heads)?,
                    checked_i32(op, "dim", dim)?,
                    ctx.stream().handle(),
                ),
                op,
            )?;
        }
        Ok(out)
    }
    #[cfg(not(apxinf_musa_available))]
    Err(super::native_unavailable(op))
}

/// Multiply each contiguous group of input channels by sigmoid(group logit).
pub fn sigmoid_group_gate_bf16(
    ctx: &MusaContext,
    input: &Tensor,
    logits: &Tensor,
) -> Result<Tensor> {
    let op = "sigmoid_group_gate";
    let (rows, width) = require_matrix_bf16(ctx, input, op, "input")?;
    let (lr, groups) = require_matrix_bf16(ctx, logits, op, "logits")?;
    if rows == 0 || width == 0 || groups == 0 || lr != rows || width % groups != 0 {
        return Err(Error::Other("invalid sigmoid group gate geometry".into()));
    }
    #[cfg(apxinf_musa_available)]
    {
        let out = bf16_tensor(ctx, &[rows, width])?;
        // SAFETY: groups evenly partition each row and one logit is present per group.
        unsafe {
            check_native(
                custom::apxinf_musa_sigmoid_group_gate_bf16(
                    tensor_ptr(input)?,
                    tensor_ptr(logits)?,
                    tensor_ptr(&out)?,
                    checked_i64(op, "count", input.shape().numel())?,
                    checked_i32(op, "group width", width / groups)?,
                    ctx.stream().handle(),
                ),
                op,
            )?;
        }
        Ok(out)
    }
    #[cfg(not(apxinf_musa_available))]
    Err(super::native_unavailable(op))
}
