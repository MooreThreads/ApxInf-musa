//! Wan UMT5 eager BF16 relative attention and gated activation.
use super::contracts::{bf16_tensor, require_matching_bf16, require_matrix_bf16};
use crate::MusaContext;
use apxinf_core::{Error, Result, Tensor};

#[cfg(apxinf_musa_available)]
use super::contracts::tensor_ptr;
#[cfg(apxinf_musa_available)]
type Ptr = *mut std::ffi::c_void;
#[cfg(apxinf_musa_available)]
extern "C" {
    fn apxinf_umt5_attention(
        q: Ptr,
        k: Ptr,
        v: Ptr,
        bias: Ptr,
        out: Ptr,
        n: i32,
        stream: Ptr,
    ) -> i32;
    fn apxinf_umt5_gelu_gate(gate: Ptr, up: Ptr, out: Ptr, n: i32, stream: Ptr) -> i32;
}

pub fn attention(
    ctx: &MusaContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    bias: &Tensor,
) -> Result<Tensor> {
    let (n, width) = require_matrix_bf16(ctx, q, "UMT5 attention", "query")?;
    require_matching_bf16(ctx, "UMT5 attention", "key", q, k)?;
    require_matching_bf16(ctx, "UMT5 attention", "value", q, v)?;
    let b = require_matrix_bf16(ctx, bias, "UMT5 attention", "relative bias")?;
    if !(1..=512).contains(&n) || width != 4096 || b != (32, 64) {
        return Err(Error::Other("invalid UMT5 attention geometry".into()));
    }
    let out = bf16_tensor(ctx, &[n, width])?;
    #[cfg(apxinf_musa_available)]
    {
        // Shape and device validated above, all pointers live on the context's stream.
        unsafe {
            super::check_native(
                apxinf_umt5_attention(
                    tensor_ptr(q)?,
                    tensor_ptr(k)?,
                    tensor_ptr(v)?,
                    tensor_ptr(bias)?,
                    tensor_ptr(&out)?,
                    n as i32,
                    ctx.stream().handle(),
                ),
                "UMT5 relative attention",
            )?;
        }
        Ok(out)
    }
    #[cfg(not(apxinf_musa_available))]
    {
        let _ = out;
        Err(super::native_unavailable("UMT5 relative attention"))
    }
}

pub fn gelu_gate(ctx: &MusaContext, gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    let (n, width) = require_matrix_bf16(ctx, gate, "UMT5 GELU", "gate")?;
    require_matching_bf16(ctx, "UMT5 GELU", "up", gate, up)?;
    let size = i32::try_from(gate.numel())
        .map_err(|_| Error::Other("UMT5 GELU size exceeds i32".into()))?;
    if size <= 0 {
        return Err(Error::Other("empty UMT5 gate".into()));
    }
    let out = bf16_tensor(ctx, &[n, width])?;
    #[cfg(apxinf_musa_available)]
    {
        unsafe {
            super::check_native(
                apxinf_umt5_gelu_gate(
                    tensor_ptr(gate)?,
                    tensor_ptr(up)?,
                    tensor_ptr(&out)?,
                    size,
                    ctx.stream().handle(),
                ),
                "UMT5 GELU",
            )?;
        }
        Ok(out)
    }
    #[cfg(not(apxinf_musa_available))]
    {
        let _ = out;
        Err(super::native_unavailable("UMT5 GELU"))
    }
}
