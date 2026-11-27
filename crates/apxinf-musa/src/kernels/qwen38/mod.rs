//! qwen38 (Qwen3.8-27B) kernel facade — M1 batch 1.
//!
//! Device code: `kernels/custom/qwen38.cuh`; launchers: `adapters/custom_kernels.mu`
//! (`apxinf_musa_qwen38_*`). Math ground truth: the f64 oracles in
//! `crates/apxinf-cuda-new/tests/qwen38_gdn.rs` (recurrence, conv, l2-norm) and
//! `native/kernels/custom/gdn_ops.cu:227-229` (decay/beta formulas), restated by
//! `tests/qwen38_contracts.rs`.
//!
//! Sequence-tensor contracts are BATCH-FIRST `[tokens, ...]` rows — see the
//! module comment in the device file for why this is pinned in writing.

mod sequence;
mod sampling;
pub use sampling::create_token_sampler;
pub use sequence::gdn_causal_conv_prefill;

use apxinf_core::{Error, Result, Tensor};

#[cfg(apxinf_musa_available)]
use super::contracts::{checked_i32, tensor_ptr};
use crate::context::MusaContext;
#[cfg(apxinf_musa_available)]
use crate::ffi;
#[cfg(apxinf_musa_available)]
use crate::kernels::check_native;

fn require_shape(
    tensor: &Tensor,
    dtype: DType,
    want: &[usize],
    operation: &str,
    label: &str,
) -> Result<()> {
    let dims = tensor.shape().dims();
    if tensor.dtype() != dtype || dims != want {
        return Err(Error::Other(format!(
            "{operation}: {label} must be {dtype:?} {want:?}, got {:?} {dims:?}",
            tensor.dtype()
        )));
    }
    Ok(())
}

fn dims_of(tensor: &Tensor) -> Vec<usize> {
    tensor.shape().dims().to_vec()
}

fn numel_of(tensor: &Tensor) -> i64 {
    tensor.shape().dims().iter().product::<usize>() as i64
}

/// Copy two unequal column groups from a contiguous BF16 projection.
pub fn split_projection_bf16(ctx:&MusaContext,input:&Tensor,left:&mut Tensor,right:&mut Tensor)->Result<()> {
    let dims=input.shape().dims();let ld=left.shape().dims();let rd=right.shape().dims();
    if dims.len()!=2||ld.len()!=2||rd.len()!=2||dims[0]==0||ld[0]!=dims[0]||rd[0]!=dims[0]||ld[1]==0||rd[1]==0||ld[1].checked_add(rd[1])!=Some(dims[1]) {
        return Err(Error::Other("projection split requires [rows,left+right] and matching nonempty outputs".into()));
    }
    if dims[0].checked_mul(dims[1]).filter(|&n|n<=i32::MAX as usize-255).is_none() {
        return Err(Error::Other("projection split exceeds native indexing capacity".into()));
    }
    for t in [&*input,&*left,&*right] {if t.dtype()!=DType::BF16||t.device()!=apxinf_core::Device::Musa(ctx.device_id()){return Err(Error::Other("projection split requires BF16 on context device".into()));}}
    require_disjoint_chunk_storage(&[input,left,right])?;
    #[cfg(apxinf_musa_available)]
    unsafe {check_native(ffi::custom::apxinf_musa_qwen38_split_projection(tensor_ptr(input)?,tensor_ptr(left)?,tensor_ptr(right)?,checked_i32("projection split","rows",dims[0])?,checked_i32("projection split","left width",ld[1])?,checked_i32("projection split","right width",rd[1])?,ctx.stream().handle()),"projection split")}
    #[cfg(not(apxinf_musa_available))]
    Err(Error::Other("projection split requires native MUSA".into()))
}

#[cfg(apxinf_musa_available)]
/// Reduce one BF16 logits row on device into one I32 token index. Lowest index
/// wins ties; any NaN or infinity is rejected and reported as `-1` in `out`.
pub fn argmax_bf16(ctx: &MusaContext, logits: &Tensor, out: &mut Tensor) -> Result<()> {
    if logits.dtype() != DType::BF16 || logits.shape().numel() == 0 {
        return Err(Error::Other("qwen38 argmax logits must be non-empty BF16".into()));
    }
    if out.dtype() != DType::I32 || out.shape().numel() != 1 {
        return Err(Error::Other("qwen38 argmax output must be one I32".into()));
    }
    if logits.device() != apxinf_core::Device::Musa(ctx.device_id())
        || out.device() != apxinf_core::Device::Musa(ctx.device_id())
    {
        return Err(Error::Other("qwen38 argmax tensors must be on the context device".into()));
    }
    let count = i32::try_from(logits.shape().numel())
        .map_err(|_| Error::Other("qwen38 argmax logits exceed i32 count".into()))?;
    unsafe {
        check_native(
            ffi::custom::apxinf_musa_qwen38_argmax_bf16(
                tensor_ptr(logits)?,
                count,
                tensor_ptr(out)?,
                ctx.stream().handle(),
            ),
            "qwen38 argmax_bf16",
        )
    }
}

#[cfg(not(apxinf_musa_available))]
pub fn argmax_bf16(_ctx: &MusaContext, _logits: &Tensor, _out: &mut Tensor) -> Result<()> {
    Err(super::native_unavailable("qwen38 argmax_bf16"))
}

use apxinf_core::DType;

// ── GDN: fused recurrent step ─────────────────────────────────────────────

/// One GDN recurrence step over a single token. `state` is
/// `[v_heads, v_dim, k_dim]` F32, updated in place (log-space `decay` input;
/// the kernel applies `exp`). q/k `[k_heads, k_dim]`, v `[v_heads, v_dim]`
/// BF16; decay/beta `[v_heads]` F32; out `[v_heads, v_dim]` BF16.
pub fn gdn_recurrent_step(
    ctx: &MusaContext,
    state: &mut Tensor,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    decay: &Tensor,
    beta: &Tensor,
    out: &mut Tensor,
) -> Result<()> {
    let sd = dims_of(state);
    if sd.len() != 3 {
        return Err(Error::Other(format!(
            "qwen38 gdn_recurrent_step: state must be 3-D, got {sd:?}"
        )));
    }
    let (v_heads, v_dim, k_dim) = (sd[0], sd[1], sd[2]);
    let k_rows = dims_of(q).first().copied().unwrap_or(0);
    if k_rows == 0 || v_dim == 0 || v_heads % k_rows != 0 {
        return Err(Error::Other(format!(
            "qwen38 gdn_recurrent_step: head sharing requires v_heads % k_heads == 0 \
             (v_heads={v_heads}, k_heads from q={k_rows})"
        )));
    }
    let k_heads = k_rows;
    require_shape(q, DType::BF16, &[k_heads, k_dim], "qwen38 gdn_recurrent_step", "q")?;
    require_shape(k, DType::BF16, &[k_heads, k_dim], "qwen38 gdn_recurrent_step", "k")?;
    require_shape(v, DType::BF16, &[v_heads, v_dim], "qwen38 gdn_recurrent_step", "v")?;
    require_shape(decay, DType::F32, &[v_heads], "qwen38 gdn_recurrent_step", "decay")?;
    require_shape(beta, DType::F32, &[v_heads], "qwen38 gdn_recurrent_step", "beta")?;
    require_shape(out, DType::BF16, &[v_heads, v_dim], "qwen38 gdn_recurrent_step", "out")?;
    if state.dtype() != DType::F32 {
        return Err(Error::Other(
            "qwen38 gdn_recurrent_step: state must be F32".into(),
        ));
    }
    #[cfg(apxinf_musa_available)]
    { launch_gdn_recurrent_step(ctx, state, q, k, v, decay, beta, out, v_heads, k_heads, v_dim, k_dim) }
    #[cfg(not(apxinf_musa_available))]
    { Err(super::native_unavailable("qwen38 gdn_recurrent_step")) }
}

#[cfg(apxinf_musa_available)]
#[allow(clippy::too_many_arguments)]
fn launch_gdn_recurrent_step(
    ctx: &MusaContext,
    state: &Tensor,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    decay: &Tensor,
    beta: &Tensor,
    out: &Tensor,
    v_heads: usize,
    k_heads: usize,
    v_dim: usize,
    k_dim: usize,
) -> Result<()> {
    unsafe {
        check_native(
            ffi::custom::apxinf_musa_qwen38_gdn_recurrent_step(
                tensor_ptr(state)?,
                tensor_ptr(q)?,
                tensor_ptr(k)?,
                tensor_ptr(v)?,
                tensor_ptr(decay)?,
                tensor_ptr(beta)?,
                tensor_ptr(out)?,
                checked_i32("qwen38 gdn", "v_heads", v_heads)?,
                checked_i32("qwen38 gdn", "k_heads", k_heads)?,
                checked_i32("qwen38 gdn", "v_dim", v_dim)?,
                checked_i32("qwen38 gdn", "k_dim", k_dim)?,
                ctx.stream().handle(),
            ),
            "qwen38 gdn_recurrent_step",
        )
    }
}

// ── GDN: decay & beta ─────────────────────────────────────────────────────

/// `decay = -exp(A_log) * softplus(a + dt_bias)`, `beta = sigmoid(b)` for one
/// token: a/b/a_log/dt_bias `[heads]` BF16 -> decay/beta `[heads]` F32.
/// Beta is rounded to BF16 before storage as F32, matching the projected
/// activation's sigmoid dtype before the FP32 recurrent update.
pub fn gdn_decay_beta_step(
    ctx: &MusaContext,
    a: &Tensor,
    b: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
    decay: &mut Tensor,
    beta: &mut Tensor,
) -> Result<()> {
    let heads = dims_of(a).first().copied().unwrap_or(0);
    require_shape(a, DType::BF16, &[heads], "qwen38 decay_beta", "a")?;
    require_shape(b, DType::BF16, &[heads], "qwen38 decay_beta", "b")?;
    require_shape(a_log, DType::BF16, &[heads], "qwen38 decay_beta", "a_log")?;
    require_shape(dt_bias, DType::BF16, &[heads], "qwen38 decay_beta", "dt_bias")?;
    require_shape(decay, DType::F32, &[heads], "qwen38 decay_beta", "decay")?;
    require_shape(beta, DType::F32, &[heads], "qwen38 decay_beta", "beta")?;
    #[cfg(apxinf_musa_available)]
    unsafe {
        check_native(
            ffi::custom::apxinf_musa_qwen38_gdn_decay_beta_step(
                tensor_ptr(a)?,
                tensor_ptr(b)?,
                tensor_ptr(a_log)?,
                tensor_ptr(dt_bias)?,
                tensor_ptr(decay)?,
                tensor_ptr(beta)?,
                checked_i32("qwen38 decay_beta", "heads", heads)?,
                ctx.stream().handle(),
            ),
            "qwen38 gdn_decay_beta_step",
        )
    }
    #[cfg(not(apxinf_musa_available))]
    { Err(super::native_unavailable("qwen38 gdn_decay_beta_step")) }
}

/// Sequence variant: a/b `[tokens, heads]` BF16 -> decay/beta `[tokens, heads]` F32.
/// Uses the same BF16-rounded beta as the single-token variant.
pub fn gdn_decay_beta_sequence(
    ctx: &MusaContext,
    a: &Tensor,
    b: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
    decay: &mut Tensor,
    beta: &mut Tensor,
) -> Result<()> {
    let ad = dims_of(a);
    if ad.len() != 2 {
        return Err(Error::Other(format!(
            "qwen38 decay_beta_sequence: a must be 2-D [tokens, heads], got {ad:?}"
        )));
    }
    let (tokens, heads) = (ad[0], ad[1]);
    require_shape(b, DType::BF16, &ad, "qwen38 decay_beta_seq", "b")?;
    require_shape(a_log, DType::BF16, &[heads], "qwen38 decay_beta_seq", "a_log")?;
    require_shape(dt_bias, DType::BF16, &[heads], "qwen38 decay_beta_seq", "dt_bias")?;
    require_shape(decay, DType::F32, &ad, "qwen38 decay_beta_seq", "decay")?;
    require_shape(beta, DType::F32, &ad, "qwen38 decay_beta_seq", "beta")?;
    #[cfg(apxinf_musa_available)]
    unsafe {
        check_native(
            ffi::custom::apxinf_musa_qwen38_gdn_decay_beta_sequence(
                tensor_ptr(a)?,
                tensor_ptr(b)?,
                tensor_ptr(a_log)?,
                tensor_ptr(dt_bias)?,
                tensor_ptr(decay)?,
                tensor_ptr(beta)?,
                checked_i32("qwen38 decay_beta_seq", "tokens", tokens)?,
                checked_i32("qwen38 decay_beta_seq", "heads", heads)?,
                ctx.stream().handle(),
            ),
            "qwen38 gdn_decay_beta_sequence",
        )
    }
    #[cfg(not(apxinf_musa_available))]
    { Err(super::native_unavailable("qwen38 gdn_decay_beta_sequence")) }
}

/// vLLM/MATE prefill gate contract: FP32 beta; exp2-based exp and log(1+exp).
#[cfg(apxinf_musa_available)]
pub fn gdn_decay_beta_sequence_fp32(
    ctx: &MusaContext,
    a: &Tensor,
    b: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
    decay: &mut Tensor,
    beta: &mut Tensor,
) -> Result<()> {
    let ad = dims_of(a);
    if ad.len() != 2 {
        return Err(Error::Other(format!(
            "qwen38 decay_beta_sequence: a must be 2-D [tokens, heads], got {ad:?}"
        )));
    }
    let (tokens, heads) = (ad[0], ad[1]);
    require_shape(a,DType::BF16,&ad,"FP32 GDN gates","a")?;
    for t in [a,b,a_log,dt_bias,&*decay,&*beta] {
        if t.device()!=apxinf_core::Device::Musa(ctx.device_id()) {return Err(Error::Other("FP32 GDN gates require context device".into()));}
    }
    require_disjoint_chunk_storage(&[a,b,a_log,dt_bias,&*decay,&*beta])?;
    require_shape(b, DType::BF16, &ad, "qwen38 decay_beta_seq", "b")?;
    require_shape(a_log, DType::BF16, &[heads], "qwen38 decay_beta_seq", "a_log")?;
    require_shape(dt_bias, DType::BF16, &[heads], "qwen38 decay_beta_seq", "dt_bias")?;
    require_shape(decay, DType::F32, &ad, "qwen38 decay_beta_seq", "decay")?;
    require_shape(beta, DType::F32, &ad, "qwen38 decay_beta_seq", "beta")?;
    unsafe {
        check_native(
            ffi::custom::apxinf_musa_qwen38_gdn_decay_beta_sequence_fp32(
                tensor_ptr(a)?,
                tensor_ptr(b)?,
                tensor_ptr(a_log)?,
                tensor_ptr(dt_bias)?,
                tensor_ptr(decay)?,
                tensor_ptr(beta)?,
                checked_i32("qwen38 decay_beta_seq", "tokens", tokens)?,
                checked_i32("qwen38 decay_beta_seq", "heads", heads)?,
                ctx.stream().handle(),
            ),
            "qwen38 gdn_decay_beta_sequence",
        )
    }
}

#[cfg(not(apxinf_musa_available))]
pub fn gdn_decay_beta_sequence_fp32(_ctx:&MusaContext,_a:&Tensor,_b:&Tensor,_a_log:&Tensor,_dt_bias:&Tensor,_decay:&mut Tensor,_beta:&mut Tensor)->Result<()> {Err(super::native_unavailable("FP32 GDN gates"))}

/// Packed `[tokens, 2*heads]` BF16 projection (a then b in each row).
/// Fuses the row-strided read into decay/beta generation without a split copy.
#[cfg(apxinf_musa_available)]
pub fn gdn_decay_beta_packed_sequence(
    ctx: &MusaContext, ab: &Tensor, a_log: &Tensor, dt_bias: &Tensor,
    decay: &mut Tensor, beta: &mut Tensor,
) -> Result<()> {
    let dims=ab.shape().dims();
    if dims.len()!=2 || dims[0]==0 || dims[1]==0 || dims[1]%2!=0 {
        return Err(Error::Other("packed decay/beta expects nonempty [tokens,2*heads]".into()));
    }
    let (tokens,heads)=(dims[0],dims[1]/2);
    require_shape(ab,DType::BF16,&[tokens,2*heads],"packed decay/beta","ab")?;
    require_shape(a_log,DType::BF16,&[heads],"packed decay/beta","a_log")?;
    require_shape(dt_bias,DType::BF16,&[heads],"packed decay/beta","dt_bias")?;
    require_shape(decay,DType::F32,&[tokens,heads],"packed decay/beta","decay")?;
    require_shape(beta,DType::F32,&[tokens,heads],"packed decay/beta","beta")?;
    checked_i32("packed decay/beta","row stride",2*heads)?;
    let tensors=[ab,a_log,dt_bias,&*decay,&*beta];
    let mut ranges=Vec::new();
    for t in tensors {
        if t.device()!=apxinf_core::Device::Musa(ctx.device_id()) {
            return Err(Error::Other("packed decay/beta operands must belong to context device".into()));
        }
        let start=tensor_ptr(t)? as usize;
        let bytes=t.numel().checked_mul(if t.dtype()==DType::F32 {4}else{2})
            .ok_or_else(||Error::Other("packed decay/beta byte size overflow".into()))?;
        let end=start.checked_add(bytes).ok_or_else(||Error::Other("packed decay/beta address overflow".into()))?;
        ranges.push((start,end));
    }
    for i in 3..5 {
        for j in 0..i {
            if ranges[i].0<ranges[j].1 && ranges[j].0<ranges[i].1 {
                return Err(Error::Other("packed decay/beta output overlaps an operand".into()));
            }
        }
    }
    unsafe {check_native(ffi::custom::apxinf_musa_qwen38_gdn_decay_beta_packed_sequence(
        tensor_ptr(ab)?,tensor_ptr(a_log)?,tensor_ptr(dt_bias)?,tensor_ptr(decay)?,tensor_ptr(beta)?,
        checked_i32("packed decay/beta","tokens",tokens)?,heads as i32,ctx.stream().handle()),
        "packed decay/beta")}
}
#[cfg(not(apxinf_musa_available))]
pub fn gdn_decay_beta_packed_sequence(
    _ctx:&MusaContext,_ab:&Tensor,_a_log:&Tensor,_dt_bias:&Tensor,_decay:&mut Tensor,_beta:&mut Tensor,
)->Result<()> {Err(super::native_unavailable("packed decay/beta"))}

// ── GDN: causal conv ──────────────────────────────────────────────────────

/// Packed A-then-B variant with FP32 beta output, as MATE prefill.
#[cfg(apxinf_musa_available)]
pub fn gdn_decay_beta_packed_sequence_fp32(
    ctx: &MusaContext, ab: &Tensor, a_log: &Tensor, dt_bias: &Tensor,
    decay: &mut Tensor, beta: &mut Tensor,
) -> Result<()> {
    let dims=ab.shape().dims();
    if dims.len()!=2 || dims[0]==0 || dims[1]==0 || dims[1]%2!=0 {
        return Err(Error::Other("packed decay/beta expects nonempty [tokens,2*heads]".into()));
    }
    let (tokens,heads)=(dims[0],dims[1]/2);
    require_shape(ab,DType::BF16,&[tokens,2*heads],"packed decay/beta","ab")?;
    require_shape(a_log,DType::BF16,&[heads],"packed decay/beta","a_log")?;
    require_shape(dt_bias,DType::BF16,&[heads],"packed decay/beta","dt_bias")?;
    require_shape(decay,DType::F32,&[tokens,heads],"packed decay/beta","decay")?;
    require_shape(beta,DType::F32,&[tokens,heads],"packed decay/beta","beta")?;
    checked_i32("packed decay/beta","row stride",2*heads)?;
    let tensors=[ab,a_log,dt_bias,&*decay,&*beta];
    let mut ranges=Vec::new();
    for t in tensors {
        if t.device()!=apxinf_core::Device::Musa(ctx.device_id()) {
            return Err(Error::Other("packed decay/beta operands must belong to context device".into()));
        }
        let start=tensor_ptr(t)? as usize;
        let bytes=t.numel().checked_mul(if t.dtype()==DType::F32 {4}else{2})
            .ok_or_else(||Error::Other("packed decay/beta byte size overflow".into()))?;
        let end=start.checked_add(bytes).ok_or_else(||Error::Other("packed decay/beta address overflow".into()))?;
        ranges.push((start,end));
    }
    for i in 3..5 {
        for j in 0..i {
            if ranges[i].0<ranges[j].1 && ranges[j].0<ranges[i].1 {
                return Err(Error::Other("packed decay/beta output overlaps an operand".into()));
            }
        }
    }
    unsafe {check_native(ffi::custom::apxinf_musa_qwen38_gdn_decay_beta_packed_sequence_fp32(
        tensor_ptr(ab)?,tensor_ptr(a_log)?,tensor_ptr(dt_bias)?,tensor_ptr(decay)?,tensor_ptr(beta)?,
        checked_i32("packed decay/beta","tokens",tokens)?,heads as i32,ctx.stream().handle()),
        "packed decay/beta")}
}
#[cfg(not(apxinf_musa_available))]
pub fn gdn_decay_beta_packed_sequence_fp32(
    _ctx:&MusaContext,_ab:&Tensor,_a_log:&Tensor,_dt_bias:&Tensor,_decay:&mut Tensor,_beta:&mut Tensor,
)->Result<()> {Err(super::native_unavailable("packed decay/beta"))}

// ── GDN: causal conv ──────────────────────────────────────────────────────

/// Whole-sequence causal conv with zero left-padding and silu: input
/// `[tokens, channels]` BF16, weight `[channels, width]` BF16 (the HF
/// `conv1d.weight [C, 1, W]` viewed as `[C, W]`), out `[tokens, channels]` BF16.
pub fn gdn_causal_conv_forward(
    ctx: &MusaContext,
    input: &Tensor,
    weight: &Tensor,
    out: &mut Tensor,
) -> Result<()> {
    let id = dims_of(input);
    let wd = dims_of(weight);
    if id.len() != 2 || wd.len() != 2 {
        return Err(Error::Other(format!(
            "qwen38 conv_forward: input must be [tokens, channels] and weight [channels, width], got {id:?} / {wd:?}"
        )));
    }
    let (tokens, channels) = (id[0], id[1]);
    let width = wd[1];
    require_shape(weight, DType::BF16, &[channels, width], "qwen38 conv_forward", "weight")?;
    require_shape(out, DType::BF16, &id, "qwen38 conv_forward", "out")?;
    require_shape(input, DType::BF16, &id, "qwen38 conv_forward", "input")?;
    #[cfg(apxinf_musa_available)]
    unsafe {
        check_native(
            ffi::custom::apxinf_musa_qwen38_gdn_causal_conv_forward(
                tensor_ptr(input)?,
                tensor_ptr(weight)?,
                tensor_ptr(out)?,
                checked_i32("qwen38 conv", "tokens", tokens)?,
                checked_i32("qwen38 conv", "channels", channels)?,
                checked_i32("qwen38 conv", "width", width)?,
                ctx.stream().handle(),
            ),
            "qwen38 gdn_causal_conv_forward",
        )
    }
    #[cfg(not(apxinf_musa_available))]
    { Err(super::native_unavailable("qwen38 gdn_causal_conv_forward")) }
}

/// Decode conv step: `window` `[channels, width]` F32 shift-register advanced
/// in place by one BF16 token; out `[channels]` BF16.
pub fn gdn_causal_conv_step(
    ctx: &MusaContext,
    window: &mut Tensor,
    input: &Tensor,
    weight: &Tensor,
    out: &mut Tensor,
) -> Result<()> {
    let wd = dims_of(window);
    if wd.len() != 2 {
        return Err(Error::Other(format!(
            "qwen38 conv_step: window must be [channels, width], got {wd:?}"
        )));
    }
    let (channels, width) = (wd[0], wd[1]);
    if window.dtype() != DType::F32 {
        return Err(Error::Other("qwen38 conv_step: window must be F32".into()));
    }
    require_shape(input, DType::BF16, &[channels], "qwen38 conv_step", "input")?;
    require_shape(weight, DType::BF16, &[channels, width], "qwen38 conv_step", "weight")?;
    require_shape(out, DType::BF16, &[channels], "qwen38 conv_step", "out")?;
    #[cfg(apxinf_musa_available)]
    unsafe {
        check_native(
            ffi::custom::apxinf_musa_qwen38_gdn_causal_conv_step(
                tensor_ptr(window)?,
                tensor_ptr(input)?,
                tensor_ptr(weight)?,
                tensor_ptr(out)?,
                checked_i32("qwen38 conv_step", "channels", channels)?,
                checked_i32("qwen38 conv_step", "width", width)?,
                ctx.stream().handle(),
            ),
            "qwen38 gdn_causal_conv_step",
        )
    }
    #[cfg(not(apxinf_musa_available))]
    { Err(super::native_unavailable("qwen38 gdn_causal_conv_step")) }
}
/// Default vLLM Triton decode: BF16 products, FP32 accumulation/SiLU, BF16 output.
pub fn gdn_causal_conv_step_vllm(
    ctx: &MusaContext,
    window: &mut Tensor,
    input: &Tensor,
    weight: &Tensor,
    out: &mut Tensor,
) -> Result<()> {
    let wd = dims_of(window);
    if wd.len() != 2 {
        return Err(Error::Other(format!(
            "qwen38 conv_step: window must be [channels, width], got {wd:?}"
        )));
    }
    let (channels, width) = (wd[0], wd[1]);
    if window.dtype() != DType::F32 {
        return Err(Error::Other("qwen38 conv_step: window must be F32".into()));
    }
    require_shape(input, DType::BF16, &[channels], "qwen38 conv_step", "input")?;
    require_shape(weight, DType::BF16, &[channels, width], "qwen38 conv_step", "weight")?;
    require_shape(out, DType::BF16, &[channels], "qwen38 conv_step", "out")?;
    require_disjoint_chunk_storage(&[&*window,input,weight,&*out])?;
    for t in [&*window,input,weight,&*out] {super::contracts::require_dtype_on(ctx,t,t.dtype(),"qwen38 FP32 conv step","operand")?;}
    #[cfg(apxinf_musa_available)]
    unsafe {
        check_native(
            ffi::custom::apxinf_musa_qwen38_gdn_causal_conv_step_vllm(
                tensor_ptr(window)?,
                tensor_ptr(input)?,
                tensor_ptr(weight)?,
                tensor_ptr(out)?,
                checked_i32("qwen38 conv_step", "channels", channels)?,
                checked_i32("qwen38 conv_step", "width", width)?,
                ctx.stream().handle(),
            ),
            "qwen38 gdn_causal_conv_step",
        )
    }
    #[cfg(not(apxinf_musa_available))]
    { Err(super::native_unavailable("qwen38 gdn_causal_conv_step_vllm")) }
}

// ── GDN: per-head L2 normalization ────────────────────────────────────────

/// L2-normalize each head in place: `[heads, head_dim]` BF16.
pub fn gdn_l2_normalize_heads(ctx: &MusaContext, data: &mut Tensor, eps: f32) -> Result<()> {
    let dd = dims_of(data);
    if dd.len() != 2 {
        return Err(Error::Other(format!(
            "qwen38 l2_normalize: data must be [heads, head_dim], got {dd:?}"
        )));
    }
    require_shape(data, DType::BF16, &dd, "qwen38 l2_normalize", "data")?;
    #[cfg(apxinf_musa_available)]
    unsafe {
        check_native(
            ffi::custom::apxinf_musa_qwen38_gdn_l2_normalize_heads(
                tensor_ptr(data)?,
                checked_i32("qwen38 l2", "heads", dd[0])?,
                checked_i32("qwen38 l2", "head_dim", dd[1])?,
                eps,
                ctx.stream().handle(),
            ),
            "qwen38 gdn_l2_normalize_heads",
        )
    }
    #[cfg(not(apxinf_musa_available))]
    { Err(super::native_unavailable("qwen38 gdn_l2_normalize_heads")) }
}

/// MATE-compatible in-place FP32 L2 norm, BF16 `[heads,128]` storage.
/// Four lanes own each row; intermediate squares, sums and inverse stay FP32.
pub fn gdn_l2_normalize_heads_mate(ctx:&MusaContext,data:&mut Tensor,eps:f32)->Result<()> {
    let d=dims_of(data);
    if d.len()!=2 || d[0]==0 || d[1]!=128 || !eps.is_finite() || eps<=0. {
        return Err(Error::Other("MATE GDN norm expects nonempty [heads,128] and finite positive epsilon".into()));
    }
    super::contracts::require_dtype_on(ctx,data,DType::BF16,"MATE GDN norm","data")?;
    #[cfg(apxinf_musa_available)]
    unsafe {check_native(ffi::custom::apxinf_musa_qwen38_gdn_l2_mate(tensor_ptr(data)?,
        checked_i32("MATE GDN norm","heads",d[0])?,eps,ctx.stream().handle()),"MATE GDN norm")}
    #[cfg(not(apxinf_musa_available))]
    {Err(super::native_unavailable("MATE GDN norm"))}
}

// ── trivial vector ops ────────────────────────────────────────────────────

/// `dst += src` elementwise, BF16, same shape.
pub fn add_into(ctx: &MusaContext, dst: &mut Tensor, src: &Tensor) -> Result<()> {
    let n = numel_of(dst);
    require_shape(src, DType::BF16, &dims_of(dst), "qwen38 add_into", "src")?;
    require_shape(dst, DType::BF16, &dims_of(dst), "qwen38 add_into", "dst")?;
    #[cfg(apxinf_musa_available)]
    unsafe {
        check_native(
            ffi::custom::apxinf_musa_qwen38_add_into(
                tensor_ptr(dst)?,
                tensor_ptr(src)?,
                n,
                ctx.stream().handle(),
            ),
            "qwen38 add_into",
        )
    }
    #[cfg(not(apxinf_musa_available))]
    { Err(super::native_unavailable("qwen38 add_into")) }
}

/// Split fused `[rows, 2*cols]` (q then gate) into `q`/`gate` `[rows, cols]` BF16.
pub fn split_query_and_gate(
    ctx: &MusaContext,
    fused: &Tensor,
    q: &mut Tensor,
    gate: &mut Tensor,
) -> Result<()> {
    let fd = dims_of(fused);
    if fd.len() != 2 || fd[1] % 2 != 0 {
        return Err(Error::Other(format!(
            "qwen38 split_query_and_gate: fused must be [rows, 2*cols], got {fd:?}"
        )));
    }
    let (rows, cols) = (fd[0], fd[1] / 2);
    require_shape(q, DType::BF16, &[rows, cols], "qwen38 split", "q")?;
    require_shape(gate, DType::BF16, &[rows, cols], "qwen38 split", "gate")?;
    #[cfg(apxinf_musa_available)]
    unsafe {
        check_native(
            ffi::custom::apxinf_musa_qwen38_split_query_and_gate(
                tensor_ptr(fused)?,
                tensor_ptr(q)?,
                tensor_ptr(gate)?,
                rows as i64,
                cols as i64,
                ctx.stream().handle(),
            ),
            "qwen38 split_query_and_gate",
        )
    }
    #[cfg(not(apxinf_musa_available))]
    { Err(super::native_unavailable("qwen38 split_query_and_gate")) }
}

/// `out *= sigmoid(gate)` elementwise, BF16, same shape.
pub fn apply_output_gate(ctx: &MusaContext, out: &mut Tensor, gate: &Tensor) -> Result<()> {
    let n = numel_of(out);
    require_shape(gate, DType::BF16, &dims_of(out), "qwen38 gate", "gate")?;
    require_shape(out, DType::BF16, &dims_of(out), "qwen38 gate", "out")?;
    #[cfg(apxinf_musa_available)]
    unsafe {
        check_native(
            ffi::custom::apxinf_musa_qwen38_apply_output_gate(
                tensor_ptr(out)?,
                tensor_ptr(gate)?,
                n,
                ctx.stream().handle(),
            ),
            "qwen38 apply_output_gate",
        )
    }
    #[cfg(not(apxinf_musa_available))]
    { Err(super::native_unavailable("qwen38 apply_output_gate")) }
}


/// BF16 GQA SDPA through muDNN. Rust tensors are batch-first contiguous:
/// Q/output `[batch, q_tokens, heads, 256]`, K/V
/// `[batch, k_tokens, kv_heads, 256]`. Prefill uses causal mode only when
/// `q_tokens == k_tokens`; decode uses non-causal mode because all KV-cache
/// entries are historical and muDNN's causal q!=k alignment is top-left.
pub fn sdpa_bf16(
    ctx: &MusaContext,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    out: &mut Tensor,
    causal: bool,
) -> Result<()> {
    let qd = dims_of(q);
    let kd = dims_of(k);
    if qd.len() != 4 || kd.len() != 4 {
        return Err(Error::Other(format!(
            "qwen38 sdpa: q/k must be 4-D [batch, seq, heads, 256], got {qd:?}/{kd:?}"
        )));
    }
    let batch = qd[0];
    let q_tokens = qd[1];
    let heads = qd[2];
    let dim = qd[3];
    let (k_batch, k_tokens, kv_heads, k_dim) = (kd[0], kd[1], kd[2], kd[3]);
    if batch == 0 || q_tokens == 0 || k_tokens == 0 {
        return Err(Error::Other("qwen38 sdpa: batch and sequences must be non-empty".into()));
    }
    if dim != 256 || k_dim != 256 || batch != k_batch || heads == 0 || kv_heads == 0
        || heads % kv_heads != 0
    {
        return Err(Error::Other(format!(
            "qwen38 sdpa: invalid GQA geometry q={qd:?}, k={kd:?}"
        )));
    }
    if causal && q_tokens != k_tokens {
        return Err(Error::Other(
            "qwen38 sdpa: causal mode requires q_tokens == k_tokens; decode is non-causal".into(),
        ));
    }
    for (name, tensor) in [("q", q), ("k", k), ("v", v), ("out", &*out)] {
        super::contracts::require_device(ctx, tensor, "qwen38 sdpa", name)?;
    }
    require_shape(q, DType::BF16, &qd, "qwen38 sdpa", "q")?;
    require_shape(k, DType::BF16, &kd, "qwen38 sdpa", "k")?;
    require_shape(v, DType::BF16, &kd, "qwen38 sdpa", "v")?;
    require_shape(out, DType::BF16, &[batch, q_tokens, heads, dim], "qwen38 sdpa", "out")?;
    #[cfg(apxinf_musa_available)]
    unsafe {
        ffi::custom::check_mudnn(
            ffi::custom::apxinf_musa_qwen38_mudnn_sdpa_bf16(
                tensor_ptr(q)?,
                tensor_ptr(k)?,
                tensor_ptr(v)?,
                tensor_ptr(out)?,
                checked_i32("qwen38 sdpa", "batch", batch)?,
                checked_i32("qwen38 sdpa", "heads", heads)?,
                checked_i32("qwen38 sdpa", "kv_heads", kv_heads)?,
                checked_i32("qwen38 sdpa", "q_tokens", q_tokens)?,
                checked_i32("qwen38 sdpa", "k_tokens", k_tokens)?,
                checked_i32("qwen38 sdpa", "dim", dim)?,
                i32::from(causal),
                ctx.stream().handle(),
            ),
            || "qwen38 sdpa".to_string(),
        ).map_err(crate::error::musa_error)
    }
    #[cfg(not(apxinf_musa_available))]
    { Err(super::native_unavailable("qwen38 sdpa_bf16")) }
}

/// Apply partial half-split mRoPE with interleaved position axes.
pub fn rope(
    ctx: &MusaContext,
    data: &mut Tensor,
    positions: &Tensor,
    rotary_dim: usize,
    sections: [usize; 3],
    theta: f32,
) -> Result<()> {
    let dd = dims_of(data);
    if dd.len() != 3 {
        return Err(Error::Other(format!(
            "qwen38 rope: data must be [tokens, heads, head_dim], got {dd:?}"
        )));
    }
    let (tokens, heads, head_dim) = (dd[0], dd[1], dd[2]);
    if rotary_dim == 0 || rotary_dim > head_dim || rotary_dim % 2 != 0 {
        return Err(Error::Other(format!(
            "qwen38 rope: rotary_dim {rotary_dim} invalid for head_dim {head_dim}"
        )));
    }
    if sections.iter().sum::<usize>() != rotary_dim / 2 {
        return Err(Error::Other(format!(
            "qwen38 rope: sections {sections:?} must sum to rotary_dim/2 ({})",
            rotary_dim / 2
        )));
    }
    require_shape(data, DType::BF16, &dd, "qwen38 rope", "data")?;
    require_shape(positions, DType::I32, &[tokens, 3], "qwen38 rope", "positions")?;
    #[cfg(apxinf_musa_available)]
    unsafe {
        check_native(
            ffi::custom::apxinf_musa_qwen38_rope(
                tensor_ptr(data)?,
                tensor_ptr(positions)?,
                checked_i32("qwen38 rope", "tokens", tokens)?,
                checked_i32("qwen38 rope", "heads", heads)?,
                checked_i32("qwen38 rope", "head_dim", head_dim)?,
                checked_i32("qwen38 rope", "rotary_dim", rotary_dim)?,
                theta,
                checked_i32("qwen38 rope", "section_t", sections[0])?,
                checked_i32("qwen38 rope", "section_h", sections[1])?,
                checked_i32("qwen38 rope", "section_w", sections[2])?,
                ctx.stream().handle(),
            ),
            "qwen38 rope",
        )
    }
    #[cfg(not(apxinf_musa_available))]
    { Err(super::native_unavailable("qwen38 rope")) }
}

/// Row-wise BF16 SwiGLU: `[rows, 2*cols]` halves -> `[rows, cols]`.
pub fn swiglu_bf16(ctx: &MusaContext, input: &Tensor, output: &mut Tensor) -> Result<()> {
    let dims = dims_of(input);
    if dims.len() != 2 || dims[0] == 0 || dims[1] == 0 || dims[1] % 2 != 0 {
        return Err(Error::Other("SwiGLU expects nonempty [rows, 2*cols]".into()));
    }
    let (rows,cols) = (dims[0],dims[1]/2);
    super::contracts::require_dtype_on(ctx,input,DType::BF16,"swiglu","input")?;
    super::contracts::require_output_tensor(ctx,output,&[rows,cols],"swiglu","output")?;
    // SAFETY: device, dtype and full contiguous shapes were checked above;
    // caller-owned tensors remain live through the asynchronous launch.
    #[cfg(apxinf_musa_available)]
    unsafe {
        check_native(ffi::custom::apxinf_musa_qwen38_swiglu_rounded_bf16(
            tensor_ptr(input)?,tensor_ptr(output)?,checked_i32("swiglu","rows",rows)?,
            checked_i32("swiglu","cols",cols)?,ctx.stream().handle()),
            "qwen38 SwiGLU")
    }
    #[cfg(not(apxinf_musa_available))]
    { Err(super::native_unavailable("qwen38 swiglu_bf16")) }
}
/// FP32 activation and multiply, with final BF16 output.
pub fn swiglu_f32_bf16(ctx: &MusaContext, input: &Tensor, output: &mut Tensor) -> Result<()> {
    let dims = dims_of(input);
    if dims.len() != 2 || dims[0] == 0 || dims[1] == 0 || dims[1] % 2 != 0 {
        return Err(Error::Other("SwiGLU expects nonempty [rows, 2*cols]".into()));
    }
    let (rows,cols) = (dims[0],dims[1]/2);
    super::contracts::require_dtype_on(ctx,input,DType::BF16,"swiglu","input")?;
    super::contracts::require_output_tensor(ctx,output,&[rows,cols],"swiglu","output")?;
    require_disjoint_chunk_storage(&[input,&*output])?;
    // SAFETY: device, dtype and full contiguous shapes were checked above;
    // caller-owned tensors remain live through the asynchronous launch.
    #[cfg(apxinf_musa_available)]
    unsafe {
        check_native(ffi::custom::apxinf_musa_qwen38_swiglu_f32_bf16(
            tensor_ptr(input)?,tensor_ptr(output)?,checked_i32("swiglu","rows",rows)?,
            checked_i32("swiglu","cols",cols)?,ctx.stream().handle()),
            "qwen38 SwiGLU")
    }
    #[cfg(not(apxinf_musa_available))]
    { Err(super::native_unavailable("qwen38 swiglu_f32_bf16")) }
}

/// SwiGLU on separate contiguous `[rows, cols]` gate/up matrices.
pub fn swiglu_separate_bf16(ctx: &MusaContext, gate: &Tensor, up: &Tensor, out: &mut Tensor) -> Result<()> {
    let dims = dims_of(gate);
    if dims.len() != 2 || dims[0] == 0 || dims[1] == 0 {
        return Err(Error::Other("SwiGLU gate must be nonempty [rows, cols]".into()));
    }
    super::contracts::require_output_tensor(ctx, gate, &dims, "swiglu separate", "gate")?;
    super::contracts::require_output_tensor(ctx, up, &dims, "swiglu separate", "up")?;
    super::contracts::require_output_tensor(ctx, out, &dims, "swiglu separate", "out")?;
    // SAFETY: matching contiguous shapes, devices, and BF16 dtype checked above.
    #[cfg(apxinf_musa_available)]
    unsafe {
        check_native(ffi::custom::apxinf_musa_qwen38_swiglu_separate_bf16(
            tensor_ptr(gate)?, tensor_ptr(up)?, tensor_ptr(out)?,
            checked_i32("swiglu separate", "rows", dims[0])?,
            checked_i32("swiglu separate", "cols", dims[1])?, ctx.stream().handle()),
            "qwen38 separate SwiGLU")
    }
    #[cfg(not(apxinf_musa_available))]
    { Err(super::native_unavailable("qwen38 swiglu_separate_bf16")) }
}
/// FP32 activation and multiply, with final BF16 output.
pub fn swiglu_separate_f32_bf16(ctx: &MusaContext, gate: &Tensor, up: &Tensor, out: &mut Tensor) -> Result<()> {
    let dims = dims_of(gate);
    if dims.len() != 2 || dims[0] == 0 || dims[1] == 0 {
        return Err(Error::Other("SwiGLU gate must be nonempty [rows, cols]".into()));
    }
    super::contracts::require_output_tensor(ctx, gate, &dims, "swiglu separate", "gate")?;
    super::contracts::require_output_tensor(ctx, up, &dims, "swiglu separate", "up")?;
    super::contracts::require_output_tensor(ctx, out, &dims, "swiglu separate", "out")?;
    require_disjoint_chunk_storage(&[gate,&*out])?;
    require_disjoint_chunk_storage(&[up,&*out])?;
    // SAFETY: matching contiguous shapes, devices, and BF16 dtype checked above.
    #[cfg(apxinf_musa_available)]
    unsafe {
        check_native(ffi::custom::apxinf_musa_qwen38_swiglu_separate_f32_bf16(
            tensor_ptr(gate)?, tensor_ptr(up)?, tensor_ptr(out)?,
            checked_i32("swiglu separate", "rows", dims[0])?,
            checked_i32("swiglu separate", "cols", dims[1])?, ctx.stream().handle()),
            "qwen38 separate SwiGLU")
    }
    #[cfg(not(apxinf_musa_available))]
    { Err(super::native_unavailable("qwen38 swiglu_separate_f32_bf16")) }
}

/// HF offset RMSNorm; the raw offset is added to one in F32, not BF16.
pub fn offset_rms_bf16(ctx:&MusaContext,input:&Tensor,weight:&Tensor,out:&mut Tensor,eps:f32)->Result<()> {
    let d=dims_of(input);
    if d.len()!=2 || d[0]==0 || d[1]==0 || !eps.is_finite() || eps<=0. {
        return Err(Error::Other("offset RMSNorm requires nonempty matrix and positive finite epsilon".into()));
    }
    super::contracts::require_dtype_on(ctx,input,DType::BF16,"offset RMSNorm","input")?;
    super::contracts::require_dtype_on(ctx,weight,DType::BF16,"offset RMSNorm","weight")?;
    require_shape(weight,DType::BF16,&[d[1]],"offset RMSNorm","weight")?;
    super::contracts::require_output_tensor(ctx,out,&d,"offset RMSNorm","output")?;
    // SAFETY: shapes, types and device ownership checked above.
    #[cfg(apxinf_musa_available)]
    unsafe {check_native(ffi::custom::apxinf_musa_qwen38_offset_rms(
        tensor_ptr(input)?,tensor_ptr(weight)?,tensor_ptr(out)?,
        checked_i32("offset RMSNorm","rows",d[0])?,checked_i32("offset RMSNorm","cols",d[1])?,eps,ctx.stream().handle()),"offset RMSNorm")}
    #[cfg(not(apxinf_musa_available))]
    { Err(super::native_unavailable("qwen38 offset_rms_bf16")) }
}

/// HF eager gated RMSNorm with explicit BF16 norm/weight cast points.
pub fn gated_rms_bf16(ctx:&MusaContext,input:&Tensor,weight:&Tensor,gate:&Tensor,out:&mut Tensor,eps:f32)->Result<()> {
    let d=dims_of(input);
    if d.len()!=2 || d[0]==0 || d[1]==0 || !eps.is_finite() || eps<=0. {
        return Err(Error::Other("gated RMSNorm requires nonempty matrix and positive finite epsilon".into()));
    }
    for (name,t) in [("input",input),("weight",weight),("gate",gate)] {
        super::contracts::require_dtype_on(ctx,t,DType::BF16,"gated RMSNorm",name)?;
    }
    require_shape(weight,DType::BF16,&[d[1]],"gated RMSNorm","weight")?;
    require_shape(gate,DType::BF16,&d,"gated RMSNorm","gate")?;
    super::contracts::require_output_tensor(ctx,out,&d,"gated RMSNorm","output")?;
    // SAFETY: all operands have validated shapes, dtype and context device.
    #[cfg(apxinf_musa_available)]
    unsafe {check_native(ffi::custom::apxinf_musa_qwen38_gated_rms(
        tensor_ptr(input)?,tensor_ptr(weight)?,tensor_ptr(gate)?,tensor_ptr(out)?,
        checked_i32("gated RMSNorm","rows",d[0])?,checked_i32("gated RMSNorm","cols",d[1])?,eps,ctx.stream().handle()),"gated RMSNorm")}
    #[cfg(not(apxinf_musa_available))]
    { Err(super::native_unavailable("qwen38 gated_rms_bf16")) }
}

/// FP32 gated RMSNorm arithmetic with a single final BF16 cast (widths 128/256).
pub fn gated_rms_f32_bf16(ctx:&MusaContext,input:&Tensor,weight:&Tensor,gate:&Tensor,out:&mut Tensor,eps:f32)->Result<()> {
    let d=dims_of(input);
    if d.len()!=2 || d[0]==0 || d[1]==0 || !eps.is_finite() || eps<=0. {
        return Err(Error::Other("gated RMSNorm requires nonempty matrix and positive finite epsilon".into()));
    }
    for (name,t) in [("input",input),("weight",weight),("gate",gate)] {
        super::contracts::require_dtype_on(ctx,t,DType::BF16,"gated RMSNorm",name)?;
    }
    require_shape(weight,DType::BF16,&[d[1]],"gated RMSNorm","weight")?;
    require_shape(gate,DType::BF16,&d,"gated RMSNorm","gate")?;
    super::contracts::require_output_tensor(ctx,out,&d,"gated RMSNorm","output")?;
    if d[1]!=128 && d[1]!=256 {return Err(Error::Other("FP32 gated RMSNorm requires width 128 or 256".into()));}
    require_disjoint_chunk_storage(&[input,weight,gate,&*out])?;
    // SAFETY: all operands have validated shapes, dtype and context device.
    #[cfg(apxinf_musa_available)]
    unsafe {check_native(ffi::custom::apxinf_musa_vllm_gated_rms(
        tensor_ptr(input)?,tensor_ptr(weight)?,tensor_ptr(gate)?,tensor_ptr(out)?,
        checked_i32("gated RMSNorm","rows",d[0])?,checked_i32("gated RMSNorm","cols",d[1])?,eps,ctx.stream().handle()),"gated RMSNorm")}
    #[cfg(not(apxinf_musa_available))]
    { Err(super::native_unavailable("qwen38 gated_rms_f32_bf16")) }
}

fn require_disjoint_chunk_storage(tensors: &[&Tensor]) -> Result<()> {
    let mut regions=Vec::new();
    for tensor in tensors {
        let buffer=crate::MusaBuffer::from_tensor(tensor).map_err(Error::Other)?;
        let start=buffer.ptr() as usize;
        let end=start.checked_add(tensor.numel()*tensor.dtype().size_in_bytes())
            .ok_or_else(||Error::Other("chunk tensor address overflow".into()))?;
        for &(a,b) in &regions {
            if start<b && a<end {return Err(Error::Other("chunk operands must not overlap".into()));}
        }
        regions.push((start,end));
    }
    Ok(())
}

/// Chunk causal convolution with an existing FP32 window and GPU-only handoff.
/// Input/output are BF16 [tokens,channels]; window is updated after all outputs.
pub fn gdn_conv_chunk(ctx: &MusaContext, input: &Tensor, weight: &Tensor,
    window: &mut Tensor, output: &mut Tensor) -> Result<()> {
    let dims=dims_of(input);
    let wd=dims_of(weight);
    if dims.len()!=2 || wd.len()!=2 || dims[0]==0 || dims[1]==0 || !(1..=8).contains(&wd[1]) {
        return Err(Error::Other("chunk conv expects nonempty [tokens,channels], width 1..8".into()));
    }
    require_shape(input,DType::BF16,&dims,"chunk conv","input")?;
    require_shape(weight,DType::BF16,&[dims[1],wd[1]],"chunk conv","weight")?;
    require_shape(window,DType::F32,&[dims[1],wd[1]],"chunk conv","window")?;
    require_shape(output,DType::BF16,&dims,"chunk conv","output")?;
    for t in [input,weight,&*window,&*output] {
        if t.device()!=apxinf_core::Device::Musa(ctx.device_id()) {
            return Err(Error::Other("chunk conv requires context device".into()));
        }
    }
    require_disjoint_chunk_storage(&[input,weight,&*window,&*output])?;
    #[cfg(apxinf_musa_available)]
    unsafe {check_native(ffi::custom::apxinf_musa_qwen38_gdn_conv_chunk(
        tensor_ptr(input)?,tensor_ptr(weight)?,tensor_ptr(window)?,tensor_ptr(output)?,
        checked_i32("chunk conv","tokens",dims[0])?,checked_i32("chunk conv","channels",dims[1])?,
        wd[1] as i32,ctx.stream().handle()),"chunk conv")}
    #[cfg(not(apxinf_musa_available))]
    { Err(Error::Other("MUSA unavailable".into())) }
}

/// Fuse four-tap BF16 causal convolution, SiLU, BF16 Q/K normalization and
/// contiguous Q/K/V output. History is committed by a separate ordered launch.
/// Vectorized input, weights and outputs must have 16-byte aligned pointers.
pub fn gdn_conv_split_normalize(ctx:&MusaContext,input:&Tensor,weight:&Tensor,
    window:&mut Tensor,q:&mut Tensor,k:&mut Tensor,v:&mut Tensor,eps:f32)->Result<()> {
    gdn_conv_split_normalize_impl(ctx,input,weight,window,q,k,v,eps,false,false)
}

/// Fused convolution and split with MATE FP32 L2 normalization.
pub fn gdn_conv_split_normalize_mate(ctx:&MusaContext,input:&Tensor,weight:&Tensor,
    window:&mut Tensor,q:&mut Tensor,k:&mut Tensor,v:&mut Tensor,eps:f32)->Result<()> {
    gdn_conv_split_normalize_impl(ctx,input,weight,window,q,k,v,eps,true,false)
}
/// Fused FP32 convolution/SiLU with MATE FP32 Q/K normalization.
pub fn gdn_conv_split_normalize_vllm(ctx:&MusaContext,input:&Tensor,weight:&Tensor,
    window:&mut Tensor,q:&mut Tensor,k:&mut Tensor,v:&mut Tensor,eps:f32)->Result<()> {
    gdn_conv_split_normalize_impl(ctx,input,weight,window,q,k,v,eps,true,true)
}
fn gdn_conv_split_normalize_impl(ctx:&MusaContext,input:&Tensor,weight:&Tensor,
    window:&mut Tensor,q:&mut Tensor,k:&mut Tensor,v:&mut Tensor,eps:f32,mate:bool,fp32_activation:bool)->Result<()> {
    let d=dims_of(input);
    if d.len()!=2 || d[1]!=10240 || !(1..=262144).contains(&d[0]) || !eps.is_finite() || eps<=0. {
        return Err(Error::Other("fused GDN conv expects 1..262144 rows,10240 channels and positive finite epsilon".into()));
    }
    for(name,t,dtype,shape)in [("input",input,DType::BF16,vec![d[0],10240]),
        ("weight",weight,DType::BF16,vec![10240,4]),("window",&*window,DType::F32,vec![10240,4]),
        ("q",&*q,DType::BF16,vec![1,d[0],16,128]),("k",&*k,DType::BF16,vec![1,d[0],16,128]),
        ("v",&*v,DType::BF16,vec![1,d[0],48,128])] {
        require_shape(t,dtype,&shape,"fused GDN conv",name)?;
        super::contracts::require_dtype_on(ctx,t,dtype,"fused GDN conv",name)?;
    }
    require_disjoint_chunk_storage(&[input,weight,&*window,&*q,&*k,&*v])?;
    #[cfg(apxinf_musa_available)]
    unsafe {
        for t in [input,weight,&*q,&*k,&*v] {if tensor_ptr(t)? as usize%16!=0 {return Err(Error::Other("fused GDN conv requires aligned inputs and outputs".into()));}}
        let launch=if fp32_activation {ffi::custom::apxinf_musa_qwen38_gdn_conv_split_normalize_vllm}else if mate {ffi::custom::apxinf_musa_qwen38_gdn_conv_split_normalize_mate}else{ffi::custom::apxinf_musa_qwen38_gdn_conv_split_normalize};
        check_native(launch(
            tensor_ptr(input)?,tensor_ptr(weight)?,tensor_ptr(window)?,tensor_ptr(q)?,tensor_ptr(k)?,tensor_ptr(v)?,
            checked_i32("fused GDN conv","tokens",d[0])?,eps,ctx.stream().handle()),"fused GDN conv")
    }
    #[cfg(not(apxinf_musa_available))]
    {Err(Error::Other("MUSA unavailable".into()))}

}

/// Unpack token-major GDN convolution outputs into contiguous Q/K/V sequences.
pub fn gdn_split_sequence(ctx: &MusaContext, input: &Tensor, q: &mut Tensor,
    k: &mut Tensor, v: &mut Tensor) -> Result<()> {
    gdn_split_sequence_impl(ctx,input,q,k,v,None)
}
/// Split a GDN sequence and normalize Q/K with the separate norm's BF16 casts.
pub fn gdn_split_normalize_sequence(ctx:&MusaContext,input:&Tensor,q:&mut Tensor,k:&mut Tensor,v:&mut Tensor,eps:f32)->Result<()> {
    if !eps.is_finite() || eps<=0. {return Err(Error::Other("invalid GDN norm epsilon".into()));}
    gdn_split_sequence_impl(ctx,input,q,k,v,Some(eps))
}
fn gdn_split_sequence_impl(ctx:&MusaContext,input:&Tensor,q:&mut Tensor,k:&mut Tensor,v:&mut Tensor,eps:Option<f32>)->Result<()> {
    let d=dims_of(input);
    if d.len()!=2 || d[0]==0 || d[1]!=10240 {
        return Err(Error::Other("GDN split expects [tokens,10240]".into()));
    }
    for (name,t,shape) in [("input",input,vec![d[0],10240]),
        ("q",&*q,vec![1,d[0],16,128]),("k",&*k,vec![1,d[0],16,128]),
        ("v",&*v,vec![1,d[0],48,128])] {
        require_shape(t,DType::BF16,&shape,"GDN split",name)?;
        if t.device()!=apxinf_core::Device::Musa(ctx.device_id()) {
            return Err(Error::Other("GDN split requires context device".into()));
        }
    }
    require_disjoint_chunk_storage(&[input,&*q,&*k,&*v])?;
    #[cfg(apxinf_musa_available)]
    unsafe {
        let tokens=checked_i32("GDN split","tokens",d[0])?;
        let code=if let Some(eps)=eps {
            ffi::custom::apxinf_musa_qwen38_gdn_split_normalize_sequence(
                tensor_ptr(input)?,tensor_ptr(q)?,tensor_ptr(k)?,tensor_ptr(v)?,tokens,eps,ctx.stream().handle())
        }else{
            ffi::custom::apxinf_musa_qwen38_gdn_split_sequence(
                tensor_ptr(input)?,tensor_ptr(q)?,tensor_ptr(k)?,tensor_ptr(v)?,tokens,ctx.stream().handle())
        };
        check_native(code,"GDN split")
    }
    #[cfg(not(apxinf_musa_available))]
    { Err(Error::Other("MUSA unavailable".into())) }
}

/// Fused Qwen GDN MATE-style recurrent update. Shapes: q/k [16,128], v/b/a [48,128?] as documented.
pub fn gdn_mate_step(ctx:&MusaContext,state:&mut Tensor,q:&Tensor,k:&Tensor,v:&Tensor,a_log:&Tensor,a:&Tensor,dt_bias:&Tensor,b:&Tensor,out:&mut Tensor)->Result<()> {
    let req=|t:&Tensor,d:DType,s:&[usize],n:&str|->Result<()> { if t.dtype()!=d || t.shape().dims()!=s {return Err(Error::Other(format!("mate {n} shape/dtype mismatch")))}; Ok(()) };
    req(state,DType::F32,&[48,128,128],"state")?; req(q,DType::BF16,&[16,128],"q")?; req(k,DType::BF16,&[16,128],"k")?; req(v,DType::BF16,&[48,128],"v")?; req(a_log,DType::F32,&[48],"a_log")?; req(a,DType::BF16,&[48],"a")?; req(dt_bias,DType::F32,&[48],"dt_bias")?; req(b,DType::BF16,&[48],"b")?; req(out,DType::BF16,&[48,128],"out")?;
    #[cfg(apxinf_musa_available)]
    unsafe { check_native(ffi::custom::apxinf_musa_qwen38_mate_step(tensor_ptr(state)?,tensor_ptr(q)?,tensor_ptr(k)?,tensor_ptr(v)?,tensor_ptr(a_log)?,tensor_ptr(a)?,tensor_ptr(dt_bias)?,tensor_ptr(b)?,tensor_ptr(out)?,48,16,128,128,ctx.stream().handle()),"qwen38 MATE step") }
    #[cfg(not(apxinf_musa_available))]
    { Err(super::native_unavailable("qwen38 gdn_mate_step")) }
}

#[cfg(apxinf_musa_available)]
pub fn text_positions(ctx: &MusaContext, out: &mut Tensor, start: usize) -> Result<()> {
    let dims=out.shape().dims();
    if dims.len()!=2 || dims[0]==0 || dims[1]!=3 || out.dtype()!=DType::I32
        || out.device()!=apxinf_core::Device::Musa(ctx.device_id()) {
        return Err(Error::Other("text positions expects I32 [tokens,3] on context device".into()));
    }
    let tokens=checked_i32("text positions","tokens",dims[0])?;
    let start=checked_i32("text positions","start",start)?;
    if start.checked_add(tokens).is_none() { return Err(Error::Other("text positions overflow".into())); }
    unsafe {check_native(ffi::custom::apxinf_musa_qwen38_positions(
        tensor_ptr(out)?,
        start,tokens,ctx.stream().handle()),"text positions")}
}
#[cfg(not(apxinf_musa_available))]
pub fn text_positions(_ctx: &MusaContext, _out: &mut Tensor, _start: usize) -> Result<()> {
    Err(super::native_unavailable("text positions"))
}
