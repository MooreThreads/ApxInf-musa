//! Layout and conditioning operations for the Wan video expert.
use super::contracts::{bf16_tensor, require_dtype_on};
use crate::MusaContext;
use apxinf_core::{DType, Error, Result, Tensor};

#[cfg(apxinf_musa_available)]
use super::contracts::tensor_ptr;
#[cfg(apxinf_musa_available)]
type Ptr = *mut std::ffi::c_void;
#[cfg(apxinf_musa_available)]
extern "C" {
    fn apxinf_host_sinusoid(t: f32, out: Ptr, s: Ptr) -> i32;
    fn apxinf_host_time_rows(
        first: Ptr,
        rest: Ptr,
        out: Ptr,
        width: i32,
        first_rows: i32,
        rows: i32,
        s: Ptr,
    ) -> i32;
    fn apxinf_host_head_modulate(
        norm: Ptr,
        base: Ptr,
        time: Ptr,
        out: Ptr,
        tokens: i32,
        frames: i32,
        time_count: i32,
        s: Ptr,
    ) -> i32;
}

macro_rules! launch {
    ($name:literal,$expr:expr) => {{
        #[cfg(apxinf_musa_available)]
        unsafe {
            super::check_native($expr, $name)?;
        }
        #[cfg(not(apxinf_musa_available))]
        {
            return Err(super::native_unavailable($name));
        }
    }};
}
fn require_size(x: &[usize]) -> Result<()> {
    if x.iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .is_some_and(|n| n > 0 && n <= i32::MAX as usize)
    {
        Ok(())
    } else {
        Err(Error::Other(format!("invalid HOST video shape {x:?}")))
    }
}
fn require(ctx: &MusaContext, t: &Tensor, shape: &[usize]) -> Result<()> {
    require_dtype_on(ctx, t, DType::BF16, "HOST video", "tensor")?;
    if t.shape().dims() != shape {
        return Err(Error::Other(format!(
            "expected HOST video shape {shape:?}, got {:?}",
            t.shape()
        )));
    }
    Ok(())
}

/// The 256 input channels of both release time encoders, cos followed by sin.
pub fn time_embedding(ctx: &MusaContext, timestep: f32) -> Result<Tensor> {
    if !timestep.is_finite() {
        return Err(Error::Other("nonfinite HOST timestep".into()));
    }
    let out = bf16_tensor(ctx, &[1, 256])?;
    launch!(
        "HOST sinusoid",
        apxinf_host_sinusoid(timestep, tensor_ptr(&out)?, ctx.stream().handle())
    );
    Ok(out)
}

/// Repeat one row for the observed tokens then another for the noisy ones.
/// Preserve any trailing modulation dimensions, e.g. [1,6,3072].
pub fn time_rows(
    ctx: &MusaContext,
    first: &Tensor,
    rest: &Tensor,
    first_rows: usize,
    rows: usize,
) -> Result<Tensor> {
    if first.shape().dims().first() != Some(&1) || first_rows > rows {
        return Err(Error::Other("invalid HOST time row counts".into()));
    }
    require(ctx, first, first.shape().dims())?;
    require(ctx, rest, first.shape().dims())?;
    let mut dims = first.shape().dims().to_vec();
    dims[0] = rows;
    require_size(&dims)?;
    let out = bf16_tensor(ctx, &dims)?;
    launch!(
        "HOST time rows",
        apxinf_host_time_rows(
            tensor_ptr(first)?,
            tensor_ptr(rest)?,
            tensor_ptr(&out)?,
            first.numel() as i32,
            first_rows as i32,
            rows as i32,
            ctx.stream().handle()
        )
    );
    Ok(out)
}

pub fn head_modulate(
    ctx: &MusaContext,
    x: &Tensor,
    base: &Tensor,
    time: &Tensor,
    frames: usize,
) -> Result<Tensor> {
    let [tokens, 3072] = *x.shape().dims() else {
        return Err(Error::Other("expected video head [tokens,3072]".into()));
    };
    let [rows, 3072] = *time.shape().dims() else {
        return Err(Error::Other("expected video head time matrix".into()));
    };
    require_size(x.shape().dims())?;
    if frames == 0
        || tokens % frames != 0
        || !(rows == 1 || rows == 2 || rows == frames || rows == tokens)
    {
        return Err(Error::Other(
            "video head time count must be scalar, first/rest, per-frame, or per-token".into(),
        ));
    }
    require(ctx, x, x.shape().dims())?;
    require(ctx, base, &[2, 3072])?;
    require(ctx, time, time.shape().dims())?;
    let out = bf16_tensor(ctx, x.shape().dims())?;
    launch!(
        "HOST video head modulation",
        apxinf_host_head_modulate(
            tensor_ptr(x)?,
            tensor_ptr(base)?,
            tensor_ptr(time)?,
            tensor_ptr(&out)?,
            tokens as i32,
            frames as i32,
            rows as i32,
            ctx.stream().handle()
        )
    );
    Ok(out)
}
