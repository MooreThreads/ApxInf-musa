//! Frame packing and spatial operators for a causal, channels-last video encoder.
use super::contracts::{bf16_tensor, require_dtype_on, require_matching_bf16};
use crate::MusaContext;
use apxinf_core::{DType, Error, Result, Tensor};

#[cfg(apxinf_musa_available)]
use super::contracts::{optional_tensor_ptr, tensor_ptr};
#[cfg(apxinf_musa_available)]
use std::ffi::c_void;
#[cfg(apxinf_musa_available)]
type Ptr = *mut c_void;
#[cfg(apxinf_musa_available)]
extern "C" {
    fn apxinf_latent_patches(
        src: Ptr,
        out: Ptr,
        pack: i32,
        frames: i32,
        h: i32,
        w: i32,
        c: i32,
        s: Ptr,
    ) -> i32;
    fn apxinf_replace_first_frame(
        src: Ptr,
        image: Ptr,
        out: Ptr,
        frames: i32,
        pixels: i32,
        n: i32,
        s: Ptr,
    ) -> i32;
    fn apxinf_vae_patch(
        x: Ptr,
        out: Ptr,
        bytes: i32,
        t: i32,
        h: i32,
        w: i32,
        f: i32,
        s: Ptr,
    ) -> i32;
    fn apxinf_vae_unfold(
        a: Ptr,
        b: Ptr,
        x: Ptr,
        out: Ptr,
        h: i32,
        w: i32,
        c: i32,
        kt: i32,
        ks: i32,
        stride: i32,
        pad: i32,
        n: i32,
        s: Ptr,
    ) -> i32;
    fn apxinf_vae_group_mean(
        p: Ptr,
        x: Ptr,
        out: Ptr,
        w: i32,
        c: i32,
        oc: i32,
        ft: i32,
        fs: i32,
        n: i32,
        s: Ptr,
    ) -> i32;
    fn apxinf_vae_norm(x: Ptr, g: Ptr, out: Ptr, rows: i32, c: i32, silu: i32, s: Ptr) -> i32;
    fn apxinf_vae_write_frame(x: Ptr, out: Ptr, t: i32, pixels: i32, c: i32, f: i32, s: Ptr)
        -> i32;
}

// Allow for the final partially filled 256-thread block when using i32 indices.
fn count(dims: &[usize]) -> Result<usize> {
    dims.iter()
        .try_fold(1usize, |n, d| n.checked_mul(*d))
        .filter(|n| *n > 0 && *n <= (i32::MAX as usize - 255))
        .ok_or_else(|| Error::Other(format!("unsupported video encoder dimensions {dims:?}")))
}

// Each safe entry verifies all stream/device/dtype, range and buffer dimensions
// before passing raw addresses to the asynchronous adapter.
macro_rules! launch {
    ($op:literal, $expr:expr) => {{
        #[cfg(apxinf_musa_available)]
        {
            unsafe {
                super::check_native($expr, $op)?;
            }
        }
        #[cfg(not(apxinf_musa_available))]
        {
            return Err(super::native_unavailable($op));
        }
    }};
}

/// Pack one frame of planar [3,T,H,W] data into 2×2 patch rows.
/// I8 is the byte storage for RGB u8; BF16 inputs are already normalized.
pub fn patch(ctx: &MusaContext, image: &Tensor, f: usize) -> Result<Tensor> {
    let &[3, t, h, w] = image.shape().dims() else {
        return Err(Error::Other("expected planar [3,T,H,W]".into()));
    };
    count(&[3, t, h, w])?;
    if f >= t || h % 2 != 0 || w % 2 != 0 || !matches!(image.dtype(), DType::I8 | DType::BF16) {
        return Err(Error::Other(
            "invalid video frame or patch dimensions".into(),
        ));
    }
    require_dtype_on(ctx, image, image.dtype(), "video patch", "image")?;
    let out = bf16_tensor(ctx, &[h * w / 4, 12])?;
    launch!(
        "video patch",
        apxinf_vae_patch(
            tensor_ptr(image)?,
            tensor_ptr(&out)?,
            i32::from(image.dtype() == DType::I8),
            t as i32,
            h as i32,
            w as i32,
            f as i32,
            ctx.stream().handle()
        )
    );
    Ok(out)
}

fn geometry(ctx: &MusaContext, x: &Tensor, h: usize, w: usize) -> Result<usize> {
    let &[rows, c] = x.shape().dims() else {
        return Err(Error::Other("expected video frame matrix".into()));
    };
    if rows != count(&[h, w])? {
        return Err(Error::Other("video frame spatial shape mismatch".into()));
    }
    count(&[rows, c])?;
    require_dtype_on(ctx, x, DType::BF16, "video frame", "x")?;
    Ok(c)
}

/// Gather patches for a 1×1 or 3×3 convolution and up to two previous frames.
#[allow(clippy::too_many_arguments)]
pub fn unfold(
    ctx: &MusaContext,
    x: &Tensor,
    previous: Option<&Tensor>,
    oldest: Option<&Tensor>,
    h: usize,
    w: usize,
    kt: usize,
    ks: usize,
    stride: usize,
    pad: usize,
) -> Result<Tensor> {
    let c = geometry(ctx, x, h, w)?;
    if !(1..=3).contains(&kt)
        || !matches!(ks, 1 | 3)
        || !matches!(stride, 1 | 2)
        || pad > 1
        || h % stride != 0
        || w % stride != 0
    {
        return Err(Error::Other("invalid video convolution geometry".into()));
    }
    for tensor in [previous, oldest].into_iter().flatten() {
        require_matching_bf16(ctx, "video unfold", "past", x, tensor)?;
    }
    let dims = [(h / stride) * (w / stride), count(&[kt, ks, ks, c])? + 8];
    let n = count(&dims)?;
    let out = bf16_tensor(ctx, &dims)?;
    launch!(
        "video unfold",
        apxinf_vae_unfold(
            optional_tensor_ptr(oldest)?,
            optional_tensor_ptr(previous)?,
            tensor_ptr(x)?,
            tensor_ptr(&out)?,
            h as i32,
            w as i32,
            c as i32,
            kt as i32,
            ks as i32,
            stride as i32,
            pad as i32,
            n as i32,
            ctx.stream().handle()
        )
    );
    Ok(out)
}

/// Average consecutive groups of [channel,time,dy,dx] after space-to-depth.
#[allow(clippy::too_many_arguments)]
pub fn group_mean(
    ctx: &MusaContext,
    x: &Tensor,
    previous: Option<&Tensor>,
    h: usize,
    w: usize,
    oc: usize,
    ft: usize,
    fs: usize,
) -> Result<Tensor> {
    let c = geometry(ctx, x, h, w)?;
    if !matches!(ft, 1 | 2)
        || !matches!(fs, 1 | 2)
        || oc == 0
        || h % fs != 0
        || w % fs != 0
        || count(&[c, ft, fs, fs])? % oc != 0
    {
        return Err(Error::Other("invalid video residual group".into()));
    }
    if let Some(p) = previous {
        require_matching_bf16(ctx, "video group mean", "previous", x, p)?;
    }
    let dims = [h / fs * (w / fs), oc];
    let n = count(&dims)?;
    let out = bf16_tensor(ctx, &dims)?;
    launch!(
        "video group mean",
        apxinf_vae_group_mean(
            optional_tensor_ptr(previous)?,
            tensor_ptr(x)?,
            tensor_ptr(&out)?,
            w as i32,
            c as i32,
            oc as i32,
            ft as i32,
            fs as i32,
            n as i32,
            ctx.stream().handle()
        )
    );
    Ok(out)
}

/// Channelwise L2 normalization with the BF16 intermediate roundings of F.normalize.
pub fn channel_norm(ctx: &MusaContext, x: &Tensor, gamma: &Tensor, silu: bool) -> Result<Tensor> {
    let &[rows, c] = x.shape().dims() else {
        return Err(Error::Other("expected video norm matrix".into()));
    };
    count(&[rows, c])?;
    require_dtype_on(ctx, x, DType::BF16, "channel norm", "x")?;
    require_dtype_on(ctx, gamma, DType::BF16, "channel norm", "gamma")?;
    if gamma.shape().dims() != [c] {
        return Err(Error::Other("invalid video norm scale".into()));
    }
    let out = bf16_tensor(ctx, &[rows, c])?;
    launch!(
        "video norm",
        apxinf_vae_norm(
            tensor_ptr(x)?,
            tensor_ptr(gamma)?,
            tensor_ptr(&out)?,
            rows as i32,
            c as i32,
            i32::from(silu),
            ctx.stream().handle()
        )
    );
    Ok(out)
}

/// Gather latent frames into contiguous [1,C,T,H,W].
pub fn stack(ctx: &MusaContext, frames: &[Tensor], h: usize, w: usize) -> Result<Tensor> {
    let first = frames
        .first()
        .ok_or_else(|| Error::Other("empty latent frames".into()))?;
    let c = geometry(ctx, first, h, w)?;
    let dims = [1, c, frames.len(), h, w];
    count(&dims)?;
    let out = bf16_tensor(ctx, &dims)?;
    for (idx, x) in frames.iter().enumerate() {
        require_matching_bf16(ctx, "video stack", "frame", first, x)?;
        launch!(
            "video stack",
            apxinf_vae_write_frame(
                tensor_ptr(x)?,
                tensor_ptr(&out)?,
                frames.len() as i32,
                (h * w) as i32,
                c as i32,
                idx as i32,
                ctx.stream().handle()
            )
        );
    }
    Ok(out)
}

/// Rearrange between [1,C,T,H,W] and [T*H/2*W/2,2*2*C] patch rows.
pub fn spatial_patches(
    ctx: &MusaContext,
    input: &Tensor,
    shape: [usize; 5],
    pack: bool,
) -> Result<Tensor> {
    let [batch, c, t, h, w] = shape;
    count(&shape)?;
    if batch != 1 || h % 2 != 0 || w % 2 != 0 {
        return Err(Error::Other("invalid video patch shape".into()));
    }
    let matrix = [t * (h / 2) * (w / 2), 4 * c];
    let (src, dst) = if pack {
        (&shape[..], &matrix[..])
    } else {
        (&matrix[..], &shape[..])
    };
    require_dtype_on(ctx, input, DType::BF16, "video patches", "input")?;
    if input.shape().dims() != src {
        return Err(Error::Other("video patch input shape mismatch".into()));
    }
    let out = bf16_tensor(ctx, dst)?;
    launch!(
        "video patches",
        apxinf_latent_patches(
            tensor_ptr(input)?,
            tensor_ptr(&out)?,
            i32::from(pack),
            t as i32,
            h as i32,
            w as i32,
            c as i32,
            ctx.stream().handle()
        )
    );
    Ok(out)
}

/// Copy a channel-first video and replace its first frame in each channel.
pub fn replace_first_frame(ctx: &MusaContext, video: &Tensor, image: &Tensor) -> Result<Tensor> {
    let &[1, c, t, h, w] = video.shape().dims() else {
        return Err(Error::Other("invalid video geometry".into()));
    };
    let n = count(video.shape().dims())?;
    if image.shape().dims() != [1, c, 1, h, w] {
        return Err(Error::Other("invalid first-frame geometry".into()));
    }
    require_dtype_on(ctx, video, DType::BF16, "replace frame", "video")?;
    require_dtype_on(ctx, image, DType::BF16, "replace frame", "image")?;
    let out = bf16_tensor(ctx, video.shape().dims())?;
    launch!(
        "replace frame",
        apxinf_replace_first_frame(
            tensor_ptr(video)?,
            tensor_ptr(image)?,
            tensor_ptr(&out)?,
            t as i32,
            (h * w) as i32,
            n as i32,
            ctx.stream().handle()
        )
    );
    Ok(out)
}
