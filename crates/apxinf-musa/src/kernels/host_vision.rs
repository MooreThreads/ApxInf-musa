//! Per-camera dual normalization and patch extraction for HOST.
use super::contracts::{bf16_tensor, require_dtype_on};
use crate::MusaContext;
use apxinf_core::{DType, Error, Result, Tensor};

/// Resize one view of a vertically stacked pair and return flattened 14x14
/// patches normalized for DINOv2 and SigLIP. I8 carries unsigned RGB bytes.
pub fn camera_patches(ctx: &MusaContext, rgb: &Tensor, camera: usize) -> Result<(Tensor, Tensor)> {
    let [1, 3, h, w] = *rgb.shape().dims() else {
        return Err(Error::Other("HOST vision expects RGB [1,3,H,W]".into()));
    };
    if camera >= 2
        || h == 0
        || h % 2 != 0
        || w == 0
        || rgb.numel() > i32::MAX as usize
        || !matches!(rgb.dtype(), DType::I8 | DType::BF16 | DType::F32)
    {
        return Err(Error::Other(
            "invalid HOST dual-camera geometry or dtype".into(),
        ));
    }
    require_dtype_on(ctx, rgb, rgb.dtype(), "HOST camera patches", "rgb")?;
    let dino = bf16_tensor(ctx, &[256, 3 * 14 * 14])?;
    let siglip = bf16_tensor(ctx, &[256, 3 * 14 * 14])?;
    #[cfg(apxinf_musa_available)]
    {
        use super::contracts::tensor_ptr;
        use std::ffi::c_void;
        extern "C" {
            fn apxinf_host_vision_patches(
                input: *mut c_void,
                bytes: i32,
                dino: *mut c_void,
                siglip: *mut c_void,
                camera: i32,
                height: i32,
                width: i32,
                stream: *mut c_void,
            ) -> i32;
        }
        // Validated planar input, two full 224x224 patch buffers, and a shared stream.
        unsafe {
            super::check_native(
                apxinf_host_vision_patches(
                    tensor_ptr(rgb)?,
                    rgb.dtype().size_in_bytes() as i32,
                    tensor_ptr(&dino)?,
                    tensor_ptr(&siglip)?,
                    camera as i32,
                    (h / 2) as i32,
                    w as i32,
                    ctx.stream().handle(),
                ),
                "HOST camera patches",
            )?;
        }
        Ok((dino, siglip))
    }
    #[cfg(not(apxinf_musa_available))]
    {
        let _ = (dino, siglip);
        Err(super::native_unavailable("HOST camera patches"))
    }
}
