//! First-frame conditioning for the released two-camera HOST policy.
use super::projection::{matrix_from_weight, weight, Linear};
use apxinf_core::{Device, Result, Tensor};
use apxinf_loader::safetensors::CheckpointReader;
use apxinf_musa::{
    kernels::{activation, attention, elementwise, gemm, host_vision, norm},
    transfers, MusaContext,
};
use half::bf16;

const PATCH: usize = 14;
const GRID: usize = 16;
const PATCHES: usize = GRID * GRID;

fn device_weight(
    ctx: &MusaContext,
    reader: &mut CheckpointReader,
    name: &str,
    shape: &[usize],
) -> Result<Tensor> {
    transfers::to_device(&weight(reader, name, shape)?, ctx.device_id())
}

struct LayerNorm {
    scale: Tensor,
    bias: Tensor,
    eps: f32,
}

impl LayerNorm {
    fn load(
        ctx: &MusaContext,
        reader: &mut CheckpointReader,
        name: &str,
        width: usize,
        eps: f32,
    ) -> Result<Self> {
        Ok(Self {
            scale: device_weight(ctx, reader, &format!("{name}.weight"), &[width])?,
            bias: device_weight(ctx, reader, &format!("{name}.bias"), &[width])?,
            eps,
        })
    }

    fn forward(&self, ctx: &MusaContext, x: &Tensor) -> Result<Tensor> {
        norm::layer_bf16(ctx, x, &self.scale, &self.bias, self.eps)
    }
}

struct Block {
    norm1: LayerNorm,
    qkv: Linear,
    proj: Linear,
    norm2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    layer_scale: Option<[Tensor; 2]>,
    heads: usize,
}

impl Block {
    fn load(
        ctx: &MusaContext,
        reader: &mut CheckpointReader,
        prefix: &str,
        dino: bool,
    ) -> Result<Self> {
        let (width, heads, hidden) = if dino {
            (768, 12, 3072)
        } else {
            (1152, 16, 4304)
        };
        let layer_scale = if dino {
            let mut read_scale = |i| {
                let w = weight(reader, &format!("{prefix}.ls{i}.gamma"), &[width])?;
                transfers::to_device(&w, ctx.device_id())
            };
            Some([read_scale(1)?, read_scale(2)?])
        } else {
            None
        };
        Ok(Self {
            norm1: LayerNorm::load(ctx, reader, &format!("{prefix}.norm1"), width, 1e-6)?,
            qkv: Linear::load(ctx, reader, &format!("{prefix}.attn.qkv"), width, 3 * width)?,
            proj: Linear::load(ctx, reader, &format!("{prefix}.attn.proj"), width, width)?,
            norm2: LayerNorm::load(ctx, reader, &format!("{prefix}.norm2"), width, 1e-6)?,
            fc1: Linear::load(ctx, reader, &format!("{prefix}.mlp.fc1"), width, hidden)?,
            fc2: Linear::load(ctx, reader, &format!("{prefix}.mlp.fc2"), hidden, width)?,
            layer_scale,
            heads,
        })
    }

    fn forward(&self, ctx: &MusaContext, x: &Tensor) -> Result<Tensor> {
        let rows = x.shape().dims()[0];
        let width = x.shape().dims()[1];
        let dim = width / self.heads;
        let qkv = self.qkv.forward(ctx, &self.norm1.forward(ctx, x)?)?;
        let (q, k, v) = elementwise::split_qkv_uneven_bf16(ctx, &qkv, width, width, width)?;
        let shape = (rows, self.heads, dim);
        let attn = attention::masked_sdpa_bf16(
            ctx,
            &q.reshape(shape)?,
            &k.reshape(shape)?,
            &v.reshape(shape)?,
            1,
            None,
            (dim as f32).sqrt().recip(),
        )?;
        let mut h = self.proj.forward(ctx, &attn.reshape((rows, width))?)?;
        if let Some([scale, _]) = &self.layer_scale {
            h = elementwise::mul_channels_bf16(ctx, &h, scale)?;
        }
        let x = elementwise::add(ctx, x, &h)?;
        let h = self.fc1.forward(ctx, &self.norm2.forward(ctx, &x)?)?;
        let mut h = self
            .fc2
            .forward(ctx, &activation::gelu_erf_bf16(ctx, &h)?)?;
        if let Some([_, scale]) = &self.layer_scale {
            h = elementwise::mul_channels_bf16(ctx, &h, scale)?;
        }
        elementwise::add(ctx, &x, &h)
    }
}

struct Backbone {
    patch_kernel: Tensor,
    patch_bias: Tensor,
    positions: Tensor,
    class_token: Option<Tensor>,
    blocks: Vec<Block>,
    norm: Option<LayerNorm>,
}

impl Backbone {
    fn load(ctx: &MusaContext, reader: &mut CheckpointReader, dino: bool) -> Result<Self> {
        let (prefix, width, depth) = if dino {
            ("visual_encoder.dino_backbone", 768, 12)
        } else {
            // Fused HOST uses SigLIP's penultimate, unnormalized block output.
            ("visual_encoder.siglip_backbone", 1152, 26)
        };
        let w = weight(
            reader,
            &format!("{prefix}.patch_embed.proj.weight"),
            &[width, 3, PATCH, PATCH],
        )?;
        let patch_kernel = matrix_from_weight(ctx, &w)?;
        let patch_bias = device_weight(
            ctx,
            reader,
            &format!("{prefix}.patch_embed.proj.bias"),
            &[width],
        )?;
        let (positions, class_token, norm) = if dino {
            let src = weight(
                reader,
                &format!("{prefix}.pos_embed"),
                &[1, 1 + 37 * 37, width],
            )?;
            let resized = resize_dino_positions(&src, width)?;
            (
                transfers::to_device(&resized, ctx.device_id())?,
                Some(
                    device_weight(ctx, reader, &format!("{prefix}.cls_token"), &[1, 1, width])?
                        .reshape((1, width))?,
                ),
                Some(LayerNorm::load(
                    ctx,
                    reader,
                    &format!("{prefix}.norm"),
                    width,
                    1e-6,
                )?),
            )
        } else {
            (
                device_weight(
                    ctx,
                    reader,
                    &format!("{prefix}.pos_embed"),
                    &[1, PATCHES, width],
                )?
                .reshape((PATCHES, width))?,
                None,
                None,
            )
        };
        let blocks = (0..depth)
            .map(|i| Block::load(ctx, reader, &format!("{prefix}.blocks.{i}"), dino))
            .collect::<Result<_>>()?;
        Ok(Self {
            patch_kernel,
            patch_bias,
            positions,
            class_token,
            blocks,
            norm,
        })
    }

    fn forward(&self, ctx: &MusaContext, patches: &Tensor) -> Result<Tensor> {
        let x = gemm::bf16(ctx, patches, &self.patch_kernel)?;
        let x = elementwise::bias_bf16(ctx, &x, Some(&self.patch_bias))?;
        let x = match &self.class_token {
            Some(cls) => elementwise::concat_rows_bf16(ctx, cls, &x)?,
            None => x,
        };
        let mut x = elementwise::add(ctx, &x, &self.positions)?;
        for block in &self.blocks {
            x = block.forward(ctx, &x)?;
        }
        if let Some(norm) = &self.norm {
            let patches = elementwise::contiguous_rows(ctx, &x, 1, PATCHES)?;
            return norm.forward(ctx, &patches);
        }
        Ok(x)
    }
}

// PyTorch bicubic interpolation with align_corners=false, antialias=false
// and DINOv2's historical scale_factor=(grid+0.1)/37.
fn resize_dino_positions(src: &Tensor, width: usize) -> Result<Tensor> {
    let src = src.as_bf16()?;
    let mut out = vec![bf16::ZERO; (1 + PATCHES) * width];
    out[..width].copy_from_slice(&src[..width]);
    let taps = |i: usize| {
        let x = (i as f32 + 0.5) * (37.0 / (GRID as f32 + 0.1)) - 0.5;
        std::array::from_fn::<_, 4, _>(|j| {
            let p = x.floor() as isize - 1 + j as isize;
            let t = (x - p as f32).abs();
            let c = if t <= 1.0 {
                ((1.25 * t - 2.25) * t) * t + 1.0
            } else {
                ((-0.75 * t + 3.75) * t - 6.0) * t + 3.0
            };
            (p.clamp(0, 36) as usize, c)
        })
    };
    for y in 0..GRID {
        for x in 0..GRID {
            let row = (1 + y * GRID + x) * width;
            let ys = taps(y);
            let xs = taps(x);
            for c in 0..width {
                let mut v = 0.0;
                for &(iy, wy) in &ys {
                    let mut vrow = 0.0;
                    for &(ix, wx) in &xs {
                        vrow += wx * src[(1 + iy * 37 + ix) * width + c].to_f32();
                    }
                    v += wy * vrow;
                }
                out[row + c] = bf16::from_f32(v);
            }
        }
    }
    Tensor::from_bf16((1 + PATCHES, width), &out)
}

/// Learned DINOv2-B/14 and SigLIP-SO400M visual conditioning.
pub struct HostVisionEncoder {
    dino: Backbone,
    siglip: Backbone,
    cameras: Tensor,
    norm: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    fc3: Linear,
    positions: Tensor,
}

impl HostVisionEncoder {
    pub fn load(ctx: &MusaContext, reader: &mut CheckpointReader) -> Result<Self> {
        Ok(Self {
            dino: Backbone::load(ctx, reader, true)?,
            siglip: Backbone::load(ctx, reader, false)?,
            cameras: device_weight(ctx, reader, "visual_encoder.camera_emb", &[2, 1920])?,
            norm: LayerNorm::load(ctx, reader, "visual_encoder.norm", 1920, 1e-5)?,
            fc1: Linear::load(ctx, reader, "visual_encoder.fc1", 1920, 7680)?,
            fc2: Linear::load(ctx, reader, "visual_encoder.fc2", 7680, 4096)?,
            fc3: Linear::load(ctx, reader, "visual_encoder.fc3", 4096, 4096)?,
            positions: device_weight(ctx, reader, "visual_encoder.pos_embed", &[1, 512, 4096])?
                .reshape((512, 4096))?,
        })
    }

    /// Accepts a [1,3,H,W] CPU or MUSA frame with vertically stacked views.
    /// Floating-point inputs use [-1,1]; I8 stores unsigned RGB bytes.
    /// Returns a MUSA [512,4096] token matrix for the policy's single observation.
    pub fn forward(&self, ctx: &MusaContext, rgb: &Tensor) -> Result<Tensor> {
        let device_rgb;
        let rgb = if rgb.device() == Device::Cpu {
            device_rgb = transfers::to_device(rgb, ctx.device_id())?;
            &device_rgb
        } else {
            rgb
        };
        let encode_cam = |cam| {
            let (d, s) = host_vision::camera_patches(ctx, rgb, cam)?;
            let d = self.dino.forward(ctx, &d)?;
            let s = self.siglip.forward(ctx, &s)?;
            let fused = elementwise::concat_columns_bf16(ctx, &[&d, &s])?;
            let bias =
                elementwise::contiguous_rows(ctx, &self.cameras, cam, 1)?.reshape(vec![1920])?;
            elementwise::bias_bf16(ctx, &fused, Some(&bias))
        };
        let tokens = elementwise::concat_rows_bf16(ctx, &encode_cam(0)?, &encode_cam(1)?)?;
        let x = self.norm.forward(ctx, &tokens)?;
        let x = activation::gelu_erf_bf16(ctx, &self.fc1.forward(ctx, &x)?)?;
        let x = activation::gelu_erf_bf16(ctx, &self.fc2.forward(ctx, &x)?)?;
        elementwise::add(ctx, &self.fc3.forward(ctx, &x)?, &self.positions)
    }
}
