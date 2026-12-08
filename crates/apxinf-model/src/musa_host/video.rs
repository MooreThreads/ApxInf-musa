//! WanVideoDiT projections and spatial layout for 448×224 conditioning.
use super::projection::{weight, Linear};
use apxinf_core::{Error, Result, Tensor};
use apxinf_loader::safetensors::CheckpointReader;
use apxinf_musa::{
    kernels::{activation, elementwise, gemm, host_vae, host_video, norm},
    transfers, MusaContext,
};
use half::bf16;

const PREFIX: &str = "mot.mixtures.video";
const WIDTH: usize = 3072;
const CHANNELS: usize = 48;
const H: usize = 28;
const W: usize = 14;
const PATCH: usize = CHANNELS * 4;
const TOKENS: usize = (H / 2) * (W / 2);

pub use host_vae::replace_first_frame as pin_frame;
pub use host_video::{time_embedding, time_rows};

pub struct VideoExpert {
    patch_weight: Tensor,
    patch_bias: Tensor,
    time_mlp: [Linear; 2],
    time_mod: Linear,
    text_mlp: [Linear; 2],
    scale: Tensor,
    bias: Tensor,
    head_mod: Tensor,
    head: Linear,
}
impl VideoExpert {
    pub fn load(ctx: &MusaContext, reader: &mut CheckpointReader) -> Result<Self> {
        let packed = weight(
            reader,
            &format!("{PREFIX}.patch_embedding.weight"),
            &[WIDTH, CHANNELS, 1, 2, 2],
        )?;
        let src = packed.as_bf16()?;
        let mut values = vec![bf16::ZERO; src.len()];
        // Conv3d stores [out,channel,dt,dy,dx]; patch rows use [dy,dx,channel].
        for dy_dx in 0..4 {
            for c in 0..CHANNELS {
                for o in 0..WIDTH {
                    values[(dy_dx * CHANNELS + c) * WIDTH + o] =
                        src[(o * CHANNELS + c) * 4 + dy_dx];
                }
            }
        }
        let to_device = |x: &Tensor| transfers::to_device(x, ctx.device_id());
        let patch_weight = to_device(&Tensor::from_bf16(vec![PATCH, WIDTH], &values)?)?;
        let patch_bias = to_device(&weight(
            reader,
            &format!("{PREFIX}.patch_embedding.bias"),
            &[WIDTH],
        )?)?;
        let head_mod = to_device(&weight(
            reader,
            &format!("{PREFIX}.head.modulation"),
            &[1, 2, WIDTH],
        )?)?
        .reshape(vec![2, WIDTH])?;
        let mut linear =
            |name: &str, i, o| Linear::load(ctx, reader, &format!("{PREFIX}.{name}"), i, o);
        Ok(Self {
            patch_weight,
            patch_bias,
            time_mlp: [
                linear("time_embedding.0", 256, WIDTH)?,
                linear("time_embedding.2", WIDTH, WIDTH)?,
            ],
            time_mod: linear("time_projection.1", WIDTH, WIDTH * 6)?,
            text_mlp: [
                linear("text_embedding.0", 4096, WIDTH)?,
                linear("text_embedding.2", WIDTH, WIDTH)?,
            ],
            scale: to_device(&Tensor::from_bf16(vec![WIDTH], &vec![bf16::ONE; WIDTH])?)?,
            bias: to_device(&Tensor::from_bf16(vec![WIDTH], &vec![bf16::ZERO; WIDTH])?)?,
            head_mod,
            head: linear("head.head", WIDTH, PATCH)?,
        })
    }

    pub fn patch(&self, ctx: &MusaContext, latent: &Tensor) -> Result<Tensor> {
        let &[1, CHANNELS, frames, H, W] = latent.shape().dims() else {
            return Err(Error::Other("HOST video requires [1,48,T,28,14]".into()));
        };
        let patches = host_vae::spatial_patches(ctx, latent, [1, CHANNELS, frames, H, W], true)?;
        elementwise::bias_bf16(
            ctx,
            &gemm::bf16(ctx, &patches, &self.patch_weight)?,
            Some(&self.patch_bias),
        )
    }
    pub fn time(&self, ctx: &MusaContext, timestep: f32) -> Result<(Tensor, Tensor)> {
        let emb = time_embedding(ctx, timestep)?;
        let h = self.time_mlp[0].forward(ctx, &emb)?;
        let t = self.time_mlp[1].forward(ctx, &activation::silu_bf16(ctx, &h)?)?;
        let projected = self
            .time_mod
            .forward(ctx, &activation::silu_bf16(ctx, &t)?)?;
        let groups = projected.reshape(vec![t.shape().dims()[0], 6, WIDTH])?;
        Ok((t, groups))
    }
    pub fn text_context(&self, ctx: &MusaContext, context: &Tensor) -> Result<Tensor> {
        let h = self.text_mlp[0].forward(ctx, context)?;
        self.text_mlp[1].forward(ctx, &activation::bias_gelu_bf16(ctx, &h, None)?)
    }
    /// The checkpoint head adds the same time embedding to both learned rows.
    /// A single row broadcasts, while per-token conditioning follows the grid.
    pub fn output(
        &self,
        ctx: &MusaContext,
        tokens: &Tensor,
        time: &Tensor,
        frames: usize,
    ) -> Result<Tensor> {
        let rows = frames
            .checked_mul(TOKENS)
            .ok_or_else(|| Error::Other("HOST video token overflow".into()))?;
        if frames == 0 || tokens.shape().dims() != [rows, WIDTH] {
            return Err(Error::Other("invalid HOST video head geometry".into()));
        }
        let normed = norm::layer_bf16(ctx, tokens, &self.scale, &self.bias, 1e-6)?;
        let modulated = host_video::head_modulate(ctx, &normed, &self.head_mod, time, frames)?;
        let patches = self.head.forward(ctx, &modulated)?;
        host_vae::spatial_patches(ctx, &patches, [1, CHANNELS, frames, H, W], false)
    }
}
