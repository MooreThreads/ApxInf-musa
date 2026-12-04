//! Wan2.2 causal VAE encoder. Each feature frame is an H×W matrix of channels.
use apxinf_core::{DType, Error, Result, Tensor};
use apxinf_loader::safetensors::CheckpointReader;
use apxinf_musa::{
    kernels::{attention, elementwise, gemm, host_vae as ops},
    transfers, MusaContext,
};
use half::bf16;

fn parameter(reader: &mut CheckpointReader, key: &str) -> Result<Tensor> {
    let key = format!("vae.model.{key}");
    reader
        .take(&key)
        .map_err(Error::Other)?
        .ok_or_else(|| Error::Other(format!("missing VAE parameter {key}")))
}

fn device_vector(ctx: &MusaContext, values: &[bf16]) -> Result<Tensor> {
    transfers::to_device(
        &Tensor::from_bf16(vec![values.len()], values)?,
        ctx.device_id(),
    )
}

fn gamma(ctx: &MusaContext, reader: &mut CheckpointReader, key: &str, c: usize) -> Result<Tensor> {
    let t = parameter(reader, key)?;
    if t.shape().dims().first() != Some(&c) || t.numel() != c {
        return Err(Error::Other(format!("invalid VAE norm {key}")));
    }
    device_vector(
        ctx,
        &t.to_f32_vec()?
            .into_iter()
            .map(bf16::from_f32)
            .collect::<Vec<_>>(),
    )
}

struct Conv {
    /// [dt,dy,dx,in] × out, followed by eight alignment rows containing bias and zeros.
    weight: Tensor,
    temporal: usize,
    spatial: usize,
    tap_rows: usize,
}

impl Conv {
    fn load(
        ctx: &MusaContext,
        reader: &mut CheckpointReader,
        key: &str,
        input: usize,
        output: usize,
        kept: usize,
    ) -> Result<Self> {
        let weight = parameter(reader, &format!("{key}.weight"))?;
        let bias = parameter(reader, &format!("{key}.bias"))?;
        let dims = weight.shape().dims();
        let (oc, ic, t, k, kw) = match *dims {
            [o, i, t, h, w] => (o, i, t, h, w),
            [o, i, h, w] => (o, i, 1, h, w),
            _ => return Err(Error::Other(format!("invalid VAE conv {key} {dims:?}"))),
        };
        if oc != output
            || ic != input
            || !matches!(t, 1 | 3)
            || !matches!(k, 1 | 3)
            || kw != k
            || kept > oc
            || bias.shape().dims() != [oc]
        {
            return Err(Error::Other(format!("invalid VAE conv {key} {dims:?}")));
        }
        let tap_rows = k * k * ic;
        let inner = t * tap_rows;
        let mut packed = vec![bf16::ZERO; (inner + 8) * kept];
        // Reorder once at load. The posterior variance half of conv1 is unused by inference.
        let source = weight.to_f32_vec()?;
        for o in 0..kept {
            for i in 0..ic {
                for offset in 0..t * k * k {
                    packed[(offset * ic + i) * kept + o] =
                        bf16::from_f32(source[(o * ic + i) * t * k * k + offset]);
                }
            }
        }
        for (o, b) in bias.to_f32_vec()?.iter().take(kept).enumerate() {
            packed[inner * kept + o] = bf16::from_f32(*b);
        }
        let weight = transfers::to_device(
            &Tensor::from_bf16(vec![inner + 8, kept], &packed)?,
            ctx.device_id(),
        )?;
        Ok(Self {
            weight,
            temporal: t,
            spatial: k,
            tap_rows,
        })
    }

    fn frame(
        &self,
        ctx: &MusaContext,
        x: &[Tensor],
        frame: usize,
        h: usize,
        w: usize,
        stride: usize,
        pad: usize,
    ) -> Result<Tensor> {
        // Exclude exactly the leading causal taps that would read zero padding.
        let temporal = self.temporal.min(frame + 1);
        let wgt = if temporal < self.temporal {
            let start = (self.temporal - temporal) * self.tap_rows;
            elementwise::contiguous_rows(ctx, &self.weight, start, temporal * self.tap_rows + 8)?
        } else {
            self.weight.clone()
        };
        let previous = frame.checked_sub(1).map(|i| &x[i]);
        let oldest = frame.checked_sub(2).map(|i| &x[i]);
        let patches = ops::unfold(
            ctx,
            &x[frame],
            previous,
            oldest,
            h,
            w,
            temporal,
            self.spatial,
            stride,
            pad,
        )?;
        gemm::bf16(ctx, &patches, &wgt)
    }
    fn apply(&self, ctx: &MusaContext, x: &[Tensor], h: usize, w: usize) -> Result<Vec<Tensor>> {
        (0..x.len())
            .map(|f| self.frame(ctx, x, f, h, w, 1, self.spatial / 2))
            .collect()
    }
}

struct Residual {
    gamma1: Tensor,
    gamma2: Tensor,
    conv1: Conv,
    conv2: Conv,
    shortcut: Option<Conv>,
}

impl Residual {
    fn load(
        ctx: &MusaContext,
        reader: &mut CheckpointReader,
        key: &str,
        ic: usize,
        oc: usize,
    ) -> Result<Self> {
        Ok(Self {
            gamma1: gamma(ctx, reader, &format!("{key}.residual.0.gamma"), ic)?,
            gamma2: gamma(ctx, reader, &format!("{key}.residual.3.gamma"), oc)?,
            conv1: Conv::load(ctx, reader, &format!("{key}.residual.2"), ic, oc, oc)?,
            conv2: Conv::load(ctx, reader, &format!("{key}.residual.6"), oc, oc, oc)?,
            shortcut: if ic != oc {
                Some(Conv::load(
                    ctx,
                    reader,
                    &format!("{key}.shortcut"),
                    ic,
                    oc,
                    oc,
                )?)
            } else {
                None
            },
        })
    }
    fn apply(&self, ctx: &MusaContext, x: &[Tensor], h: usize, w: usize) -> Result<Vec<Tensor>> {
        let apply_norm = |xs: &[Tensor], g: &Tensor| {
            xs.iter()
                .map(|v| ops::channel_norm(ctx, v, g, true))
                .collect::<Result<Vec<_>>>()
        };
        let hidden = self.conv1.apply(ctx, &apply_norm(x, &self.gamma1)?, h, w)?;
        let hidden = self
            .conv2
            .apply(ctx, &apply_norm(&hidden, &self.gamma2)?, h, w)?;
        hidden
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let skip = match &self.shortcut {
                    Some(conv) => conv.frame(ctx, x, i, h, w, 1, 0)?,
                    None => x[i].clone(),
                };
                elementwise::add(ctx, v, &skip)
            })
            .collect()
    }
}

struct Stage {
    blocks: [Residual; 2],
    down: Option<Conv>,
    down_time: Option<Conv>,
    channels: usize,
}
impl Stage {
    fn apply(
        &self,
        ctx: &MusaContext,
        frames: &[Tensor],
        h: usize,
        w: usize,
    ) -> Result<Vec<Tensor>> {
        let hidden = self.blocks[0].apply(ctx, frames, h, w)?;
        let hidden = self.blocks[1].apply(ctx, &hidden, h, w)?;
        let fs = if self.down.is_some() { 2 } else { 1 };
        let ft = if self.down_time.is_some() { 2 } else { 1 };
        let spatial = match &self.down {
            Some(conv) => (0..hidden.len())
                .map(|i| conv.frame(ctx, &hidden, i, h, w, 2, 0))
                .collect::<Result<Vec<_>>>()?,
            None => hidden,
        };
        (0..frames.len())
            .step_by(ft)
            .map(|f| {
                // Resample38 preserves frame zero verbatim and applies stride-two
                // temporal convolution to subsequent pairs with one frame of history.
                let main = match &self.down_time {
                    Some(conv) if f > 0 => conv.frame(ctx, &spatial, f, h / fs, w / fs, 1, 0)?,
                    _ => spatial[f].clone(),
                };
                let prev = f.checked_sub(1).map(|i| &frames[i]);
                let skip = ops::group_mean(ctx, &frames[f], prev, h, w, self.channels, ft, fs)?;
                elementwise::add(ctx, &main, &skip)
            })
            .collect()
    }
}

pub struct HostVae {
    input: Conv,
    stages: Vec<Stage>,
    mid_in: Residual,
    mid_out: Residual,
    attn_norm: Tensor,
    qkv: Conv,
    proj: Conv,
    head_norm: Tensor,
    head: Conv,
    moments: Conv,
    negative_mean: Tensor,
    inverse_std: Tensor,
}

impl HostVae {
    pub fn load(ctx: &MusaContext, reader: &mut CheckpointReader) -> Result<Self> {
        let input = Conv::load(ctx, reader, "encoder.conv1", 12, 160, 160)?;
        let mut stages = Vec::new();
        let mut ic = 160;
        for (i, oc) in [160, 320, 640, 640].into_iter().enumerate() {
            let key = format!("encoder.downsamples.{i}.downsamples");
            stages.push(Stage {
                blocks: [
                    Residual::load(ctx, reader, &format!("{key}.0"), ic, oc)?,
                    Residual::load(ctx, reader, &format!("{key}.1"), oc, oc)?,
                ],
                down: if i < 3 {
                    Some(Conv::load(
                        ctx,
                        reader,
                        &format!("{key}.2.resample.1"),
                        oc,
                        oc,
                        oc,
                    )?)
                } else {
                    None
                },
                down_time: if i == 1 || i == 2 {
                    Some(Conv::load(
                        ctx,
                        reader,
                        &format!("{key}.2.time_conv"),
                        oc,
                        oc,
                        oc,
                    )?)
                } else {
                    None
                },
                channels: oc,
            });
            ic = oc;
        }
        Ok(Self {
            input,
            stages,
            mid_in: Residual::load(ctx, reader, "encoder.middle.0", 640, 640)?,
            mid_out: Residual::load(ctx, reader, "encoder.middle.2", 640, 640)?,
            attn_norm: gamma(ctx, reader, "encoder.middle.1.norm.gamma", 640)?,
            qkv: Conv::load(ctx, reader, "encoder.middle.1.to_qkv", 640, 1920, 1920)?,
            proj: Conv::load(ctx, reader, "encoder.middle.1.proj", 640, 640, 640)?,
            head_norm: gamma(ctx, reader, "encoder.head.0.gamma", 640)?,
            head: Conv::load(ctx, reader, "encoder.head.2", 640, 96, 96)?,
            moments: Conv::load(ctx, reader, "conv1", 96, 96, 48)?,
            negative_mean: device_vector(ctx, &MEAN.map(|x| bf16::from_f32(-x)))?,
            inverse_std: device_vector(ctx, &STD.map(|x| bf16::from_f32(1. / x)))?,
        })
    }

    /// Encode resized RGB [3,T,H,W] with T=4n+1, or a single [1,3,H,W] image.
    /// Device BF16 inputs are normalized to [-1,1]; I8 stores raw RGB bytes.
    /// The output is BF16 [1,48,1+(T-1)/4,H/16,W/16].
    pub fn encode(&self, ctx: &MusaContext, image: &Tensor) -> Result<Tensor> {
        let (t, height, width) = match *image.shape().dims() {
            [1, 3, t, h, w] | [3, t, h, w] => (t, h, w),
            [1, 3, h, w] | [3, h, w] => (1, h, w),
            _ => {
                return Err(Error::Other(
                    "expected [3,T,H,W] or [1,3,H,W] VAE input".into(),
                ))
            }
        };
        if t % 4 != 1
            || height == 0
            || width == 0
            || height % 16 != 0
            || width % 16 != 0
            || !matches!(image.dtype(), DType::I8 | DType::BF16)
        {
            return Err(Error::Other(
                "invalid VAE temporal/spatial profile or dtype".into(),
            ));
        }
        let image = image.reshape(vec![3, t, height, width])?;
        let patch = (0..t)
            .map(|f| ops::patch(ctx, &image, f))
            .collect::<Result<Vec<_>>>()?;
        let mut h = height / 2;
        let mut w = width / 2;
        let mut frames = self.input.apply(ctx, &patch, h, w)?;
        for stage in &self.stages {
            frames = stage.apply(ctx, &frames, h, w)?;
            if stage.down.is_some() {
                h /= 2;
                w /= 2;
            }
        }
        let frames = self.mid_in.apply(ctx, &frames, h, w)?;
        let mut attended = Vec::with_capacity(frames.len());
        for x in frames {
            let norm = ops::channel_norm(ctx, &x, &self.attn_norm, false)?;
            let packed = self.qkv.frame(ctx, &[norm], 0, h, w, 1, 0)?;
            let (q, k, v) = elementwise::split_qkv_uneven_bf16(ctx, &packed, 640, 640, 640)?;
            let heads = vec![h * w, 1, 640];
            let a = attention::masked_sdpa_bf16(
                ctx,
                &q.reshape(heads.clone())?,
                &k.reshape(heads.clone())?,
                &v.reshape(heads)?,
                1,
                None,
                640f32.sqrt().recip(),
            )?
            .reshape(vec![h * w, 640])?;
            let p = self.proj.frame(ctx, &[a], 0, h, w, 1, 0)?;
            attended.push(elementwise::add(ctx, &x, &p)?);
        }
        let frames = self.mid_out.apply(ctx, &attended, h, w)?;
        let normalized = frames
            .iter()
            .map(|x| ops::channel_norm(ctx, x, &self.head_norm, true))
            .collect::<Result<Vec<_>>>()?;
        let features = self.head.apply(ctx, &normalized, h, w)?;
        let mu = self.moments.apply(ctx, &features, h, w)?;
        let latent = mu
            .iter()
            .map(|x| {
                let x = elementwise::bias_bf16(ctx, x, Some(&self.negative_mean))?;
                elementwise::mul_channels_bf16(ctx, &x, &self.inverse_std)
            })
            .collect::<Result<Vec<_>>>()?;
        ops::stack(ctx, &latent, h, w)
    }
}

const MEAN: [f32; 48] = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557, -0.1382, 0.0542, 0.2813,
    0.0891, 0.157, -0.0098, 0.0375, -0.1825, -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108,
    -0.2158, 0.2502, -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.123, -0.0313,
    -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.052, 0.3748, 0.0152, 0.1957, 0.1433, -0.2944,
    0.3573, -0.0548, -0.1681, -0.0667,
];

const STD: [f32; 48] = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.499, 0.4818, 0.5013, 0.8158, 1.0344, 0.5894, 1.0901,
    0.6885, 0.6165, 0.8454, 0.4978, 0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093, 0.5709, 0.6065, 0.6415, 0.4944,
    0.5726, 1.2042, 0.5458, 1.6887, 0.3971, 1.06, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
];
