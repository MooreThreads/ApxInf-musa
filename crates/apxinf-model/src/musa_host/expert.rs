//! Shared attention and FFN weights of the released HOST experts.
use super::projection::{weight, Linear};
use apxinf_core::{Error, Result, Tensor};
use apxinf_loader::safetensors::CheckpointReader;
use apxinf_musa::{
    kernels::{attention, elementwise, modulation, norm},
    transfers, MusaContext,
};

#[path = "mot.rs"]
mod mot;
pub use mot::{ExpertCondition, MixtureOfTransformers};
#[path = "rope.rs"]
pub(super) mod rope;
pub use rope::{action_rotations, video_rotations};

const HEADS: usize = 24;
const HEAD_DIM: usize = 128;
const INNER: usize = HEADS * HEAD_DIM;
const EPS: f32 = 1e-6;

#[derive(Clone, Copy)]
pub enum Expert {
    Video,
    Action,
}

impl Expert {
    fn dimensions(self) -> (&'static str, usize, usize) {
        match self {
            Self::Video => ("video", 3072, 14336),
            Self::Action => ("action", 1024, 4096),
        }
    }

    fn prefix(self, layer: usize) -> Result<String> {
        if layer >= 30 {
            return Err(Error::Other(format!("invalid HOST layer {layer}")));
        }
        Ok(format!(
            "mot.mixtures.{}.blocks.{layer}",
            self.dimensions().0
        ))
    }
}

fn load_weight(
    ctx: &MusaContext,
    reader: &mut CheckpointReader,
    key: &str,
    dims: &[usize],
) -> Result<Tensor> {
    transfers::to_device(&weight(reader, key, dims)?, ctx.device_id())
}

struct AttentionWeights {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    norm_q: Tensor,
    norm_k: Tensor,
}

pub(crate) struct Qkv {
    q: Tensor,
    k: Tensor,
    v: Tensor,
}

impl Qkv {
    fn attend(&self, ctx: &MusaContext) -> Result<Tensor> {
        let rows = self.q.shape().dims()[0];
        let keys = self.k.shape().dims()[0];
        let q = self.q.reshape(vec![rows, HEADS, HEAD_DIM])?;
        let k = self.k.reshape(vec![keys, HEADS, HEAD_DIM])?;
        let v = self.v.reshape(vec![keys, HEADS, HEAD_DIM])?;
        attention::masked_sdpa_bf16(ctx, &q, &k, &v, 1, None, 1. / (HEAD_DIM as f32).sqrt())?
            .reshape(vec![rows, INNER])
    }
}

impl AttentionWeights {
    fn load(
        ctx: &MusaContext,
        reader: &mut CheckpointReader,
        prefix: &str,
        hidden: usize,
        context_width: usize,
    ) -> Result<Self> {
        let mut linear =
            |name: &str, i, o| Linear::load(ctx, reader, &format!("{prefix}.{name}"), i, o);
        Ok(Self {
            q: linear("q", hidden, INNER)?,
            k: linear("k", context_width, INNER)?,
            v: linear("v", context_width, INNER)?,
            o: linear("o", INNER, hidden)?,
            norm_q: load_weight(ctx, reader, &format!("{prefix}.norm_q.weight"), &[INNER])?,
            norm_k: load_weight(ctx, reader, &format!("{prefix}.norm_k.weight"), &[INNER])?,
        })
    }

    fn context_kv(&self, ctx: &MusaContext, context: &Tensor) -> Result<(Tensor, Tensor)> {
        Ok((
            norm::rms_bf16(ctx, &self.k.forward(ctx, context)?, &self.norm_k, EPS)?,
            self.v.forward(ctx, context)?,
        ))
    }
    fn project(
        &self,
        ctx: &MusaContext,
        x: &Tensor,
        context: &Tensor,
        rotations: Option<(&Tensor, &Tensor)>,
    ) -> Result<Qkv> {
        let q = norm::rms_bf16(ctx, &self.q.forward(ctx, x)?, &self.norm_q, EPS)?;
        let (k, v) = self.context_kv(ctx, context)?;
        let (q, k) = if let Some((qr, kr)) = rotations {
            (
                modulation::interleaved_rope_bf16(ctx, &q, qr, HEADS)?,
                modulation::interleaved_rope_bf16(ctx, &k, kr, HEADS)?,
            )
        } else {
            (q, k)
        };
        Ok(Qkv { q, k, v })
    }
}

pub struct ExpertSublayers {
    text: AttentionWeights,
    ffn_in: Linear,
    ffn_out: Linear,
    optimize_video_down: bool,
}

impl ExpertSublayers {
    pub(super) fn load(
        ctx: &MusaContext,
        reader: &mut CheckpointReader,
        expert: Expert,
        layer: usize,
        optimize: bool,
    ) -> Result<Self> {
        let prefix = expert.prefix(layer)?;
        let (_, hidden, ffn) = expert.dimensions();
        Ok(Self {
            text: AttentionWeights::load(
                ctx,
                reader,
                &format!("{prefix}.cross_attn"),
                hidden,
                hidden,
            )?,
            ffn_in: Linear::load(ctx, reader, &format!("{prefix}.ffn.0"), hidden, ffn)?,
            ffn_out: Linear::load(ctx, reader, &format!("{prefix}.ffn.2"), ffn, hidden)?,
            optimize_video_down: optimize && matches!(expert, Expert::Video),
        })
    }

    fn text_attention_kv(
        &self,
        ctx: &MusaContext,
        x: &Tensor,
        kv: &(Tensor, Tensor),
    ) -> Result<Tensor> {
        let qkv = Qkv {
            q: norm::rms_bf16(ctx, &self.text.q.forward(ctx, x)?, &self.text.norm_q, EPS)?,
            k: kv.0.clone(),
            v: kv.1.clone(),
        };
        self.text.o.forward(ctx, &qkv.attend(ctx)?)
    }

    pub fn feed_forward(&self, ctx: &MusaContext, x: &Tensor) -> Result<Tensor> {
        let hidden = self.ffn_in.forward_gelu(ctx, x)?;
        if self.optimize_video_down {
            let y =
                apxinf_musa::kernels::gemm::host_video_down(ctx, &hidden, &self.ffn_out.weight)?;
            elementwise::bias_bf16(ctx, &y, Some(&self.ffn_out.bias))
        } else {
            self.ffn_out.forward(ctx, &hidden)
        }
    }
}
