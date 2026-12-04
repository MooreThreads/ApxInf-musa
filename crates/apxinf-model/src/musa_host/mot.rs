//! Two-stage mixture of transformers from the released HOST model.
use super::{load_weight, AttentionWeights, Expert, ExpertSublayers, Linear, Qkv, EPS, HEADS};
use apxinf_core::{Result, Tensor};
use apxinf_loader::safetensors::CheckpointReader;
use apxinf_musa::{
    kernels::{elementwise, modulation, norm},
    transfers, MusaContext,
};
use half::bf16;

/// Device tensors for one expert and denoising step (batch size one).
pub struct ExpertCondition<'a> {
    /// FP32 [tokens,128], adjacent cosine/sine pairs.
    pub rotations: &'a Tensor,
    /// BF16 [tokens or 1,6,hidden].
    pub time: &'a Tensor,
    pub split: Option<usize>,
}

struct LayerNorm {
    weight: Tensor,
    bias: Tensor,
}

impl LayerNorm {
    fn load(
        ctx: &MusaContext,
        reader: &mut CheckpointReader,
        prefix: &str,
        width: usize,
    ) -> Result<Self> {
        Ok(Self {
            weight: load_weight(ctx, reader, &format!("{prefix}.weight"), &[width])?,
            bias: load_weight(ctx, reader, &format!("{prefix}.bias"), &[width])?,
        })
    }
    fn identity(ctx: &MusaContext, width: usize) -> Result<Self> {
        let vector = |value| {
            transfers::to_device(
                &Tensor::from_bf16(vec![width], &vec![bf16::from_f32(value); width])?,
                ctx.device_id(),
            )
        };
        Ok(Self {
            weight: vector(1.0)?,
            bias: vector(0.0)?,
        })
    }
    fn forward(&self, ctx: &MusaContext, x: &Tensor) -> Result<Tensor> {
        norm::layer_bf16(ctx, x, &self.weight, &self.bias, EPS)
    }
}

struct SelfAttention {
    qkv: Linear,
    o: Linear,
    norm_q: Tensor,
    norm_k: Tensor,
}
impl SelfAttention {
    fn load(
        ctx: &MusaContext,
        reader: &mut CheckpointReader,
        prefix: &str,
        width: usize,
    ) -> Result<Self> {
        let inner = HEADS * super::HEAD_DIM;
        Ok(Self {
            qkv: Linear::load_qkv(ctx, reader, prefix, width, inner)?,
            o: Linear::load(ctx, reader, &format!("{prefix}.o"), inner, width)?,
            norm_q: load_weight(ctx, reader, &format!("{prefix}.norm_q.weight"), &[inner])?,
            norm_k: load_weight(ctx, reader, &format!("{prefix}.norm_k.weight"), &[inner])?,
        })
    }
    fn project(&self, ctx: &MusaContext, x: &Tensor, rot: &Tensor) -> Result<Qkv> {
        let inner = HEADS * super::HEAD_DIM;
        let packed = self.qkv.forward(ctx, x)?;
        let (q, k, v) = elementwise::split_qkv_uneven_bf16(ctx, &packed, inner, inner, inner)?;
        let apply = |x: &Tensor, scale: &Tensor| {
            modulation::interleaved_rope_bf16(ctx, &norm::rms_bf16(ctx, x, scale, EPS)?, rot, HEADS)
        };
        Ok(Qkv {
            q: apply(&q, &self.norm_q)?,
            k: apply(&k, &self.norm_k)?,
            v,
        })
    }
}

struct Block {
    attention: SelfAttention,
    task: AttentionWeights,
    task_gate: Linear,
    norm_task: LayerNorm,
    norm_text: LayerNorm,
    base: Tensor,
    sublayers: ExpertSublayers,
}

impl Block {
    fn load(
        ctx: &MusaContext,
        reader: &mut CheckpointReader,
        expert: Expert,
        layer: usize,
        optimize: bool,
    ) -> Result<Self> {
        let (_, width, _) = expert.dimensions();
        let p = expert.prefix(layer)?;
        // The reference calls the decomposed self-attention Q/K/V/O projections
        // directly. Only task-video cross-attention invokes its headwise gate.
        Ok(Self {
            attention: SelfAttention::load(ctx, reader, &format!("{p}.self_attn"), width)?,
            task: AttentionWeights::load(
                ctx,
                reader,
                &format!("{p}.task_video_cross_attn"),
                width,
                3072,
            )?,
            task_gate: Linear::load(
                ctx,
                reader,
                &format!("{p}.task_video_cross_attn.gate_proj"),
                width,
                HEADS,
            )?,
            norm_task: LayerNorm::load(ctx, reader, &format!("{p}.norm_task_video"), width)?,
            norm_text: LayerNorm::load(ctx, reader, &format!("{p}.norm3"), width)?,
            base: load_weight(ctx, reader, &format!("{p}.modulation"), &[1, 6, width])?
                .reshape(vec![6, width])?,
            sublayers: ExpertSublayers::load(ctx, reader, expert, layer, optimize)?,
        })
    }

    fn project(
        &self,
        ctx: &MusaContext,
        x: &Tensor,
        cond: &ExpertCondition<'_>,
        norm: &LayerNorm,
    ) -> Result<Qkv> {
        let normalized = norm.forward(ctx, x)?;
        let x = modulation::token_modulation_split_bf16(
            ctx,
            &normalized,
            &self.base,
            cond.time,
            cond.split,
            0,
            None,
        )?;
        self.attention.project(ctx, &x, cond.rotations)
    }

    fn self_residual(
        &self,
        ctx: &MusaContext,
        x: &Tensor,
        mixed: &Tensor,
        time: &Tensor,
        split: Option<usize>,
    ) -> Result<Tensor> {
        let residual = self.attention.o.forward(ctx, mixed)?;
        modulation::token_modulation_split_bf16(ctx, &residual, &self.base, time, split, 2, Some(x))
    }

    fn task_residual(
        &self,
        ctx: &MusaContext,
        x: &Tensor,
        context: &Tensor,
        qr: &Tensor,
        kr: &Tensor,
    ) -> Result<Tensor> {
        let q = self.norm_task.forward(ctx, x)?;
        let qkv = self.task.project(ctx, &q, context, Some((qr, kr)))?;
        let out = qkv.attend(ctx)?;
        let gated =
            modulation::sigmoid_group_gate_bf16(ctx, &out, &self.task_gate.forward(ctx, &q)?)?;
        elementwise::add(ctx, x, &self.task.o.forward(ctx, &gated)?)
    }

    fn finish(
        &self,
        ctx: &MusaContext,
        x: &Tensor,
        cond: &ExpertCondition<'_>,
        norm: &LayerNorm,
        kv: &(Tensor, Tensor),
    ) -> Result<Tensor> {
        let text = self
            .sublayers
            .text_attention_kv(ctx, &self.norm_text.forward(ctx, x)?, kv)?;
        let x = elementwise::add(ctx, x, &text)?;
        let ffn_in = modulation::token_modulation_split_bf16(
            ctx,
            &norm.forward(ctx, &x)?,
            &self.base,
            cond.time,
            cond.split,
            3,
            None,
        )?;
        let ffn = self.sublayers.feed_forward(ctx, &ffn_in)?;
        modulation::token_modulation_split_bf16(
            ctx,
            &ffn,
            &self.base,
            cond.time,
            cond.split,
            5,
            Some(&x),
        )
    }
}

struct JointLayer {
    video: Block,
    action: Block,
}

pub struct MixtureOfTransformers {
    optimize: bool,
    layers: Vec<JointLayer>,
    video_norm: LayerNorm,
    action_norm: LayerNorm,
}

impl MixtureOfTransformers {
    pub(in crate::musa_host) fn load(
        ctx: &MusaContext,
        reader: &mut CheckpointReader,
        optimize: bool,
    ) -> Result<Self> {
        Self::load_layers(ctx, reader, 30, optimize)
    }

    fn load_layers(
        ctx: &MusaContext,
        reader: &mut CheckpointReader,
        count: usize,
        optimize: bool,
    ) -> Result<Self> {
        let mut layers = Vec::with_capacity(count);
        for layer in 0..count {
            layers.push(JointLayer {
                video: Block::load(ctx, reader, Expert::Video, layer, optimize)?,
                action: Block::load(ctx, reader, Expert::Action, layer, optimize)?,
            });
        }
        Ok(Self {
            optimize,
            layers,
            video_norm: LayerNorm::identity(ctx, 3072)?,
            action_norm: LayerNorm::identity(ctx, 1024)?,
        })
    }

    pub(crate) fn context_kv(
        &self,
        ctx: &MusaContext,
        context: &Tensor,
        expert: Expert,
    ) -> Result<Vec<(Tensor, Tensor)>> {
        self.layers
            .iter()
            .map(|layer| {
                let b = match expert {
                    Expert::Video => &layer.video,
                    Expert::Action => &layer.action,
                };
                b.sublayers.text.context_kv(ctx, context)
            })
            .collect()
    }

    fn time_span(
        time: &Tensor,
        rows: usize,
        width: usize,
        start: usize,
        count: usize,
        ctx: &MusaContext,
    ) -> Result<Tensor> {
        if time.numel() == 6 * width {
            return Ok(time.clone());
        }
        let flat = time.reshape(vec![rows, 6 * width])?;
        elementwise::contiguous_rows(ctx, &flat, start, count)?.reshape(vec![count, 6, width])
    }

    // Only the clean rows entering block zero are invariant across the progress solver.
    // Attention mixes in the changing progress row immediately afterwards.
    pub(crate) fn clean_progress_projection(
        &self,
        ctx: &MusaContext,
        clean: &Tensor,
        rotations: &Tensor,
        zero_time: &Tensor,
    ) -> Result<Qkv> {
        let block = &self.layers[0].video;
        let x = self.video_norm.forward(ctx, clean)?;
        let x = modulation::token_modulation_split_bf16(
            ctx,
            &x,
            &block.base,
            zero_time,
            None,
            0,
            None,
        )?;
        block.attention.project(ctx, &x, rotations)
    }

    pub(crate) fn run_progress(
        &self,
        ctx: &MusaContext,
        tokens: &Tensor,
        cond: &ExpertCondition<'_>,
        kv: &[(Tensor, Tensor)],
        clean: Option<&Qkv>,
    ) -> Result<Tensor> {
        let mut x = tokens.clone();
        for (i, (layer, kv)) in self.layers.iter().zip(kv).enumerate() {
            let b = &layer.video;
            let width = x.shape().dims()[1];
            let qkv = if let Some(c) = clean.filter(|_| i == 0) {
                let first = elementwise::contiguous_rows(ctx, &x, 0, 1)?;
                let first_time =
                    Self::time_span(cond.time, cond.time.shape().dims()[0], width, 0, 1, ctx)?;
                let rot = elementwise::contiguous_rows(ctx, cond.rotations, 0, 1)?;
                let qkv = b.project(
                    ctx,
                    &first,
                    &ExpertCondition {
                        time: &first_time,
                        split: None,
                        rotations: &rot,
                        ..*cond
                    },
                    &self.video_norm,
                )?;
                Qkv {
                    q: elementwise::concat_rows_bf16(ctx, &qkv.q, &c.q)?,
                    k: elementwise::concat_rows_bf16(ctx, &qkv.k, &c.k)?,
                    v: elementwise::concat_rows_bf16(ctx, &qkv.v, &c.v)?,
                }
            } else {
                b.project(ctx, &x, cond, &self.video_norm)?
            };
            if i + 1 == self.layers.len() {
                let qkv = Qkv {
                    q: elementwise::contiguous_rows(ctx, &qkv.q, 0, 1)?,
                    ..qkv
                };
                let time =
                    Self::time_span(cond.time, cond.time.shape().dims()[0], width, 0, 1, ctx)?;
                let row = elementwise::contiguous_rows(ctx, &x, 0, 1)?;
                let row = b.self_residual(ctx, &row, &qkv.attend(ctx)?, &time, None)?;
                return b.finish(
                    ctx,
                    &row,
                    &ExpertCondition {
                        time: &time,
                        split: None,
                        ..*cond
                    },
                    &self.video_norm,
                    kv,
                );
            }
            let mixed = qkv.attend(ctx)?;
            x = b.self_residual(ctx, &x, &mixed, cond.time, cond.split)?;
            x = b.finish(ctx, &x, cond, &self.video_norm, kv)?;
        }
        Ok(x)
    }

    pub(crate) fn joint_with_first_frame(
        &self,
        ctx: &MusaContext,
        video: &Tensor,
        action: &Tensor,
        vc: &ExpertCondition<'_>,
        ac: &ExpertCondition<'_>,
        prefix_rows: usize,
        frame_rows: usize,
        kv: (&[(Tensor, Tensor)], &[(Tensor, Tensor)]),
    ) -> Result<(Tensor, Tensor)> {
        let video_rows = video.shape().dims()[0];
        let total = video_rows + action.shape().dims()[0];
        // With no noisy group, every visible KV set is a contiguous prefix.
        let groups =
            crate::musa_host::mask::inference_prefixes(prefix_rows, frame_rows, video_rows, total);
        self.joint_with(ctx, video, action, vc, ac, prefix_rows, kv, |qkv| {
            if self.optimize {
                return apxinf_musa::kernels::attention::prefix_sdpa_bf16(
                    ctx,
                    &qkv.q,
                    &qkv.k,
                    &qkv.v,
                    &groups,
                    HEADS,
                    super::HEAD_DIM,
                    1. / (super::HEAD_DIM as f32).sqrt(),
                );
            }
            let mut start = 0;
            let mut parts: Option<Tensor> = None;
            for (end, keys) in groups {
                if end == start {
                    continue;
                }
                let range = Qkv {
                    q: elementwise::contiguous_rows(ctx, &qkv.q, start, end - start)?,
                    k: elementwise::contiguous_rows(ctx, &qkv.k, 0, keys)?,
                    v: elementwise::contiguous_rows(ctx, &qkv.v, 0, keys)?,
                };
                let out = range.attend(ctx)?;
                parts = Some(match parts {
                    Some(previous) => elementwise::concat_rows_bf16(ctx, &previous, &out)?,
                    None => out,
                });
                start = end;
            }
            Ok(parts.expect("the progress row is always present"))
        })
    }

    fn joint_with(
        &self,
        ctx: &MusaContext,
        video: &Tensor,
        action: &Tensor,
        vc: &ExpertCondition<'_>,
        ac: &ExpertCondition<'_>,
        prefix_rows: usize,
        kv: (&[(Tensor, Tensor)], &[(Tensor, Tensor)]),
        attend: impl Fn(&Qkv) -> Result<Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let concat = |a: &Tensor, b: &Tensor| elementwise::concat_rows_bf16(ctx, a, b);
        let slice = |x: &Tensor, start, count| elementwise::contiguous_rows(ctx, x, start, count);
        let num_video = video.shape().dims().first().copied().unwrap_or_default();
        let num_action = action.shape().dims().first().copied().unwrap_or_default();
        let task_rotations = if prefix_rows > 0 {
            Some(slice(vc.rotations, 0, prefix_rows)?)
        } else {
            None
        };
        let (mut v, mut a) = (video.clone(), action.clone());
        for ((layer, vk), ak) in self.layers.iter().zip(kv.0).zip(kv.1) {
            let vq = layer.video.project(ctx, &v, vc, &self.video_norm)?;
            let aq = layer.action.project(ctx, &a, ac, &self.action_norm)?;
            let mixed = attend(&Qkv {
                q: concat(&vq.q, &aq.q)?,
                k: concat(&vq.k, &aq.k)?,
                v: concat(&vq.v, &aq.v)?,
            })?;
            v = layer.video.self_residual(
                ctx,
                &v,
                &slice(&mixed, 0, num_video)?,
                vc.time,
                vc.split,
            )?;
            a = layer.action.self_residual(
                ctx,
                &a,
                &slice(&mixed, num_video, num_action)?,
                ac.time,
                ac.split,
            )?;
            if let Some(kr) = &task_rotations {
                // Video takes the prefix after self-attention, before text and MLP.
                v = layer.video.task_residual(
                    ctx,
                    &v,
                    &slice(&v, 0, prefix_rows)?,
                    vc.rotations,
                    kr,
                )?;
            }
            v = layer.video.finish(ctx, &v, vc, &self.video_norm, vk)?;
            if let Some(kr) = &task_rotations {
                // Action conditions on this layer's *updated* video prefix.
                a = layer.action.task_residual(
                    ctx,
                    &a,
                    &slice(&v, 0, prefix_rows)?,
                    ac.rotations,
                    kr,
                )?;
            }
            a = layer.action.finish(ctx, &a, ac, &self.action_norm, ak)?;
        }
        Ok((v, a))
    }
}
