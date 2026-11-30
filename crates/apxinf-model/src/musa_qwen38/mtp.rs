use std::collections::VecDeque;

use super::{
    config::{HIDDEN, RMS_EPS},
    model::{
        attention::{AttentionBlock, KvState},
        mlp::Qwen38MlpBf16,
    },
    runner::EagerRunner,
};
use crate::llm_trait::{GeneratedToken, TokenSequence};
use apxinf_core::{DType, Error, Result, Shape, Tensor};
use apxinf_musa::{
    kernels::{elementwise, embedding, qwen38},
    native_attention::NativeAttention,
    MusaBuffer, MusaContext,
};

pub(super) struct Draft {
    pub(super) depth: usize,
    pub(super) selected: Tensor,
    pub(super) fc: Tensor,
    pub(super) embedding_norm: Tensor,
    pub(super) hidden_norm: Tensor,
    pub(super) output_norm: Tensor,
    pub(super) attention: AttentionBlock,
    pub(super) mlp: Qwen38MlpBf16,
    pub(super) cache: KvState,
    pub(super) pending_hidden: Option<Tensor>,
    pub(super) accepted_tokens: Vec<u32>,
}

pub(super) const MAX_DEPTH: usize = 16;

pub(super) fn rows(tensor: &Tensor, start: usize, count: usize, width: usize) -> Result<Tensor> {
    let row_bytes = width * tensor.dtype().size_in_bytes();
    MusaBuffer::from_tensor(tensor)
        .map_err(Error::Other)?
        .view(start * row_bytes, count * row_bytes)
        .map_err(Error::Other)?
        .as_tensor(Shape::new(vec![count, width]), tensor.dtype())
        .map_err(Error::Other)
}

pub(super) fn normalize(ctx: &MusaContext, input: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let mut output = ctx.allocate_output(input.shape().clone(), DType::BF16)?;
    qwen38::offset_rms_bf16(ctx, input, weight, &mut output, RMS_EPS)?;
    Ok(output)
}

impl Draft {
    pub(super) fn append(
        &mut self,
        ctx: &MusaContext,
        provider: &NativeAttention,
        embedding: &Tensor,
        tokens: &[u32],
        target_hidden: &Tensor,
    ) -> Result<Tensor> {
        let embedded = embedding::lookup_unscaled_bf16(ctx, embedding, tokens)?;
        let embedded = normalize(ctx, &embedded, &self.embedding_norm)?;
        let hidden = normalize(ctx, target_hidden, &self.hidden_norm)?;
        let combined = elementwise::concat_columns_bf16(ctx, &[&embedded, &hidden])?;
        let projected = super::model::gemm(ctx, &combined, &self.fc, vec![tokens.len(), HIDDEN])?;
        self.attention.forward_positioned(
            ctx, &projected, &mut self.cache, Some(provider), true, None,
        )
    }

    pub(super) fn predict(&self, ctx: &MusaContext, mixed: &Tensor) -> Result<Tensor> {
        let output = self.mlp.forward(ctx, mixed)?;
        normalize(ctx, &output, &self.output_norm)
    }

    pub(super) fn reset(&mut self) {
        self.cache.reset();
        self.pending_hidden = None;
        self.accepted_tokens.clear();
    }
}

pub(super) struct MtpSequence<'runner> {
    runner: &'runner mut EagerRunner,
    first: Option<Tensor>,
    previous: Option<u32>,
    ready: VecDeque<u32>,
    drafted: usize,
    accepted: usize,
    partial: usize,
}

impl<'runner> MtpSequence<'runner> {
    pub(super) fn new(runner: &'runner mut EagerRunner, first: Tensor) -> Self {
        Self {
            runner,
            first: Some(first),
            previous: None,
            ready: VecDeque::new(),
            drafted: 0,
            accepted: 0,
            partial: 0,
        }
    }
}

impl TokenSequence for MtpSequence<'_> {
    fn next(&mut self, remaining: usize) -> Result<GeneratedToken> {
        let token_id = if let Some(logits) = self.first.take() {
            self.runner.select_greedy(&logits)?
        } else if let Some(token) = self.ready.pop_front() {
            token
        } else {
            let previous = self.previous.expect("previous generated token");
            if remaining > 1 {
                let depth = self.runner.mtp_depth().min(remaining - 1);
                let verified = self.runner.verify_mtp(previous, depth)?;
                let accepted = verified.len() - 1;
                self.drafted += depth;
                self.accepted += accepted;
                self.partial += usize::from(accepted > 0 && accepted < depth);
                self.ready = verified.into();
                self.ready.pop_front().expect("verified MTP round")
            } else {
                self.runner.forward_greedy(previous, self.runner.position())?
            }
        };
        self.previous = Some(token_id);
        Ok(GeneratedToken { token_id, logprob: None })
    }

    fn finish(self: Box<Self>, published: usize) -> Result<()> {
        if self.drafted != 0 {
            eprintln!(
                "Qwen3.8 MTP: published={published} drafted={} accepted={} partial={}",
                self.drafted, self.accepted, self.partial,
            );
        }
        if !self.ready.is_empty() {
            self.runner.reset()?;
        }
        Ok(())
    }
}
