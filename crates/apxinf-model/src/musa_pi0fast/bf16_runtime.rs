//! Fixed-shape native-BF16 π0-FAST inference runtime on MUSA.
//!
//! Execution is two explicit phases:
//!
//! 1. **Prefix**: the SigLIP tower + projector produce image embeddings, the
//!    prompt token ids are looked up and scaled, the two are concatenated, and
//!    the Gemma stack runs once with bidirectional attention. Each layer's
//!    K/V is parked in a cache sized for the prefix plus every decoding step.
//! 2. **Decode**: the LM head argmaxes the last position, the winning token is
//!    written to a device buffer, and it is fed straight back into the tied
//!    embedding lookup through the persistent cache. The token never leaves the
//!    device inside the loop.
//!
//! The runtime returns the raw action tokens. FAST detokenization (BPE + DCT)
//! is action postprocessing and belongs to the Python policy layer.

use std::sync::{Arc, Mutex};

use super::backend::{ops, Context, DeviceBuffer as MusaBuffer, RuntimeBackend};
use apxinf_core::{DType, Error, Result, Shape, Tensor};
use ops::ExecutionSession;

use super::{
    language_layer_bf16, language_layer_cached_decode_bf16, vision_layer_bf16,
    vision_patch_embed_f32_bf16, Pi0FastConfig, StaticBf16Pi0FastWeights,
};

fn add_optional_bias(ctx: &Context, input: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    let Some(bias) = bias else {
        return Ok(input.clone());
    };
    let mut output = ctx.allocate_output(input.shape().clone(), input.dtype())?;
    let mut args =
        ops::PointwiseArgs::new(ops::PointwiseSemantic::BiasActivation, input, &mut output);
    args.bias = Some(bias);
    args.activation = ops::PointwiseActivation::None;
    ops::pointwise(ctx, args)?;
    Ok(output)
}

/// Token lookup and `sqrt(width)` scaling in one step.
///
/// This backend's embedding lookup folds the prompt's scale in, exactly as it
/// does for PI0.5: the multiplicative factor is `bf16(sqrt(width))`, which is
/// the value the reference computes too (the normalizer is a tensor in the
/// embedding dtype). LeRobot scales language and generated action-token
/// embeddings but leaves image embeddings alone, so the factor belongs to the
/// caller's token stream and image rows never pass through here.
fn embedding_lookup(
    ctx: &Context,
    table: &Tensor,
    ids: &MusaBuffer,
    tokens: usize,
) -> Result<Tensor> {
    let dims = table.shape().dims();
    if dims.len() != 2 {
        return Err(Error::Other(
            "PI0-FAST embedding table must be rank 2".into(),
        ));
    }
    let mut output = ctx.allocate_output(Shape::new(vec![tokens, dims[1]]), table.dtype())?;
    let mut args = ops::GatherArgs::new(ops::GatherSemantic::EmbeddingLookup, table, &mut output);
    args.ids = Some(ids);
    ops::gather(ctx, args)?;
    Ok(output)
}

/// Alias the last row of a `[rows, cols]` BF16 matrix.
///
/// The decode loop feeds the prefix's final hidden row to the LM head. The CUDA
/// runtime gathers it into a new row; here the row is the tail of an arena
/// allocation, so a bounds-checked view is the same tensor with no copy.
fn last_row(hidden: &Tensor) -> Result<Tensor> {
    let dims = hidden.shape().dims();
    let [rows, cols] = dims else {
        return Err(Error::Other("PI0-FAST prefix hidden must be 2-D".into()));
    };
    if *rows == 0 {
        return Err(Error::Other("PI0-FAST prefix hidden is empty".into()));
    }
    let row_bytes = cols * DType::BF16.size_in_bytes();
    let offset = (rows - 1) * row_bytes;
    let buffer = MusaBuffer::from_tensor(hidden).map_err(Error::Other)?;
    buffer
        .view(offset, row_bytes)
        .and_then(|row| row.as_tensor(Shape::new(vec![1, *cols]), DType::BF16))
        .map_err(Error::Other)
}

/// Conservative arena reservation for one `infer` traversal.
///
/// [`ExecutionSession`] is a bump arena: every buffer `allocate_output` hands
/// out during a call stays live until the scope ends, so the capacity has to
/// cover the *sum* of the call's intermediates rather than their peak. The
/// estimate follows `infer_arena` op by op and is deliberately generous; an
/// under-estimate surfaces as a workspace-exhausted error naming the exact
/// requirement.
fn arena_bytes(config: &Pi0FastConfig, token_count: usize) -> usize {
    const BF16: usize = 2;
    const F32: usize = 4;
    const ALIGN: usize = 256;

    let patches = config.patch_tokens();
    let vw = config.vision_width;
    let vmlp = config.vision_mlp_dim;
    let lw = config.language.width;
    let lmlp = config.language.mlp_dim;
    let prefix = patches + token_count;
    let cache_rows = prefix + config.max_action_tokens;
    let kv_cols = config.language.num_kv_heads * config.language.head_dim;

    let mut total = 0usize;
    let mut add = |bytes: usize| total += bytes + ALIGN;

    // FP32 SigLIP patch embedding: projection, bias+position, BF16 output.
    add(patches * vw * F32);
    add(patches * vw * F32);
    add(patches * vw * BF16);

    for _ in 0..config.vision_depth {
        add(patches * vw * BF16);
        add(patches * 3 * vw * BF16);
        add(patches * 3 * vw * BF16);
        add(patches * vw * BF16);
        add(patches * vw * BF16);
        add(patches * vw * BF16);
        add(patches * vw * BF16);
        add(patches * vmlp * BF16);
        add(patches * vmlp * BF16);
        add(patches * vw * BF16);
        add(patches * vw * BF16);
    }
    add(patches * vw * BF16);
    add(patches * vw * BF16);
    add(patches * lw * BF16);
    add(patches * lw * BF16);

    add(token_count * lw * BF16);
    add(prefix * lw * BF16);
    for _ in 0..config.language.depth {
        add(prefix * lw * BF16);
        add(prefix * 3 * lw * BF16);
        add(prefix * 2 * lw * BF16);
        add(prefix * lw * BF16);
        add(prefix * lw * BF16);
        add(prefix * lw * BF16);
        add(prefix * lw * BF16);
        add(prefix * 2 * lmlp * BF16);
        add(prefix * lmlp * BF16);
        add(prefix * lw * BF16);
        add(prefix * lw * BF16);
    }
    // Prefix KV cache copy (the cache itself is a separate allocation).
    add(2 * config.language.depth * cache_rows * kv_cols * BF16);

    // Autoregressive steps: one token through every layer, plus lm_head logits.
    let per_step = config.language.depth * 7 * lw * BF16 + config.language.depth * 3 * lmlp * BF16;
    add(config.max_action_tokens * (per_step + config.action_head_width() * BF16));

    total + (total / 4)
}

pub struct Pi0FastBf16Runtime {
    backend: Arc<RuntimeBackend>,
    config: Arc<Pi0FastConfig>,
    weights: Arc<StaticBf16Pi0FastWeights>,
    /// Maps the pruned LM-head columns back to global token ids; see
    /// [`super::action_head_remap`].
    lm_head_remap: Tensor,
    /// Persistent arena for the per-call intermediates. Without it every
    /// intermediate is a raw allocation pair.
    arena: Mutex<Option<ArenaState>>,
}

struct ArenaState {
    token_count: usize,
    session: ExecutionSession,
}

impl Pi0FastBf16Runtime {
    pub fn new(
        backend: Arc<RuntimeBackend>,
        config: Arc<Pi0FastConfig>,
        weights: Arc<StaticBf16Pi0FastWeights>,
    ) -> Result<Self> {
        config.validate()?;
        if weights.vision_layers.len() != config.vision_depth
            || weights.language_layers.len() != config.language.depth
        {
            return Err(Error::Other(
                "π0-FAST BF16 device weight depth mismatch".into(),
            ));
        }
        let lm_head_remap = super::action_head_remap(&config, &backend)?;
        Ok(Self {
            backend,
            config,
            weights,
            lm_head_remap,
            arena: Mutex::new(None),
        })
    }

    fn ctx(&self) -> &Context {
        self.backend.as_ref()
    }

    /// Run `operation` inside the persistent arena. A prompt-length change
    /// replaces the session so shape-specific prepared executions stay bounded.
    fn with_arena<T>(
        &self,
        token_count: usize,
        operation: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        let capacity = arena_bytes(&self.config, token_count);
        let mut arena = self
            .arena
            .lock()
            .map_err(|_| Error::Other("π0-FAST arena mutex is poisoned".into()))?;
        if arena
            .as_ref()
            .is_none_or(|state| {
                state.token_count != token_count || state.session.workspace().capacity() < capacity
            })
        {
            *arena = Some(ArenaState {
                token_count,
                session: ExecutionSession::with_capacity(capacity, self.ctx().device_id())?,
            });
        }
        let state = arena.as_ref().expect("arena is populated above");
        ops::prepare_with_session(&state.session, operation)
    }

    /// Bytes of the arena the last call used.
    pub fn arena_used_bytes(&self) -> usize {
        self.arena
            .lock()
            .ok()
            .and_then(|arena| {
                arena
                    .as_ref()
                    .map(|state| state.session.workspace().used())
            })
            .unwrap_or(0)
    }

    /// Longest token sequence the decode loop can address: the whole prompt
    /// (conversation prefix + BOS) plus every action token.
    pub fn max_sequence(&self, token_count: usize) -> usize {
        self.config.patch_tokens() + token_count + self.config.max_action_tokens
    }

    /// Run the vision tower and projector, returning `[views*patches, hidden]`.
    ///
    /// `patches` is the FP32 patch-major tensor PaliGemma's SigLIP tower
    /// consumes; the BF16 encoder input is produced inside the patch embedding.
    fn embed_images(&self, patches: &Tensor) -> Result<Tensor> {
        let config = &self.config;
        let weights = &self.weights;
        let patches_per_view = config.patches_per_view();
        let mut hidden = vision_patch_embed_f32_bf16(
            self.ctx(),
            &weights.patch_embedding,
            patches,
            patches_per_view,
        )?;
        for layer in &weights.vision_layers {
            hidden = vision_layer_bf16(
                self.ctx(),
                layer,
                &hidden,
                patches_per_view,
                config.vision_heads,
                config.vision_head_dim,
                config.layer_norm_eps,
            )?;
        }
        let mut normalized = self
            .ctx()
            .allocate_output(hidden.shape().clone(), hidden.dtype())?;
        ops::layer_norm(
            self.ctx(),
            ops::LayerNormArgs::new(
                &hidden,
                &weights.vision_post_norm.weight,
                &weights.vision_post_norm.bias,
                &mut normalized,
                config.layer_norm_eps,
            ),
        )?;
        let projected = super::bf16_executor::plain_gemm(
            self.ctx(),
            &normalized,
            &weights.multimodal_projector.weight,
        )?;
        add_optional_bias(
            self.ctx(),
            &projected,
            weights.multimodal_projector.bias.as_ref(),
        )
    }

    /// Full observation-to-token inference. `token_count` is the prompt length,
    /// which already includes the BOS token the reference appends.
    pub fn infer(
        &self,
        patches: &Tensor,
        token_ids: &MusaBuffer,
        token_count: usize,
        stop_token: Option<u32>,
    ) -> Result<Vec<u32>> {
        self.with_arena(token_count, || {
            self.infer_arena(patches, token_ids, token_count, stop_token)
        })
    }

    /// One full traversal. The caller has already bound the arena.
    fn infer_arena(
        &self,
        patches: &Tensor,
        token_ids: &MusaBuffer,
        token_count: usize,
        stop_token: Option<u32>,
    ) -> Result<Vec<u32>> {
        let config = &self.config;
        if token_count == 0 || token_count > config.max_token_len + 1 {
            return Err(Error::Other(format!(
                "pi0fast prompt token count must be in 1..={}, got {token_count}",
                config.max_token_len + 1
            )));
        }
        let max_sequence = self.max_sequence(token_count);

        let image = self.embed_images(patches)?;
        let language = self.embed_tokens(token_ids, token_count)?;
        let prefix = ops::concat_rows(self.ctx(), &image, &language)?;

        let (hidden, keys, values) = self.decode_prefix(prefix, max_sequence)?;
        let prefix_len = token_count + config.patch_tokens();

        let step_bytes = std::mem::size_of::<u32>();
        let tokens = MusaBuffer::alloc(
            config.max_action_tokens * step_bytes,
            self.ctx().device_id(),
        )
        .map_err(Error::Other)?;
        // The LM head and every decode step run inside the decode scope so the
        // dispatcher may pick the assembly decode tiles for registered weights.
        let _decode_scope = ops::decode_scope();
        let mut logits = self.lm_head(&hidden)?;

        // One generated token per step: argmax on device, feed the id straight
        // back into the tied embedding lookup, and only read the ids back once
        // the loop ends. `stop_token` (the `|` terminator) ends the stream one
        // step after it is emitted; the detokenizer truncates there regardless,
        // so the decoded chunk is unchanged and the remaining steps are skipped.
        let mut produced = config.max_action_tokens;
        for step in 0..config.max_action_tokens {
            let slot = tokens
                .view(step * step_bytes, step_bytes)
                .map_err(Error::Other)?;
            let mut slot_tensor = slot
                .as_tensor(Shape::new(vec![1]), DType::I32)
                .map_err(Error::Other)?;
            ops::argmax(
                self.ctx(),
                &logits,
                Some(&self.lm_head_remap),
                &mut slot_tensor,
            )?;
            if let Some(stop) = stop_token {
                // The argmax launch is asynchronous; a host read has to wait
                // for it before the slot's bytes mean anything.
                self.ctx().synchronize()?;
                let mut raw = [0u8; 4];
                slot.copy_to_host(&mut raw).map_err(Error::Other)?;
                if u32::from_ne_bytes(raw) == stop {
                    produced = step + 1;
                    break;
                }
            }
            if step + 1 == config.max_action_tokens {
                break;
            }
            let mut step_hidden = self.embed_tokens(&slot, 1)?;
            for (index, layer) in self.weights.language_layers.iter().enumerate() {
                step_hidden = language_layer_cached_decode_bf16(
                    self.ctx(),
                    config.language,
                    layer,
                    &step_hidden,
                    &keys[index],
                    &values[index],
                    prefix_len + step,
                    config.rms_norm_eps,
                    config.rope_theta,
                )?;
            }
            logits = self.lm_head(&step_hidden)?;
        }

        self.ctx().synchronize()?;
        let mut bytes = vec![0u8; produced * step_bytes];
        tokens.copy_to_host(&mut bytes).map_err(Error::Other)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|chunk| u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect())
    }

    fn decode_prefix(
        &self,
        prefix: Tensor,
        max_sequence: usize,
    ) -> Result<(Tensor, Vec<Tensor>, Vec<Tensor>)> {
        let config = &self.config;
        let weights = &self.weights;
        let mut hidden = prefix;
        let mut keys = Vec::with_capacity(weights.language_layers.len());
        let mut values = Vec::with_capacity(weights.language_layers.len());
        for layer in &weights.language_layers {
            let output = language_layer_bf16(
                self.ctx(),
                config.language,
                layer,
                &hidden,
                true,
                0,
                config.rms_norm_eps,
                config.rope_theta,
            )?;
            hidden = output.hidden;
            keys.push(ops::reserve_prefix(
                self.ctx(),
                &output.key,
                max_sequence,
            )?);
            values.push(ops::reserve_prefix(
                self.ctx(),
                &output.value,
                max_sequence,
            )?);
        }
        let last = last_row(&hidden)?;
        Ok((last, keys, values))
    }

    fn lm_head(&self, hidden: &Tensor) -> Result<Tensor> {
        let mut normalized = self
            .ctx()
            .allocate_output(hidden.shape().clone(), hidden.dtype())?;
        ops::rms_norm(
            self.ctx(),
            ops::RmsNormArgs::new(
                hidden,
                &self.weights.language_final_norm_scale,
                &mut normalized,
                self.config.rms_norm_eps,
            ),
        )?;
        super::bf16_executor::decode_projection(
            self.ctx(),
            &normalized,
            &self.weights.lm_head.weight,
        )
    }

    fn embed_tokens(&self, ids: &MusaBuffer, token_count: usize) -> Result<Tensor> {
        embedding_lookup(self.ctx(), &self.weights.token_embedding, ids, token_count)
    }
}
