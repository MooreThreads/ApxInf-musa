//! Fixed-shape native-BF16 π0-FAST inference runtime on MUSA.
//!
//! Execution is two explicit phases, and each one is a unit a plan can run on
//! its own -- eagerly, or recorded and replayed:
//!
//! 1. **Prefix** ([`Pi0FastBf16Runtime::prefix`]): the SigLIP tower + projector
//!    produce image embeddings, the prompt token ids are looked up and scaled,
//!    the two are concatenated, and the Gemma stack runs once with
//!    bidirectional attention. Each layer's K/V is parked in a cache sized for
//!    the prefix plus every decoding step. The LM head then argmaxes the last
//!    position into a device slot.
//! 2. **Decode** ([`Pi0FastBf16Runtime::decode_step`]): the token in the slot
//!    is fed straight into the tied embedding lookup through the persistent
//!    cache, one layer after another, and the LM head argmaxes the next token
//!    back into the same slot.
//!
//! The ids stay on the device throughout. Appending a token to the output and
//! advancing the step counter happen on the device too
//! ([`DecodeOutput`]), so the only host round trip is the caller's decision of
//! when to stop: it reads one id per step when it has a `stop_token`, and
//! nothing at all when it has none. A step takes its position either from the
//! host or, when the step is a recorded graph, from the device counter
//! ([`DecodePosition`]).
//!
//! The runtime returns the raw action tokens. FAST detokenization (BPE + DCT)
//! is action postprocessing and belongs to the Python policy layer.

use std::sync::Arc;

use super::backend::{ops, Context, DeviceBuffer as MusaBuffer, RuntimeBackend};
use apxinf_core::{DType, Error, Result, Shape, Tensor};

use super::bf16_executor::DecodePosition;
use super::{
    language_layer_bf16, language_layer_cached_decode_bf16, vision_layer_bf16, Pi0FastConfig,
    StaticBf16Pi0FastWeights,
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

/// Token lookup for ids this runtime generated itself.
///
/// The decode loop's input is the previous step's argmax output, already
/// remapped into the table's rows, so the lookup's host-side range check is
/// redundant; skipping it keeps the per-token path free of an extra
/// device-to-host round trip.
fn embedding_lookup_generated(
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
    apxinf_musa::kernels::embedding::lookup_bf16_into_trusted(
        ctx, table, ids, &mut output, tokens,
    )?;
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

/// Device words the decode loop reads and writes in place.
pub(super) struct DecodeOutput {
    /// The last token sampled, which the next step embeds. I32 `[1]`.
    pub slot: Tensor,
    /// Every generated id in order. I32 `[max_action_tokens]`.
    pub tokens: Tensor,
    /// How many ids `tokens` holds. I32 `[1]`.
    pub step: Tensor,
    /// Valid rows of every KV cache for the step being run. I32 `[1]`.
    pub kv_len: Tensor,
}

/// What the decode steps read from the prefix: one KV cache per layer.
pub(super) struct DecodeState {
    keys: Vec<Tensor>,
    values: Vec<Tensor>,
    /// Rows of every cache the prefix filled; the first decode step writes
    /// the row after them.
    pub(super) prefix_len: usize,
}

/// Arena reservation for one `infer` traversal: `(peak, sum)`.
///
/// The session's default allocator is a size-segregated pool: a buffer that is
/// dropped between ops is reused by the next one, so the reservation only has
/// to cover the **peak** live set, not everything the traversal ever allocates.
/// Layer loops are therefore counted once and the decode loop is counted for a
/// single step. `APXINF_MUSA_WORKSPACE_POOL=0` selects the monotonic bump
/// allocator, whose `used()` really is the sum of every intermediate; the
/// second figure is that bound, and `with_arena` picks by the active allocator.
pub(super) fn arena_bytes(config: &Pi0FastConfig, token_count: usize) -> (usize, usize) {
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

    let byte_block = |bytes: usize| bytes + ALIGN;

    // FP32 SigLIP patch embedding: projection and position-add, then BF16 out.
    let embed = byte_block(patches * vw * F32)
        + byte_block(patches * vw * F32)
        + byte_block(patches * vw * BF16);
    // One vision block: the eleven buffers a layer hands out.
    let vision_layer = 9 * byte_block(patches * vw * BF16) + 2 * byte_block(patches * vmlp * BF16);
    // Projector tail; the image rows survive into the language phase.
    let vision_tail = 2 * byte_block(patches * vw * BF16) + 2 * byte_block(patches * lw * BF16);
    // One language block: twelve width buffers, three MLP buffers.
    let language_layer =
        12 * byte_block(prefix * lw * BF16) + 3 * byte_block(prefix * lmlp * BF16);
    let language_input = byte_block(token_count * lw * BF16) + byte_block(prefix * lw * BF16);
    let cache = byte_block(2 * config.language.depth * cache_rows * kv_cols * BF16);
    // One decode step: a layer's buffers, the step hidden, and its logits row.
    let decode_step = byte_block(7 * lw * BF16)
        + byte_block(3 * lmlp * BF16)
        + byte_block(config.action_head_width() * BF16);

    let prefix_peak = embed + vision_layer + vision_tail + language_input + language_layer + cache;
    let decode_peak = cache + decode_step;
    let peak = prefix_peak.max(decode_peak);
    let sum = prefix_peak + decode_step * config.max_action_tokens;
    // A quarter margin absorbs the rounding the block sums above approximate.
    (peak + peak / 4, sum + sum / 4)
}

/// Reservation to hand the session for one traversal at `token_count`.
///
/// The pooled allocator reuses dropped slices, so the peak live set is enough;
/// the monotonic bump allocator never reuses, so it needs the full sum.
pub(super) fn arena_capacity(config: &Pi0FastConfig, token_count: usize) -> usize {
    let (peak, sum) = arena_bytes(config, token_count);
    if apxinf_musa::workspace_pool_enabled() {
        peak
    } else {
        sum
    }
}

pub struct Pi0FastBf16Runtime {
    backend: Arc<RuntimeBackend>,
    config: Arc<Pi0FastConfig>,
    weights: Arc<StaticBf16Pi0FastWeights>,
    /// Maps the pruned LM-head columns back to global token ids; see
    /// [`super::action_head_remap`].
    lm_head_remap: Tensor,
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
        })
    }

    pub(super) fn ctx(&self) -> &Context {
        self.backend.as_ref()
    }

    pub(super) fn backend(&self) -> &Arc<RuntimeBackend> {
        &self.backend
    }

    pub(super) fn config(&self) -> &Pi0FastConfig {
        &self.config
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
        let mut hidden = super::bf16_executor::vision_patch_embed_f32_bf16(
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

    /// Run the observation through the prefix and sample the first action
    /// token into `output`.
    ///
    /// `token_count` is the prompt length, which already includes the BOS token
    /// the reference appends. What comes back is the per-layer KV caches the
    /// decode steps read. They are arena allocations: a caller that records
    /// this call has to keep them alive until it has recorded the steps too.
    pub(super) fn prefix(
        &self,
        patches: &Tensor,
        token_ids: &MusaBuffer,
        token_count: usize,
        output: &DecodeOutput,
    ) -> Result<DecodeState> {
        let config = &self.config;
        if token_count == 0 || token_count > config.max_token_len {
            return Err(Error::Other(format!(
                "pi0fast prompt token count must be in 1..={}, got {token_count}",
                config.max_token_len
            )));
        }
        if output.tokens.numel() != config.max_action_tokens {
            return Err(Error::Other(format!(
                "pi0fast token output holds {} ids but {} are required",
                output.tokens.numel(),
                config.max_action_tokens
            )));
        }
        let max_sequence = self.max_sequence(token_count);

        let image = self.embed_images(patches)?;
        let language = self.embed_tokens(token_ids, token_count)?;
        let prefix = ops::concat_rows(self.ctx(), &image, &language)?;

        let (hidden, keys, values) = self.decode_prefix(prefix, max_sequence)?;
        let state = DecodeState {
            keys,
            values,
            prefix_len: token_count + config.patch_tokens(),
        };

        // The LM head and every decode step run inside the decode scope so the
        // dispatcher may pick the assembly decode tiles for registered weights.
        let _decode_scope = ops::decode_scope();
        let logits = self.lm_head(&hidden)?;
        self.sample(&logits, output)?;
        // The stream starts here whatever the device counters held from the
        // last call.
        apxinf_musa::kernels::sampling::set_i32_pair(
            self.ctx(),
            &output.step,
            -1,
            &output.kv_len,
            0,
        )?;
        self.publish(output, state.prefix_len)?;
        Ok(state)
    }

    /// One decode step: embed the token in `output.slot`, run the language
    /// stack against the prefix's caches, and sample the next token back into
    /// `output.slot`.
    pub(super) fn decode_step(
        &self,
        state: &DecodeState,
        position: &DecodePosition,
        output: &DecodeOutput,
    ) -> Result<()> {
        let config = &self.config;
        let _decode_scope = ops::decode_scope();
        let slot = MusaBuffer::from_tensor(&output.slot).map_err(Error::Other)?;
        let mut step_hidden =
            embedding_lookup_generated(self.ctx(), &self.weights.token_embedding, &slot, 1)?;
        for (index, layer) in self.weights.language_layers.iter().enumerate() {
            step_hidden = language_layer_cached_decode_bf16(
                self.ctx(),
                config.language,
                layer,
                &step_hidden,
                &state.keys[index],
                &state.values[index],
                position,
                config.rms_norm_eps,
                config.rope_theta,
            )?;
        }
        let logits = self.lm_head(&step_hidden)?;
        self.sample(&logits, output)?;
        self.publish(output, state.prefix_len)
    }

    /// Greedy pick from one logits row, remapped into the table's rows.
    fn sample(&self, logits: &Tensor, output: &DecodeOutput) -> Result<()> {
        let mut slot = output.slot.clone();
        ops::argmax(self.ctx(), logits, Some(&self.lm_head_remap), &mut slot)
    }

    /// Append the sampled token to the stream and advance the counters.
    ///
    /// This is on the device rather than in the caller's loop because a
    /// recorded step cannot let the host keep count between replays. `kv_base`
    /// is `prefix_len + 1`: the step that follows writes row `prefix_len +
    /// step` and attends over itself, so its valid length is `step + kv_base`.
    fn publish(&self, output: &DecodeOutput, prefix_len: usize) -> Result<()> {
        let kv_base = i32::try_from(prefix_len + 1)
            .map_err(|_| Error::Other("π0-FAST prefix is too long for the decode counters".into()))?;
        apxinf_musa::kernels::sampling::decode_publish(
            self.ctx(),
            &output.slot,
            &output.tokens,
            &output.step,
            &output.kv_len,
            kv_base,
        )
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
        super::bf16_executor::plain_gemm(self.ctx(), &normalized, &self.weights.lm_head.weight)
    }

    fn embed_tokens(&self, ids: &MusaBuffer, token_count: usize) -> Result<Tensor> {
        embedding_lookup(self.ctx(), &self.weights.token_embedding, ids, token_count)
    }
}
