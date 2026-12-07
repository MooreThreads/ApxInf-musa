//! Typed PI0.5 checkpoint weights.
//!
//! LeRobot checkpoints use Hugging Face's `[out, in]` linear layout. ApxInf's
//! row-major GEMMs consume `[in, out]`, so every projection is physically
//! transposed while loading. Gemma language RMSNorm parameters are learned
//! offsets and are converted once to their final `1 + weight` scale.

use std::collections::HashMap;
use std::path::Path;

use apxinf_core::{DType, Error, Result, Tensor};
use half::bf16;

use crate::musa_pi05::{GemmaVariantConfig, Pi05Config};

use super::source::WeightSource;

pub(super) const ROOT: &str = "paligemma_with_expert";

/// The namespace a LeRobot export may wrap every key in.
pub(super) const MODEL_PREFIX: &str = "model.";

#[derive(Debug)]
pub struct LinearWeights {
    /// Physical `[in, out]` matrix used by row-major GEMM.
    pub weight: Tensor,
    pub bias: Option<Tensor>,
}

#[derive(Debug)]
pub struct LayerNormWeights {
    pub weight: Tensor,
    pub bias: Tensor,
}

#[derive(Debug)]
pub struct AdaRmsNormWeights {
    /// Conditioning projection `[width, 3 * width]`.
    pub modulation: LinearWeights,
}

#[derive(Debug)]
pub struct VisionBlockWeights {
    pub norm1: LayerNormWeights,
    pub q: LinearWeights,
    pub k: LinearWeights,
    pub v: LinearWeights,
    pub output: LinearWeights,
    pub norm2: LayerNormWeights,
    pub fc1: LinearWeights,
    pub fc2: LinearWeights,
}

#[derive(Debug)]
pub struct VisionWeights {
    /// Flattened patch convolution `[3 * patch * patch, vision_width]`.
    pub patch_embedding: LinearWeights,
    pub position_embedding: Tensor,
    pub blocks: Vec<VisionBlockWeights>,
    pub post_layer_norm: LayerNormWeights,
    pub multimodal_projector: LinearWeights,
    /// Tied PaliGemma token embedding `[vocab, language_width]`.
    pub token_embedding: Tensor,
}

#[derive(Debug)]
pub struct GemmaAttentionWeights {
    pub q: LinearWeights,
    pub k: LinearWeights,
    pub v: LinearWeights,
    pub output: LinearWeights,
}

#[derive(Debug)]
pub struct GemmaMlpWeights {
    pub gate: LinearWeights,
    pub up: LinearWeights,
    pub down: LinearWeights,
}

#[derive(Debug)]
pub struct LanguageLayerWeights {
    /// Final multiplicative scale, after applying Gemma's `1 + weight` rule.
    pub input_norm_scale: Tensor,
    pub attention: GemmaAttentionWeights,
    pub post_attention_norm_scale: Tensor,
    pub mlp: GemmaMlpWeights,
}

#[derive(Debug)]
pub struct ActionLayerWeights {
    pub input_norm: AdaRmsNormWeights,
    pub attention: GemmaAttentionWeights,
    pub post_attention_norm: AdaRmsNormWeights,
    pub mlp: GemmaMlpWeights,
}

#[derive(Debug)]
pub struct Pi05Weights {
    pub vision: VisionWeights,
    pub language_layers: Vec<LanguageLayerWeights>,
    pub language_final_norm_scale: Tensor,
    pub action_layers: Vec<ActionLayerWeights>,
    pub action_final_norm: AdaRmsNormWeights,
    pub action_in: LinearWeights,
    pub action_out: LinearWeights,
    pub time_mlp_in: LinearWeights,
    pub time_mlp_out: LinearWeights,
}

impl Pi05Weights {
    /// Load a single-file or sharded LeRobot/OpenPI SafeTensors checkpoint.
    pub fn from_safetensors(config: &Pi05Config, path: &Path, keep_mlp_scale: bool) -> Result<Self> {
        let (tensors, _) = apxinf_loader::safetensors::load_native_path(path)
            .map_err(|error| Error::Other(format!("load PI0.5 SafeTensors: {error}")))?;
        Self::from_map(config, tensors, keep_mlp_scale)
    }

    /// Consume a LeRobot/OpenPI PI0.5 safetensors map and validate every tensor
    /// required by the inference graph. Unused action LM-head weights may remain.
    pub fn from_map(config: &Pi05Config, mut tensors: HashMap<String, Tensor>, keep_mlp_scale: bool) -> Result<Self> {
        config.validate()?;
        normalize_lerobot_prefix(&mut tensors);

        let vision_prefix = format!("{ROOT}.paligemma.model.vision_tower.vision_model");
        let vision_blocks = (0..config.vision_depth)
            .map(|layer| take_vision_block(&mut tensors, &vision_prefix, layer))
            .collect::<Result<Vec<_>>>()?;

        let patch_embedding = take_patch_embedding(&mut tensors, config, &vision_prefix)?;
        let position_embedding = take_position_embedding(&mut tensors, &vision_prefix)?;
        let post_layer_norm = take_vision_post_layer_norm(&mut tensors, &vision_prefix)?;
        let multimodal_projector = take_multimodal_projector(&mut tensors)?;
        let token_embedding = take_token_embedding(&mut tensors)?;
        let vision = VisionWeights {
            patch_embedding,
            position_embedding,
            blocks: vision_blocks,
            post_layer_norm,
            multimodal_projector,
            token_embedding,
        };

        let language_prefix = format!("{ROOT}.paligemma.model.language_model");
        let mut language_layers = Vec::with_capacity(config.language.depth);
        for layer in 0..config.language.depth {
            let p = format!("{language_prefix}.layers.{layer}");
            // QKV always uses folded weights. W4 gate/up instead quantizes raw
            // weights and applies the learned scale once, in the preceding RMSNorm.
            let attention_scale =
                add_one(take(&mut tensors, &format!("{p}.input_layernorm.weight"))?)?;
            let mlp_scale = add_one(take(
                &mut tensors,
                &format!("{p}.post_attention_layernorm.weight"),
            )?)?;
            let mut attention = take_attention(&mut tensors, &p)?;
            attention.q = fold_input_scale(attention.q, &attention_scale)?;
            attention.k = fold_input_scale(attention.k, &attention_scale)?;
            attention.v = fold_input_scale(attention.v, &attention_scale)?;
            let mut mlp = take_mlp(&mut tensors, &p)?;
            let post_attention_norm_scale = if keep_mlp_scale {
                mlp_scale
            } else {
                mlp.gate = fold_input_scale(mlp.gate, &mlp_scale)?;
                mlp.up = fold_input_scale(mlp.up, &mlp_scale)?;
                ones(mlp_scale.shape().dims())?
            };
            language_layers.push(LanguageLayerWeights {
                input_norm_scale: ones(attention_scale.shape().dims())?,
                attention,
                post_attention_norm_scale,
                mlp,
            });
        }

        let action_prefix = format!("{ROOT}.gemma_expert.model");
        let action_layers = (0..config.action_expert.depth)
            .map(|layer| take_action_layer(&mut tensors, &action_prefix, layer))
            .collect::<Result<Vec<_>>>()?;

        let language_final_norm_scale =
            take_language_final_norm_scale(&mut tensors, &language_prefix)?;
        let action_final_norm = take_action_final_norm(&mut tensors, &action_prefix)?;
        let glue = take_action_glue(&mut tensors)?;

        let weights = Self {
            vision,
            language_layers,
            language_final_norm_scale,
            action_layers,
            action_final_norm,
            action_in: glue.action_in,
            action_out: glue.action_out,
            time_mlp_in: glue.time_mlp_in,
            time_mlp_out: glue.time_mlp_out,
        };

        validate_shapes(config, &weights)?;
        Ok(weights)
    }

    /// Build deterministic random host weights for a config, with no checkpoint.
    ///
    /// Latency depends only on tensor shape and dtype, so a benchmark that only
    /// measures the engine (L0/L1) needs no trained weights. Every tensor is
    /// produced directly at ApxInf's final `[in, out]` orientation (no transpose
    /// or scale fold), filled by a seeded LCG in a small range so deep BF16/FP8
    /// stacks stay finite. RMSNorm scales are ones (the language folder already
    /// folds the learned offset into the projections, so the runtime multiplies
    /// by unit scale); LayerNorm gamma is one and beta is zero.
    pub fn synthetic(config: &Pi05Config, seed: u64) -> Result<Self> {
        config.validate()?;
        let mut rng = SyntheticRng::new(seed);

        let lang = &config.language;
        let action = &config.action_expert;
        let vision_qkv = config.vision_width; // SigLIP heads*head_dim == width
        let patch_width = 3 * config.patch_size * config.patch_size;

        let mut vision_blocks = Vec::with_capacity(config.vision_depth);
        for _ in 0..config.vision_depth {
            vision_blocks.push(VisionBlockWeights {
                norm1: synthetic_layer_norm(config.vision_width)?,
                q: synthetic_linear(&mut rng, config.vision_width, vision_qkv, true)?,
                k: synthetic_linear(&mut rng, config.vision_width, vision_qkv, true)?,
                v: synthetic_linear(&mut rng, config.vision_width, vision_qkv, true)?,
                output: synthetic_linear(&mut rng, vision_qkv, config.vision_width, true)?,
                norm2: synthetic_layer_norm(config.vision_width)?,
                fc1: synthetic_linear(&mut rng, config.vision_width, config.vision_mlp_dim, true)?,
                fc2: synthetic_linear(&mut rng, config.vision_mlp_dim, config.vision_width, true)?,
            });
        }

        let vision = VisionWeights {
            patch_embedding: synthetic_linear(&mut rng, patch_width, config.vision_width, true)?,
            position_embedding: synthetic_tensor(
                &mut rng,
                vec![config.patches_per_view(), config.vision_width],
            )?,
            blocks: vision_blocks,
            post_layer_norm: synthetic_layer_norm(config.vision_width)?,
            multimodal_projector: synthetic_linear(
                &mut rng,
                config.vision_width,
                lang.width,
                true,
            )?,
            token_embedding: synthetic_tensor(&mut rng, vec![config.vocab_size, lang.width])?,
        };

        let mut language_layers = Vec::with_capacity(lang.depth);
        for _ in 0..lang.depth {
            language_layers.push(LanguageLayerWeights {
                input_norm_scale: ones(&[lang.width])?,
                attention: synthetic_attention(&mut rng, lang)?,
                post_attention_norm_scale: ones(&[lang.width])?,
                mlp: synthetic_mlp(&mut rng, lang)?,
            });
        }

        let mut action_layers = Vec::with_capacity(action.depth);
        for _ in 0..action.depth {
            action_layers.push(ActionLayerWeights {
                input_norm: synthetic_ada_norm(&mut rng, action.width)?,
                attention: synthetic_attention(&mut rng, action)?,
                post_attention_norm: synthetic_ada_norm(&mut rng, action.width)?,
                mlp: synthetic_mlp(&mut rng, action)?,
            });
        }

        let weights = Self {
            vision,
            language_layers,
            language_final_norm_scale: ones(&[lang.width])?,
            action_layers,
            action_final_norm: synthetic_ada_norm(&mut rng, action.width)?,
            action_in: synthetic_linear(&mut rng, config.action_dim, action.width, true)?,
            action_out: synthetic_linear(&mut rng, action.width, config.action_dim, true)?,
            time_mlp_in: synthetic_linear(&mut rng, action.width, action.width, true)?,
            time_mlp_out: synthetic_linear(&mut rng, action.width, action.width, true)?,
        };

        validate_shapes(config, &weights)?;
        Ok(weights)
    }
}

/// Small deterministic LCG used only to fill synthetic benchmark weights.
struct SyntheticRng {
    state: u64,
}

impl SyntheticRng {
    /// Peak magnitude of every synthetic weight element. Small enough that deep
    /// BF16/FP8 stacks cannot overflow and trip the runtime's finite-output gate.
    const AMPLITUDE: f32 = 0.02;

    fn new(seed: u64) -> Self {
        // Offset the seed so seed=0 does not start the LCG at a fixed point.
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    fn next_f32(&mut self) -> f32 {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = (self.state >> 33) as u32; // top 31 bits
        let unit = bits as f32 / (1u32 << 31) as f32; // [0, 1)
        (unit * 2.0 - 1.0) * Self::AMPLITUDE
    }
}

fn synthetic_tensor(rng: &mut SyntheticRng, shape: Vec<usize>) -> Result<Tensor> {
    let count: usize = shape.iter().product();
    let values: Vec<bf16> = (0..count).map(|_| bf16::from_f32(rng.next_f32())).collect();
    Tensor::from_bf16(shape, &values)
}

fn synthetic_linear(
    rng: &mut SyntheticRng,
    in_dim: usize,
    out_dim: usize,
    has_bias: bool,
) -> Result<LinearWeights> {
    Ok(LinearWeights {
        weight: synthetic_tensor(rng, vec![in_dim, out_dim])?,
        bias: has_bias
            .then(|| synthetic_tensor(rng, vec![out_dim]))
            .transpose()?,
    })
}

fn synthetic_layer_norm(dim: usize) -> Result<LayerNormWeights> {
    let weight = vec![bf16::ONE; dim];
    let bias = vec![bf16::ZERO; dim];
    Ok(LayerNormWeights {
        weight: Tensor::from_bf16(vec![dim], &weight)?,
        bias: Tensor::from_bf16(vec![dim], &bias)?,
    })
}

fn synthetic_ada_norm(rng: &mut SyntheticRng, width: usize) -> Result<AdaRmsNormWeights> {
    Ok(AdaRmsNormWeights {
        modulation: synthetic_linear(rng, width, 3 * width, true)?,
    })
}

fn synthetic_attention(
    rng: &mut SyntheticRng,
    config: &GemmaVariantConfig,
) -> Result<GemmaAttentionWeights> {
    let q = config.num_heads * config.head_dim;
    let kv = config.num_kv_heads * config.head_dim;
    Ok(GemmaAttentionWeights {
        q: synthetic_linear(rng, config.width, q, false)?,
        k: synthetic_linear(rng, config.width, kv, false)?,
        v: synthetic_linear(rng, config.width, kv, false)?,
        output: synthetic_linear(rng, q, config.width, false)?,
    })
}

fn synthetic_mlp(rng: &mut SyntheticRng, config: &GemmaVariantConfig) -> Result<GemmaMlpWeights> {
    Ok(GemmaMlpWeights {
        gate: synthetic_linear(rng, config.width, config.mlp_dim, false)?,
        up: synthetic_linear(rng, config.width, config.mlp_dim, false)?,
        down: synthetic_linear(rng, config.mlp_dim, config.width, false)?,
    })
}

pub(in crate::musa_pi05) fn take_attention(
    source: &mut impl WeightSource,
    layer: &str,
) -> Result<GemmaAttentionWeights> {
    let p = format!("{layer}.self_attn");
    Ok(GemmaAttentionWeights {
        q: take_linear(source, &format!("{p}.q_proj"), false)?,
        k: take_linear(source, &format!("{p}.k_proj"), false)?,
        v: take_linear(source, &format!("{p}.v_proj"), false)?,
        output: take_linear(source, &format!("{p}.o_proj"), false)?,
    })
}

pub(in crate::musa_pi05) fn take_mlp(
    source: &mut impl WeightSource,
    layer: &str,
) -> Result<GemmaMlpWeights> {
    let p = format!("{layer}.mlp");
    Ok(GemmaMlpWeights {
        gate: take_linear(source, &format!("{p}.gate_proj"), false)?,
        up: take_linear(source, &format!("{p}.up_proj"), false)?,
        down: take_linear(source, &format!("{p}.down_proj"), false)?,
    })
}

pub(in crate::musa_pi05) fn take_layer_norm(
    source: &mut impl WeightSource,
    prefix: &str,
) -> Result<LayerNormWeights> {
    Ok(LayerNormWeights {
        weight: take(source, &format!("{prefix}.weight"))?,
        bias: take(source, &format!("{prefix}.bias"))?,
    })
}

pub(in crate::musa_pi05) fn take_ada_norm(
    source: &mut impl WeightSource,
    prefix: &str,
) -> Result<AdaRmsNormWeights> {
    Ok(AdaRmsNormWeights {
        modulation: take_linear(source, &format!("{prefix}.dense"), true)?,
    })
}

pub(in crate::musa_pi05) fn take_linear(
    source: &mut impl WeightSource,
    prefix: &str,
    has_bias: bool,
) -> Result<LinearWeights> {
    let weight = transpose_2d(&take(source, &format!("{prefix}.weight"))?)?;
    let bias = has_bias
        .then(|| take(source, &format!("{prefix}.bias")))
        .transpose()?;
    Ok(LinearWeights { weight, bias })
}

pub(in crate::musa_pi05) fn take(source: &mut impl WeightSource, name: &str) -> Result<Tensor> {
    WeightSource::take(source, name)
}

pub(in crate::musa_pi05) fn take_any(
    source: &mut impl WeightSource,
    names: &[String],
) -> Result<Tensor> {
    WeightSource::take_any(source, names)
}

// ---- extraction helpers shared by the map and streaming paths ----

pub(in crate::musa_pi05) fn take_vision_block(
    source: &mut impl WeightSource,
    vision_prefix: &str,
    layer: usize,
) -> Result<VisionBlockWeights> {
    let p = format!("{vision_prefix}.encoder.layers.{layer}");
    Ok(VisionBlockWeights {
        norm1: take_layer_norm(source, &format!("{p}.layer_norm1"))?,
        q: take_linear(source, &format!("{p}.self_attn.q_proj"), true)?,
        k: take_linear(source, &format!("{p}.self_attn.k_proj"), true)?,
        v: take_linear(source, &format!("{p}.self_attn.v_proj"), true)?,
        output: take_linear(source, &format!("{p}.self_attn.out_proj"), true)?,
        norm2: take_layer_norm(source, &format!("{p}.layer_norm2"))?,
        fc1: take_linear(source, &format!("{p}.mlp.fc1"), true)?,
        fc2: take_linear(source, &format!("{p}.mlp.fc2"), true)?,
    })
}

pub(in crate::musa_pi05) fn take_patch_embedding(
    source: &mut impl WeightSource,
    config: &Pi05Config,
    vision_prefix: &str,
) -> Result<LinearWeights> {
    let patch_weight_name = format!("{vision_prefix}.embeddings.patch_embedding.weight");
    let patch_weight = take(source, &patch_weight_name)?;
    let expected_patch_elements = config.vision_width * 3 * config.patch_size * config.patch_size;
    if patch_weight.numel() != expected_patch_elements {
        return Err(Error::Other(format!(
            "{patch_weight_name}: expected {expected_patch_elements} elements, got {}",
            patch_weight.numel()
        )));
    }
    let patch_weight = patch_weight.reshape(vec![
        config.vision_width,
        3 * config.patch_size * config.patch_size,
    ])?;
    Ok(LinearWeights {
        weight: transpose_2d(&patch_weight)?,
        bias: Some(take(
            source,
            &format!("{vision_prefix}.embeddings.patch_embedding.bias"),
        )?),
    })
}

pub(in crate::musa_pi05) fn take_position_embedding(
    source: &mut impl WeightSource,
    vision_prefix: &str,
) -> Result<Tensor> {
    take(
        source,
        &format!("{vision_prefix}.embeddings.position_embedding.weight"),
    )
}

pub(in crate::musa_pi05) fn take_vision_post_layer_norm(
    source: &mut impl WeightSource,
    vision_prefix: &str,
) -> Result<LayerNormWeights> {
    take_layer_norm(source, &format!("{vision_prefix}.post_layernorm"))
}

pub(in crate::musa_pi05) fn take_multimodal_projector(
    source: &mut impl WeightSource,
) -> Result<LinearWeights> {
    take_linear(
        source,
        &format!("{ROOT}.paligemma.model.multi_modal_projector.linear"),
        true,
    )
}

pub(in crate::musa_pi05) fn take_token_embedding(source: &mut impl WeightSource) -> Result<Tensor> {
    take_any(
        source,
        &[
            format!("{ROOT}.paligemma.model.language_model.embed_tokens.weight"),
            format!("{ROOT}.paligemma.lm_head.weight"),
        ],
    )
}

pub(in crate::musa_pi05) fn take_language_layer(
    source: &mut impl WeightSource,
    language_prefix: &str,
    layer: usize,
) -> Result<LanguageLayerWeights> {
    let p = format!("{language_prefix}.layers.{layer}");
    // Fold Gemma's learned RMSNorm multiplier into the consuming weights in
    // FP32 before the destination format is chosen. Keeping it as an activation
    // multiply can round channels near -1 to zero, and it gives the packed
    // QKV/gate-up matrix a much worse tensor scale; after the fold the norm
    // multipliers become `ones` below.
    let attention_scale = add_one(take(source, &format!("{p}.input_layernorm.weight"))?)?;
    let mlp_scale = add_one(take(
        source,
        &format!("{p}.post_attention_layernorm.weight"),
    )?)?;
    let mut attention = take_attention(source, &p)?;
    attention.q = fold_input_scale(attention.q, &attention_scale)?;
    attention.k = fold_input_scale(attention.k, &attention_scale)?;
    attention.v = fold_input_scale(attention.v, &attention_scale)?;
    let mut mlp = take_mlp(source, &p)?;
    mlp.gate = fold_input_scale(mlp.gate, &mlp_scale)?;
    mlp.up = fold_input_scale(mlp.up, &mlp_scale)?;
    Ok(LanguageLayerWeights {
        input_norm_scale: ones(attention_scale.shape().dims())?,
        attention,
        post_attention_norm_scale: ones(mlp_scale.shape().dims())?,
        mlp,
    })
}

pub(in crate::musa_pi05) fn take_language_final_norm_scale(
    source: &mut impl WeightSource,
    language_prefix: &str,
) -> Result<Tensor> {
    add_one(take(source, &format!("{language_prefix}.norm.weight"))?)
}

pub(in crate::musa_pi05) fn take_action_layer(
    source: &mut impl WeightSource,
    action_prefix: &str,
    layer: usize,
) -> Result<ActionLayerWeights> {
    let p = format!("{action_prefix}.layers.{layer}");
    Ok(ActionLayerWeights {
        input_norm: take_ada_norm(source, &format!("{p}.input_layernorm"))?,
        attention: take_attention(source, &p)?,
        post_attention_norm: take_ada_norm(source, &format!("{p}.post_attention_layernorm"))?,
        mlp: take_mlp(source, &p)?,
    })
}

pub(in crate::musa_pi05) fn take_action_final_norm(
    source: &mut impl WeightSource,
    action_prefix: &str,
) -> Result<AdaRmsNormWeights> {
    take_ada_norm(source, &format!("{action_prefix}.norm"))
}

pub(in crate::musa_pi05) struct ActionGlueWeights {
    pub action_in: LinearWeights,
    pub action_out: LinearWeights,
    pub time_mlp_in: LinearWeights,
    pub time_mlp_out: LinearWeights,
}

pub(in crate::musa_pi05) fn take_action_glue(
    source: &mut impl WeightSource,
) -> Result<ActionGlueWeights> {
    Ok(ActionGlueWeights {
        action_in: take_linear(source, "action_in_proj", true)?,
        action_out: take_linear(source, "action_out_proj", true)?,
        time_mlp_in: take_linear(source, "time_mlp_in", true)?,
        time_mlp_out: take_linear(source, "time_mlp_out", true)?,
    })
}

/// Whether a checkpoint's keys are wrapped in a `model.` namespace.
///
/// Both loaders ask the same question from the header keys; the map path
/// rewrites its keys, and the streaming path builds a canonical-key map with
/// [`canonical_lerobot_key`] so a mixed checkpoint resolves the same way.
pub(super) fn needs_model_prefix_strip<'a>(keys: impl Iterator<Item = &'a str>) -> bool {
    let canonical_prefix = format!("{ROOT}.");
    let wrapped_prefix = format!("{MODEL_PREFIX}{ROOT}.");
    let mut canonical = false;
    let mut wrapped = false;
    for key in keys {
        if key.starts_with(&canonical_prefix) {
            canonical = true;
        } else if key.starts_with(&wrapped_prefix) {
            wrapped = true;
        }
    }
    !canonical && wrapped
}

/// The canonical name a checkpoint key maps to: the LeRobot `model.` namespace
/// is stripped when the checkpoint uses it, and left alone otherwise.
pub(super) fn canonical_lerobot_key(name: &str) -> &str {
    name.strip_prefix(MODEL_PREFIX).unwrap_or(name)
}

pub(super) fn normalize_lerobot_prefix(tensors: &mut HashMap<String, Tensor>) {
    if !needs_model_prefix_strip(tensors.keys().map(String::as_str)) {
        return;
    }
    *tensors = std::mem::take(tensors)
        .into_iter()
        .map(|(name, tensor)| (canonical_lerobot_key(&name).to_owned(), tensor))
        .collect();
}

fn transpose_2d(tensor: &Tensor) -> Result<Tensor> {
    let dims = tensor.shape().dims();
    if dims.len() != 2 {
        return Err(Error::Other(format!(
            "PI0.5 linear weight must be 2D, got shape {dims:?}"
        )));
    }
    let (rows, cols) = (dims[0], dims[1]);
    match tensor.dtype() {
        DType::F32 => {
            let src = tensor.as_f32()?;
            let mut dst = vec![0.0; src.len()];
            for row in 0..rows {
                for col in 0..cols {
                    dst[col * rows + row] = src[row * cols + col];
                }
            }
            Tensor::from_f32(vec![cols, rows], &dst)
        }
        DType::F16 => {
            let src = tensor.as_f16()?;
            let mut dst = vec![half::f16::ZERO; src.len()];
            for row in 0..rows {
                for col in 0..cols {
                    dst[col * rows + row] = src[row * cols + col];
                }
            }
            Tensor::from_f16(vec![cols, rows], &dst)
        }
        DType::BF16 => {
            let src = tensor.as_bf16()?;
            let mut dst = vec![bf16::ZERO; src.len()];
            for row in 0..rows {
                for col in 0..cols {
                    dst[col * rows + row] = src[row * cols + col];
                }
            }
            Tensor::from_bf16(vec![cols, rows], &dst)
        }
        DType::F8E4M3 => {
            let src = tensor.as_f8_e4m3()?;
            let mut dst = vec![0u8; src.len()];
            for row in 0..rows {
                for col in 0..cols {
                    dst[col * rows + row] = src[row * cols + col];
                }
            }
            Tensor::from_f8_e4m3(vec![cols, rows], &dst)
        }
        dtype => Err(Error::Other(format!(
            "PI0.5 cannot transpose a {dtype} checkpoint tensor"
        ))),
    }
}

fn add_one(tensor: Tensor) -> Result<Tensor> {
    let dims = tensor.shape().dims().to_vec();
    match tensor.dtype() {
        DType::F32 => {
            let values = tensor.as_f32()?.iter().map(|x| x + 1.0).collect::<Vec<_>>();
            Tensor::from_f32(dims, &values)
        }
        DType::F16 => {
            let values = tensor
                .as_f16()?
                .iter()
                .map(|x| half::f16::from_f32(x.to_f32() + 1.0))
                .collect::<Vec<_>>();
            Tensor::from_f16(dims, &values)
        }
        DType::BF16 => {
            let values = tensor
                .as_bf16()?
                .iter()
                .map(|x| bf16::from_f32(x.to_f32() + 1.0))
                .collect::<Vec<_>>();
            Tensor::from_bf16(dims, &values)
        }
        DType::F8E4M3 => Err(Error::Other(
            "PI0.5 RMSNorm parameters cannot be stored as unscaled FP8".into(),
        )),
        dtype => Err(Error::Other(format!(
            "PI0.5 RMSNorm parameters cannot use dtype {dtype}"
        ))),
    }
}

fn ones(shape: &[usize]) -> Result<Tensor> {
    Tensor::from_f32(shape.to_vec(), &vec![1.0; shape.iter().product()])
}

fn fold_input_scale(mut linear: LinearWeights, scale: &Tensor) -> Result<LinearWeights> {
    let dims = linear.weight.shape().dims();
    if dims.len() != 2 || scale.shape().dims() != [dims[0]] {
        return Err(Error::Other(format!(
            "PI0.5 input-scale fold mismatch: weight {dims:?}, scale {:?}",
            scale.shape().dims()
        )));
    }
    let mut weight = linear.weight.to_f32_vec()?;
    let scale = scale.to_f32_vec()?;
    for (row, multiplier) in weight.chunks_exact_mut(dims[1]).zip(scale) {
        for value in row {
            *value *= multiplier;
        }
    }
    linear.weight = Tensor::from_f32(dims.to_vec(), &weight)?;
    Ok(linear)
}

pub(in crate::musa_pi05) fn validate_token_embedding(
    config: &Pi05Config,
    token_embedding: &Tensor,
) -> Result<()> {
    expect_shape(
        "token_embedding",
        token_embedding,
        &[config.vocab_size, config.language.width],
    )
}

pub(in crate::musa_pi05) fn validate_multimodal_projector(
    config: &Pi05Config,
    projector: &LinearWeights,
) -> Result<()> {
    expect_linear(
        "multimodal_projector",
        projector,
        config.vision_width,
        config.language.width,
    )
}

pub(in crate::musa_pi05) fn validate_action_glue(
    config: &Pi05Config,
    action_in: &LinearWeights,
    action_out: &LinearWeights,
    time_mlp_in: &LinearWeights,
    time_mlp_out: &LinearWeights,
) -> Result<()> {
    expect_linear(
        "action_in_proj",
        action_in,
        config.action_dim,
        config.action_expert.width,
    )?;
    expect_linear(
        "action_out_proj",
        action_out,
        config.action_expert.width,
        config.action_dim,
    )?;
    expect_linear(
        "time_mlp_in",
        time_mlp_in,
        config.action_expert.width,
        config.action_expert.width,
    )?;
    expect_linear(
        "time_mlp_out",
        time_mlp_out,
        config.action_expert.width,
        config.action_expert.width,
    )
}

fn validate_shapes(config: &Pi05Config, weights: &Pi05Weights) -> Result<()> {
    validate_token_embedding(config, &weights.vision.token_embedding)?;
    validate_multimodal_projector(config, &weights.vision.multimodal_projector)?;
    validate_action_glue(
        config,
        &weights.action_in,
        &weights.action_out,
        &weights.time_mlp_in,
        &weights.time_mlp_out,
    )?;
    validate_expert_shapes("language", &config.language, &weights.language_layers)?;
    validate_action_shapes(&config.action_expert, &weights.action_layers)?;
    Ok(())
}

fn validate_expert_shapes(
    name: &str,
    config: &GemmaVariantConfig,
    layers: &[LanguageLayerWeights],
) -> Result<()> {
    if layers.len() != config.depth {
        return Err(Error::Other(format!(
            "{name}: expected {} layers, got {}",
            config.depth,
            layers.len()
        )));
    }
    for (index, layer) in layers.iter().enumerate() {
        validate_attention(name, index, config, &layer.attention)?;
        validate_mlp(name, index, config, &layer.mlp)?;
    }
    Ok(())
}

fn validate_action_shapes(
    config: &GemmaVariantConfig,
    layers: &[ActionLayerWeights],
) -> Result<()> {
    if layers.len() != config.depth {
        return Err(Error::Other(format!(
            "action: expected {} layers, got {}",
            config.depth,
            layers.len()
        )));
    }
    for (index, layer) in layers.iter().enumerate() {
        validate_attention("action", index, config, &layer.attention)?;
        validate_mlp("action", index, config, &layer.mlp)?;
    }
    Ok(())
}

pub(in crate::musa_pi05) fn validate_attention(
    name: &str,
    index: usize,
    config: &GemmaVariantConfig,
    attention: &GemmaAttentionWeights,
) -> Result<()> {
    expect_linear(
        &format!("{name}.{index}.q"),
        &attention.q,
        config.width,
        config.num_heads * config.head_dim,
    )?;
    let kv = config.num_kv_heads * config.head_dim;
    expect_linear(&format!("{name}.{index}.k"), &attention.k, config.width, kv)?;
    expect_linear(&format!("{name}.{index}.v"), &attention.v, config.width, kv)?;
    expect_linear(
        &format!("{name}.{index}.output"),
        &attention.output,
        config.num_heads * config.head_dim,
        config.width,
    )
}

pub(in crate::musa_pi05) fn validate_mlp(
    name: &str,
    index: usize,
    config: &GemmaVariantConfig,
    mlp: &GemmaMlpWeights,
) -> Result<()> {
    expect_linear(
        &format!("{name}.{index}.gate"),
        &mlp.gate,
        config.width,
        config.mlp_dim,
    )?;
    expect_linear(
        &format!("{name}.{index}.up"),
        &mlp.up,
        config.width,
        config.mlp_dim,
    )?;
    expect_linear(
        &format!("{name}.{index}.down"),
        &mlp.down,
        config.mlp_dim,
        config.width,
    )
}

/// The per-layer subset of [`validate_shapes`], for the streaming builder:
/// exactly the checks `validate_shapes` runs, in the same order. Vision blocks
/// and norms are deliberately not added here — the map path does not check
/// them either, and a stricter streaming path would reject checkpoints that
/// load today.
pub(in crate::musa_pi05) fn validate_language_layer(
    config: &GemmaVariantConfig,
    index: usize,
    layer: &LanguageLayerWeights,
) -> Result<()> {
    validate_attention("language", index, config, &layer.attention)?;
    validate_mlp("language", index, config, &layer.mlp)
}

pub(in crate::musa_pi05) fn validate_action_layer(
    config: &GemmaVariantConfig,
    index: usize,
    layer: &ActionLayerWeights,
) -> Result<()> {
    validate_attention("action", index, config, &layer.attention)?;
    validate_mlp("action", index, config, &layer.mlp)
}

pub(in crate::musa_pi05) fn expect_linear(
    name: &str,
    linear: &LinearWeights,
    input: usize,
    output: usize,
) -> Result<()> {
    expect_shape(name, &linear.weight, &[input, output])?;
    if let Some(bias) = &linear.bias {
        expect_shape(&format!("{name}.bias"), bias, &[output])?;
    }
    Ok(())
}

pub(in crate::musa_pi05) fn expect_shape(
    name: &str,
    tensor: &Tensor,
    expected: &[usize],
) -> Result<()> {
    if tensor.shape().dims() != expected {
        return Err(Error::Other(format!(
            "PI0.5 {name}: expected shape {expected:?}, got {:?}",
            tensor.shape().dims()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transpose_f32_is_physical() {
        let tensor = Tensor::from_f32(vec![2, 3], &[1., 2., 3., 4., 5., 6.]).unwrap();
        let transposed = transpose_2d(&tensor).unwrap();
        assert_eq!(transposed.shape().dims(), &[3, 2]);
        assert_eq!(transposed.as_f32().unwrap(), &[1., 4., 2., 5., 3., 6.]);
    }

    #[test]
    fn transpose_bf16_preserves_dtype() {
        let values = [1., 2., 3., 4.].map(bf16::from_f32);
        let tensor = Tensor::from_bf16(vec![2, 2], &values).unwrap();
        let transposed = transpose_2d(&tensor).unwrap();
        assert_eq!(transposed.dtype(), DType::BF16);
        assert_eq!(
            transposed
                .as_bf16()
                .unwrap()
                .iter()
                .map(|x| x.to_f32())
                .collect::<Vec<_>>(),
            vec![1., 3., 2., 4.]
        );
    }

    #[test]
    fn gemma_norm_offset_is_finalized_once() {
        let tensor = Tensor::from_f32(vec![3], &[-0.5, 0.0, 0.5]).unwrap();
        assert_eq!(add_one(tensor).unwrap().as_f32().unwrap(), &[0.5, 1.0, 1.5]);
    }

    #[test]
    fn missing_key_names_the_checkpoint_tensor() {
        let error = take(&mut HashMap::new(), "a.b.weight").unwrap_err();
        assert!(error.to_string().contains("a.b.weight"));
    }

    #[test]
    fn normalizes_lerobot_model_namespace() {
        let mut tensors = HashMap::from([
            (
                format!("model.{ROOT}.paligemma.lm_head.weight"),
                Tensor::zeros(vec![1], DType::F32),
            ),
            (
                "model.action_in_proj.bias".to_string(),
                Tensor::zeros(vec![1], DType::F32),
            ),
        ]);
        normalize_lerobot_prefix(&mut tensors);
        assert!(tensors.contains_key(&format!("{ROOT}.paligemma.lm_head.weight")));
        assert!(tensors.contains_key("action_in_proj.bias"));
    }

    fn linear(fan_in: usize, fan_out: usize) -> LinearWeights {
        LinearWeights {
            weight: Tensor::from_f32(vec![fan_in, fan_out], &vec![0.0; fan_in * fan_out]).unwrap(),
            bias: None,
        }
    }

    fn bad_linear() -> LinearWeights {
        linear(1, 1)
    }

    #[test]
    fn validate_glue_rejects_each_bad_tensor_by_name() {
        let config = Pi05Config::default();

        let error =
            validate_token_embedding(&config, &Tensor::from_f32(vec![1, 1], &[0.0]).unwrap())
                .unwrap_err()
                .to_string();
        assert!(error.contains("token_embedding"), "{error}");

        let error = validate_multimodal_projector(&config, &bad_linear())
            .unwrap_err()
            .to_string();
        assert!(error.contains("multimodal_projector"), "{error}");

        let width = config.action_expert.width;
        let action_in = linear(config.action_dim, width);
        let action_out = linear(width, config.action_dim);
        let time_mlp_in = linear(width, width);
        let time_mlp_out = linear(width, width);
        assert!(validate_action_glue(
            &config,
            &action_in,
            &action_out,
            &time_mlp_in,
            &time_mlp_out
        )
        .is_ok());

        for (name, result) in [
            (
                "action_in_proj",
                validate_action_glue(
                    &config,
                    &bad_linear(),
                    &action_out,
                    &time_mlp_in,
                    &time_mlp_out,
                ),
            ),
            (
                "action_out_proj",
                validate_action_glue(
                    &config,
                    &action_in,
                    &bad_linear(),
                    &time_mlp_in,
                    &time_mlp_out,
                ),
            ),
            (
                "time_mlp_in",
                validate_action_glue(
                    &config,
                    &action_in,
                    &action_out,
                    &bad_linear(),
                    &time_mlp_out,
                ),
            ),
            (
                "time_mlp_out",
                validate_action_glue(
                    &config,
                    &action_in,
                    &action_out,
                    &time_mlp_in,
                    &bad_linear(),
                ),
            ),
        ] {
            let error = result.unwrap_err().to_string();
            assert!(error.contains(name), "{name}: {error}");
        }
    }

    #[test]
    fn synthetic_weights_pass_shape_validation() {
        // validate_shapes runs inside synthetic(); reaching Ok proves every
        // validated linear/embedding shape is consistent with the config.
        for config in [Pi05Config::default(), Pi05Config::two_view_config()] {
            let weights = Pi05Weights::synthetic(&config, 7).unwrap();
            assert_eq!(weights.language_layers.len(), config.language.depth);
            assert_eq!(weights.action_layers.len(), config.action_expert.depth);
            assert_eq!(
                weights.vision.position_embedding.shape().dims(),
                &[config.patches_per_view(), config.vision_width]
            );
        }
    }

    #[test]
    fn synthetic_weights_are_deterministic() {
        let a = Pi05Weights::synthetic(&Pi05Config::two_view_config(), 3).unwrap();
        let b = Pi05Weights::synthetic(&Pi05Config::two_view_config(), 3).unwrap();
        assert_eq!(
            a.action_in.weight.as_bf16().unwrap(),
            b.action_in.weight.as_bf16().unwrap()
        );
    }
}
