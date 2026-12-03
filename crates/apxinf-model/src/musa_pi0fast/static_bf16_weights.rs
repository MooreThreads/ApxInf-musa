//! Fully materialized native-BF16 π0-FAST weights.

use apxinf_core::{DType, Result, Tensor};

use super::backend::Context;
use super::{
    bf16_to_device, f32_to_device, Bf16LinearWeights, Pi0FastWeights,
};
use super::weights::{LanguageLayerWeights, LayerNormWeights, VisionBlockWeights};

#[derive(Debug)]
pub struct Bf16DeviceLayerNorm {
    pub weight: Tensor,
    pub bias: Tensor,
}

#[derive(Debug)]
pub struct Bf16DeviceVisionBlock {
    pub norm1: Bf16DeviceLayerNorm,
    pub qkv: Bf16LinearWeights,
    pub output: Bf16LinearWeights,
    pub norm2: Bf16DeviceLayerNorm,
    pub fc1: Bf16LinearWeights,
    pub fc2: Bf16LinearWeights,
}

#[derive(Debug)]
pub struct Bf16DeviceLanguageLayer {
    pub input_norm_scale: Tensor,
    pub qkv: Bf16LinearWeights,
    pub output: Bf16LinearWeights,
    pub post_attention_norm_scale: Tensor,
    pub gate_up: Bf16LinearWeights,
    pub down: Bf16LinearWeights,
}

/// SigLIP patch embedding kept in FP32.
///
/// LeRobot's `to_bfloat16_for_selected_params` returns exactly these three
/// tensors to FP32 after the blanket BF16 cast, and HF's `SiglipVisionEmbeddings`
/// casts the pixels up to the projection dtype before convolving. Running the
/// same convolution in BF16 instead perturbs the vision features enough to flip
/// autoregressive action tokens, so π0-FAST keeps the reference's precision here.
#[derive(Debug)]
pub struct VisionPatchEmbeddingF32 {
    /// Physical row-major `[3*patch*patch, vision_width]` projection matrix.
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    /// Learned `[patches_per_view, vision_width]` position embedding.
    pub position: Tensor,
}

#[derive(Debug)]
pub struct StaticBf16Pi0FastWeights {
    pub patch_embedding: VisionPatchEmbeddingF32,
    pub vision_layers: Vec<Bf16DeviceVisionBlock>,
    pub vision_post_norm: Bf16DeviceLayerNorm,
    pub multimodal_projector: Bf16LinearWeights,
    /// Tied token embedding `[vocab, width]`, used for image/language/action looks.
    pub token_embedding: Tensor,
    /// Tied LM head `[width, vocab]`, physically transposed for the output GEMM.
    pub lm_head: Bf16LinearWeights,
    pub language_layers: Vec<Bf16DeviceLanguageLayer>,
    pub language_final_norm_scale: Tensor,
}

impl StaticBf16Pi0FastWeights {
    pub fn from_host(
        weights: &Pi0FastWeights,
        config: &super::Pi0FastConfig,
        ctx: &Context,
    ) -> Result<Self> {
        Ok(Self {
            patch_embedding: VisionPatchEmbeddingF32::from_host(
                &weights.vision.patch_embedding,
                &weights.vision.position_embedding,
                ctx,
            )?,
            vision_layers: weights
                .vision
                .blocks
                .iter()
                .map(|layer| Bf16DeviceVisionBlock::from_host(layer, ctx))
                .collect::<Result<Vec<_>>>()?,
            vision_post_norm: Bf16DeviceLayerNorm::from_host(
                &weights.vision.post_layer_norm,
                ctx,
            )?,
            multimodal_projector: prepare(ctx, Bf16LinearWeights::from_host(
                &weights.vision.multimodal_projector,
                ctx,
            )?)?,
            token_embedding: bf16_to_device(ctx, &weights.lm_head)?,
            lm_head: prepare(ctx, Bf16LinearWeights::from_host(
                &LinearView::columns(&weights.lm_head, &config.action_head_columns()?)?,
                ctx,
            )?)?,
            language_layers: weights
                .language_layers
                .iter()
                .map(|layer| Bf16DeviceLanguageLayer::from_host(layer, ctx))
                .collect::<Result<Vec<_>>>()?,
            language_final_norm_scale: bf16_to_device(
                ctx,
                &weights.language_final_norm_scale,
            )?,
        })
    }
}

impl VisionPatchEmbeddingF32 {
    pub(super) fn from_host(
        projection: &super::LinearWeights,
        position: &Tensor,
        ctx: &Context,
    ) -> Result<Self> {
        Ok(Self {
            weight: f32_to_device(ctx, &projection.weight)?,
            bias: projection
                .bias
                .as_ref()
                .map(|value| f32_to_device(ctx, value))
                .transpose()?,
            position: f32_to_device(ctx, position)?,
        })
    }
}

impl Bf16DeviceLayerNorm {
    pub(super) fn from_host(weights: &LayerNormWeights, ctx: &Context) -> Result<Self> {
        Ok(Self {
            weight: bf16_to_device(ctx, &weights.weight)?,
            bias: bf16_to_device(ctx, &weights.bias)?,
        })
    }
}

impl Bf16DeviceVisionBlock {
    fn from_host(weights: &VisionBlockWeights, ctx: &Context) -> Result<Self> {
        Ok(Self {
            norm1: Bf16DeviceLayerNorm::from_host(&weights.norm1, ctx)?,
            qkv: prepare(ctx, Bf16LinearWeights::from_host_parts(
                &[&weights.q, &weights.k, &weights.v],
                ctx,
            )?)?,
            output: prepare(ctx, Bf16LinearWeights::from_host(&weights.output, ctx)?)?,
            norm2: Bf16DeviceLayerNorm::from_host(&weights.norm2, ctx)?,
            fc1: prepare(ctx, Bf16LinearWeights::from_host(&weights.fc1, ctx)?)?,
            fc2: prepare(ctx, Bf16LinearWeights::from_host(&weights.fc2, ctx)?)?,
        })
    }
}

impl Bf16DeviceLanguageLayer {
    fn from_host(weights: &LanguageLayerWeights, ctx: &Context) -> Result<Self> {
        Ok(Self {
            input_norm_scale: bf16_to_device(ctx, &weights.input_norm_scale)?,
            qkv: prepare(ctx, Bf16LinearWeights::from_host_parts(
                &[
                    &weights.attention.q,
                    &weights.attention.k,
                    &weights.attention.v,
                ],
                ctx,
            )?)?,
            output: prepare(
                ctx,
                Bf16LinearWeights::from_host(&weights.attention.output, ctx)?,
            )?,
            post_attention_norm_scale: bf16_to_device(
                ctx,
                &weights.post_attention_norm_scale,
            )?,
            gate_up: prepare(ctx, Bf16LinearWeights::from_host_parts(
                &[&weights.mlp.gate, &weights.mlp.up],
                ctx,
            )?)?,
            down: prepare(ctx, Bf16LinearWeights::from_host(&weights.mlp.down, ctx)?)?,
        })
    }
}

/// Register a linear's BF16 weight with the native assembly GEMM.
///
/// Registration is what makes the decode tiles reachable; an unregistered
/// weight silently keeps the vendor path. Shapes the assembly cannot serve
/// (a `K` that is not a multiple of 32) are skipped by the backend.
fn prepare(ctx: &Context, linear: Bf16LinearWeights) -> Result<Bf16LinearWeights> {
    super::backend::ops::prepare_bf16_nn_weight(ctx, &linear.weight)?;
    Ok(linear)
}

/// Adapter that lets the LM head reuse the generic linear upload path after a
/// host transpose, keeping the tied embedding readable as `[vocab, width]`.
///
/// The head only ever needs the columns the decode can actually emit
/// ([`super::Pi0FastConfig::action_head_columns`]), so the transpose is both a
/// gather and a transpose: it touches a few thousand of the 257152 rows instead
/// of materializing a full float32 copy of the tied embedding.
pub(super) struct LinearView;

impl LinearView {
    pub(super) fn columns(tensor: &Tensor, columns: &[usize]) -> Result<super::LinearWeights> {
        let dims = tensor.shape().dims();
        if dims.len() != 2 {
            return Err(apxinf_core::Error::Other(format!(
                "π0-FAST lm_head must be 2D, got {dims:?}"
            )));
        }
        // Host tensor is `[vocab, width]`; the GEMM wants `[width, columns]`.
        let (vocab, width) = (dims[0], dims[1]);
        let mut dst = vec![0.0f32; width * columns.len()];
        // Read the selected rows straight out of the host storage: a full
        // `to_f32_vec()` here would materialize the whole 257152×2048 embedding
        // (2.1 GB) just to copy a few thousand rows.
        match tensor.dtype() {
            DType::F32 => {
                let src = tensor.as_f32()?;
                for (slot, &column) in columns.iter().enumerate() {
                    let source = row(src, vocab, width, column)?;
                    for input in 0..width {
                        dst[input * columns.len() + slot] = source[input];
                    }
                }
            }
            DType::BF16 => {
                let src = tensor.as_bf16()?;
                for (slot, &column) in columns.iter().enumerate() {
                    let source = row(src, vocab, width, column)?;
                    for input in 0..width {
                        dst[input * columns.len() + slot] = source[input].to_f32();
                    }
                }
            }
            DType::F16 => {
                let src = tensor.as_f16()?;
                for (slot, &column) in columns.iter().enumerate() {
                    let source = row(src, vocab, width, column)?;
                    for input in 0..width {
                        dst[input * columns.len() + slot] = source[input].to_f32();
                    }
                }
            }
            dtype => {
                return Err(apxinf_core::Error::Other(format!(
                    "π0-FAST lm_head cannot be read from {dtype} storage"
                )))
            }
        }
        Ok(super::LinearWeights {
            weight: Tensor::from_f32(vec![width, columns.len()], &dst)?,
            bias: None,
        })
    }
}

/// Bounds-checked `[column]` row of a row-major `[rows, width]` host matrix.
fn row<T>(storage: &[T], rows: usize, width: usize, column: usize) -> Result<&[T]> {
    if column >= rows || storage.len() < rows * width {
        return Err(apxinf_core::Error::Other(format!(
            "π0-FAST lm_head row {column} is outside the {rows}-row vocabulary"
        )));
    }
    Ok(&storage[column * width..column * width + width])
}
