//! SLA semantic backbones and layers, specialized at model construction.
//! Blocks own precision/layout/fusion details and fixed weights. They do not
//! capture graphs, cache requests, or run the complete model schedule.

pub(super) mod bf16;

pub(super) use bf16::backbone::Bf16Blocks;
pub use bf16::backbone::{Bf16PrefixKvCache, Bf16StepModulation};

use crate::musa_sla::backend::{
    self,
    ops::{
        adaptive_rms_norm, bias_residual, bias_residual_layer_norm, bias_residual_rms_norm,
        layer_norm, AdaptiveRmsNormArgs, BiasResidualArgs, BiasResidualLayerNormArgs,
        BiasResidualRmsNormArgs, LayerNormArgs,
    },
    Context, DeviceBuffer,
};
use crate::musa_sla::SlaConfig;
use apxinf_core::{DType, Error, Result, Shape, Tensor};

#[derive(Clone, Default)]
pub(in crate::musa_sla) struct L3Policies {
    pub gemm: backend::ops::GemmPolicy,
    pub attention: backend::ops::AttentionPolicy,
}

pub(super) struct QkvTensors {
    pub(super) q: Tensor,
    pub(super) k: Tensor,
    pub(super) v: Tensor,
}

pub(super) trait QkvViews {
    fn key_2d(&self, tokens: usize, head_dim: usize) -> Result<Tensor>;
    fn value_2d(&self, tokens: usize, head_dim: usize) -> Result<Tensor>;
}

impl QkvViews for QkvTensors {
    fn key_2d(&self, tokens: usize, head_dim: usize) -> Result<Tensor> {
        self.k.reshape(vec![tokens, head_dim])
    }

    fn value_2d(&self, tokens: usize, head_dim: usize) -> Result<Tensor> {
        self.v.reshape(vec![tokens, head_dim])
    }
}

pub(super) struct ResidualNormTensors {
    pub(super) hidden: Tensor,
    pub(super) normalized: Tensor,
}

/// The first `elements` BF16 values of `tensor`, as a 1-D view.
pub(super) fn bf16_vector_prefix(tensor: &Tensor, elements: usize) -> Result<Tensor> {
    let bytes = elements
        .checked_mul(DType::BF16.size_in_bytes())
        .ok_or_else(|| Error::Other("SLA BF16 vector size overflow".into()))?;
    DeviceBuffer::from_tensor(tensor)
        .and_then(|buffer| buffer.view(0, bytes))
        .and_then(|buffer| buffer.as_tensor(Shape::new(vec![elements]), DType::BF16))
        .map_err(Error::Other)
}

pub(super) fn layer_bf16(
    ctx: &Context,
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    let mut output = ctx.allocate_output(input.shape().clone(), DType::BF16)?;
    layer_norm(
        ctx,
        LayerNormArgs::new(input, weight, bias, &mut output, eps),
    )?;
    Ok(output)
}

pub(super) fn adaptive_rms_bf16(
    ctx: &Context,
    input: &Tensor,
    style: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    let cols = input
        .shape()
        .dims()
        .last()
        .copied()
        .ok_or_else(|| Error::Other("SLA adaptive RMS input has no columns".into()))?;
    let style = bf16_vector_prefix(style, 2 * cols)?;
    let mut output = ctx.allocate_output(input.shape().clone(), DType::BF16)?;
    adaptive_rms_norm(
        ctx,
        AdaptiveRmsNormArgs::new(input, &style, &mut output, eps),
    )?;
    Ok(output)
}

pub(super) fn bias_residual_bf16(
    ctx: &Context,
    projection: &Tensor,
    bias: Option<&Tensor>,
    residual: &Tensor,
) -> Result<Tensor> {
    let mut hidden = ctx.allocate_output(projection.shape().clone(), DType::BF16)?;
    bias_residual(
        ctx,
        BiasResidualArgs::new(projection, bias, residual, &mut hidden),
    )?;
    Ok(hidden)
}

pub(super) fn bias_residual_rms_bf16(
    ctx: &Context,
    projection: &Tensor,
    bias: Option<&Tensor>,
    residual: &Tensor,
    weight: &Tensor,
    eps: f32,
) -> Result<ResidualNormTensors> {
    let mut hidden = ctx.allocate_output(projection.shape().clone(), DType::BF16)?;
    let mut normalized = ctx.allocate_output(projection.shape().clone(), DType::BF16)?;
    bias_residual_rms_norm(
        ctx,
        BiasResidualRmsNormArgs::new(
            projection,
            bias,
            residual,
            weight,
            &mut hidden,
            &mut normalized,
            eps,
        ),
    )?;
    Ok(ResidualNormTensors { hidden, normalized })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn bias_residual_layer_bf16(
    ctx: &Context,
    projection: &Tensor,
    projection_bias: Option<&Tensor>,
    residual: &Tensor,
    norm_weight: &Tensor,
    norm_bias: &Tensor,
    eps: f32,
) -> Result<ResidualNormTensors> {
    let mut hidden = ctx.allocate_output(projection.shape().clone(), DType::BF16)?;
    let mut normalized = ctx.allocate_output(projection.shape().clone(), DType::BF16)?;
    bias_residual_layer_norm(
        ctx,
        BiasResidualLayerNormArgs::new(
            projection,
            projection_bias,
            residual,
            norm_weight,
            norm_bias,
            &mut hidden,
            &mut normalized,
            eps,
        ),
    )?;
    Ok(ResidualNormTensors { hidden, normalized })
}
