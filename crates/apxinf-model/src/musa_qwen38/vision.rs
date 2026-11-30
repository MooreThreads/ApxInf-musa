//! BF16 image tower using the shared Qwen3.8 checkpoint layout.

use apxinf_core::{DType, Device, Error, Result, Shape, Tensor};
use apxinf_musa::{
    kernels::{attention, elementwise, preprocess, rope},
    ops, transfers, MusaBuffer, MusaContext,
};

use crate::qwen38_vision::*;

pub(super) fn forward(
    ctx: &MusaContext,
    weights: &VisionWeights,
    pixels: &Tensor,
    height: usize,
    width: usize,
) -> Result<Tensor> {
    let eps = 1e-6;
    let patches = height * width;
    let pixels = match pixels.device() {
        Device::Cpu => transfers::to_device(pixels, ctx.device_id())?,
        Device::Musa(index) if index == ctx.device_id() => pixels.clone(),
        device => return Err(Error::UnsupportedDevice(device)),
    };
    let mut projected = matrix(ctx, patches, VISION_HIDDEN)?;
    let mut current = matrix(ctx, patches, VISION_HIDDEN)?;
    let mut spare = matrix(ctx, patches, VISION_HIDDEN)?;
    let mut normed = matrix(ctx, patches, VISION_HIDDEN)?;
    let mut qkv = matrix(ctx, patches, 3 * VISION_HIDDEN)?;
    let mut mlp = matrix(ctx, patches, VISION_INTERMEDIATE)?;
    let mut positions = ctx.allocate_output(Shape::new(vec![patches, 2]), DType::I32)?;

    ops::gemm(ctx, ops::GemmArgs::new(&pixels, &weights.patch_w, &mut projected))?;
    elementwise::bias_bf16_into(ctx, &projected, Some(&weights.patch_b), &mut current)?;
    preprocess::bilinear_position_add_bf16(
        ctx, &weights.pos_embed, VISION_POSITION_SIDE, [height, width], VISION_MERGE,
        &mut current, &mut positions,
    )?;
    let rotation = rope::prepare_vision_2d_rotation_table(
        ctx, patches, VISION_HEAD_DIM, 10_000.0, &buffer(&positions)?,
    )?;

    let first = &weights.blocks[0];
    ops::layer_norm(ctx, ops::LayerNormArgs::new(
        &current, &first.norm1_w, &first.norm1_b, &mut normed, eps,
    ))?;
    for (index, block) in weights.blocks.iter().enumerate() {
        ops::gemm(ctx, ops::GemmArgs::new(&normed, &block.qkv_w, &mut qkv))?;
        let parts = rope::split_qkv_bias_apply_vision_2d_precomputed(
            ctx, &qkv, &block.qkv_b, VISION_HEADS, VISION_HEAD_DIM, &rotation,
        )?;
        let attended = attend(ctx, &parts.q, &parts.k, &parts.v, patches)?;
        ops::gemm(ctx, ops::GemmArgs::new(&attended, &block.proj_w, &mut projected))?;
        ops::bias_residual_layer_norm(ctx, ops::BiasResidualLayerNormArgs::new(
            &projected, Some(&block.proj_b), &current, &block.norm2_w, &block.norm2_b,
            &mut spare, &mut normed, eps,
        ))?;
        std::mem::swap(&mut current, &mut spare);

        ops::gemm_bias_gelu(ctx, ops::GemmBiasGeluArgs {
            gemm: ops::GemmArgs::new(&normed, &block.fc1_w, &mut mlp), bias: &block.fc1_b,
        })?;
        ops::gemm(ctx, ops::GemmArgs::new(&mlp, &block.fc2_w, &mut projected))?;
        let (weight, bias) = weights.blocks.get(index + 1)
            .map(|next| (&next.norm1_w, &next.norm1_b))
            .unwrap_or((&weights.merger_norm_w, &weights.merger_norm_b));
        ops::bias_residual_layer_norm(ctx, ops::BiasResidualLayerNormArgs::new(
            &projected, Some(&block.fc2_b), &current, weight, bias, &mut spare, &mut normed, eps,
        ))?;
        std::mem::swap(&mut current, &mut spare);
    }

    let merge_area = VISION_MERGE * VISION_MERGE;
    let (rows, hidden) = (patches / merge_area, VISION_HIDDEN * merge_area);
    let merged = normed.reshape(vec![rows, hidden])?;
    let mut activated = matrix(ctx, rows, hidden)?;
    ops::gemm_bias_gelu(ctx, ops::GemmBiasGeluArgs {
        gemm: ops::GemmArgs::new(&merged, &weights.merger_fc1_w, &mut activated),
        bias: &weights.merger_fc1_b,
    })?;
    let mut output = matrix(ctx, rows, VISION_OUT_HIDDEN)?;
    ops::gemm(ctx, ops::GemmArgs::new(&activated, &weights.merger_fc2_w, &mut output))?;
    elementwise::bias_bf16(ctx, &output, Some(&weights.merger_fc2_b))
}

fn attend(ctx: &MusaContext, q: &Tensor, k: &Tensor, v: &Tensor, patches: usize) -> Result<Tensor> {
    const SCORE_ELEMENTS_PER_HEAD: usize = 1024 * 1024;
    let query_rows = (SCORE_ELEMENTS_PER_HEAD / patches).max(1);
    if patches <= query_rows {
        return attention::noncausal(ctx, q, k, v, VISION_HEADS, VISION_HEAD_DIM);
    }
    let result = matrix(ctx, patches, VISION_HIDDEN)?;
    let output = buffer(&result)?;
    let query = buffer(q)?;
    let row_bytes = VISION_HIDDEN * DType::BF16.size_in_bytes();
    for start in (0..patches).step_by(query_rows) {
        let rows = query_rows.min(patches - start);
        let (offset, bytes) = (start * row_bytes, rows * row_bytes);
        let slice = query.view(offset, bytes).map_err(Error::Other)?
            .as_tensor(Shape::new(vec![rows, VISION_HEADS, VISION_HEAD_DIM]), DType::BF16)
            .map_err(Error::Other)?;
        let attended = attention::noncausal(ctx, &slice, k, v, VISION_HEADS, VISION_HEAD_DIM)?;
        output.view(offset, bytes).map_err(Error::Other)?
            .copy_from_device_async(&buffer(&attended)?, bytes, ctx.stream()).map_err(Error::Other)?;
    }
    Ok(result)
}

fn matrix(ctx: &MusaContext, rows: usize, cols: usize) -> Result<Tensor> {
    ctx.allocate_output(Shape::new(vec![rows, cols]), DType::BF16)
}

fn buffer(tensor: &Tensor) -> Result<MusaBuffer> {
    MusaBuffer::from_tensor(tensor).map_err(Error::Other)
}
