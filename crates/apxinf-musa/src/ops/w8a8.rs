//! The W8A8 (dynamic INT8) operator surface.
//!
//! PI0.5's INT8 route reaches the device through these names rather than
//! through the generic GEMM contract's `GemmQuantization::W8A8` arm, because
//! the operand contract differs in one place that costs time on every call:
//! upstream's typed GEMM carries f32 row scales of `[rows]`, while this
//! backend reads FP16 scales and indexes a vector with [`W8A8_SCALE_PAD`]
//! trailing zeros. Serving the generic arm would convert scales per GEMM —
//! over a thousand calls per traversal — so the quantizer here writes exactly
//! the padded FP16 vector the consumer reads.
//!
//! The quantizer surface is retained, but this build has no native INT8 GEMM:
//! [`tile_serves`] answers false for every shape, and a checkpoint that reaches
//! the GEMM directly reports a named gap. Model code keeps every projection's
//! BF16 copy and runs the BF16 path instead.

use apxinf_core::{Result, Tensor};

use crate::kernels::elementwise;
use crate::kernels::gemm as gemm_kernels;
use crate::MusaContext;

pub use crate::kernels::gemm::{
    W8A8Activation, W8A8Layout, W8A8ScaleMode, W8A8WeightView, W8A8_SCALE_PAD,
};

/// Row-quantize a BF16 `[rows, input_dim]` activation.
///
/// `inv_c` is the activation half of a per-channel equalization fold:
/// `input_dim` f32 factors the row is multiplied by before its amax is
/// measured, paired with a weight whose contraction rows were folded by `c` at
/// pack time. `None` quantizes the activation as-is.
pub fn quantize(
    ctx: &MusaContext,
    activation: &Tensor,
    inv_c: Option<&Tensor>,
) -> Result<W8A8Activation> {
    gemm_kernels::quantize_w8a8_activation(ctx, activation, inv_c)
}

/// INT8 GEMM over an already-quantized activation, into a caller-provided
/// BF16 `[rows, output_dim]` output.
pub fn gemm_quantized(
    ctx: &MusaContext,
    activation: &W8A8Activation,
    weight: W8A8WeightView<'_>,
    out: &mut Tensor,
) -> Result<()> {
    gemm_kernels::gemm_quantized_w8a8_into(ctx, activation, weight, out)
}

/// `out = activation @ weight`, quantizing the activation on the way.
///
/// The two-projection case that shares one activation (a transformer's gate and
/// up) is served better by [`quantize`] once and [`gemm_quantized`] twice.
pub fn gemm(
    ctx: &MusaContext,
    activation: &Tensor,
    weight: W8A8WeightView<'_>,
    out: &mut Tensor,
) -> Result<()> {
    let quantized = quantize(ctx, activation, weight.equalization_inv_c)?;
    gemm_quantized(ctx, &quantized, weight, out)
}

/// `out = geglu(gate_up) @ weight`, with the activation quantized as it is
/// produced.
///
/// `gate_up` is the packed `[rows, 2 * input_dim]` projection output. The
/// fused producer applies the weight view's equalization factors while it
/// measures each row, so the down projection's per-channel fold costs no extra
/// pass; widths and alignments the fused kernel does not take fall back to a
/// materialized GeGLU and [`gemm`], which computes the same thing.
pub fn gemm_geglu(
    ctx: &MusaContext,
    gate_up: &Tensor,
    weight: W8A8WeightView<'_>,
    out: &mut Tensor,
) -> Result<()> {
    let quantized =
        gemm_kernels::quantize_w8a8_geglu_activation(ctx, gate_up, weight.equalization_inv_c)?;
    gemm_quantized(ctx, &quantized, weight, out)
}

/// `out = bias_gelu(input) @ weight`, with the activation quantized as it is
/// produced.
///
/// Mirrors [`gemm_geglu`] for the vision MLP's FC1->FC2 chain: the fused
/// producer applies the weight view's equalization factors while it measures
/// each row, so the BF16 intermediate never lands in the arena. Callers
/// without a fused kernel materialize with the pointwise operator and take
/// [`gemm`] instead.
pub fn gemm_bias_gelu(
    ctx: &MusaContext,
    input: &Tensor,
    bias: Option<&Tensor>,
    weight: W8A8WeightView<'_>,
    out: &mut Tensor,
) -> Result<()> {
    let quantized = gemm_kernels::quantize_w8a8_bias_gelu_activation(
        ctx,
        input,
        bias,
        weight.equalization_inv_c,
    )?;
    gemm_quantized(ctx, &quantized, weight, out)
}

/// INT8 GEMM over an already-quantized activation, allocating the BF16 output.
///
/// Serves model code that holds a [`W8A8Activation`] from a fused producer and
/// owns the result's lifetime itself; the typed operator surface otherwise
/// hands every operator a caller-owned output.
pub fn gemm_quantized_alloc(
    ctx: &MusaContext,
    activation: &W8A8Activation,
    weight: W8A8WeightView<'_>,
) -> Result<Tensor> {
    gemm_kernels::gemm_quantized_w8a8(ctx, activation, weight)
}

/// Whether this build serves a native INT8 contraction of `[rows, k] @ [k, n]`.
///
/// No tile is linked in this tree, so every shape answers false. The model asks
/// this before committing a projection to INT8 and keeps a BF16 copy when the
/// answer is false.
pub fn tile_serves(_n: usize, _k: usize) -> bool {
    false
}

/// Multiply a BF16 matrix by a per-channel f32 scale vector.
///
/// The activation half of the equalization fold for a projection whose input
/// has no RMS norm in front of it; the fused quantizer applies the same factor
/// itself, so this is only for the BF16 fallback combination.
pub fn mul_channels(
    ctx: &MusaContext,
    input: &Tensor,
    channel_scale: &Tensor,
    out: &mut Tensor,
) -> Result<()> {
    elementwise::mul_channels_bf16_into(ctx, input, channel_scale, out)
}

#[cfg(test)]
mod tests {
    use super::tile_serves;

    #[test]
    fn no_shape_claims_a_native_int8_tile() {
        // The quantizers remain, but this build links no INT8 GEMM, so every
        // projection keeps its BF16 copy.
        for (n, k) in [
            (1152, 1152),
            (4352, 4352),
            (2048, 64),
            (1152, 588),
            (32, 32),
            (4304, 4304),
            (0, 64),
        ] {
            assert!(!tile_serves(n, k));
        }
    }
}
