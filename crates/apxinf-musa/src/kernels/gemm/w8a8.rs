//! W8A8 (INT8) operator contracts.
//!
//! The quantizer and fused producer surface is retained: an activation is
//! quantized per row and weights are output-major INT8 carrying one f32
//! dequantization scale per output channel. The consumer reads FP16 scales with
//! [`SCALE_PAD`] trailing zeros, so the model stores that copy once at pack
//! time and [`W8A8WeightView::scales_f16`] borrows it.
//!
//! This tree links no native INT8 GEMM. A caller that reaches the GEMM directly
//! receives a named gap; model code asks [`crate::ops::w8a8::tile_serves`]
//! first, gets false for every shape, and keeps the projection's BF16 copy.
//!
//! Signatures mirror `apxinf-cuda/src/kernels/gemm/w8a8.rs`, including the
//! private fields on [`W8A8Activation`]: a caller cannot fabricate one, which
//! is what keeps the quantized buffer, its row scales and its dimensions
//! agreeing with each other.

#[cfg(apxinf_musa_available)]
use apxinf_core::{DType, Device, Error, Shape};
use apxinf_core::{Result, Tensor};
#[cfg(apxinf_musa_available)]
use std::ffi::c_void;

use crate::buffer::MusaBuffer;
use crate::context::MusaContext;
#[cfg(apxinf_musa_available)]
use crate::error::musa_error;
#[cfg(apxinf_musa_available)]
use crate::ffi;
#[cfg(apxinf_musa_available)]
use crate::kernels::check_native;
#[cfg(apxinf_musa_available)]
use crate::kernels::contracts::checked_i32;
#[cfg(not(apxinf_musa_available))]
use crate::kernels::native_unavailable;
use crate::kernels::not_ported;

#[path = "w8a8_affine_norm.rs"]
mod affine_norm_quant;
pub use affine_norm_quant::norm_quantize_w8a8_activation;

#[path = "w8a8_norm.rs"]
mod norm_quant;
pub use norm_quant::{
    adaptive_gate_residual_rms_quantize_w8a8_activation, adaptive_rms_quantize_w8a8_activation,
};

#[cfg(all(test, apxinf_musa_available))]
#[path = "w8a8_norm_tests.rs"]
mod action_norm_tests;

#[cfg(all(test, apxinf_musa_available))]
#[path = "w8a8_affine_norm_tests.rs"]
mod encode_norm_tests;

/// How the activation's scales are produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W8A8ScaleMode {
    DynamicRowPerOutputChannel,
}

/// Physical weight layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W8A8Layout {
    OutputMajor,
}

/// Borrowed W8A8 weight view: keeps values, scales and layout in one value so
/// they cannot be mismatched at a call site.
#[derive(Clone, Copy)]
pub struct W8A8WeightView<'a> {
    pub values_i8: &'a MusaBuffer,
    /// The output-channel dequantization scales as the tile reads them: FP16,
    /// with [`SCALE_PAD`] trailing zeros. The model renders its f32 scales to
    /// this form once at pack time; the f32 -> FP16 rounding is
    /// round-to-nearest-even on either side, so the packed copy is
    /// bitwise-identical to converting the scales per GEMM.
    pub scales_f16: &'a MusaBuffer,
    pub input_dim: usize,
    pub output_dim: usize,
    pub scale_mode: W8A8ScaleMode,
    pub layout: W8A8Layout,
    /// Per-channel equalization factors the activation is multiplied by while
    /// it is quantized: `input_dim` f32, `1/c` in the SmoothQuant identity
    /// `x @ W^T == (x ./ c) @ (W .* c)^T`, paired with a weight whose
    /// contraction rows were folded by `c` at pack time. Fusing the multiply
    /// into the quantizer costs one cached vector load per lane instead of a
    /// separate elementwise pass. `None` quantizes the activation as-is.
    pub equalization_inv_c: Option<&'a Tensor>,
}

impl<'a> W8A8WeightView<'a> {
    /// Build the view. `scales_f32` is the cross-backend contract's f32 scale
    /// vector: CUDA consumes it, while this backend's tiles read FP16 scales
    /// and consume `scales_f16`. It is part of the signature so model code
    /// constructs the view identically on either backend.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        values_i8: &'a MusaBuffer,
        _scales_f32: &'a Tensor,
        scales_f16: &'a MusaBuffer,
        input_dim: usize,
        output_dim: usize,
        scale_mode: W8A8ScaleMode,
        layout: W8A8Layout,
        equalization_inv_c: Option<&'a Tensor>,
    ) -> Self {
        Self {
            values_i8,
            scales_f16,
            input_dim,
            output_dim,
            scale_mode,
            layout,
            equalization_inv_c,
        }
    }
}

/// A dynamically row-quantized activation, shareable by projections that
/// consume the same BF16 input (a transformer's gate and up, for example).
///
/// The fields are private so that only this module can build the triple and the
/// quantized buffer, its scales and its dimensions cannot disagree. `row_scales`
/// is **FP16**, not f32 as on CUDA, because the consumer reads it that way,
/// and it carries [`SCALE_PAD`] trailing zeros; `quantized` is `rows *
/// input_dim` INT8.
#[cfg_attr(not(apxinf_musa_available), allow(dead_code))]
pub struct W8A8Activation {
    quantized: MusaBuffer,
    row_scales: MusaBuffer,
    rows: usize,
    input_dim: usize,
}

/// Owner for the allocations a fused producer writes before it hands them to
/// [`W8A8Activation`]. The `hidden` stream is only present for producers whose
/// kernel writes the residual/normalized BF16 tensor back.
#[cfg(apxinf_musa_available)]
struct ProducerBuffers {
    hidden: Option<Tensor>,
    quantized: MusaBuffer,
    row_scales: MusaBuffer,
    rows_i32: i32,
    cols_i32: i32,
}

#[cfg(apxinf_musa_available)]
impl ProducerBuffers {
    fn allocate(
        ctx: &MusaContext,
        operation: &str,
        rows: usize,
        input_dim: usize,
        hidden: bool,
    ) -> Result<Self> {
        let elements = rows
            .checked_mul(input_dim)
            .ok_or_else(|| Error::Other(format!("{operation}: size overflow")))?;
        let hidden = if hidden {
            let bytes = elements
                .checked_mul(2)
                .ok_or_else(|| Error::Other(format!("{operation}: size overflow")))?;
            Some(
                crate::workspace::output_buffer(ctx, bytes)?
                    .as_tensor(Shape::new(vec![rows, input_dim]), DType::BF16)
                    .map_err(musa_error)?,
            )
        } else {
            None
        };
        let quantized = crate::workspace::output_buffer(ctx, elements)?;
        let row_scales =
            crate::workspace::output_buffer(ctx, padded_scale_bytes(rows, operation)?)?;
        Ok(Self {
            hidden,
            quantized,
            row_scales,
            rows_i32: checked_i32(operation, "rows", rows)?,
            cols_i32: checked_i32(operation, "cols", input_dim)?,
        })
    }

    fn hidden_ptr(&self) -> Result<*mut c_void> {
        match self.hidden.as_ref() {
            Some(t) => Ok(MusaBuffer::from_tensor(t).map_err(musa_error)?.ptr() as *mut c_void),
            None => Ok(std::ptr::null_mut()),
        }
    }

    fn into_activation(self, rows: usize, input_dim: usize) -> (Option<Tensor>, W8A8Activation) {
        (
            self.hidden,
            W8A8Activation {
                quantized: self.quantized,
                row_scales: self.row_scales,
                rows,
                input_dim,
            },
        )
    }
}

/// The FP16 zero pad both scale vectors carry past their length.
///
/// Must match `kW8A8ScalePad` in `kernels/custom/quantization.cuh` and the
/// model's packer. Public and
/// toolkit-independent because the model's packer sizes the FP16 weight-scale
/// copy by it (`musa_pi05/weights/int8_dynamic.rs`).
pub const SCALE_PAD: usize = 512;

/// Bytes of an FP16 scale vector holding `length` scales plus the pad.
#[cfg(apxinf_musa_available)]
fn padded_scale_bytes(length: usize, operation: &str) -> Result<usize> {
    length
        .checked_add(SCALE_PAD)
        .and_then(|entries| entries.checked_mul(2))
        .ok_or_else(|| Error::Other(format!("MUSA {operation} scale vector size overflow")))
}

/// Require a non-empty 2-D BF16 activation on this context's device.
#[cfg(apxinf_musa_available)]
fn activation_matrix(
    ctx: &MusaContext,
    activation: &Tensor,
    operation: &str,
) -> Result<(usize, usize)> {
    if activation.dtype() != DType::BF16 || activation.device() != Device::Musa(ctx.device_id()) {
        return Err(Error::Other(format!(
            "MUSA {operation} expects a BF16 activation on {}, got {} on {}",
            Device::Musa(ctx.device_id()),
            activation.dtype(),
            activation.device()
        )));
    }
    let dims = activation.shape().dims();
    if dims.len() != 2 || dims[0] == 0 || dims[1] == 0 {
        return Err(Error::Other(format!(
            "MUSA {operation} expects a non-empty 2-D activation, got {dims:?}"
        )));
    }
    Ok((dims[0], dims[1]))
}

/// INT8 GEMM over a BF16 activation, quantizing the activation on the way.
pub fn gemm_w8a8(
    ctx: &MusaContext,
    activation: &Tensor,
    weight: W8A8WeightView<'_>,
) -> Result<Tensor> {
    let quantized = quantize_w8a8_activation(ctx, activation, weight.equalization_inv_c)?;
    gemm_quantized_w8a8(ctx, &quantized, weight)
}

/// The equalization factors as a raw pointer, or the null pointer when this
/// projection carries no fold.
///
/// Both quantizers take the same optional `1/c` vector under the same
/// contract, so the check lives here rather than in two near-copies whose
/// messages could drift apart.
#[cfg(apxinf_musa_available)]
fn equalization_factors_ptr(
    ctx: &MusaContext,
    operation: &str,
    inv_c: Option<&Tensor>,
    input_dim: usize,
) -> Result<*const c_void> {
    let Some(factors) = inv_c else {
        return Ok(std::ptr::null());
    };
    if factors.dtype() != DType::F32
        || factors.device() != Device::Musa(ctx.device_id())
        || factors.shape().dims() != [input_dim]
    {
        return Err(Error::Other(format!(
            "MUSA {operation} expects the equalization factors to be {} f32 on {}, got {} {:?} on {}",
            input_dim,
            Device::Musa(ctx.device_id()),
            factors.dtype(),
            factors.shape().dims(),
            factors.device()
        )));
    }
    Ok(MusaBuffer::from_tensor(factors).map_err(musa_error)?.ptr() as *const c_void)
}

/// Row-quantize a BF16 activation to INT8.
///
/// `inv_c` is the activation half of a per-channel equalization fold:
/// `input_dim` f32 factors the row is multiplied by before its amax is
/// measured, or `None` to quantize as-is.
#[cfg(apxinf_musa_available)]
pub fn quantize_w8a8_activation(
    ctx: &MusaContext,
    activation: &Tensor,
    inv_c: Option<&Tensor>,
) -> Result<W8A8Activation> {
    let operation = "gemm::quantize_w8a8_activation";
    let (rows, input_dim) = activation_matrix(ctx, activation, operation)?;
    let source = MusaBuffer::from_tensor(activation).map_err(musa_error)?;
    let factors = equalization_factors_ptr(ctx, operation, inv_c, input_dim)?;
    let buffers = ProducerBuffers::allocate(ctx, operation, rows, input_dim, false)?;
    // SAFETY: `activation_matrix` established that the activation is a
    // contiguous 2-D BF16 tensor on this context's device, so `source` borrows
    // `rows * input_dim` readable bytes; `factors` is null or borrows the
    // validated `input_dim` f32 vector; `quantized` and `row_scales` are
    // allocations on the same device sized for the INT8 values and the padded
    // FP16 scales the kernel writes. The launch is asynchronous on
    // `ctx.stream()`, and every buffer it touches outlives the call.
    unsafe {
        check_native(
            ffi::custom::apxinf_musa_quantize_rows_bf16_int8(
                source.ptr() as *const c_void,
                buffers.quantized.ptr(),
                buffers.row_scales.ptr(),
                buffers.rows_i32,
                buffers.cols_i32,
                factors,
                ctx.stream().handle(),
            ),
            operation,
        )?;
    }
    Ok(buffers.into_activation(rows, input_dim).1)
}

/// No toolkit: report the gap, do not fall back.
#[cfg(not(apxinf_musa_available))]
pub fn quantize_w8a8_activation(
    _ctx: &MusaContext,
    _activation: &Tensor,
    _inv_c: Option<&Tensor>,
) -> Result<W8A8Activation> {
    Err(native_unavailable("gemm::quantize_w8a8_activation"))
}

/// GeGLU followed by row quantization, preserving BF16 intermediate rounding.
///
/// The down projection consumes `geglu(gate_up)` and then quantizes it; running
/// the activation and the quantizer as one kernel keeps the two-pass version's
/// arithmetic exactly (the product is rounded back to BF16 in registers before
/// its row is measured) while dropping the intermediate matrix. Widths or
/// alignments the fused kernel does not take keep the materialized path, which
/// is why this returns the same type either way.
#[cfg(apxinf_musa_available)]
pub fn quantize_w8a8_geglu_activation(
    ctx: &MusaContext,
    activation: &Tensor,
    inv_c: Option<&Tensor>,
) -> Result<W8A8Activation> {
    let operation = "gemm::quantize_w8a8_geglu_activation";
    let (rows, packed_dim) = activation_matrix(ctx, activation, operation)?;
    if packed_dim % 2 != 0 {
        return Err(Error::Other(format!(
            "MUSA {operation} requires an even gate/up width"
        )));
    }
    let input_dim = packed_dim / 2;
    let source = MusaBuffer::from_tensor(activation).map_err(musa_error)?;
    let factors = equalization_factors_ptr(ctx, operation, inv_c, input_dim)?;
    if input_dim % 8 != 0
        || input_dim > 16384
        || source.ptr() as usize % 16 != 0
        || factors as usize % 16 != 0
    {
        let activated = crate::kernels::activation::geglu_bf16(ctx, activation)?;
        return quantize_w8a8_activation(ctx, &activated, inv_c);
    }
    let buffers = ProducerBuffers::allocate(ctx, operation, rows, input_dim, false)?;
    // SAFETY: `activation_matrix` established that the activation is a
    // contiguous 2-D BF16 tensor on this context's device, so `source` borrows
    // `rows * 2 * input_dim` readable BF16 elements; `factors` is null or borrows
    // the validated `input_dim` f32 vector; `quantized` and `row_scales` are
    // allocations on the same device sized for the INT8 values and the padded
    // FP16 scales the kernel writes. The launch is asynchronous on
    // `ctx.stream()`, and every buffer it touches outlives the call.
    unsafe {
        check_native(
            ffi::custom::apxinf_musa_geglu_quantize_rows_bf16_int8(
                source.ptr() as *const c_void,
                buffers.quantized.ptr(),
                buffers.row_scales.ptr(),
                buffers.rows_i32,
                buffers.cols_i32,
                factors,
                ctx.stream().handle(),
            ),
            operation,
        )?;
    }
    Ok(buffers.into_activation(rows, input_dim).1)
}

/// No toolkit: report the gap, do not fall back.
#[cfg(not(apxinf_musa_available))]
pub fn quantize_w8a8_geglu_activation(
    _ctx: &MusaContext,
    _activation: &Tensor,
    _inv_c: Option<&Tensor>,
) -> Result<W8A8Activation> {
    Err(native_unavailable("gemm::quantize_w8a8_geglu_activation"))
}

/// Bias + GELU followed by row quantization, preserving BF16 intermediate rounding.
/// The measured 4352-column producer is fused; other widths and unaligned views
/// retain the unfused arithmetic.
#[cfg(apxinf_musa_available)]
pub fn quantize_w8a8_bias_gelu_activation(
    ctx: &MusaContext,
    activation: &Tensor,
    bias: Option<&Tensor>,
    inv_c: Option<&Tensor>,
) -> Result<W8A8Activation> {
    let operation = "gemm::quantize_w8a8_bias_gelu_activation";
    let (rows, input_dim) = activation_matrix(ctx, activation, operation)?;
    let bias_pointer = match bias {
        Some(bias) => {
            super::super::contracts::require_vector_bf16(ctx, bias, input_dim, operation, "bias")?;
            MusaBuffer::from_tensor(bias).map_err(musa_error)?.ptr() as *const c_void
        }
        None => std::ptr::null(),
    };
    let source = MusaBuffer::from_tensor(activation).map_err(musa_error)?;
    let factors = equalization_factors_ptr(ctx, operation, inv_c, input_dim)?;
    if input_dim != 4352
        || source.ptr() as usize % 16 != 0
        || factors as usize % 16 != 0
        || bias_pointer as usize % 16 != 0
    {
        let activated = crate::kernels::activation::bias_gelu_bf16(ctx, activation, bias)?;
        return quantize_w8a8_activation(ctx, &activated, inv_c);
    }
    let buffers = ProducerBuffers::allocate(ctx, operation, rows, input_dim, false)?;
    // SAFETY: `activation_matrix` established that the activation is a
    // contiguous 2-D BF16 tensor on this context's device, so `source` borrows
    // `rows * input_dim` readable BF16 elements; `bias_pointer` is null or
    // borrows a validated BF16 bias vector. `factors` is null or borrows the
    // validated `input_dim` f32 vector; `quantized` and `row_scales` are
    // allocations on the same device sized for the INT8 values and the padded
    // FP16 scales the kernel writes. The launch is asynchronous on
    // `ctx.stream()`, and every buffer it touches outlives the call.
    unsafe {
        check_native(
            ffi::custom::apxinf_musa_bias_gelu_quantize_rows_bf16_int8(
                source.ptr() as *const c_void,
                bias_pointer,
                buffers.quantized.ptr(),
                buffers.row_scales.ptr(),
                buffers.rows_i32,
                buffers.cols_i32,
                factors,
                ctx.stream().handle(),
            ),
            operation,
        )?;
    }
    Ok(buffers.into_activation(rows, input_dim).1)
}

/// No toolkit: report the gap, do not fall back.
#[cfg(not(apxinf_musa_available))]
pub fn quantize_w8a8_bias_gelu_activation(
    _ctx: &MusaContext,
    _activation: &Tensor,
    _bias: Option<&Tensor>,
    _inv_c: Option<&Tensor>,
) -> Result<W8A8Activation> {
    Err(native_unavailable(
        "gemm::quantize_w8a8_bias_gelu_activation",
    ))
}

/// INT8 GEMM over an already-quantized activation.
///
/// This tree links no native INT8 GEMM; a caller that reaches the operator
/// directly gets a named gap. Model code keeps the projection's BF16 copy and
/// uses the BF16 path instead.
pub fn gemm_quantized_w8a8(
    _ctx: &MusaContext,
    _activation: &W8A8Activation,
    _weight: W8A8WeightView<'_>,
) -> Result<Tensor> {
    Err(not_ported("gemm::gemm_quantized_w8a8"))
}

/// INT8 GEMM into a caller-provided BF16 `[rows, output_dim]` output.
pub fn gemm_quantized_w8a8_into(
    _ctx: &MusaContext,
    _activation: &W8A8Activation,
    _weight: W8A8WeightView<'_>,
    _output: &mut Tensor,
) -> Result<()> {
    Err(not_ported("gemm::gemm_quantized_w8a8_into"))
}

/// Fused `silu(gate) * up`, then row quantization.
pub fn quantize_w8a8_silu_mul_activation(
    _ctx: &MusaContext,
    _gate: &Tensor,
    _up: &Tensor,
) -> Result<W8A8Activation> {
    Err(not_ported("gemm::quantize_w8a8_silu_mul_activation"))
}

/// Adaptive layer norm, then row quantization.
pub fn adaptive_layer_norm_quantize_w8a8_activation(
    _ctx: &MusaContext,
    _input: &Tensor,
    _modulation: &Tensor,
    _eps: f32,
) -> Result<(Tensor, W8A8Activation)> {
    Err(not_ported(
        "gemm::adaptive_layer_norm_quantize_w8a8_activation",
    ))
}

#[cfg(all(test, apxinf_musa_available))]
mod tests {
    //! Device tests. They need a MUSA device, and `apxinf_musa_available` only
    //! records that the *toolkit* was found when this crate was built, so they
    //! are `#[ignore]`d, exactly as `gemm::bf16`'s are.
    //!
    //! ```text
    //! cargo test -p apxinf-musa --release --lib -- --ignored --nocapture
    //! ```

    use std::time::Instant;

    use apxinf_core::{DType, Graph, Shape, Tensor};

    use crate::buffer::MusaBuffer;
    use crate::context::MusaContext;
    use crate::kernels::test_support::{
        from_bf16_bits, gate_for, read_back, to_bf16_bits, upload, values,
    };

    use super::{
        gemm_quantized_w8a8, gemm_w8a8, quantize_w8a8_activation, quantize_w8a8_geglu_activation,
        W8A8Activation, W8A8Layout, W8A8ScaleMode, W8A8WeightView,
    };

    /// A device f32 vector: the equalization factors, which are f32 by contract.
    fn upload_f32(ctx: &MusaContext, values: &[f32]) -> Tensor {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let buffer = MusaBuffer::alloc_on(ctx, bytes.len()).expect("allocate factors");
        buffer.copy_from_host(&bytes).expect("upload factors");
        buffer
            .as_tensor(Shape::new(vec![values.len()]), DType::F32)
            .expect("view as f32")
    }

    /// The fused producer and the materialized chain must agree byte for byte:
    /// the fused kernel reproduces the intermediate BF16 rounding in registers,
    /// and the validated equalization alphas only hold for that arithmetic.
    #[test]
    #[ignore = "needs a MUSA device"]
    fn geglu_quantization_matches_the_materialized_chain_byte_for_byte() {
        let ctx = MusaContext::new(0).expect("MUSA device 0");
        for (rows, width) in [
            (10, 4096),
            (522, 16384),
            (3, 4104),
            (3, 8192),
            (3, 150),
            (3, 16392),
        ] {
            for case in 0..4 {
                let mut data = values(rows * width * 2, 41);
                if case == 1 {
                    data.fill(0.0);
                }
                if case == 2 {
                    data[0] = 128.0;
                    data[width] = 64.0;
                }
                let input = upload(&ctx, &data, Shape::new(vec![rows, width * 2]));
                let factors = upload_f32(
                    &ctx,
                    &(0..width)
                        .map(|i| 0.25 + (i % 13) as f32 * 0.2)
                        .collect::<Vec<_>>(),
                );
                let inv = if case == 3 { Some(&factors) } else { None };
                let materialized = crate::kernels::activation::geglu_bf16(&ctx, &input).unwrap();
                let expected = quantize_w8a8_activation(&ctx, &materialized, inv).unwrap();
                let actual = quantize_w8a8_geglu_activation(&ctx, &input, inv).unwrap();
                ctx.synchronize().unwrap();
                for (got, want, bytes) in [
                    (&actual.quantized, &expected.quantized, rows * width),
                    (
                        &actual.row_scales,
                        &expected.row_scales,
                        (rows + super::SCALE_PAD) * 2,
                    ),
                ] {
                    let mut got_bytes = vec![0; bytes];
                    let mut want_bytes = vec![0; bytes];
                    got.copy_to_host(&mut got_bytes).unwrap();
                    want.copy_to_host(&mut want_bytes).unwrap();
                    assert_eq!(
                        got_bytes, want_bytes,
                        "rows={rows} width={width} case={case}"
                    );
                }
            }
        }
    }

    /// Views the fused kernel cannot take must fall back, not refuse.
    #[test]
    #[ignore = "needs a MUSA device"]
    fn geglu_quantization_accepts_unaligned_views() {
        let ctx = MusaContext::new(0).unwrap();
        for (input_offset, factor_offset) in [(4, 0), (0, 4), (4, 4)] {
            let input_bytes: Vec<u8> = values(4 * 128, 41)
                .iter()
                .flat_map(|value| half::bf16::from_f32(*value).to_bits().to_le_bytes())
                .collect();
            let input_storage =
                MusaBuffer::alloc_on(&ctx, input_bytes.len() + input_offset).unwrap();
            let input_view = input_storage.view(input_offset, input_bytes.len()).unwrap();
            input_view.copy_from_host(&input_bytes).unwrap();
            let input = input_view
                .as_tensor(Shape::new(vec![4, 128]), DType::BF16)
                .unwrap();
            let factor_bytes: Vec<u8> = (0..64)
                .flat_map(|i| (0.5f32 + (i % 7) as f32 * 0.25).to_le_bytes())
                .collect();
            let factor_storage =
                MusaBuffer::alloc_on(&ctx, factor_bytes.len() + factor_offset).unwrap();
            let factor_view = factor_storage
                .view(factor_offset, factor_bytes.len())
                .unwrap();
            factor_view.copy_from_host(&factor_bytes).unwrap();
            let factors = factor_view
                .as_tensor(Shape::new(vec![64]), DType::F32)
                .unwrap();
            for inv in [None, Some(&factors)] {
                let materialized = crate::kernels::activation::geglu_bf16(&ctx, &input).unwrap();
                let expected = quantize_w8a8_activation(&ctx, &materialized, inv).unwrap();
                let actual = quantize_w8a8_geglu_activation(&ctx, &input, inv).unwrap();
                ctx.synchronize().unwrap();
                for (got, want, bytes) in [
                    (&actual.quantized, &expected.quantized, 4 * 64),
                    (
                        &actual.row_scales,
                        &expected.row_scales,
                        (4 + super::SCALE_PAD) * 2,
                    ),
                ] {
                    let mut got_bytes = vec![0; bytes];
                    let mut want_bytes = vec![0; bytes];
                    got.copy_to_host(&mut got_bytes).unwrap();
                    want.copy_to_host(&mut want_bytes).unwrap();
                    assert_eq!(
                        got_bytes, want_bytes,
                        "input_offset={input_offset} factor_offset={factor_offset}"
                    );
                }
            }
        }
    }

    fn assert_quantized_equal(actual: &W8A8Activation, expected: &W8A8Activation) {
        assert_eq!(
            (actual.rows, actual.input_dim),
            (expected.rows, expected.input_dim)
        );
        for (a, b, bytes) in [
            (
                &actual.quantized,
                &expected.quantized,
                actual.rows * actual.input_dim,
            ),
            (
                &actual.row_scales,
                &expected.row_scales,
                (actual.rows + super::SCALE_PAD) * 2,
            ),
        ] {
            let mut got = vec![0; bytes];
            let mut want = vec![0; bytes];
            a.copy_to_host(&mut got).unwrap();
            b.copy_to_host(&mut want).unwrap();
            assert_eq!(got, want);
        }
    }

    #[test]
    #[ignore = "needs a MUSA device"]
    fn bias_gelu_quantization_matches_unfused_bytes() {
        let ctx = MusaContext::new(0).unwrap();
        for (rows, width) in [
            (1, 8),
            (3, 150),
            (3, 4304),
            (512, 4352),
            (3, 8192),
            (3, 8200),
        ] {
            for case in 0..4 {
                let mut data = values(rows * width, 41);
                let mut bias_values = values(width, 19);
                if width == 4352 {
                    for row in data.chunks_mut(width) {
                        row[4304..].fill(0.0);
                    }
                    bias_values[4304..].fill(0.0);
                }
                if case == 1 {
                    data.fill(0.0);
                    bias_values.fill(0.0);
                }
                if case == 2 {
                    data[0] = 128.0;
                    data[1] = -128.0;
                }
                let input = upload(&ctx, &data, Shape::new(vec![rows, width]));
                let bias = upload(&ctx, &bias_values, Shape::new(vec![width]));
                let factors = upload_f32_scales(
                    &ctx,
                    &(0..width)
                        .map(|i| 0.25 + (i % 13) as f32 * 0.2)
                        .collect::<Vec<_>>(),
                );
                let bias = if case == 0 { None } else { Some(&bias) };
                let inv = if case == 3 { Some(&factors) } else { None };
                let activated =
                    crate::kernels::activation::bias_gelu_bf16(&ctx, &input, bias).unwrap();
                let expected = super::quantize_w8a8_activation(&ctx, &activated, inv).unwrap();
                let actual =
                    super::quantize_w8a8_bias_gelu_activation(&ctx, &input, bias, inv).unwrap();
                ctx.synchronize().unwrap();
                assert_quantized_equal(&actual, &expected);
            }
        }
        // Unaligned views must preserve the unfused path, including each
        // independently unaligned operand. Invalid bias metadata is rejected.
        for (input_offset, bias_offset, factor_offset) in [(4, 0, 0), (0, 2, 0), (0, 0, 4)] {
            let width = 4352;
            let data: Vec<u8> = values(3 * width, 42)
                .iter()
                .flat_map(|v| to_bf16_bits(*v).to_le_bytes())
                .collect();
            let storage = MusaBuffer::alloc_on(&ctx, data.len() + input_offset).unwrap();
            let view = storage.view(input_offset, data.len()).unwrap();
            view.copy_from_host(&data).unwrap();
            let input = view
                .as_tensor(Shape::new(vec![3, width]), DType::BF16)
                .unwrap();
            let bias_storage = MusaBuffer::alloc_on(&ctx, width * 2 + bias_offset).unwrap();
            let bias_view = bias_storage.view(bias_offset, width * 2).unwrap();
            bias_view.copy_from_host(&data[..width * 2]).unwrap();
            let bias = bias_view
                .as_tensor(Shape::new(vec![width]), DType::BF16)
                .unwrap();
            let factors: Vec<u8> = (0..width)
                .flat_map(|i| (0.25 + (i % 13) as f32 * 0.2).to_le_bytes())
                .collect();
            let factor_storage = MusaBuffer::alloc_on(&ctx, factors.len() + factor_offset).unwrap();
            let factor_view = factor_storage.view(factor_offset, factors.len()).unwrap();
            factor_view.copy_from_host(&factors).unwrap();
            let inv = factor_view
                .as_tensor(Shape::new(vec![width]), DType::F32)
                .unwrap();
            let activated =
                crate::kernels::activation::bias_gelu_bf16(&ctx, &input, Some(&bias)).unwrap();
            let expected = super::quantize_w8a8_activation(&ctx, &activated, Some(&inv)).unwrap();
            let actual =
                super::quantize_w8a8_bias_gelu_activation(&ctx, &input, Some(&bias), Some(&inv))
                    .unwrap();
            ctx.synchronize().unwrap();
            assert_quantized_equal(&actual, &expected);
            let bad_bias = upload(&ctx, &[0.0], Shape::new(vec![1]));
            assert!(
                super::quantize_w8a8_bias_gelu_activation(&ctx, &input, Some(&bad_bias), None)
                    .is_err()
            );
        }
    }

    #[test]
    #[ignore = "needs MP22"]
    fn bias_gelu_quantization_graph_replays_changed_inputs() {
        if !int8_tiles_built() {
            return;
        }
        use std::sync::Arc;
        let ctx = Arc::new(MusaContext::new(0).unwrap());
        let (rows, width) = (512, 4352);
        let data = values(rows * width, 19);
        let input = upload(&ctx, &data, Shape::new(vec![rows, width]));
        let bias = upload(&ctx, &values(width, 20), Shape::new(vec![width]));
        let factors = upload_f32_scales(&ctx, &vec![0.75; width]);
        for inv in [None, Some(&factors)] {
            let a_workspace =
                crate::workspace::GraphWorkspace::new(rows * width * 4 + 8192, 0).unwrap();
            let b_workspace =
                crate::workspace::GraphWorkspace::new(rows * width + 8192, 0).unwrap();
            let (a_graph, expected) =
                crate::kernels::test_support::capture_with_output(ctx.clone(), || {
                    crate::kernels::test_support::with_workspace(a_workspace, || {
                        let activated =
                            crate::kernels::activation::bias_gelu_bf16(&ctx, &input, Some(&bias))?;
                        super::quantize_w8a8_activation(&ctx, &activated, inv)
                    })
                })
                .unwrap();
            let (b_graph, actual) =
                crate::kernels::test_support::capture_with_output(ctx.clone(), || {
                    crate::kernels::test_support::with_workspace(b_workspace, || {
                        super::quantize_w8a8_bias_gelu_activation(&ctx, &input, Some(&bias), inv)
                    })
                })
                .unwrap();
            for sign in [1.0, -1.0, 0.0, -1.0].into_iter().cycle().take(16) {
                let bytes: Vec<u8> = data
                    .iter()
                    .flat_map(|v| to_bf16_bits(*v * sign).to_le_bytes())
                    .collect();
                MusaBuffer::from_tensor(&input)
                    .unwrap()
                    .copy_from_host(&bytes)
                    .unwrap();
                let bias_bytes: Vec<u8> = (0..width)
                    .flat_map(|i| to_bf16_bits(sign * (i % 7) as f32 * 0.1).to_le_bytes())
                    .collect();
                MusaBuffer::from_tensor(&bias)
                    .unwrap()
                    .copy_from_host(&bias_bytes)
                    .unwrap();
                ctx.synchronize().unwrap();
                a_graph.replay().unwrap();
                b_graph.replay().unwrap();
                ctx.synchronize().unwrap();
                assert_quantized_equal(&actual, &expected);
            }
            let n = 1152;
            let weight = upload_int8(&ctx, &int8_values(n * width, 123));
            let scales = column_scales(n);
            let scales_f32 = upload_f32_scales(&ctx, &scales);
            let scales_f16 = upload_f16_scales(&ctx, &scales);
            let view = W8A8WeightView::new(
                &weight,
                &scales_f32,
                &scales_f16,
                width,
                n,
                W8A8ScaleMode::DynamicRowPerOutputChannel,
                W8A8Layout::OutputMajor,
                inv,
            );
            let a = gemm_quantized_w8a8(&ctx, &actual, view).unwrap();
            let b = gemm_quantized_w8a8(&ctx, &expected, view).unwrap();
            ctx.synchronize().unwrap();
            assert_eq!(read_back(&a), read_back(&b));
        }
    }

    /// Whether this build links native INT8 tiles. This tree links none, so the
    /// cases that need them skip rather than reporting a device-less build as a
    /// failure.
    fn int8_tiles_built() -> bool {
        false
    }

    /// Deterministic INT8 values spread over `[-127, 127]`.
    fn int8_values(count: usize, mut seed: u32) -> Vec<i8> {
        (0..count)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (((seed >> 9) % 255) as i32 - 127) as i8
            })
            .collect()
    }

    fn f16_bits(value: f32) -> u16 {
        half::f16::from_f32(value).to_bits()
    }

    fn f16_value(bits: u16) -> f32 {
        half::f16::from_bits(bits).to_f32()
    }

    /// An INT8 operand buffer: the GEMM ABI takes a raw pointer, not a view.
    fn upload_int8(ctx: &MusaContext, values: &[i8]) -> MusaBuffer {
        let bytes: Vec<u8> = values.iter().map(|value| *value as u8).collect();
        let buffer = MusaBuffer::alloc_on(ctx, bytes.len()).expect("allocate INT8 operand");
        buffer.copy_from_host(&bytes).expect("upload INT8 operand");
        buffer
    }

    /// An FP16 scale vector with the 512-entry zero pad the tile's guarded load
    /// may read.
    fn upload_f16_scales(ctx: &MusaContext, scales: &[f32]) -> MusaBuffer {
        let mut bytes: Vec<u8> = scales
            .iter()
            .flat_map(|value| f16_bits(*value).to_le_bytes())
            .collect();
        bytes.resize(bytes.len() + 512 * 2, 0);
        let buffer = MusaBuffer::alloc_on(ctx, bytes.len()).expect("allocate scales");
        buffer.copy_from_host(&bytes).expect("upload scales");
        buffer
    }

    /// An f32 vector, the shape the weights' column scales arrive in.
    fn upload_f32_scales(ctx: &MusaContext, scales: &[f32]) -> Tensor {
        let bytes: Vec<u8> = scales
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let buffer = MusaBuffer::alloc_on(ctx, bytes.len()).expect("allocate f32 scales");
        buffer.copy_from_host(&bytes).expect("upload f32 scales");
        buffer
            .as_tensor(Shape::new(vec![scales.len()]), DType::F32)
            .expect("view as f32")
    }

    /// Per-row scales with enough spread that a swapped or dropped row shows.
    fn row_scales(rows: usize) -> Vec<f32> {
        (0..rows)
            .map(|row| 0.0039 + 0.0007 * (row % 7) as f32)
            .collect()
    }

    fn column_scales(columns: usize) -> Vec<f32> {
        (0..columns)
            .map(|column| 0.0021 + 0.0004 * (column % 5) as f32)
            .collect()
    }

    /// The leading and trailing rows: the adapter splits a shape that ends
    /// mid-tile (`M = 522` into `512 + 10`), so the tail carries as much signal
    /// as the head.
    fn sampled_rows(m: usize) -> Vec<usize> {
        let head = m.min(8);
        let mut sampled: Vec<usize> = (0..head).collect();
        for row in m.saturating_sub(8)..m {
            if !sampled.contains(&row) {
                sampled.push(row);
            }
        }
        sampled
    }

    /// The GEMM and its dequantization epilogue against an integer reference.
    ///
    /// Both operands and both scale vectors are supplied exactly, so the only
    /// error this can report is the tile's own -- the activation quantizer is
    /// not on this path.
    fn check_quantized_gemm(ctx: &MusaContext, m: usize, k: usize, n: usize) {
        let a_values = int8_values(m * k, 0x1234_5678);
        let b_values = int8_values(n * k, 0x0bad_c0de);
        let a_scales = row_scales(m);
        let b_scales = column_scales(n);

        let activation = W8A8Activation {
            quantized: upload_int8(ctx, &a_values),
            row_scales: upload_f16_scales(ctx, &a_scales),
            rows: m,
            input_dim: k,
        };
        let b_buffer = upload_int8(ctx, &b_values);
        let b_scale_tensor = upload_f32_scales(ctx, &b_scales);
        let b_scales_f16 = upload_f16_scales(ctx, &b_scales);
        let weight = W8A8WeightView::new(
            &b_buffer,
            &b_scale_tensor,
            &b_scales_f16,
            k,
            n,
            W8A8ScaleMode::DynamicRowPerOutputChannel,
            W8A8Layout::OutputMajor,
            None,
        );

        let out = gemm_quantized_w8a8(ctx, &activation, weight).expect("INT8 gemm");
        ctx.stream().synchronize().expect("synchronise");
        assert_eq!(out.shape().dims(), &[m, n]);
        assert_eq!(out.dtype(), DType::BF16);
        let got = read_back(&out);

        let tolerance = gate_for(&got).max(1.0e-3);
        let mut worst = 0.0f32;
        for &row in &sampled_rows(m) {
            let a_scale = f16_value(f16_bits(a_scales[row]));
            for column in 0..n.min(8) {
                let b_scale = f16_value(f16_bits(b_scales[column]));
                let mut sum = 0i64;
                for inner in 0..k {
                    sum += i64::from(a_values[row * k + inner])
                        * i64::from(b_values[column * k + inner]);
                }
                let expected = f64::from(a_scale) * f64::from(b_scale) * sum as f64;
                let error = (f64::from(got[row * n + column]) - expected).abs() as f32;
                worst = worst.max(error);
                assert!(
                    error <= tolerance,
                    "[{m}x{k}]@[{k}x{n}] out[{row}][{column}]: {} vs {expected}, \
                     abs {error:.3e} > {tolerance:.3e}",
                    got[row * n + column]
                );
            }
        }
        println!(
            "  [{m:>4} x {k:>5}] @ [{k:>5} x {n:>5}]  worst abs {worst:.3e} (gate {tolerance:.3e})"
        );
    }

    #[test]
    #[ignore = "needs a MUSA device"]
    fn w8a8_quantized_gemm_matches_an_integer_reference() {
        if !int8_tiles_built() {
            eprintln!(
                "skipping: this build links no native INT8 tile; the device is {}",
                crate::MUSA_ARCH
            );
            return;
        }
        let ctx = MusaContext::new(0).expect("MUSA device 0");
        // The last two are the `(n, k)` pairs the removed tail override table
        // named, at the `m = 522` row split. The first-but-one is the action
        // expert's bare `m = 10` qkv.
        for (m, k, n) in [
            (10, 2560, 2560),
            (128, 1152, 1152),
            (256, 2048, 2048),
            (522, 2048, 2048),
            (522, 2048, 16384),
            (522, 2560, 2048),
            (522, 16384, 2048), // encode down: M-fast main plus the ten-row tail
            (10, 1024, 2560),
            (522, 2048, 2560),
            (522, 1024, 2560),
        ] {
            check_quantized_gemm(&ctx, m, k, n);
        }
    }

    #[test]
    #[ignore = "needs MP22"]
    fn w8a8_encode_down_graph_replays_changed_inputs() {
        if !int8_tiles_built() {
            return;
        }
        let ctx = std::sync::Arc::new(MusaContext::new(0).unwrap());
        let (m, k, n) = (522, 16384, 2048);
        let av = int8_values(m * k, 123);
        let bv = int8_values(n * k, 456);
        let activation = W8A8Activation {
            quantized: upload_int8(&ctx, &av),
            row_scales: upload_f16_scales(&ctx, &row_scales(m)),
            rows: m,
            input_dim: k,
        };
        let b = upload_int8(&ctx, &bv);
        let scales = column_scales(n);
        let f32_scales = upload_f32_scales(&ctx, &scales);
        let f16_scales = upload_f16_scales(&ctx, &scales);
        let weight = W8A8WeightView::new(
            &b,
            &f32_scales,
            &f16_scales,
            k,
            n,
            W8A8ScaleMode::DynamicRowPerOutputChannel,
            W8A8Layout::OutputMajor,
            None,
        );
        // Warm both main and tail modules before capture. The integer-reference
        // test above separately checks this shape's arithmetic and row split.
        let reference = gemm_quantized_w8a8(&ctx, &activation, weight).unwrap();
        ctx.synchronize().unwrap();
        let expected = read_back(&reference);
        let arena =
            crate::workspace::ExecutionSession::with_capacity(1 << 23, ctx.device_id()).unwrap();
        arena
            .prepare(|| gemm_quantized_w8a8(&ctx, &activation, weight))
            .unwrap();
        let run = || arena.run(|| gemm_quantized_w8a8(&ctx, &activation, weight));
        let (graph, out) =
            crate::kernels::test_support::capture_with_output(std::sync::Arc::clone(&ctx), run)
                .unwrap();
        for sign in [1i8, -1, 0, -1].into_iter().cycle().take(16) {
            let changed: Vec<u8> = av.iter().map(|value| (*value * sign) as u8).collect();
            activation.quantized.copy_from_host(&changed).unwrap();
            ctx.synchronize().unwrap();
            graph.replay().unwrap();
            ctx.synchronize().unwrap();
            let got = read_back(&out);
            assert!(got
                .iter()
                .zip(&expected)
                .all(|(a, b)| *a == *b * f32::from(sign)));
        }
    }

    /// The whole operator, quantizer included: the activation arrives BF16 and
    /// the kernel row-quantizes it, so the reference quantizes it the same way.
    /// `equalization` is the per-channel `1/c` fold the quantizer applies, or
    /// `None`.
    fn check_full_gemm(
        ctx: &MusaContext,
        m: usize,
        k: usize,
        n: usize,
        equalization: Option<&[f32]>,
    ) {
        let activation_values = values(m * k, 0x5eed_1234);
        let activation = upload(ctx, &activation_values, Shape::new(vec![m, k]));
        let b_values = int8_values(n * k, 0x0bad_c0de);
        let b_scales = column_scales(n);
        let b_buffer = upload_int8(ctx, &b_values);
        let b_scale_tensor = upload_f32_scales(ctx, &b_scales);
        let b_scales_f16 = upload_f16_scales(ctx, &b_scales);
        let inv_c_tensor = equalization.map(|factors| upload_f32_scales(ctx, factors));
        let weight = W8A8WeightView::new(
            &b_buffer,
            &b_scale_tensor,
            &b_scales_f16,
            k,
            n,
            W8A8ScaleMode::DynamicRowPerOutputChannel,
            W8A8Layout::OutputMajor,
            inv_c_tensor.as_ref(),
        );

        let out = gemm_w8a8(ctx, &activation, weight).expect("INT8 gemm");
        ctx.stream().synchronize().expect("synchronise");
        assert_eq!(out.shape().dims(), &[m, n]);
        let got = read_back(&out);

        // `quantize_rows_bf16_int8_kernel` replicated: per-row amax over the
        // bf16 input (times the equalization factors when they are set, the
        // product rounded back to bf16 exactly as the kernel does), scale
        // `max(amax / 127, 1e-12)`, `round(x / scale)` clamped
        // to `[-128, 127]`. The quantizer divides by the f32 scale but stores its
        // FP16 rounding, which is what the epilogue multiplies back.
        let scaled = |row: usize, column: usize| {
            from_bf16_bits(to_bf16_bits(
                from_bf16_bits(to_bf16_bits(activation_values[row * k + column]))
                    * equalization.map_or(1.0, |factors| factors[column]),
            ))
        };
        let mut quantized = vec![0i8; m * k];
        let mut scales = vec![0.0f32; m];
        for row in 0..m {
            let mut amax = 0.0f32;
            for inner in 0..k {
                amax = amax.max(scaled(row, inner).abs());
            }
            let scale = (amax / 127.0).max(1.0e-12);
            scales[row] = scale;
            for inner in 0..k {
                let quantized_value = (scaled(row, inner) / scale).round().clamp(-128.0, 127.0);
                quantized[row * k + inner] = quantized_value as i8;
            }
        }

        let tolerance = gate_for(&got).max(1.0e-3);
        let mut worst = 0.0f32;
        for &row in &sampled_rows(m) {
            let a_scale = f16_value(f16_bits(scales[row]));
            for column in 0..n.min(8) {
                let b_scale = f16_value(f16_bits(b_scales[column]));
                let mut sum = 0i64;
                for inner in 0..k {
                    sum += i64::from(quantized[row * k + inner])
                        * i64::from(b_values[column * k + inner]);
                }
                let expected = f64::from(a_scale) * f64::from(b_scale) * sum as f64;
                let error = (f64::from(got[row * n + column]) - expected).abs() as f32;
                worst = worst.max(error);
                assert!(
                    error <= tolerance,
                    "[{m}x{k}]@[{k}x{n}] out[{row}][{column}]: {} vs {expected}, \
                     abs {error:.3e} > {tolerance:.3e}",
                    got[row * n + column]
                );
            }
        }
        println!(
            "  [{m:>4} x {k:>5}] @ [{k:>5} x {n:>5}]  worst abs {worst:.3e} (gate {tolerance:.3e})"
        );
    }

    #[test]
    #[ignore = "needs a MUSA device"]
    fn w8a8_gemm_quantizes_the_activation_like_the_reference() {
        if !int8_tiles_built() {
            eprintln!(
                "skipping: this build links no native INT8 tile; the device is {}",
                crate::MUSA_ARCH
            );
            return;
        }
        let ctx = MusaContext::new(0).expect("MUSA device 0");
        for (m, k, n) in [
            (10, 2560, 2560),
            (256, 2048, 2048),
            (522, 2048, 2048),
            (522, 2048, 16384),
        ] {
            check_full_gemm(&ctx, m, k, n, None);
        }
    }

    /// The equalization fold: a non-uniform `1/c` vector must change both the
    /// measured amax and the quantized values exactly as the reference's
    /// pre-multiplied copy does. Includes the down projection's `k = 16384`,
    /// the shape the fold runs on in the model.
    #[test]
    #[ignore = "needs a MUSA device"]
    fn w8a8_gemm_applies_the_equalization_factors() {
        if !int8_tiles_built() {
            eprintln!(
                "skipping: this build links no native INT8 tile; the device is {}",
                crate::MUSA_ARCH
            );
            return;
        }
        let ctx = MusaContext::new(0).expect("MUSA device 0");
        for (m, k, n) in [(522, 2048, 2048), (522, 2048, 16384)] {
            // Positive, non-uniform, and not a power of two per channel: a
            // factor that only rescales the row uniformly would leave the
            // quantized values unchanged and test nothing.
            let factors: Vec<f32> = (0..k)
                .map(|column| 0.3 + (column % 13) as f32 * 0.31)
                .collect();
            check_full_gemm(&ctx, m, k, n, Some(&factors));
        }
    }

    /// Timing for the four GEMMs one pi0.5 L1 encode layer runs, through the
    /// operator the model calls -- quantizer and GEMM included.
    #[test]
    #[ignore = "needs a MUSA device"]
    fn w8a8_gemm_encode_shapes_throughput() {
        if !int8_tiles_built() {
            eprintln!(
                "skipping: this build links no native INT8 tile; the device is {}",
                crate::MUSA_ARCH
            );
            return;
        }
        let ctx = &MusaContext::new(0).expect("MUSA device 0");
        // (m, n, k) for qkv, o_proj, gate_up and down of one encode layer.
        for (m, n, k) in [
            (522, 2560, 2048),
            (522, 2048, 2048),
            (522, 32768, 2048),
            (522, 2048, 16384),
        ] {
            let activation_values = values(m * k, 0x5eed_1234);
            let activation = upload(ctx, &activation_values, Shape::new(vec![m, k]));
            let b_values = int8_values(n * k, 0x0bad_c0de);
            let b_scales = column_scales(n);
            let b_buffer = upload_int8(ctx, &b_values);
            let b_scale_tensor = upload_f32_scales(ctx, &b_scales);
            let b_scales_f16 = upload_f16_scales(ctx, &b_scales);
            let weight = W8A8WeightView::new(
                &b_buffer,
                &b_scale_tensor,
                &b_scales_f16,
                k,
                n,
                W8A8ScaleMode::DynamicRowPerOutputChannel,
                W8A8Layout::OutputMajor,
                None,
            );

            for _ in 0..5 {
                let _ = gemm_w8a8(ctx, &activation, weight).expect("warmup");
            }
            ctx.stream().synchronize().expect("synchronise");

            let iterations = 20;
            let start = Instant::now();
            for _ in 0..iterations {
                let _ = gemm_w8a8(ctx, &activation, weight).expect("timed");
            }
            ctx.stream().synchronize().expect("synchronise");
            let elapsed = start.elapsed().as_secs_f64() / f64::from(iterations);
            let flops = 2.0 * m as f64 * n as f64 * k as f64;
            println!(
                "  [{m:>4} x {k:>5}] @ [{k:>5} x {n:>5}]  {:.4} ms  {:.2} TOPS  \
                 (tile mode {:?})",
                elapsed * 1.0e3,
                flops / elapsed / 1.0e12,
                "unavailable"
            );
        }
    }
}
