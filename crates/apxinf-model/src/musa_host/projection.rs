use apxinf_core::{DType, Error, Result, Tensor};
use apxinf_loader::safetensors::CheckpointReader;
use apxinf_musa::{
    kernels::{activation, elementwise, gemm, norm},
    transfers, MusaContext,
};

pub(super) fn weight(reader: &mut CheckpointReader, name: &str, dims: &[usize]) -> Result<Tensor> {
    let t = reader
        .take(name)
        .map_err(Error::Other)?
        .ok_or_else(|| Error::Other(format!("missing HOST tensor {name}")))?;
    if t.dtype() != DType::BF16 || t.shape().dims() != dims {
        return Err(Error::Other(format!(
            "expected BF16 {dims:?} at {name}, got {} {:?}",
            t.dtype(),
            t.shape().dims()
        )));
    }
    Ok(t)
}

/// Convert checkpoint [out,in] BF16 weights to GEMM's contiguous [in,out].
pub(super) fn matrix_weight(
    ctx: &MusaContext,
    reader: &mut CheckpointReader,
    prefix: &str,
    input: usize,
    output: usize,
) -> Result<Tensor> {
    let source = weight(reader, &format!("{prefix}.weight"), &[output, input])?;
    matrix_from_weight(ctx, &source)
}

/// Flatten convolution input axes, then materialize GEMM's transposed matrix.
pub(super) fn matrix_from_weight(ctx: &MusaContext, source: &Tensor) -> Result<Tensor> {
    let output = source
        .shape()
        .dims()
        .first()
        .copied()
        .filter(|n| *n > 0)
        .ok_or_else(|| Error::Other("empty HOST projection".into()))?;
    let input = source.numel() / output;
    let values = source.as_bf16()?;
    let mut transposed = vec![half::bf16::ZERO; values.len()];
    // Keep the strided destination stores cache-local for the 10k-wide FFN.
    for first in (0..input).step_by(32) {
        let end = (first + 32).min(input);
        for y in 0..output {
            for x in first..end {
                transposed[x * output + y] = values[y * input + x];
            }
        }
    }
    transfers::to_device(
        &Tensor::from_bf16((input, output), &transposed)?,
        ctx.device_id(),
    )
}

pub(super) struct Linear {
    pub(super) weight: Tensor,
    pub(super) bias: Tensor,
}

impl Linear {
    pub(super) fn load(
        ctx: &MusaContext,
        reader: &mut CheckpointReader,
        prefix: &str,
        input: usize,
        output: usize,
    ) -> Result<Self> {
        let kernel = matrix_weight(ctx, reader, prefix, input, output)?;
        let bias = weight(reader, &format!("{prefix}.bias"), &[output])?;
        Ok(Self {
            weight: kernel,
            bias: transfers::to_device(&bias, ctx.device_id())?,
        })
    }

    pub(super) fn load_qkv(
        ctx: &MusaContext,
        reader: &mut CheckpointReader,
        prefix: &str,
        input: usize,
        output: usize,
    ) -> Result<Self> {
        // Build KN directly, keeping inner writes contiguous and the small row tile in cache.
        let mut packed = vec![half::bf16::ZERO; input * 3 * output];
        let mut biases = Vec::with_capacity(3 * output);
        for (j, proj) in ["q", "k", "v"].iter().enumerate() {
            let w = weight(reader, &format!("{prefix}.{proj}.weight"), &[output, input])?;
            let source = w.as_bf16()?;
            for o0 in (0..output).step_by(32) {
                for i0 in (0..input).step_by(32) {
                    for i in i0..(i0 + 32).min(input) {
                        let dest = i * 3 * output + j * output;
                        for o in o0..(o0 + 32).min(output) {
                            packed[dest + o] = source[o * input + i];
                        }
                    }
                }
            }
            let b = weight(reader, &format!("{prefix}.{proj}.bias"), &[output])?;
            biases.extend_from_slice(b.as_bf16()?);
        }
        Ok(Self {
            weight: transfers::to_device(
                &Tensor::from_bf16((input, 3 * output), &packed)?,
                ctx.device_id(),
            )?,
            bias: transfers::to_device(
                &Tensor::from_bf16(vec![3 * output], &biases)?,
                ctx.device_id(),
            )?,
        })
    }

    pub(super) fn forward_gelu(&self, ctx: &MusaContext, x: &Tensor) -> Result<Tensor> {
        let hidden = gemm::bf16(ctx, x, &self.weight)?;
        apxinf_musa::kernels::activation::rounded_bias_gelu_bf16(ctx, &hidden, &self.bias)
    }

    pub(super) fn forward(&self, ctx: &MusaContext, x: &Tensor) -> Result<Tensor> {
        elementwise::bias_bf16(ctx, &gemm::bf16(ctx, x, &self.weight)?, Some(&self.bias))
    }
}

/// BF16 proprioception projection and progress MLPs from SelfGroundedPredictorJoint.
pub struct HostConditioningHeads {
    proprio: Linear,
    progress_in: [Linear; 2],
    progress_out: [Linear; 2],
    norm_weight: Tensor,
    norm_bias: Tensor,
}

impl HostConditioningHeads {
    pub fn load(ctx: &MusaContext, reader: &mut CheckpointReader) -> Result<Self> {
        let hidden = 3072;
        let norm_weight = weight(reader, "progress_decoder.0.weight", &[hidden])?;
        let norm_bias = weight(reader, "progress_decoder.0.bias", &[hidden])?;
        Ok(Self {
            proprio: Linear::load(ctx, reader, "proprio_encoder", 20, 4096)?,
            progress_in: [
                Linear::load(ctx, reader, "progress_encoder.0", 2, hidden)?,
                Linear::load(ctx, reader, "progress_encoder.2", hidden, hidden)?,
            ],
            progress_out: [
                Linear::load(ctx, reader, "progress_decoder.1", hidden, hidden)?,
                Linear::load(ctx, reader, "progress_decoder.3", hidden, 2)?,
            ],
            norm_weight: transfers::to_device(&norm_weight, ctx.device_id())?,
            norm_bias: transfers::to_device(&norm_bias, ctx.device_id())?,
        })
    }

    pub fn encode_proprio(&self, ctx: &MusaContext, state: &Tensor) -> Result<Tensor> {
        self.proprio.forward(ctx, state)
    }

    pub fn encode_progress(&self, ctx: &MusaContext, progress: &Tensor) -> Result<Tensor> {
        let h = self.progress_in[0].forward(ctx, progress)?;
        self.progress_in[1].forward(ctx, &activation::gelu_erf_bf16(ctx, &h)?)
    }

    pub fn decode_progress(&self, ctx: &MusaContext, token: &Tensor) -> Result<Tensor> {
        let h = norm::layer_bf16(ctx, token, &self.norm_weight, &self.norm_bias, 1e-5)?;
        let h = self.progress_out[0].forward(ctx, &h)?;
        self.progress_out[1].forward(ctx, &activation::gelu_erf_bf16(ctx, &h)?)
    }
}
