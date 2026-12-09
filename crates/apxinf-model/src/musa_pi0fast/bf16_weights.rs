//! Device-ready BF16 linear weights for π0-FAST on MUSA.

use apxinf_core::{DType, Error, Result, Tensor};

use super::backend::Context;
use super::{device_weights::concat_host_2d, LinearWeights};

#[derive(Debug)]
pub struct Bf16LinearWeights {
    /// Physical row-major `[input, output]` matrix.
    pub weight: Tensor,
    pub bias: Option<Tensor>,
}

impl Bf16LinearWeights {
    pub fn from_host(linear: &LinearWeights, ctx: &Context) -> Result<Self> {
        Self::from_host_parts(&[linear], ctx)
    }

    /// Pack projections along the output dimension so QKV and gate/up each
    /// remain one tensor-core GEMM.
    pub fn from_host_parts(linears: &[&LinearWeights], ctx: &Context) -> Result<Self> {
        if linears.is_empty() {
            return Err(Error::Other(
                "cannot pack an empty BF16 linear group".into(),
            ));
        }
        let plain_weight = concat_host_2d(
            &linears
                .iter()
                .map(|linear| &linear.weight)
                .collect::<Vec<_>>(),
        )?;
        let weight = bf16_to_device(ctx, &plain_weight)?;
        let bias = if linears.iter().all(|linear| linear.bias.is_none()) {
            None
        } else if linears.iter().all(|linear| linear.bias.is_some()) {
            Some(concat_biases_bf16(
                &linears
                    .iter()
                    .map(|linear| linear.bias.as_ref().unwrap())
                    .collect::<Vec<_>>(),
                ctx,
            )?)
        } else {
            return Err(Error::Other(
                "cannot pack BF16 projections with mixed bias presence".into(),
            ));
        };
        Ok(Self { weight, bias })
    }
}

pub fn bf16_to_device(ctx: &Context, tensor: &Tensor) -> Result<Tensor> {
    if tensor.dtype() == DType::F8E4M3 {
        return Err(Error::Other(
            "cannot convert scale-less E4M3 data to BF16".into(),
        ));
    }
    let host = match tensor.dtype() {
        // Already in the upload dtype: hand the storage straight to the
        // transfer instead of widening to FP32 and narrowing back.
        DType::BF16 => tensor.clone(),
        _ => {
            let values = tensor
                .to_f32_vec()?
                .into_iter()
                .map(half::bf16::from_f32)
                .collect::<Vec<_>>();
            Tensor::from_bf16(tensor.shape().dims().to_vec(), &values)?
        }
    };
    apxinf_musa::transfers::to_device(&host, ctx.device_id())
}

/// Upload a host tensor in FP32, widening narrower checkpoints where needed.
///
/// PaliGemma deliberately keeps the SigLIP patch embedding (weight, bias, and
/// position embedding) in FP32 while the rest of the tower is BF16, so these
/// three tensors bypass the BF16 conversion. A checkpoint that stores them in
/// BF16 or FP16 is widened here rather than rejected.
pub fn f32_to_device(ctx: &Context, tensor: &Tensor) -> Result<Tensor> {
    let host = match tensor.dtype() {
        DType::F32 => tensor.clone(),
        DType::BF16 | DType::F16 => {
            Tensor::from_f32(tensor.shape().dims().to_vec(), &tensor.to_f32_vec()?)?
        }
        dtype => {
            return Err(Error::Other(format!(
                "π0-FAST FP32 passthrough cannot widen {dtype}"
            )))
        }
    };
    apxinf_musa::transfers::to_device(&host, ctx.device_id())
}

pub(super) fn concat_biases_bf16(tensors: &[&Tensor], ctx: &Context) -> Result<Tensor> {
    let mut values = Vec::new();
    for tensor in tensors {
        if tensor.shape().dims().len() != 1 || tensor.dtype() == DType::F8E4M3 {
            return Err(Error::Other(
                "packed BF16 biases must be non-FP8 vectors".into(),
            ));
        }
        values.extend(tensor.to_f32_vec()?.into_iter().map(half::bf16::from_f32));
    }
    let host = Tensor::from_bf16(vec![values.len()], &values)?;
    apxinf_musa::transfers::to_device(&host, ctx.device_id())
}
