//! bf16 device weights: model aggregates and linear storage.
mod linear {
    //! Device-ready BF16 linear weights for PI0.5.

    use apxinf_core::{DType, Error, Result, Tensor};

    use crate::musa_pi05::backend::{self, Context};
    use crate::musa_pi05::weights::packing::{concat_bf16_host, to_bf16_host};
    use crate::musa_pi05::LinearWeights;

    #[derive(Debug)]
    pub struct Bf16LinearWeights {
        /// Canonical row-major `[input, output]` matrix. Candidate-specific
        /// preparation belongs to cuda-new and is never stored in model state.
        pub weight: Tensor,
        pub bias: Option<Tensor>,
    }

    impl Bf16LinearWeights {
        pub fn from_host(linear: &LinearWeights, context: &Context) -> Result<Self> {
            Self::from_host_parts(&[linear], context)
        }

        /// Pack projections along the output dimension so QKV and gate/up each
        /// remain one tensor-core GEMM, matching the static FP8 computation schedule.
        pub fn from_host_parts(linears: &[&LinearWeights], context: &Context) -> Result<Self> {
            if linears.is_empty() {
                return Err(Error::Other(
                    "cannot pack an empty BF16 linear group".into(),
                ));
            }
            let plain_weight = concat_bf16_host(
                &linears
                    .iter()
                    .map(|linear| &linear.weight)
                    .collect::<Vec<_>>(),
            )?;
            let weight = bf16_to_device(&plain_weight, context)?;
            let bias = if linears.iter().all(|linear| linear.bias.is_none()) {
                None
            } else if linears.iter().all(|linear| linear.bias.is_some()) {
                Some(backend::to_device(context, &concat_biases_bf16(
                    &linears
                        .iter()
                        .map(|linear| linear.bias.as_ref().unwrap())
                        .collect::<Vec<_>>(),
                )?)?)
            } else {
                return Err(Error::Other(
                    "cannot pack BF16 projections with mixed bias presence".into(),
                ));
            };
            Ok(Self {
                weight,
                bias,
            })
        }
        /// Pad one weight axis with zeros up to `padded` so a projection can use
        /// the assembly GEMM tiles (whose K must be a multiple of 32). Vision MLP
        /// width is 4304 -> 4320; the extra reduction terms are exactly zero
        /// because the added fc1 outputs are gelu(0) = 0 and the added fc2 rows
        /// are zero, so the projection result is unchanged.
        pub fn from_host_padded(
            linear: &LinearWeights,
            pad_rows: bool,
            padded: usize,
            context: &Context,
        ) -> Result<Self> {
            let dims = linear.weight.shape().dims().to_vec();
            if dims.len() != 2 {
                return Err(Error::Other(format!("expected 2D pad weight, got {dims:?}")));
            }
            let (rows, cols) = (dims[0], dims[1]);
            let (out_rows, out_cols) = if pad_rows { (padded, cols) } else { (rows, padded) };
            if (pad_rows && padded < rows) || (!pad_rows && padded < cols) {
                return Err(Error::Other("pad width must not shrink the weight".into()));
            }
            let source = linear.weight.to_f32_vec()?;
            let mut values = vec![0.0f32; out_rows * out_cols];
            for row in 0..rows {
                values[row * out_cols..row * out_cols + cols]
                    .copy_from_slice(&source[row * cols..(row + 1) * cols]);
            }
            let weight =
                bf16_to_device(&Tensor::from_f32(vec![out_rows, out_cols], &values)?, context)?;
            let bias = match linear.bias.as_ref() {
                Some(bias) => {
                    let mut values = bias.to_f32_vec()?;
                    let want = if pad_rows { cols } else { out_cols };
                    if values.len() < want {
                        values.resize(want, 0.0);
                    }
                    Some(bf16_to_device(
                        &Tensor::from_f32(vec![values.len()], &values)?,
                        context,
                    )?)
                }
                None => None,
            };
            Ok(Self { weight, bias })
        }
    }

    /// Upload a tensor as BF16.
    ///
    /// `to_bf16_host` borrows native BF16 host storage, so a BF16 tensor goes
    /// straight to the device; other dtypes take one BF16-sized host buffer.
    pub fn bf16_to_device(tensor: &Tensor, context: &Context) -> Result<Tensor> {
        let host = to_bf16_host(tensor)?;
        backend::to_device(context, host.as_ref())
    }

    fn concat_biases_bf16(tensors: &[&Tensor]) -> Result<Tensor> {
        let mut values = Vec::new();
        for tensor in tensors {
            if tensor.shape().dims().len() != 1 || tensor.dtype() == DType::F8E4M3 {
                return Err(Error::Other(
                    "packed BF16 biases must be non-FP8 vectors".into(),
                ));
            }
            values.extend(tensor.to_f32_vec()?.into_iter().map(half::bf16::from_f32));
        }
        Tensor::from_bf16(vec![values.len()], &values)
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::musa_pi05::weights::packing::concat_host_2d;
        #[test]
        fn packs_qkv_as_native_bf16() {
            let linear = |weight: &[f32], shape: [usize; 2], bias: &[f32]| LinearWeights {
                weight: Tensor::from_f32(shape.to_vec(), weight).unwrap(),
                bias: Some(Tensor::from_f32(vec![bias.len()], bias).unwrap()),
            };
            let q = linear(&[1., 2., 3., 4.], [2, 2], &[1., 2.]);
            let k = linear(&[5., 6.], [2, 1], &[3.]);
            let v = linear(&[7., 8.], [2, 1], &[4.]);
            let plain = concat_host_2d(&[&q.weight, &k.weight, &v.weight]).unwrap();
            let packed = to_bf16_host(&plain).unwrap();
            assert_eq!(packed.shape().dims(), &[2, 4]);
            assert_eq!(packed.dtype(), DType::BF16);
            let biases = concat_biases_bf16(&[
                q.bias.as_ref().unwrap(),
                k.bias.as_ref().unwrap(),
                v.bias.as_ref().unwrap(),
            ])
            .unwrap();
            assert_eq!(
                biases.to_f32_vec().unwrap(),
                vec![1., 2., 3., 4.]
            );
        }

        /// The fast path in `bf16_to_device` skips a BF16 -> F32 -> BF16
        /// round trip. This is the numeric claim it rests on: every finite
        /// BF16 value and both infinities survive that round trip bit for bit.
        /// A NaN payload may be canonicalized by `from_f32`, so those patterns
        /// are excluded; the fast path preserves them too, which is stronger,
        /// not different.
        #[test]
        fn bf16_to_bf16_host_is_the_identity() {
            use apxinf_core::{Device, Shape};

            let mut bytes = Vec::with_capacity(65536 * 2);
            for value in 0..=u16::MAX {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            let tensor = Tensor::from_raw(
                Shape::new(vec![65536]),
                DType::BF16,
                Device::Cpu,
                bytes.clone(),
            )
            .expect("bf16 tensor");
            let converted = to_bf16_host(&tensor).expect("identity");
            assert_eq!(converted.dtype(), DType::BF16);
            let converted_bytes = converted.storage().as_cpu().expect("cpu storage");
            for value in 0..=u16::MAX {
                let index = value as usize * 2;
                let exponent = (value >> 7) & 0xFF;
                let mantissa = value & 0x7F;
                if exponent == 0xFF && mantissa != 0 {
                    continue; // NaN payload canonicalization
                }
                assert_eq!(
                    &converted_bytes[index..index + 2],
                    &bytes[index..index + 2],
                    "BF16 bits 0x{value:04x} changed"
                );
            }
        }
    }
}
pub use linear::*;
// Fully materialized native-BF16 PI0.5 weights.

use apxinf_core::{Result, Tensor};
use crate::musa_pi05::backend::{self, Context};

use crate::musa_pi05::{
    ActionLayerWeights, AdaRmsNormWeights, LanguageLayerWeights, LayerNormWeights, Pi05Weights,
    VisionBlockWeights,
};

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

#[derive(Debug)]
pub struct Bf16DeviceActionLayer {
    pub input_modulation: Bf16LinearWeights,
    pub qkv: Bf16LinearWeights,
    pub output: Bf16LinearWeights,
    pub post_attention_modulation: Bf16LinearWeights,
    pub gate_up: Bf16LinearWeights,
    pub down: Bf16LinearWeights,
}

#[derive(Debug)]
pub struct Bf16Weights {
    pub patch_embedding: Bf16LinearWeights,
    pub position_embedding: Tensor,
    pub vision_layers: Vec<Bf16DeviceVisionBlock>,
    pub vision_post_norm: Bf16DeviceLayerNorm,
    pub multimodal_projector: Bf16LinearWeights,
    pub token_embedding: Tensor,
    pub language_layers: Vec<Bf16DeviceLanguageLayer>,
    pub language_final_norm_scale: Tensor,
    pub action_layers: Vec<Bf16DeviceActionLayer>,
    pub action_final_modulation: Bf16LinearWeights,
    pub action_in: Bf16LinearWeights,
    pub action_out: Bf16LinearWeights,
    pub time_mlp_in: Bf16LinearWeights,
    pub time_mlp_out: Bf16LinearWeights,
}

impl Bf16Weights {
    /// Register the fixed weights the native assembly GEMM can take, and
    /// prepare the decode layouts it needs.
    ///
    /// Called once from `load`, before any traversal: registration is refused
    /// inside capture, and a weight left unregistered does not fail — it keeps
    /// the vendor path, which is the silent outcome this exists to prevent.
    ///
    /// NN registration retains the canonical `[input, output]` storage as it
    /// stands; NT also materialises a transposed copy. So this runs after the
    /// host checkpoint is dropped, which is what keeps the transposes from
    /// meeting a live FP32 copy of the model.
    pub fn prepare_assembly_weights(&self, context: &Context) -> Result<()> {
        // The encoder reads its weights in their stored layout, so the language
        // projections are registered NN and cost no extra device memory.
        for layer in &self.language_layers {
            for linear in [&layer.qkv, &layer.output, &layer.gate_up, &layer.down] {
                backend::gemm::prepare_bf16_nn_weight(context, &linear.weight)?;
            }
        }
        for linear in [&self.action_in, &self.action_out] {
            backend::gemm::prepare_bf16_nt_weight(context, &linear.weight)?;
        }
        for layer in &self.action_layers {
            for linear in [&layer.qkv, &layer.output, &layer.down] {
                backend::gemm::prepare_bf16_nt_weight(context, &linear.weight)?;
            }
            // The concatenated `[gate | up]` stays in its stored layout.
            backend::gemm::prepare_bf16_nn_weight(context, &layer.gate_up.weight)?;
        }
        Ok(())
    }

    pub fn from_host(weights: &Pi05Weights, backend: &Context) -> Result<Self> {
        Ok(Self {
            patch_embedding: Bf16LinearWeights::from_host(
                &weights.vision.patch_embedding,
                backend,
            )?,
            position_embedding: bf16_to_device(&weights.vision.position_embedding, backend)?,
            vision_layers: weights
                .vision
                .blocks
                .iter()
                .map(|layer| Bf16DeviceVisionBlock::from_host(layer, backend))
                .collect::<Result<Vec<_>>>()?,
            vision_post_norm: Bf16DeviceLayerNorm::from_host(
                &weights.vision.post_layer_norm,
                backend,
            )?,
            multimodal_projector: Bf16LinearWeights::from_host(
                &weights.vision.multimodal_projector,
                backend,
            )?,
            token_embedding: bf16_to_device(&weights.vision.token_embedding, backend)?,
            language_layers: weights
                .language_layers
                .iter()
                .map(|layer| Bf16DeviceLanguageLayer::from_host(layer, backend))
                .collect::<Result<Vec<_>>>()?,
            language_final_norm_scale: bf16_to_device(&weights.language_final_norm_scale, backend)?,
            action_layers: weights
                .action_layers
                .iter()
                .map(|layer| Bf16DeviceActionLayer::from_host(layer, backend))
                .collect::<Result<Vec<_>>>()?,
            action_final_modulation: modulation_to_device(&weights.action_final_norm, backend)?,
            action_in: Bf16LinearWeights::from_host(&weights.action_in, backend)?,
            action_out: Bf16LinearWeights::from_host(&weights.action_out, backend)?,
            time_mlp_in: Bf16LinearWeights::from_host(&weights.time_mlp_in, backend)?,
            time_mlp_out: Bf16LinearWeights::from_host(&weights.time_mlp_out, backend)?,
        })
    }
}

impl Bf16DeviceLayerNorm {
    pub(super) fn from_host(weights: &LayerNormWeights, backend: &Context) -> Result<Self> {
        Ok(Self {
            weight: bf16_to_device(&weights.weight, backend)?,
            bias: bf16_to_device(&weights.bias, backend)?,
        })
    }
}

impl Bf16DeviceVisionBlock {
    pub(super) fn from_host(weights: &VisionBlockWeights, backend: &Context) -> Result<Self> {
        Ok(Self {
            norm1: Bf16DeviceLayerNorm::from_host(&weights.norm1, backend)?,
            qkv: Bf16LinearWeights::from_host_parts(
                &[&weights.q, &weights.k, &weights.v],
                backend,
            )?,
            output: Bf16LinearWeights::from_host(&weights.output, backend)?,
            norm2: Bf16DeviceLayerNorm::from_host(&weights.norm2, backend)?,
            // Vision MLP width 4304 -> 4320: the projection K must be a
            // multiple of 32 to use the assembly tiles instead of muBLAS.
            fc1: Bf16LinearWeights::from_host_padded(&weights.fc1, false, 4320, backend)?,
            fc2: Bf16LinearWeights::from_host_padded(&weights.fc2, true, 4320, backend)?,
        })
    }
}

impl Bf16DeviceLanguageLayer {
    pub(super) fn from_host(weights: &LanguageLayerWeights, backend: &Context) -> Result<Self> {
        Ok(Self {
            input_norm_scale: bf16_to_device(&weights.input_norm_scale, backend)?,
            qkv: Bf16LinearWeights::from_host_parts(
                &[
                    &weights.attention.q,
                    &weights.attention.k,
                    &weights.attention.v,
                ],
                backend,
            )?,
            output: Bf16LinearWeights::from_host(&weights.attention.output, backend)?,
            post_attention_norm_scale: bf16_to_device(&weights.post_attention_norm_scale, backend)?,
            gate_up: Bf16LinearWeights::from_host_parts(
                &[&weights.mlp.gate, &weights.mlp.up],
                backend,
            )?,
            down: Bf16LinearWeights::from_host(&weights.mlp.down, backend)?,
        })
    }
}

impl Bf16DeviceActionLayer {
    pub(super) fn from_host(weights: &ActionLayerWeights, backend: &Context) -> Result<Self> {
        Ok(Self {
            input_modulation: modulation_to_device(&weights.input_norm, backend)?,
            qkv: Bf16LinearWeights::from_host_parts(
                &[
                    &weights.attention.q,
                    &weights.attention.k,
                    &weights.attention.v,
                ],
                backend,
            )?,
            output: Bf16LinearWeights::from_host(&weights.attention.output, backend)?,
            post_attention_modulation: modulation_to_device(&weights.post_attention_norm, backend)?,
            gate_up: Bf16LinearWeights::from_host_parts(
                &[&weights.mlp.gate, &weights.mlp.up],
                backend,
            )?,
            down: Bf16LinearWeights::from_host(&weights.mlp.down, backend)?,
        })
    }
}

pub(super) fn modulation_to_device(
    weights: &AdaRmsNormWeights,
    backend: &Context,
) -> Result<Bf16LinearWeights> {
    Bf16LinearWeights::from_host(&weights.modulation, backend)
}
