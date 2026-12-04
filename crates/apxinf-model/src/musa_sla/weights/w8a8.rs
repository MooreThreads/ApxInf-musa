//! SLA-owned W8A8 storage. No environment switches, device-pointer cache or
//! first-request calibration. Preparation must finish before graph capture.
//! Packing follows the isolated SLA experiment: BF16 source, FP32 channel fold,
//! FP16-rounded output-channel scales, ties-to-even and symmetric [-127,127].
use crate::musa_sla::backend::{self, ops, Context, DeviceBuffer};
use apxinf_core::{DType, Error, Result, Tensor};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;

const CALIBRATION_SCHEMA: &str = "apxinf.sla.w8a8.calibration.v1";

/// A load-time calibration artifact.  The model owns the parsed vectors and
/// passes a selected vector to each projection; no request can replace it.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CalibrationFile {
    pub schema: String,
    pub model: String,
    /// Factors apply after the learned RMSNorm multiplier is folded into weights.
    pub boundary: String,
    pub checkpoint_sha256: String,
    pub sites: BTreeMap<String, Vec<f32>>,
}

impl CalibrationFile {
    pub(crate) fn read(path: &Path, checkpoint_sha256: &str) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|error| {
            invalid(&format!(
                "cannot read calibration file {}: {error}",
                path.display()
            ))
        })?;
        let artifact: Self = serde_json::from_str(&text).map_err(|error| {
            invalid(&format!(
                "invalid calibration JSON {}: {error}",
                path.display()
            ))
        })?;
        if artifact.schema != CALIBRATION_SCHEMA {
            return Err(invalid("unsupported calibration schema"));
        }
        if artifact.model != "sla_base" {
            return Err(invalid("calibration model must be sla_base"));
        }
        if artifact.boundary != "native_folded_rmsnorm" {
            return Err(invalid("calibration must target native_folded_rmsnorm"));
        }
        if artifact.checkpoint_sha256 != checkpoint_sha256 {
            return Err(invalid(
                "calibration checkpoint hash does not match weights",
            ));
        }
        if artifact.sites.is_empty() {
            return Err(invalid("calibration must contain at least one site"));
        }
        for (site, channels) in &artifact.sites {
            if channels.is_empty()
                || channels
                    .iter()
                    .any(|value| !value.is_finite() || *value < 1e-4 || *value > 1e4)
            {
                return Err(invalid(&format!("invalid channel scales at site {site}")));
            }
        }
        Ok(artifact)
    }

    pub(crate) fn site(&self, name: &str, input_dim: usize) -> Result<&[f32]> {
        let values = self
            .sites
            .get(name)
            .ok_or_else(|| invalid(&format!("missing calibration site {name}")))?;
        if values.len() != input_dim {
            return Err(invalid(&format!(
                "site {name} has {} channels, expected {input_dim}",
                values.len()
            )));
        }
        Ok(values)
    }
}

/// Immutable physical representation owned by the model, not a backend cache.
/// Dropping the owner releases both layouts and the associated scale buffers.
pub(in crate::musa_sla) struct W8A8LinearWeights {
    values: DeviceBuffer,
    input_major: Option<DeviceBuffer>,
    scales: DeviceBuffer,
    inverse_channels: Tensor,
    input_dim: usize,
    output_dim: usize,
}

impl std::fmt::Debug for W8A8LinearWeights {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("W8A8LinearWeights")
            .field("input_dim", &self.input_dim)
            .field("output_dim", &self.output_dim)
            .finish_non_exhaustive()
    }
}

struct PackedWeight {
    values: Vec<u8>,
    scales: Vec<u8>,
    inverse_channels: Vec<f32>,
    input_dim: usize,
    output_dim: usize,
}

impl PackedWeight {
    fn input_major(&self) -> Vec<u8> {
        let mut values = vec![0; self.values.len()];
        for input in 0..self.input_dim {
            for output in 0..self.output_dim {
                values[input * self.output_dim + output] =
                    self.values[output * self.input_dim + input];
            }
        }
        values
    }
}

fn invalid(message: &str) -> Error {
    Error::Other(format!("SLA W8A8: {message}"))
}

fn pack(weight: &Tensor, channels: &[f32]) -> Result<PackedWeight> {
    let dims = weight.shape().dims();
    if weight.dtype() != DType::BF16 || dims.len() != 2 || dims.contains(&0) {
        return Err(invalid(
            "requires a nonempty canonical BF16 [input,output] matrix",
        ));
    }
    let (k, n) = (dims[0], dims[1]);
    if channels.len() != k
        || channels
            .iter()
            .any(|x| !x.is_finite() || *x < 1e-4 || *x > 1e4)
    {
        return Err(invalid(
            "channel scales must match input width and be finite in [1e-4,1e4]",
        ));
    }
    let source = weight.to_f32_vec()?;
    if source.iter().any(|x| !x.is_finite()) {
        return Err(invalid("nonfinite weight"));
    }
    let count = k
        .checked_mul(n)
        .ok_or_else(|| invalid("weight size overflow"))?;
    let scale_count = n
        .checked_add(ops::w8a8::W8A8_SCALE_PAD)
        .and_then(|x| x.checked_mul(2))
        .ok_or_else(|| invalid("scale size overflow"))?;
    let mut values = vec![0u8; count];
    let mut scales = vec![0u8; scale_count];
    for output in 0..n {
        let mut maximum = 0.0f32;
        for input in 0..k {
            maximum = maximum.max((source[input * n + output] * channels[input]).abs());
        }
        let scale_half = half::f16::from_f32((maximum / 127.0).max(1e-6));
        let scale = scale_half.to_f32();
        if !scale.is_finite() || scale <= 0.0 {
            return Err(invalid("output scale is not representable in FP16"));
        }
        scales[2 * output..2 * output + 2].copy_from_slice(&scale_half.to_bits().to_le_bytes());
        for input in 0..k {
            let x = source[input * n + output] * channels[input] / scale;
            values[output * k + input] = x.round_ties_even().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
    Ok(PackedWeight {
        values,
        scales,
        inverse_channels: channels.iter().map(|x| x.recip()).collect(),
        input_dim: k,
        output_dim: n,
    })
}

impl W8A8LinearWeights {
    /// `channels` is a caller-validated, explicit calibration vector. Ones
    /// disable equalization; this never derives scales from a live request.
    pub(in crate::musa_sla) fn from_host(
        weight: &Tensor,
        channels: &[f32],
        ctx: &Context,
    ) -> Result<Self> {
        Self::from_host_with_layout(weight, channels, ctx, false)
    }

    /// Build the optional KN layout once on the host; no transpose kernel is
    /// needed during preparation or replay. Only callers needing the short-row
    /// layout should request the extra allocation.
    pub(in crate::musa_sla) fn from_host_with_layout(
        weight: &Tensor,
        channels: &[f32],
        ctx: &Context,
        input_major: bool,
    ) -> Result<Self> {
        let packed = pack(weight, channels)?;
        if !ops::w8a8::tile_serves(packed.output_dim, packed.input_dim) {
            return Err(invalid(
                "matrix requires padding or an explicitly selected BF16 fallback",
            ));
        }
        let upload = |bytes: &[u8]| -> Result<DeviceBuffer> {
            let storage =
                DeviceBuffer::alloc(bytes.len(), ctx.device_id()).map_err(Error::Other)?;
            storage.copy_from_host(bytes).map_err(Error::Other)?;
            Ok(storage)
        };
        Ok(Self {
            values: upload(&packed.values)?,
            input_major: if input_major {
                Some(upload(&packed.input_major())?)
            } else {
                None
            },
            scales: upload(&packed.scales)?,
            inverse_channels: backend::to_device(
                ctx,
                &Tensor::from_f32(vec![packed.input_dim], &packed.inverse_channels)?,
            )?,
            input_dim: packed.input_dim,
            output_dim: packed.output_dim,
        })
    }

    pub(in crate::musa_sla) fn view(&self) -> ops::w8a8::W8A8WeightView<'_> {
        ops::w8a8::W8A8WeightView {
            values_i8: &self.values,
            scales_f16: &self.scales,
            input_dim: self.input_dim,
            output_dim: self.output_dim,
            scale_mode: ops::w8a8::W8A8ScaleMode::DynamicRowPerOutputChannel,
            layout: ops::w8a8::W8A8Layout::OutputMajor,
            equalization_inv_c: Some(&self.inverse_channels),
            decode_nn_values_i8: self.input_major.as_ref(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn weight(values: &[f32], k: usize, n: usize) -> Tensor {
        Tensor::from_bf16(
            vec![k, n],
            &values
                .iter()
                .copied()
                .map(half::bf16::from_f32)
                .collect::<Vec<_>>(),
        )
        .unwrap()
    }
    #[test]
    #[ignore = "requires MUSA hardware"]
    fn owned_weights_execute_and_reload() {
        let ctx = Context::new(0).unwrap();
        let mut identity = vec![0.0; 64 * 64];
        for i in 0..64 {
            identity[i * 64 + i] = 1.0;
        }
        let host = weight(&identity, 64, 64);
        let input = backend::to_device(&ctx, &weight(&vec![1.0; 64 * 64], 64, 64)).unwrap();
        for _ in 0..3 {
            let packed = W8A8LinearWeights::from_host(&host, &[1.0; 64], &ctx).unwrap();
            let mut output = ctx
                .allocate_output(apxinf_core::Shape::new(vec![64, 64]), DType::BF16)
                .unwrap();
            ops::w8a8::gemm(&ctx, &input, packed.view(), &mut output).unwrap();
            ctx.synchronize().unwrap();
            let values = backend::to_cpu(&output).unwrap().to_f32_vec().unwrap();
            assert!(values.iter().all(|x| (*x - 1.0).abs() < 0.02));
            // Each iteration retires all per-weight buffers before rebuilding.
        }
    }

    #[test]
    fn input_major_layout_preserves_signed_bytes() {
        let p = pack(&weight(&[127., -127., 0., 127., -127., 0.], 3, 2), &[1.; 3]).unwrap();
        assert_eq!(
            p.input_major(),
            vec![127, -127i8 as u8, 0, 127, -127i8 as u8, 0]
        );
    }

    #[test]
    fn output_major_layout_scales_and_padding() {
        let p = pack(&weight(&[127., 0., -127., 0.], 2, 2), &[1., 1.]).unwrap();
        assert_eq!(p.values, vec![127u8, -127i8 as u8, 0, 0]);
        assert_eq!(
            u16::from_le_bytes(p.scales[..2].try_into().unwrap()),
            half::f16::ONE.to_bits()
        );
        assert!(p.scales[4..].iter().all(|x| *x == 0));
    }
    #[test]
    fn rounding_uses_fp16_scale_and_ties_to_even() {
        let p = pack(&weight(&[127., 0.5, 1.5, -0.5, -1.5], 5, 1), &[1.; 5]).unwrap();
        assert_eq!(p.values, vec![127, 0, 2, 0, -2i8 as u8]);
    }
    #[test]
    fn rejects_invalid_calibration_and_nonfinite_weights() {
        let w = weight(&[1., 2.], 2, 1);
        for channels in [vec![1.], vec![0., 1.], vec![f32::NAN, 1.], vec![1e5, 1.]] {
            assert!(pack(&w, &channels).is_err());
        }
        assert!(pack(&weight(&[f32::INFINITY], 1, 1), &[1.]).is_err());
    }
    #[test]
    fn equalization_is_explicit_and_reproducible() {
        let w = weight(&[1., 2.], 2, 1);
        let a = pack(&w, &[2., 1.]).unwrap();
        let b = pack(&w, &[2., 1.]).unwrap();
        assert_eq!(a.values, b.values);
        assert_eq!(a.scales, b.scales);
        assert_eq!(a.inverse_channels, vec![0.5, 1.]);
        assert_eq!(a.values[0], a.values[1]);
    }

    #[test]
    fn calibration_file_is_bound_to_schema_model_and_checkpoint() {
        let path =
            std::env::temp_dir().join(format!("sla-calibration-{}.json", std::process::id()));
        std::fs::write(
            &path,
            r#"{"schema":"apxinf.sla.w8a8.calibration.v1","model":"sla_base","boundary":"native_folded_rmsnorm","checkpoint_sha256":"abc","sites":{"prefix_gate_up":[1.0,2.0]}}"#,
        )
        .unwrap();
        let artifact = CalibrationFile::read(&path, "abc").unwrap();
        assert_eq!(artifact.site("prefix_gate_up", 2).unwrap(), &[1.0, 2.0]);
        assert!(artifact.site("prefix_gate_up", 3).is_err());
        assert!(CalibrationFile::read(&path, "different").is_err());
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn calibration_file_rejects_nonfinite_or_unknown_contract() {
        let path = std::env::temp_dir().join(format!(
            "sla-calibration-invalid-{}.json",
            std::process::id()
        ));
        std::fs::write(
            &path,
            r#"{"schema":"wrong","model":"sla_base","boundary":"native_folded_rmsnorm","checkpoint_sha256":"abc","sites":{"x":[1.0]}}"#,
        )
        .unwrap();
        assert!(CalibrationFile::read(&path, "abc").is_err());
        std::fs::write(
            &path,
            r#"{"schema":"apxinf.sla.w8a8.calibration.v1","model":"sla_base","boundary":"native_folded_rmsnorm","checkpoint_sha256":"abc","sites":{"x":[1e30]}}"#,
        )
        .unwrap();
        assert!(CalibrationFile::read(&path, "abc").is_err());
        std::fs::write(
            &path,
            r#"{"schema":"apxinf.sla.w8a8.calibration.v1","model":"sla_base","boundary":"torch_unfolded","checkpoint_sha256":"abc","sites":{"x":[1.0]}}"#,
        ).unwrap();
        assert!(CalibrationFile::read(&path, "abc").is_err());
        let _ = std::fs::remove_file(path);
    }
}
