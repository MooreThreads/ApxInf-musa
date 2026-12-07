//! Real-checkpoint numerical gates; opt-in because they require MUSA hardware.
use super::{backend, Bf16Weights, SlaWeights};
use crate::musa_sla::backend::ops;
use crate::musa_sla::{weights::w8a8::CalibrationFile, SlaConfig};
use apxinf_core::Tensor;
use apxinf_core::{DType, Shape};
use backend::Context;
#[test]
#[ignore = "requires MUSA and checkpoint/calibration/fixture environment"]
fn mlp_int8_matches_reference() {
    use crate::musa_sla::model::{build_bf16_model, upload_time_embeddings_bf16};
    use std::sync::Arc;
    let (cfg, ctx, w) = load_quantized_weights();
    let fixture: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(std::env::var("APXINF_SLA_REFERENCE_FIXTURE").unwrap()).unwrap(),
    )
    .unwrap();
    let rgb: Vec<u8> = serde_json::from_value(fixture["rgb"].clone()).unwrap();
    let ids: Vec<u32> = serde_json::from_value(fixture["tokens"].clone()).unwrap();
    let noise: Vec<f32> = serde_json::from_value(fixture["noise"].clone()).unwrap();
    let reference: Vec<f64> = serde_json::from_value(fixture["reference"].clone()).unwrap();
    let raw = backend::DeviceBuffer::alloc(rgb.len(), 0).unwrap();
    raw.copy_from_host(&rgb).unwrap();
    let idbuf = backend::DeviceBuffer::alloc(ids.len() * 4, 0).unwrap();
    idbuf
        .copy_from_host(&ids.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
        .unwrap();
    let mut patches = ctx
        .allocate_output(Shape::new(vec![cfg.num_views * 256, 588]), DType::BF16)
        .unwrap();
    ops::gather(
        &ctx,
        ops::GatherArgs::rgb_to_patches(
            &raw,
            &mut patches,
            ops::GatherPatchGeometry {
                views: cfg.num_views,
                image_size: 224,
                patch_size: 14,
                nhwc: true,
            },
        ),
    )
    .unwrap();
    let noise = backend::to_device(
        &ctx,
        &Tensor::from_bf16(
            vec![cfg.action_horizon, 32],
            &noise
                .into_iter()
                .map(half::bf16::from_f32)
                .collect::<Vec<_>>(),
        )
        .unwrap(),
    )
    .unwrap();
    let embeddings = upload_time_embeddings_bf16(&cfg, &ctx).unwrap();
    w.prepare_assembly_weights(&ctx).unwrap();
    let shared = Arc::new(w);
    let model = build_bf16_model(ctx.clone(), cfg.clone(), shared, &embeddings).unwrap();
    let output = model.infer(&patches, &idbuf, ids.len(), &noise).unwrap();
    ctx.synchronize().unwrap();
    let actual = backend::to_cpu(&output).unwrap().to_f32_vec().unwrap();
    assert_eq!(actual.len(), reference.len());
    let dot: f64 = actual
        .iter()
        .zip(&reference)
        .map(|(a, b)| *a as f64 * b)
        .sum();
    let aa: f64 = actual.iter().map(|x| (*x as f64).powi(2)).sum();
    let bb: f64 = reference.iter().map(|x| x * x).sum();
    let cosine = dot / (aa * bb).sqrt();
    let error: f64 = actual
        .iter()
        .zip(&reference)
        .map(|(a, b)| (*a as f64 - b).powi(2))
        .sum();
    let relative_l2 = (error / bb).sqrt();
    let max_abs = actual
        .iter()
        .zip(&reference)
        .map(|(a, b)| (*a as f64 - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
            cosine >= 0.999 && relative_l2 <= 0.05 && max_abs <= 0.125,
            "MLP INT8 failed reference gate: cosine={cosine}, relative_l2={relative_l2}, max_abs={max_abs}"
        );
}

#[test]
#[ignore = "requires MUSA and APXINF_SLA_TEST_CHECKPOINT / APXINF_SLA_CALIBRATION"]
fn selected_linears_match_bf16_arithmetic() {
    let (_cfg, ctx, w) = load_quantized_weights();
    for (name, linear, m) in [
        ("prefix", &w.language_layers[0].gate_up, 522),
        ("vision", &w.vision_layers[0].fc2, 512),
        ("action_up", &w.action_layers[0].gate_up, 10),
        ("action_down", &w.action_layers[0].down, 10),
    ] {
        let (k, n) = (
            linear.weight.shape().dims()[0],
            linear.weight.shape().dims()[1],
        );
        let a: Vec<half::bf16> = (0..m * k)
            .map(|i| half::bf16::from_f32((((i * 73 + 19) % 1021) as f32 / 510.) - 1.))
            .collect();
        let a = backend::to_device(&ctx, &Tensor::from_bf16(vec![m, k], &a).unwrap()).unwrap();
        let mut reference = ctx
            .allocate_output(Shape::new(vec![m, n]), DType::BF16)
            .unwrap();
        let mut actual = ctx
            .allocate_output(Shape::new(vec![m, n]), DType::BF16)
            .unwrap();
        ops::gemm(&ctx, ops::GemmArgs::new(&a, &linear.weight, &mut reference)).unwrap();
        {
            let _decode = if m == 10 {
                Some(ops::w8a8::decode_scope())
            } else {
                None
            };
            ops::w8a8::gemm(
                &ctx,
                &a,
                linear.quantized.as_ref().unwrap().view(),
                &mut actual,
            )
            .unwrap();
        }
        ctx.synchronize().unwrap();
        let r = backend::to_cpu(&reference).unwrap().to_f32_vec().unwrap();
        let a = backend::to_cpu(&actual).unwrap().to_f32_vec().unwrap();
        let diff: f64 = r
            .iter()
            .zip(&a)
            .map(|(r, a)| (*r as f64 - *a as f64).powi(2))
            .sum();
        let norm: f64 = r.iter().map(|r| (*r as f64).powi(2)).sum();
        let rel = (diff / norm).sqrt();
        assert!(rel < 0.1, "{name}: {rel}");
    }
}

fn load_quantized_weights() -> (
    std::sync::Arc<SlaConfig>,
    std::sync::Arc<Context>,
    Bf16Weights,
) {
    let path = std::path::PathBuf::from(std::env::var("APXINF_SLA_TEST_CHECKPOINT").unwrap());
    let cfg = std::sync::Arc::new(SlaConfig::from_json_file(&path.join("config.json")).unwrap());
    let ctx = std::sync::Arc::new(Context::new(0).unwrap());
    let host = SlaWeights::from_safetensors(&cfg, &path).unwrap();
    let mut w = Bf16Weights::from_host(&host, &ctx).unwrap();
    drop(host);
    let cal: CalibrationFile = serde_json::from_str(
        &std::fs::read_to_string(std::env::var("APXINF_SLA_CALIBRATION").unwrap()).unwrap(),
    )
    .unwrap();
    w.enable_mlp_int8(&ctx, &cal).unwrap();
    (cfg, ctx, w)
}
