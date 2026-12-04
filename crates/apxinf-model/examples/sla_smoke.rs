//! Real-weight SLA smoke test through the unified loader.
use apxinf_core::{DType, Device, Tensor};
use apxinf_model::vla::{ImageLayout, Observation, VisionObservation, VlaRequest};
use apxinf_model::{AutoModel, ExecutionPolicy, LoadOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("expected MODEL_DIR")?;
    let config = apxinf_model::musa_sla::SlaConfig::from_json_file(
        &std::path::Path::new(&path).join("config.json"),
    )?;
    let policy = if std::env::args().any(|x| x == "--graph") {
        ExecutionPolicy::RequireGraph
    } else {
        ExecutionPolicy::Eager
    };
    let model = AutoModel::load_model(
        Device::Musa(0),
        &path,
        &LoadOptions {
            model_variant: Some("bf16".into()),
            execution_policy: Some(policy),
            ..Default::default()
        },
    )?;
    eprintln!("SLA loaded");
    let observation = Observation {
        vision: VisionObservation::RgbU8 {
            bytes: vec![127; config.num_views * 224 * 224 * 3],
            layout: ImageLayout::Nhwc,
        },
        token_ids: vec![2, 100, 200, 300],
        state: None,
        action_mask: None,
    };
    let noise = Tensor::zeros(vec![config.action_horizon, config.action_dim], DType::BF16);
    let request = VlaRequest::provided(&observation, &noise);
    let plan = model.prepare_for(&request, policy)?;
    eprintln!("SLA prepared: {:?}", plan.status());
    let action = plan.run(&request)?;
    let cpu = apxinf_musa::transfers::to_cpu(action.tensor())?;
    let values = cpu.to_f32_vec()?;
    if !values.iter().all(|x| x.is_finite()) {
        return Err("non-finite actions".into());
    }
    println!(
        "SLA output {:?}, first values {:?}",
        cpu.shape().dims(),
        &values[..8]
    );
    Ok(())
}
