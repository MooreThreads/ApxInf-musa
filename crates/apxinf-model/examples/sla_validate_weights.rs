//! Validate an exported SLA checkpoint and optionally upload BF16 device weights.
//! cargo run -p apxinf-model --features musa --example sla_validate_weights -- MODEL_DIR
use apxinf_model::musa_sla::{Bf16Weights, SlaConfig, SlaWeights};
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = PathBuf::from(std::env::args().nth(1).ok_or("expected MODEL_DIR")?);
    let config = SlaConfig::from_json_file(&path.join("config.json"))?;
    let weights = SlaWeights::from_safetensors(&config, &path)?;
    println!(
        "Validated SLA: {} vision layers, {} language layers, {} action layers",
        weights.vision.blocks.len(),
        weights.language_layers.len(),
        weights.action_layers.len()
    );
    if std::env::args().any(|arg| arg == "--upload") {
        let context = apxinf_musa::MusaContext::new(0)?;
        let device_weights = Bf16Weights::from_host(&weights, &context)?;
        drop(weights);
        device_weights.prepare_assembly_weights(&context)?;
        context.synchronize()?;
        println!("SLA BF16 device weights uploaded and prepared on MUSA:0");
    }
    Ok(())
}
