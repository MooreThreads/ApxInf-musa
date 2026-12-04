use super::{backend, model, Bf16Weights, SlaConfig, SlaModelRunner, SlaWeights};
use crate::auto::{LoadOptions, LoadedModel, ModelPrecision};
use apxinf_core::{Device, Error, Result};
use std::{path::Path, sync::Arc};

pub(crate) fn load(path: &Path, device: Device, options: &LoadOptions) -> Result<LoadedModel> {
    let Device::Musa(device_id) = device else {
        return Err(Error::Other("SLA requires a MUSA device".into()));
    };
    let runner = load_runner(path, Arc::new(backend::Context::new(device_id)?), options)?;
    Ok(LoadedModel::Vla(Box::new(runner)))
}

pub(super) fn load_runner(
    path: &Path,
    context: Arc<backend::Context>,
    options: &LoadOptions,
) -> Result<SlaModelRunner> {
    let mlp_int8 = options.model_variant.as_deref() == Some("mlp_int8");
    if !matches!(
        options.model_variant.as_deref(),
        None | Some("auto" | "bf16" | "mlp_int8")
    ) || !matches!(
        options.precision,
        ModelPrecision::Auto | ModelPrecision::Bf16
    ) {
        return Err(Error::Other(
            "SLA supports bf16 or mlp_int8 variants with BF16 activations".into(),
        ));
    }
    if options.config.is_some()
        || options.synthetic.is_some()
        || options.uniform_fp8_scale.is_some()
        || options.num_views.is_some()
    {
        return Err(Error::Other("SLA requires its on-disk config and real BF16 weights; PI0.5 overrides are unsupported".into()));
    }
    if options.autotune || options.tuning_path.is_some() {
        let directory = options.tuning_path.as_ref().ok_or_else(|| {
            Error::Other("SLA autotune requires an explicit tactics directory".into())
        })?;
        if directory.as_os_str().is_empty() {
            return Err(Error::Other(
                "SLA tactics directory must not be empty".into(),
            ));
        }
        let paths = backend::tuning::TuningPaths::for_directory(directory);
        let database = if paths.tactics.is_file() {
            Some(paths.load_database()?)
        } else {
            None
        };
        let mode = if options.autotune {
            backend::tuning::TuningMode::AutoTune
        } else {
            backend::tuning::TuningMode::Inference
        };
        backend::configure_tuning(&context, mode, database.as_slice(), Some(paths))?;
    }
    let root = if path.is_dir() {
        path
    } else {
        path.parent().unwrap_or(Path::new("."))
    };
    let config = Arc::new(SlaConfig::from_json_file(&root.join("config.json"))?);
    let calibration = if mlp_int8 {
        if (path.is_dir() && path.join("model.safetensors.index.json").exists())
            || (!path.is_dir() && path.extension().and_then(|x| x.to_str()) != Some("safetensors"))
        {
            return Err(Error::Other(
                "SLA mlp_int8 requires a single SafeTensors file, not an index".into(),
            ));
        }
        let calibration_path = options.calibration_path.as_ref().ok_or_else(|| {
            Error::Other("SLA mlp_int8 requires an explicit calibration file".into())
        })?;
        use sha2::{Digest, Sha256};
        use std::io::Read;
        let file = if path.is_dir() {
            path.join("model.safetensors")
        } else {
            path.to_path_buf()
        };
        let mut reader = std::fs::File::open(file).map_err(|e| Error::Other(e.to_string()))?;
        let mut hash = Sha256::new();
        let mut bytes = vec![0u8; 8 * 1024 * 1024];
        loop {
            let count = reader
                .read(&mut bytes)
                .map_err(|e| Error::Other(e.to_string()))?;
            if count == 0 {
                break;
            }
            hash.update(&bytes[..count]);
        }
        Some(super::weights::w8a8::CalibrationFile::read(
            calibration_path,
            &format!("{:x}", hash.finalize()),
        )?)
    } else {
        if options.calibration_path.is_some() {
            return Err(Error::Other(
                "SLA BF16 does not consume INT8 calibration".into(),
            ));
        }
        None
    };
    let host = SlaWeights::from_safetensors(&config, path)?;
    let mut weights = Bf16Weights::from_host(&host, &context)?;
    drop(host);
    if let Some(calibration) = calibration {
        weights.enable_mlp_int8(&context, &calibration)?;
    }
    let weights = Arc::new(weights);
    weights.prepare_assembly_weights(&context)?;
    let embeddings = model::upload_time_embeddings_bf16(&config, &context)?;
    let computation =
        model::build_bf16_model(context.clone(), config.clone(), weights, &embeddings)?;
    let runner = SlaModelRunner::new(context, config, computation);
    let runner = match options.execution_policy {
        Some(policy) => runner.with_execution_policy(policy),
        None => runner,
    };
    Ok(runner)
}
