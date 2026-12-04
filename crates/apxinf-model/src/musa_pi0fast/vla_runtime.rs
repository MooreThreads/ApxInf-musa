//! Owning VLA frontend for the BF16 π0-FAST runtime on MUSA.
//!
//! π0-FAST is the first autoregressive token VLA in ApxInf: the model emits
//! discrete action tokens, not continuous actions. This frontend therefore
//! exposes them through [`VlaRuntime::infer_action_tokens`]; the continuous
//! [`Action`] tensor the trait still requires carries the same ids encoded as
//! `f32` so generic consumers keep working, and the Python policy layer turns
//! them back into actions with the FAST tokenizer.
//!
//! This is the MUSA port of `pi0fast::vla_runtime`. FP8 is not carried over:
//! `apxinf-musa` has no FP8 operator path, and π0-FAST's precision selection
//! resolves `auto` to BF16 anyway.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use apxinf_core::{Device, Error, Result, Tensor};

use crate::auto::{LoadOptions, LoadedModel, ModelPrecision};
use crate::vla::{
    Action, ExecutionMode, ExecutionPolicy, InferenceSpec, Observation, PreparationStatus,
    PreparedInference, VlaContract, VlaRequest, VlaRuntime,
};

use super::backend::Context as MusaContext;
use super::prepared::{self, Pi0FastPreparedInference};
use super::{Pi0FastBf16Runtime, Pi0FastConfig, Pi0FastWeights, StaticBf16Pi0FastWeights};

/// Checkpoint directory for a path that may point at the safetensors file.
fn artifact_root(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.to_path_buf()
    } else {
        path.parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf()
    }
}

pub struct Pi0FastVlaRuntime {
    backend: Arc<MusaContext>,
    config: Arc<Pi0FastConfig>,
    runtime: Arc<Pi0FastBf16Runtime>,
    /// Implicit fixed-shape plans, most recently used first. A plan's shapes
    /// include the prompt length, so one plan serves one length; a few are kept
    /// so alternating prompts do not rebuild on every call.
    prepared: RefCell<Vec<(InferenceSpec, Pi0FastPreparedInference)>>,
}

/// How many prompt lengths keep an implicit plan alive.
const IMPLICIT_PLAN_CAPACITY: usize = 3;

impl Pi0FastVlaRuntime {
    fn patch_shape(&self) -> [usize; 2] {
        let config = &self.config;
        [
            config.patch_tokens(),
            3 * config.patch_size * config.patch_size,
        ]
    }

    fn run(&self, observation: &Observation, stop_token: Option<u32>) -> Result<Vec<u32>> {
        self.run_prepared(observation, stop_token)
    }

    /// Run the fixed-shape plan for this observation, building it on first use.
    ///
    /// A `stop_token` changes only how long the host lets the decode go on: the
    /// plan replays its one recorded step and reads a single id back after each
    /// replay, so it ends at the terminator like the eager loop while a stop-free
    /// request still runs the whole budget without a readback. Both take this
    /// path; the difference is that one reads `n` ids and the other none.
    fn run_prepared(
        &self,
        observation: &Observation,
        stop_token: Option<u32>,
    ) -> Result<Vec<u32>> {
        observation.validate()?;
        let spec = observation.inference_spec();
        let mut cache = self.prepared.borrow_mut();
        let index = match cache.iter().position(|(cached, _)| *cached == spec) {
            Some(index) => index,
            None => {
                let plan = prepared::build(&self.runtime, &spec, ExecutionPolicy::PreferGraph)?;
                if cache.len() >= IMPLICIT_PLAN_CAPACITY {
                    cache.pop();
                }
                cache.insert(0, (spec, plan));
                0
            }
        };
        if index != 0 {
            let entry = cache.remove(index);
            cache.insert(0, entry);
        }
        cache[0].1.run_tokens(observation, stop_token)
    }

    fn token_tensor(&self, tokens: &[u32]) -> Result<Tensor> {
        let values: Vec<f32> = tokens.iter().map(|token| *token as f32).collect();
        Tensor::from_f32(vec![1, values.len()], &values)
    }
}

impl VlaRuntime for Pi0FastVlaRuntime {
    fn contract(&self) -> VlaContract {
        VlaContract {
            action_shape: [1, self.config.max_action_tokens],
            patch_shape: self.patch_shape(),
            max_token_len: self.config.max_token_len,
            // The wire contract names the cameras the caller must supply; the
            // checkpoint's declared-empty views are padding the runtime drops.
            num_views: self.config.effective_views(),
            image_size: self.config.image_size,
            patch_size: self.config.patch_size,
            accepts_rgb_u8: true,
        }
    }

    fn action_token_shape(&self) -> Option<[usize; 2]> {
        Some([1, self.config.max_action_tokens])
    }

    fn infer(&self, request: &VlaRequest<'_>) -> Result<Action> {
        let tokens = self.run(request.observation, None)?;
        Ok(Action::new(self.token_tensor(&tokens)?))
    }

    fn infer_action_tokens(
        &self,
        request: &VlaRequest<'_>,
        stop_token: Option<u32>,
    ) -> Result<Tensor> {
        let tokens = self.run(request.observation, stop_token)?;
        self.token_tensor(&tokens)
    }

    fn infer_host_f32(&self, request: &VlaRequest<'_>) -> Result<Vec<f32>> {
        let tokens = self.run(request.observation, None)?;
        Ok(tokens.iter().map(|token| *token as f32).collect())
    }

    fn prepare(&self, spec: &InferenceSpec) -> Result<Box<dyn PreparedInference>> {
        self.prepare_with_policy(spec, ExecutionPolicy::PreferGraph)
    }

    fn prepare_with_policy(
        &self,
        spec: &InferenceSpec,
        policy: ExecutionPolicy,
    ) -> Result<Box<dyn PreparedInference>> {
        Ok(Box::new(prepared::build(&self.runtime, spec, policy)?))
    }

    fn prepare_for(
        &self,
        sample: &VlaRequest<'_>,
        policy: ExecutionPolicy,
    ) -> Result<Box<dyn PreparedInference>> {
        sample.observation.validate()?;
        self.prepare_with_policy(&sample.observation.inference_spec(), policy)
    }

    fn execution_mode(&self) -> &'static str {
        match self.prepared.borrow().first().map(|(_, plan)| plan.status()) {
            None => "unprepared",
            Some(PreparationStatus::Ready {
                mode: ExecutionMode::Graph,
                ..
            }) => "graph",
            Some(PreparationStatus::Ready {
                mode: ExecutionMode::Eager,
                ..
            }) => "eager",
            Some(PreparationStatus::Invalidated) => "invalidated",
            Some(PreparationStatus::RuntimeManaged) => "runtime-managed",
        }
    }

    fn clear_prepared(&self) -> Result<()> {
        self.backend.synchronize()?;
        self.prepared.borrow_mut().clear();
        Ok(())
    }
}

/// Where this load's tactic store lives; `Some("")` means no disk caching.
fn tuning_paths(
    cache_dir: Option<&Path>,
    caps: &apxinf_musa::MusaDeviceCaps,
    versions: &apxinf_musa::MusaLibraryVersions,
) -> Option<apxinf_musa::tuning::TuningPaths> {
    match cache_dir {
        Some(directory) if directory.as_os_str().is_empty() => None,
        Some(directory) => Some(apxinf_musa::tuning::TuningPaths::for_directory(directory)),
        None => Some(apxinf_musa::tuning::TuningPaths::resolve_for_device(
            "configs/tuning",
            caps,
            versions,
        )),
    }
}

/// Install the tactic database before any weight is prepared or captured.
///
/// A missing database is not an error: every shape then keeps its safe
/// inference default instead of failing the load on a machine that has never
/// been measured.
fn install_tactics(ctx: &MusaContext, options: &LoadOptions) -> Result<()> {
    use apxinf_musa::tuning::{TuningDb, TuningMode};

    let paths = tuning_paths(
        options.tuning_path.as_deref(),
        ctx.caps(),
        ctx.library_versions(),
    );
    let database = paths
        .as_ref()
        .filter(|paths| paths.tactics.is_file())
        .map(|paths| TuningDb::from_json_file(&paths.tactics))
        .transpose()?;
    let mode = if options.autotune {
        TuningMode::AutoTune
    } else {
        TuningMode::Inference
    };
    apxinf_musa::kernels::gemm::configure_tuning(ctx, mode, database.as_slice(), paths)
}

/// Load one π0-FAST checkpoint for a MUSA device.
pub fn load(
    path: &Path,
    device: Device,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    let Device::Musa(device_id) = device else {
        return Err(Error::Other(format!(
            "π0-FAST MUSA loader was handed {device}"
        )));
    };
    if options.config.is_some() {
        return Err(Error::Other(
            "π0-FAST takes its shape from the checkpoint's config.json; \
             action_horizon/num_views overrides are not supported"
                .into(),
        ));
    }
    if options.synthetic.is_some() {
        return Err(Error::Other(
            "π0-FAST does not support synthetic weights yet".into(),
        ));
    }
    if !matches!(options.precision, ModelPrecision::Auto | ModelPrecision::Bf16) {
        return Err(Error::Other(format!(
            "π0-FAST on MUSA implements BF16 only, got {:?}",
            options.precision
        )));
    }
    if options.calibration_path.is_some() {
        return Err(Error::Other(
            "π0-FAST on MUSA has no FP8 path, so a calibration profile cannot be used"
                .into(),
        ));
    }
    let root = artifact_root(path);
    let config_path = root.join("config.json");
    let config = Arc::new(if config_path.is_file() {
        Pi0FastConfig::from_json_file(&config_path)?
    } else {
        Pi0FastConfig::default()
    });
    let context = Arc::new(MusaContext::new(device_id)?);
    install_tactics(&context, options)?;
    let host_weights = Pi0FastWeights::from_safetensors(&config, path)?;
    let weights = Arc::new(StaticBf16Pi0FastWeights::from_host(
        &host_weights,
        &config,
        &*context,
    )?);
    let runtime = Arc::new(Pi0FastBf16Runtime::new(
        Arc::clone(&context),
        Arc::clone(&config),
        weights,
    )?);
    Ok(LoadedModel::Vla(Box::new(Pi0FastVlaRuntime {
        backend: context,
        config,
        runtime,
        prepared: RefCell::new(Vec::new()),
    })))
}
