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

use apxinf_core::{DType, Device, Error, Result, Tensor};

use crate::auto::{LoadOptions, LoadedModel, ModelPrecision};
use crate::vla::{
    Action, ExecutionMode, ExecutionPolicy, InferenceSpec, ImageLayout, Observation,
    PreparationStatus, PreparedInference, VisionObservation, VlaContract, VlaRequest, VlaRuntime,
};

use super::backend::{ops, Context as MusaContext, DeviceBuffer as MusaBuffer};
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
    /// Implicit fixed-shape plans for `stop_token`-free calls, most recently
    /// used first. A plan's shapes include the prompt length, so one plan
    /// serves one length; a few are kept so alternating prompts do not rebuild
    /// on every call.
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

    fn device_tokens(&self, tokens: &[u32]) -> Result<MusaBuffer> {
        let bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_ne_bytes()).collect();
        let buffer = MusaBuffer::alloc(bytes.len(), self.backend.device_id()).map_err(Error::Other)?;
        buffer.copy_from_host(&bytes).map_err(Error::Other)?;
        Ok(buffer)
    }

    /// Materialize the observation's camera input as device patches.
    ///
    /// π0-FAST's patch tensor is FP32 because PaliGemma runs the SigLIP patch
    /// embedding at FP32 precision; see [`super::VisionPatchEmbeddingF32`].
    /// Unlike PI0.5, the RGB gather here writes f32 directly rather than
    /// rounding each pixel to BF16 first.
    fn device_patches(&self, observation: &Observation) -> Result<Tensor> {
        match &observation.vision {
            VisionObservation::Patches(tensor) => {
                if tensor.dtype() != DType::F32 {
                    return Err(Error::Other(format!(
                        "π0-FAST expects FP32 patches, got {}",
                        tensor.dtype()
                    )));
                }
                apxinf_musa::transfers::to_device(tensor, self.backend.device_id())
            }
            VisionObservation::RgbU8 { bytes, layout } => {
                let config = &self.config;
                let mut patches =
                    apxinf_musa::transfers::to_device(
                        &Tensor::zeros(self.patch_shape().to_vec(), DType::F32),
                        self.backend.device_id(),
                    )?;
                // Stream-ordered: the gather below launches asynchronously and
                // reads these bytes after this binding is dropped, so the free
                // has to queue behind it rather than return the block at once.
                let images = MusaBuffer::alloc_on(self.backend.as_ref(), bytes.len())
                    .map_err(Error::Other)?;
                images.copy_from_host(bytes).map_err(Error::Other)?;
                let geometry = ops::GatherPatchGeometry {
                    views: config.effective_views(),
                    image_size: config.image_size,
                    patch_size: config.patch_size,
                    nhwc: matches!(layout, ImageLayout::Nhwc),
                };
                ops::gather(
                    &self.backend,
                    ops::GatherArgs::rgb_to_patches(&images, &mut patches, geometry),
                )?;
                Ok(patches)
            }
        }
    }

    /// Validate one Observation and materialize its device patches and tokens.
    fn device_inputs(&self, observation: &Observation) -> Result<(Tensor, MusaBuffer)> {
        observation.validate()?;
        if observation.token_ids.len() > self.config.max_token_len {
            return Err(Error::Other(format!(
                "π0-FAST token count {} exceeds maximum {}",
                observation.token_ids.len(),
                self.config.max_token_len
            )));
        }
        let patches = self.device_patches(observation)?;
        let tokens = self.device_tokens(&observation.token_ids)?;
        Ok((patches, tokens))
    }

    fn run(&self, observation: &Observation, stop_token: Option<u32>) -> Result<Vec<u32>> {
        if stop_token.is_none() {
            return self.run_prepared(observation);
        }
        let (patches, tokens) = self.device_inputs(observation)?;
        self.runtime
            .infer(&patches, &tokens, observation.token_ids.len(), stop_token)
    }

    /// Run the fixed-shape plan for this observation, building it on first use.
    ///
    /// A request that carries a `stop_token` takes the eager runtime path
    /// instead: the loop then reads one id per step and ends at the terminator,
    /// which skips most of the 256-step budget on real prompts. The plan has no
    /// such branch — replaying it always decodes the whole budget — so routing
    /// a stop-token request through it would trade ~90% more decode steps for
    /// the per-step readback it saves.
    fn run_prepared(&self, observation: &Observation) -> Result<Vec<u32>> {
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
        cache[0].1.run_tokens(observation)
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
