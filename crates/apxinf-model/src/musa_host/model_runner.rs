//! HOST request binding and device lifetime.
use super::runtime::{HostInputs, HostModel};
use super::text::token_tensor;
#[path = "prepare.rs"]
mod prepare;
use crate::auto::{LoadOptions, LoadedModel, ModelPrecision};
use crate::vla::{
    Action, ExecutionPolicy, InferenceSpec, InitialLatent, PreparedInference, VisionObservation,
    VlaContract, VlaRequest, VlaRuntime,
};
use apxinf_core::{standard_normal_f32, DType, Device, Error, Result, RngKey, Tensor};
use apxinf_musa::{transfers, MusaContext};
use half::bf16;
use prepare::Plan;
use std::{cell::RefCell, path::Path, rc::Rc, sync::Arc};

fn configure_tactics(ctx: &MusaContext, options: &LoadOptions) -> Result<()> {
    use apxinf_musa::tuning::{TuningMode, TuningPaths};
    use std::path::PathBuf;

    let paths = match options.tuning_path.as_deref() {
        Some(dir) if dir.as_os_str().is_empty() => None,
        Some(dir) => Some(TuningPaths::for_directory(dir)),
        None if options.autotune => {
            let cache = std::env::var_os("XDG_CACHE_HOME")
                .filter(|dir| !dir.is_empty())
                .map(PathBuf::from)
                .or_else(|| {
                    std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache"))
                });
            cache.map(|root| {
                TuningPaths::for_device_toolkit(
                    root.join("apxinf/host"),
                    ctx.caps(),
                    ctx.library_versions(),
                )
            })
        }
        None => return Ok(()),
    };
    let database = paths
        .as_ref()
        .filter(|p| p.tactics.is_file())
        .map(TuningPaths::load_database)
        .transpose()?;
    let mode = if options.autotune {
        TuningMode::AutoTune
    } else {
        TuningMode::Inference
    };
    apxinf_musa::kernels::gemm::configure_tuning(ctx, mode, database.as_slice(), paths)
}

pub(crate) fn load(root: &Path, device: Device, options: &LoadOptions) -> Result<LoadedModel> {
    let Device::Musa(id) = device else {
        return Err(Error::UnsupportedDevice(device));
    };
    if !matches!(
        options.precision,
        ModelPrecision::Auto | ModelPrecision::Bf16
    ) {
        return Err(Error::Other(
            "HOST MUSA requires BF16 weights and precision".into(),
        ));
    }
    if options.config.is_some() || options.num_views.is_some() {
        return Err(Error::Other(
            "HOST geometry comes from the checkpoint".into(),
        ));
    }
    let horizon = options.host_action_horizon.unwrap_or(32);
    if !matches!(horizon, 24 | 32) {
        return Err(Error::Other("HOST action horizon must be 24 or 32".into()));
    }
    let ctx = Arc::new(MusaContext::new(id)?);
    if !matches!(
        options.model_variant.as_deref(),
        None | Some("auto" | "bf16")
    ) {
        return Err(Error::Other("HOST requires BF16".into()));
    }
    configure_tactics(&ctx, options)?;
    let model = HostModel::load(root, &ctx, options.host_optimize.unwrap_or(true))?;
    Ok(LoadedModel::Vla(Box::new(ModelRunner {
        loaded: Rc::new(Loaded {
            model,
            ctx,
            horizon,
        }),
        policy: options
            .execution_policy
            .unwrap_or(ExecutionPolicy::RequireGraph),
        plan: RefCell::new(None),
    })))
}

struct Loaded {
    horizon: usize,
    model: HostModel,
    ctx: Arc<MusaContext>,
}

struct ModelRunner {
    loaded: Rc<Loaded>,
    policy: ExecutionPolicy,
    plan: RefCell<Option<Plan>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ProfileKey {
    spec: InferenceSpec,
    task_frames: usize,
    latent_frames: usize,
    steps: usize,
    progress_steps: usize,
}

fn ensure_input(t: &Tensor, key: &str, dims: &[usize]) -> Result<Tensor> {
    if t.device() != Device::Cpu || t.shape().dims() != dims {
        return Err(Error::Other(format!(
            "HOST {key} requires a CPU tensor of shape {dims:?}"
        )));
    }
    match t.dtype() {
        DType::BF16 => Ok(t.clone()),
        DType::F32 => Tensor::from_bf16(
            dims.to_vec(),
            &t.as_f32()?
                .iter()
                .copied()
                .map(bf16::from_f32)
                .collect::<Vec<_>>(),
        ),
        other => Err(Error::Other(format!(
            "HOST {key} expects BF16 or f32, got {other}"
        ))),
    }
}

fn noise(dims: &[usize], rng: RngKey) -> Result<Tensor> {
    let vals = standard_normal_f32(dims.iter().product(), rng);
    Tensor::from_bf16(
        dims.to_vec(),
        &vals.into_iter().map(bf16::from_f32).collect::<Vec<_>>(),
    )
}

impl ModelRunner {
    fn bind(request: &VlaRequest<'_>, horizon: usize) -> Result<(HostInputs, ProfileKey)> {
        request.observation.validate()?;
        let obs = request.observation;
        let v = request
            .metadata
            .video
            .ok_or_else(|| Error::Other("HOST requires a conditioning video".into()))?;
        let Some(&t) = v.task_video.shape().dims().get(1) else {
            return Err(Error::Other(
                "HOST task video requires [3,T,448,224]".into(),
            ));
        };
        if t == 0 || t % 4 != 1 || v.latent_frames == 0 || v.latent_frames > 1024 {
            return Err(Error::Other(
                "HOST requires 4k+1 task frames and 1..=1024 generated latent frames".into(),
            ));
        }
        let VisionObservation::Patches(current) = &obs.vision else {
            return Err(Error::Other(
                "HOST requires normalized stacked camera views".into(),
            ));
        };
        let current = ensure_input(current, "current", &[1, 3, 448, 224])?;
        let task_video = ensure_input(v.task_video, "task video", &[3, t, 448, 224])?;
        let state = ensure_input(
            obs.state
                .as_ref()
                .ok_or_else(|| Error::Other("HOST requires normalized proprioception".into()))?,
            "state",
            &[1, 20],
        )?;
        let video_shape = [1, 48, v.latent_frames, 28, 14];
        let (video_noise, action_noise, progress_noise) =
            match (request.initial_latent, v.video_noise, v.progress_noise) {
                (InitialLatent::Provided(action), Some(video), Some(progress)) => (
                    ensure_input(video, "video noise", &video_shape)?,
                    ensure_input(action, "action noise", &[horizon, 22])?,
                    ensure_input(progress, "progress noise", &[1, 2])?,
                ),
                (InitialLatent::Generate { rng }, None, None) => {
                    let video = noise(&video_shape, rng)?;
                    let action = noise(&[horizon, 22], rng)?;
                    (video, action, noise(&[1, 2], rng)?)
                }
                _ => {
                    return Err(Error::Other(
                        "provide all three HOST noise tensors together".into(),
                    ))
                }
            };
        let steps = request
            .metadata
            .planning
            .and_then(|p| p.num_steps)
            .unwrap_or(12);
        if steps == 0 {
            return Err(Error::Other(
                "HOST requires at least one joint inference step".into(),
            ));
        }
        Ok((
            HostInputs {
                current,
                task_video,
                state,
                video_noise,
                action_noise,
                progress_noise,
                token_ids: token_tensor(&obs.token_ids)?,
            },
            ProfileKey {
                spec: obs.inference_spec(),
                task_frames: t,
                latent_frames: v.latent_frames,
                steps,
                progress_steps: v.progress_steps.unwrap_or(2),
            },
        ))
    }
}

impl VlaRuntime for ModelRunner {
    fn contract(&self) -> VlaContract {
        VlaContract {
            action_shape: [self.loaded.horizon, 22],
            patch_shape: [0, 0],
            max_token_len: 512,
            num_views: 2,
            image_size: 224,
            patch_size: 14,
            accepts_rgb_u8: false,
        }
    }
    fn model_variant(&self) -> Option<&'static str> {
        Some("bf16")
    }
    fn execution_mode(&self) -> &'static str {
        self.plan.borrow().as_ref().map_or("unprepared", Plan::mode)
    }
    fn infer(&self, request: &VlaRequest<'_>) -> Result<Action> {
        let (inputs, key) = Self::bind(request, self.loaded.horizon)?;
        let mut cached = self.plan.borrow_mut();
        if let Some(plan) = cached.as_ref().filter(|p| p.matches(key)) {
            return plan.run_inputs(&inputs);
        }
        // Drop the old arena before reserving memory for a changed profile.
        cached.take();
        let (plan, action) = Plan::new(self.loaded.clone(), &inputs, key, self.policy)?;
        *cached = Some(plan);
        Ok(action)
    }
    fn infer_host_f32(&self, request: &VlaRequest<'_>) -> Result<Vec<f32>> {
        let output = self.infer(request)?;
        self.loaded.ctx.synchronize()?;
        transfers::to_cpu(output.tensor())?.to_f32_vec()
    }
    fn clear_prepared(&self) -> Result<()> {
        self.plan.borrow_mut().take();
        Ok(())
    }
    fn prepare(&self, spec: &InferenceSpec) -> Result<Box<dyn PreparedInference>> {
        self.prepare_with_policy(spec, self.policy)
    }
    fn prepare_with_policy(
        &self,
        spec: &InferenceSpec,
        _policy: ExecutionPolicy,
    ) -> Result<Box<dyn PreparedInference>> {
        spec.validate()?;
        Err(Error::Other("HOST preparation requires a sample with task length, video length and solver steps; call prepare_for".into()))
    }
    fn prepare_for(
        &self,
        request: &VlaRequest<'_>,
        policy: ExecutionPolicy,
    ) -> Result<Box<dyn PreparedInference>> {
        let (inputs, key) = Self::bind(request, self.loaded.horizon)?;
        let (plan, _) = Plan::new(self.loaded.clone(), &inputs, key, policy)?;
        Ok(Box::new(plan))
    }
}
