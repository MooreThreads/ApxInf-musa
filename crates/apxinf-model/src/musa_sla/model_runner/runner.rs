//! SLA runner: preparation, bounded plan cache, and per-call input binding.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use apxinf_core::{DType, Device, Error, NormalGenerator, Result, Tensor};
use half::{bf16, f16};

use crate::vla::{
    Action, ExecutionMode, ExecutionPolicy, ImageLayout, InferenceSpec, InitialLatent, Observation,
    PreparationStatus, PreparedInference, VisionObservation, VlaRequest, VlaRuntime,
};

use super::prepare::CapturedGraph;
use crate::musa_sla::backend::{
    self, ops, transfers, Context, DeviceBuffer, ExecutionSession, ImageLayout as KernelImageLayout,
};
use crate::musa_sla::model::Bf16Model;
use crate::musa_sla::SlaConfig;

impl CapturedGraph {
    fn update(
        &self,
        observation: &Observation,
        noise: &Tensor,
        patches: Option<&Tensor>,
    ) -> Result<()> {
        match &observation.vision {
            VisionObservation::Patches(_) => self.update_inputs(
                patches.expect("validated patches"),
                &observation.token_ids,
                noise,
            ),
            VisionObservation::RgbU8 { bytes, .. } => {
                self.update_raw_image_inputs(bytes, &observation.token_ids, noise)
            }
        }
    }
    fn replay_output(&self) -> Result<Tensor> {
        self.replay()?;
        Ok(self.output().clone())
    }
    fn update_without_noise(
        &self,
        observation: &Observation,
        patches: Option<&Tensor>,
    ) -> Result<()> {
        match &observation.vision {
            VisionObservation::Patches(_) => self.update_inputs_without_noise(
                patches.expect("validated patches"),
                &observation.token_ids,
            ),
            VisionObservation::RgbU8 { bytes, .. } => {
                self.update_raw_image_inputs_without_noise(bytes, &observation.token_ids)
            }
        }
    }
}

struct EagerInputs {
    patches: Tensor,
    raw_images: Option<DeviceBuffer>,
    noise: Tensor,
    token_ids: DeviceBuffer,
    session: ExecutionSession,
}

struct PreparedBuffers {
    patches: Tensor,
    noise: Tensor,
    token_ids: DeviceBuffer,
    normal_generator: Box<dyn NormalGenerator>,
}

enum ExecStrategy {
    Graph(CapturedGraph),
    Eager(EagerInputs),
}

/// Run the fixed eager traversal prefix shared by preparation, inference, and
/// calibration. Keeping RGB preprocessing here is important: an
/// `ExecutionSession` keys native executions by both operator and binding, so
/// every traversal after preparation must execute this prefix in the same
/// order.
fn eager_traversal<T>(
    model: &Bf16Model,
    spec: &InferenceSpec,
    inputs: &EagerInputs,
    operation: impl FnOnce() -> Result<T>,
) -> Result<T> {
    if let (Some(raw), Some(layout)) = (&inputs.raw_images, spec.image_layout) {
        model.preprocess_rgb(raw, &inputs.patches, kernel_image_layout(layout))?;
    }
    operation()
}

/// Owning prepared SLA inference plan. Runs neither capture nor autotune.
/// Graph actions alias reusable device output: copy to host/device storage before
/// the next run if a stable result is needed. Runs are serialized on this runner.
/// Each call fully binds input and RNG key; there is no implicit episode counter.
pub struct SlaPreparedInference {
    tuning_generation: u64,
    spec: InferenceSpec,
    backend: Arc<Context>,
    config: Arc<SlaConfig>,
    model: Bf16Model,
    strategy: ExecStrategy,
    normal_generator: RefCell<Box<dyn NormalGenerator>>,
    fallback_reason: Option<String>,
}

impl SlaPreparedInference {
    fn update_eager_inputs(&self, inputs: &EagerInputs, request: &VlaRequest<'_>) -> Result<()> {
        let observation = request.observation;
        backend::synchronize(&self.backend)?;
        let patches = normalize_tensor(
            match &observation.vision {
                VisionObservation::Patches(patches) => Some(patches),
                VisionObservation::RgbU8 { bytes, .. } => {
                    let raw = inputs
                        .raw_images
                        .as_ref()
                        .expect("prepared raw image input");
                    if bytes.len() != raw.len() {
                        return Err(Error::Other(format!(
                            "SLA expected {} raw image bytes, got {}",
                            raw.len(),
                            bytes.len()
                        )));
                    }
                    raw.copy_from_host(bytes).map_err(Error::Other)?;
                    None
                }
            },
            crate::musa_sla::model::ACTIVATION_DTYPE,
            patch_shape(&self.config),
            "patches",
        )?;
        if let Some(patches) = patches.as_ref() {
            transfers::copy_cpu_to_device(patches, &inputs.patches)?;
        }
        match request.initial_latent {
            InitialLatent::Provided(latent) => {
                let noise = normalize_tensor(
                    Some(latent),
                    crate::musa_sla::model::ACTIVATION_DTYPE,
                    noise_shape(&self.config),
                    "initial latent",
                )?
                .expect("provided latent is present");
                transfers::copy_cpu_to_device(&noise, &inputs.noise)?;
            }
            InitialLatent::Generate { rng } => {
                self.normal_generator.borrow_mut().generate(rng)?;
            }
        }
        copy_token_ids(&inputs.token_ids, &observation.token_ids)?;
        Ok(())
    }

    fn run_eager(&self, inputs: &EagerInputs, request: &VlaRequest<'_>) -> Result<Action> {
        self.update_eager_inputs(inputs, request)?;
        Ok(Action::new(ops::with_session(&inputs.session, || {
            eager_traversal(&self.model, &self.spec, inputs, || {
                self.model.infer(
                    &inputs.patches,
                    &inputs.token_ids,
                    self.spec.token_count,
                    &inputs.noise,
                )
            })
        })?))
    }
}

impl PreparedInference for SlaPreparedInference {
    fn spec(&self) -> &InferenceSpec {
        &self.spec
    }

    fn status(&self) -> PreparationStatus {
        if self.backend.tuning().generation() != self.tuning_generation {
            return PreparationStatus::Invalidated;
        }
        PreparationStatus::Ready {
            mode: match self.strategy {
                ExecStrategy::Graph(_) => ExecutionMode::Graph,
                ExecStrategy::Eager(_) => ExecutionMode::Eager,
            },
            fallback_reason: self.fallback_reason.clone(),
        }
    }

    fn run(&self, request: &VlaRequest<'_>) -> Result<Action> {
        self.run_impl(request)
    }
}

impl SlaPreparedInference {
    fn run_impl(&self, request: &VlaRequest<'_>) -> Result<Action> {
        if self.status() == PreparationStatus::Invalidated {
            return Err(Error::Other(
                "SLA prepared plan is stale after tuning changed; prepare again".into(),
            ));
        }
        let observation = request.observation;
        observation.validate()?;
        if observation.state.is_some() || observation.action_mask.is_some() {
            return Err(Error::Other(
                "SLA uses state in prompt tokens and does not accept a state tensor or action mask"
                    .into(),
            ));
        }
        if observation
            .token_ids
            .iter()
            .any(|&id| id as usize >= self.config.vocab_size)
        {
            return Err(Error::Other(
                "SLA token ID exceeds checkpoint vocabulary".into(),
            ));
        }
        if !self.spec.matches(observation) {
            return Err(Error::Other(format!(
                "prepared SLA spec {:?} does not match observation {:?}",
                self.spec,
                observation.inference_spec()
            )));
        }
        let patches = match &observation.vision {
            VisionObservation::Patches(tensor) => normalize_tensor(
                Some(tensor),
                crate::musa_sla::model::ACTIVATION_DTYPE,
                patch_shape(&self.config),
                "patches",
            )?,
            VisionObservation::RgbU8 { bytes, .. } => {
                validate_image_bytes(&self.config, bytes)?;
                None
            }
        };
        match &self.strategy {
            ExecStrategy::Graph(graph) => {
                match request.initial_latent {
                    InitialLatent::Provided(latent) => {
                        let noise = normalize_tensor(
                            Some(latent),
                            crate::musa_sla::model::ACTIVATION_DTYPE,
                            noise_shape(&self.config),
                            "initial latent",
                        )?
                        .expect("provided latent is present");
                        graph.update(observation, &noise, patches.as_ref())?;
                    }
                    InitialLatent::Generate { rng } => {
                        graph.update_without_noise(observation, patches.as_ref())?;
                        self.normal_generator.borrow_mut().generate(rng)?;
                    }
                }
                Ok(Action::new(graph.replay_output()?))
            }
            ExecStrategy::Eager(inputs) => self.run_eager(inputs, request),
        }
    }
}

/// SLA model whose cached prepared plan owns all graph-visible resources.
///
/// A graph workspace can reserve multiple GiB, so the implicit `infer` path
/// retains only the most recently used shape. Callers that need more than one
/// simultaneously prepared shape can own those plans explicitly via `prepare`.
pub struct SlaModelRunner {
    backend: Arc<Context>,
    config: Arc<SlaConfig>,
    model: Bf16Model,
    /// Policy for plans this runner builds on its own. Explicit
    /// `prepare_with_policy`/`prepare_for` calls carry their own policy and
    /// are unaffected.
    execution_policy: ExecutionPolicy,
    prepared: RefCell<Option<(InferenceSpec, Rc<SlaPreparedInference>)>>,
}

// Keep policy selection testable without inducing a real GPU capture failure.
fn select_graph<G>(
    policy: ExecutionPolicy,
    capture: impl FnOnce() -> Result<G>,
) -> Result<(Option<G>, Option<String>)> {
    match policy {
        ExecutionPolicy::Eager => Ok((None, None)),
        ExecutionPolicy::RequireGraph => capture().map(|graph| (Some(graph), None)),
        ExecutionPolicy::PreferGraph => match capture() {
            Ok(graph) => Ok((Some(graph), None)),
            Err(error) => Ok((None, Some(error.to_string()))),
        },
    }
}

fn cached_or_build<K, V>(
    cache: &mut Option<(K, Rc<V>)>,
    key: K,
    build: impl FnOnce() -> Result<V>,
) -> Result<Rc<V>>
where
    K: Copy + PartialEq,
{
    if let Some((cached_key, value)) = cache.as_ref() {
        if *cached_key == key {
            return Ok(Rc::clone(value));
        }
    }

    // Drop the previous value before building its replacement. SLA graph
    // workspaces can reserve multiple GiB, so a transient 2x peak can OOM.
    drop(cache.take());
    let value = Rc::new(build()?);
    *cache = Some((key, Rc::clone(&value)));
    Ok(value)
}

impl SlaModelRunner {
    pub(in crate::musa_sla) fn new(
        backend: Arc<Context>,
        config: Arc<SlaConfig>,
        model: Bf16Model,
    ) -> Self {
        Self {
            backend,
            config,
            model,
            execution_policy: ExecutionPolicy::PreferGraph,
            prepared: RefCell::new(None),
        }
    }

    /// Choose how this runner builds the plans it caches for [`Self::infer`].
    ///
    /// [`ExecutionPolicy::RequireGraph`] turns a capture failure into an error
    /// instead of the eager fallback [`ExecutionPolicy::PreferGraph`] records,
    /// which is what keeps a verification run from silently measuring eager.
    pub(in crate::musa_sla) fn with_execution_policy(mut self, policy: ExecutionPolicy) -> Self {
        self.execution_policy = policy;
        self
    }

    fn allocate_prepared_buffers(&self, spec: &InferenceSpec) -> Result<PreparedBuffers> {
        spec.validate()?;
        if spec.token_count > self.config.max_token_len {
            return Err(Error::Other(format!(
                "SLA token count {} exceeds maximum {}",
                spec.token_count, self.config.max_token_len
            )));
        }
        let cuda = &*self.backend;
        let dtype = crate::musa_sla::model::ACTIVATION_DTYPE;
        let patches = backend::to_device(
            &self.backend,
            &Tensor::zeros(
                patch_shape(&self.config),
                crate::musa_sla::model::ACTIVATION_DTYPE,
            ),
        )?;
        let noise = backend::to_device(
            &self.backend,
            &Tensor::zeros(noise_shape(&self.config), dtype),
        )?;
        let normal_generator = backend::create_normal_generator(&self.backend, noise.clone())?;
        let token_ids = DeviceBuffer::alloc_zeros(spec.token_count * 4, cuda.device_id())
            .map_err(Error::Other)?;
        Ok(PreparedBuffers {
            patches,
            noise,
            token_ids,
            normal_generator,
        })
    }

    fn prepare_eager_inputs(
        &self,
        spec: &InferenceSpec,
        patches: Tensor,
        noise: Tensor,
        token_ids: DeviceBuffer,
        raw_images: Option<DeviceBuffer>,
    ) -> Result<EagerInputs> {
        let required = self.model.workspace_requirements(spec.token_count)?.bytes;
        let (inputs, _session) = super::prepare::with_capacity_ladder(
            &self.backend,
            "eager",
            required,
            |session| {
                // The caller's buffers are driver allocations; clone them so a
                // failed rung leaves the next attempt whole.
                let inputs = EagerInputs {
                    patches: patches.clone(),
                    raw_images: raw_images.clone(),
                    noise: noise.clone(),
                    token_ids: token_ids.clone(),
                    session: session.clone(),
                };
                let output = ops::prepare_with_session(&inputs.session, || {
                    eager_traversal(&self.model, spec, &inputs, || {
                        self.model.infer(
                            &inputs.patches,
                            &inputs.token_ids,
                            spec.token_count,
                            &inputs.noise,
                        )
                    })
                })?;
                Ok((inputs, output))
            },
            |_session, (inputs, output)| {
                backend::synchronize(&self.backend)?;
                drop(output);
                Ok(inputs)
            },
        )?;
        Ok(inputs)
    }

    fn build_eager(&self, spec: &InferenceSpec) -> Result<SlaPreparedInference> {
        let PreparedBuffers {
            patches,
            noise,
            token_ids,
            normal_generator,
        } = self.allocate_prepared_buffers(spec)?;
        let cuda = &*self.backend;
        let raw_images = spec
            .image_layout
            .is_some()
            .then(|| DeviceBuffer::alloc_zeros(image_bytes(&self.config), cuda.device_id()))
            .transpose()
            .map_err(Error::Other)?;
        let inputs = self.prepare_eager_inputs(spec, patches, noise, token_ids, raw_images)?;
        Ok(SlaPreparedInference {
            tuning_generation: self.backend.tuning().generation(),
            spec: *spec,
            backend: Arc::clone(&self.backend),
            config: Arc::clone(&self.config),
            model: self.model.clone(),
            strategy: ExecStrategy::Eager(inputs),
            normal_generator: RefCell::new(normal_generator),
            fallback_reason: None,
        })
    }

    fn build_prepared(
        &self,
        spec: &InferenceSpec,
        policy: ExecutionPolicy,
    ) -> Result<SlaPreparedInference> {
        self.build_prepared_using(spec, policy, |patches, tokens, noise| {
            super::prepare::capture_loaded(&self.model, spec, patches, tokens, noise)
        })
    }

    fn build_prepared_using(
        &self,
        spec: &InferenceSpec,
        policy: ExecutionPolicy,
        capture: impl FnOnce(&Tensor, &DeviceBuffer, &Tensor) -> Result<CapturedGraph>,
    ) -> Result<SlaPreparedInference> {
        if policy == ExecutionPolicy::Eager {
            return self.build_eager(spec);
        }
        let PreparedBuffers {
            patches,
            noise,
            token_ids,
            normal_generator,
        } = self.allocate_prepared_buffers(spec)?;
        let cuda = &*self.backend;
        let raw_rgb = spec.image_layout.is_some();

        let (graph, fallback_reason) =
            select_graph(policy, || capture(&patches, &token_ids, &noise))?;
        if let Some(reason) = &fallback_reason {
            eprintln!("[apxinf] SLA graph capture unavailable, using eager: {reason}");
        }
        let strategy = match graph {
            Some(graph) => ExecStrategy::Graph(graph),
            None => {
                let raw_images = if raw_rgb {
                    Some(
                        DeviceBuffer::alloc_zeros(image_bytes(&self.config), cuda.device_id())
                            .map_err(Error::Other)?,
                    )
                } else {
                    None
                };
                ExecStrategy::Eager(
                    self.prepare_eager_inputs(spec, patches, noise, token_ids, raw_images)?,
                )
            }
        };
        Ok(SlaPreparedInference {
            tuning_generation: self.backend.tuning().generation(),
            spec: *spec,
            backend: Arc::clone(&self.backend),
            config: Arc::clone(&self.config),
            model: self.model.clone(),
            strategy,
            fallback_reason,
            normal_generator: RefCell::new(normal_generator),
        })
    }
}

impl VlaRuntime for SlaModelRunner {
    fn model_variant(&self) -> Option<&'static str> {
        Some(self.model.name())
    }

    fn contract(&self) -> crate::VlaContract {
        crate::VlaContract {
            action_shape: [self.config.action_horizon, self.config.action_dim],
            patch_shape: [
                self.config.num_views * self.config.patches_per_view(),
                3 * self.config.patch_size * self.config.patch_size,
            ],
            max_token_len: self.config.max_token_len,
            num_views: self.config.num_views,
            image_size: self.config.image_size,
            patch_size: self.config.patch_size,
            accepts_rgb_u8: true,
        }
    }

    fn infer(&self, request: &VlaRequest<'_>) -> Result<Action> {
        let observation = request.observation;
        observation.validate()?;
        let spec = observation.inference_spec();
        let needs_prepare = self
            .prepared
            .borrow()
            .as_ref()
            .map_or(true, |(cached_spec, plan)| {
                *cached_spec != spec || plan.status() == PreparationStatus::Invalidated
            });
        if needs_prepare {
            // Release the old implicit plan before preparing a replacement.
            // Explicitly retained plans are caller-owned and remain alive.
            self.clear_prepared()?;
        }
        let prepared = {
            let mut cache = self.prepared.borrow_mut();
            if cache
                .as_ref()
                .is_some_and(|(cached_spec, _)| *cached_spec != spec)
            {
                drop(cache.take());
            }
            cached_or_build(&mut cache, spec, || {
                self.build_prepared(&spec, self.execution_policy)
            })?
        };
        prepared.run(request)
    }

    fn prepare(&self, spec: &InferenceSpec) -> Result<Box<dyn PreparedInference>> {
        self.prepare_with_policy(spec, self.execution_policy)
    }

    fn prepare_with_policy(
        &self,
        spec: &InferenceSpec,
        policy: ExecutionPolicy,
    ) -> Result<Box<dyn PreparedInference>> {
        Ok(Box::new(self.build_prepared(spec, policy)?))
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
        match self
            .prepared
            .borrow()
            .as_ref()
            .map(|(_, plan)| plan.status())
        {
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
        backend::synchronize(&self.backend)?;
        drop(self.prepared.borrow_mut().take());
        Ok(())
    }

    fn infer_host_f32(&self, request: &VlaRequest<'_>) -> Result<Vec<f32>> {
        let action = self.infer(request)?;
        backend::to_cpu(action.tensor())?.to_f32_vec()
    }
}

pub(super) fn kernel_image_layout(layout: ImageLayout) -> KernelImageLayout {
    match layout {
        ImageLayout::Nhwc => KernelImageLayout::Nhwc,
        ImageLayout::Nchw => KernelImageLayout::Nchw,
    }
}

fn patch_shape(config: &SlaConfig) -> Vec<usize> {
    vec![
        config.num_views * config.patches_per_view(),
        3 * config.patch_size * config.patch_size,
    ]
}

fn noise_shape(config: &SlaConfig) -> Vec<usize> {
    vec![config.action_horizon, config.action_dim]
}

fn image_bytes(config: &SlaConfig) -> usize {
    config.num_views * 3 * config.image_size * config.image_size
}

fn validate_image_bytes(config: &SlaConfig, bytes: &[u8]) -> Result<()> {
    let expected = image_bytes(config);
    if bytes.len() != expected {
        return Err(Error::Other(format!(
            "SLA expected {expected} raw image bytes, got {}",
            bytes.len()
        )));
    }
    Ok(())
}

fn copy_token_ids(buffer: &DeviceBuffer, token_ids: &[u32]) -> Result<()> {
    let bytes = token_ids
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect::<Vec<_>>();
    buffer.copy_from_host(&bytes).map_err(Error::Other)
}

fn normalize_tensor(
    tensor: Option<&Tensor>,
    dtype: DType,
    shape: Vec<usize>,
    label: &str,
) -> Result<Option<Tensor>> {
    let Some(tensor) = tensor else {
        return Ok(None);
    };
    if tensor.device() != Device::Cpu {
        return Err(Error::Other(format!("SLA {label} must be a CPU tensor")));
    }
    if tensor.shape().dims() != shape {
        return Err(Error::Other(format!(
            "SLA {label} shape {:?} does not match {:?}",
            tensor.shape().dims(),
            shape
        )));
    }
    if tensor.dtype() == dtype {
        return Ok(Some(tensor.clone()));
    }
    let values = tensor.to_f32_vec()?;
    let converted = match dtype {
        DType::F16 => Tensor::from_f16(
            shape,
            &values.into_iter().map(f16::from_f32).collect::<Vec<_>>(),
        )?,
        DType::BF16 => Tensor::from_bf16(
            shape,
            &values.into_iter().map(bf16::from_f32).collect::<Vec<_>>(),
        )?,
        _ => {
            return Err(Error::Other(format!(
                "SLA cannot normalize {label} to {dtype}"
            )))
        }
    };
    Ok(Some(converted))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LoadOptions;
    use std::path::Path;

    fn load_test_runner(options: LoadOptions) -> (Arc<Context>, SlaModelRunner) {
        let path =
            std::env::var("APXINF_SLA_TEST_CHECKPOINT").expect("fixed real checkpoint required");
        let backend = Arc::new(Context::new(0).unwrap());
        let runner =
            crate::musa_sla::load::load_runner(Path::new(&path), backend.clone(), &options)
                .unwrap();
        (backend, runner)
    }

    fn zero_inputs(config: &SlaConfig) -> (Observation, Tensor) {
        (
            Observation {
                vision: VisionObservation::Patches(Tensor::zeros(patch_shape(config), DType::BF16)),
                token_ids: vec![0; 10],
                state: None,
                action_mask: None,
            },
            Tensor::zeros(noise_shape(config), DType::BF16),
        )
    }

    fn host_values(tensor: &Tensor) -> Vec<f32> {
        transfers::to_cpu(tensor).unwrap().to_f32_vec().unwrap()
    }

    /// A host tensor of one repeated value, in the dtype every request
    /// normalizes from.
    fn host_tensor(dims: Vec<usize>, value: f32) -> Tensor {
        let count = dims.iter().product();
        Tensor::from_f32(dims, &vec![value; count]).unwrap()
    }

    /// Replay a privately captured official SLA fixture at backbone boundaries.
    /// JSON contains flattened RGB, token IDs, noise and expected stage arrays.
    #[test]
    #[ignore = "requires MUSA, APXINF_SLA_TEST_CHECKPOINT and APXINF_SLA_REFERENCE_FIXTURE"]
    fn official_reference_stages_match() {
        let fixture = std::env::var("APXINF_SLA_REFERENCE_FIXTURE").unwrap();
        let fixture: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(fixture).unwrap()).unwrap();
        let (backend, runner) = load_test_runner(LoadOptions::default());
        let rgb: Vec<u8> = serde_json::from_value(fixture["rgb"].clone()).unwrap();
        let tokens: Vec<u32> = serde_json::from_value(fixture["tokens"].clone()).unwrap();
        let noise: Vec<f32> = serde_json::from_value(fixture["noise"].clone()).unwrap();
        let raw = DeviceBuffer::alloc_zeros(rgb.len(), 0).unwrap();
        raw.copy_from_host(&rgb).unwrap();
        let ids = DeviceBuffer::alloc_zeros(tokens.len() * 4, 0).unwrap();
        copy_token_ids(&ids, &tokens).unwrap();
        let patches = backend::to_device(
            &backend,
            &Tensor::zeros(patch_shape(&runner.config), DType::BF16),
        )
        .unwrap();
        let noise = Tensor::from_f32(noise_shape(&runner.config), &noise).unwrap();
        let noise = normalize_tensor(
            Some(&noise),
            DType::BF16,
            noise_shape(&runner.config),
            "noise",
        )
        .unwrap()
        .unwrap();
        let noise = backend::to_device(&backend, &noise).unwrap();
        let compare = |name: &str, tensor: &Tensor, length: Option<usize>| {
            let actual = transfers::to_cpu(tensor).unwrap().to_f32_vec().unwrap();
            let actual = &actual[..length.unwrap_or(actual.len())];
            let expected: Vec<f64> =
                serde_json::from_value(fixture["expected"][name].clone()).unwrap();
            assert_eq!(actual.len(), expected.len(), "{name}");
            let (mut aa, mut bb, mut ab, mut diff, mut max) = (0., 0., 0., 0., 0f64);
            for (&a, &b) in actual.iter().zip(&expected) {
                let a = a as f64;
                aa += a * a;
                bb += b * b;
                ab += a * b;
                diff += (a - b) * (a - b);
                max = max.max((a - b).abs());
            }
            let cosine = ab / (aa * bb).sqrt();
            let relative_l2 = (diff / bb).sqrt();
            println!(
                "SLA reference {name}: cosine={cosine} relative_l2={relative_l2} max_abs={max}"
            );
            assert!(cosine >= 0.999 && relative_l2 <= 0.05, "{name}");
            if name == "actions" {
                assert!(max <= 0.125);
            }
        };
        // Diagnostic traversal deliberately reads stage outputs; production infer
        // has no intermediate transfers and uses the same model computation.
        runner
            .model
            .preprocess_rgb(&raw, &patches, KernelImageLayout::Nhwc)
            .unwrap();
        let vision = runner.model.encode_vision(&patches).unwrap();
        compare("vision", &vision, None);
        let prefix = runner
            .model
            .embed_prefix(&vision, &ids, tokens.len())
            .unwrap();
        let kv = runner.model.prefix_forward(&prefix).unwrap();
        for index in [0, runner.config.language.depth - 1] {
            compare(
                &format!("key_{index}"),
                &kv.keys[index],
                Some(kv.tokens * 256),
            );
            compare(
                &format!("value_{index}"),
                &kv.values[index],
                Some(kv.tokens * 256),
            );
        }
        let actions = runner.model.denoise_all_steps(&noise, &kv).unwrap();
        compare("actions", &actions, None);
    }

    /// Actions as raw bit patterns: the comparison these tests make is
    /// bit-identity, which `f32` equality would blur for signed zeros.
    fn action_bits(tensor: &Tensor) -> Vec<u32> {
        host_values(tensor)
            .iter()
            .map(|value| value.to_bits())
            .collect()
    }

    #[test]
    #[ignore = "requires MUSA and APXINF_SLA_TEST_CHECKPOINT"]
    fn native_preparation_failure_falls_back_and_retained_plan_runs() {
        let (backend, runner) = load_test_runner(LoadOptions {
            model_variant: Some("bf16".into()),
            ..LoadOptions::default()
        });
        let (observation, noise) = zero_inputs(&runner.config);
        let request = VlaRequest::provided(&observation, &noise);
        let spec = observation.inference_spec();
        let failing_capture = |_: &Tensor, _: &DeviceBuffer, _: &Tensor| -> Result<CapturedGraph> {
            crate::musa_sla::backend::capture(&backend, || backend::synchronize(&backend))?;
            panic!("MUSA must reject synchronization during stream capture");
        };
        assert!(runner
            .build_prepared_using(&spec, ExecutionPolicy::RequireGraph, failing_capture)
            .is_err());
        let fallback = runner
            .build_prepared_using(&spec, ExecutionPolicy::PreferGraph, failing_capture)
            .unwrap();
        assert!(matches!(
            fallback.status(),
            PreparationStatus::Ready {
                mode: ExecutionMode::Eager,
                fallback_reason: Some(_)
            }
        ));
        let expected = host_values(fallback.run(&request).unwrap().tensor());
        drop(fallback);
        let recovered = runner
            .prepare_with_policy(&spec, ExecutionPolicy::RequireGraph)
            .unwrap();
        drop(runner);
        drop(backend);
        let actual = host_values(recovered.run(&request).unwrap().tensor());
        assert_eq!(expected, actual);
    }

    #[test]
    #[ignore = "requires MUSA and APXINF_SLA_TEST_CHECKPOINT"]
    fn native_prepare_for_reuses_prepared_execution() {
        let (backend, runner) = load_test_runner(LoadOptions {
            model_variant: Some("bf16".into()),
            ..LoadOptions::default()
        });
        assert_eq!(runner.model_variant(), Some("bf16"));
        let (observation, noise) = zero_inputs(&runner.config);
        let request = VlaRequest::provided(&observation, &noise);
        for policy in [ExecutionPolicy::Eager, ExecutionPolicy::RequireGraph] {
            let prepared = runner.prepare_for(&request, policy).unwrap();
            let first = host_values(prepared.run(&request).unwrap().tensor());
            let second = host_values(prepared.run(&request).unwrap().tensor());
            backend::synchronize(&backend).unwrap();
            assert_eq!(first, second);
            assert!(second.iter().all(|x| x.is_finite()));
            let mut incompatible = observation.clone();
            incompatible.token_ids.push(1);
            assert!(prepared
                .run(&VlaRequest::provided(&incompatible, &noise))
                .is_err());
            backend
                .install_tuning(apxinf_musa::tuning::TuningSession::inference(
                    backend.tuning().store(),
                ))
                .unwrap();
            assert_eq!(prepared.status(), PreparationStatus::Invalidated);
            assert!(prepared.run(&request).is_err());
        }
    }

    /// The implicit plan honors the policy this runner was configured with,
    /// and reports the mode it landed on rather than the one requested.
    #[test]
    #[ignore = "requires MUSA and APXINF_SLA_TEST_CHECKPOINT"]
    fn configured_policy_reaches_the_implicit_plan() {
        let (backend, runner) = load_test_runner(LoadOptions {
            model_variant: Some("bf16".into()),
            execution_policy: Some(ExecutionPolicy::Eager),
            ..LoadOptions::default()
        });
        assert_eq!(runner.execution_mode(), "unprepared");
        let (observation, noise) = zero_inputs(&runner.config);
        let request = VlaRequest::provided(&observation, &noise);
        runner.infer(&request).unwrap();
        assert_eq!(runner.execution_mode(), "eager");
    }

    /// Capture acceptance: the captured plan has to produce the eager plan's
    /// numbers under the inputs it was captured with **and** under different
    /// ones.
    ///
    /// A graph that only reproduced the tensors it recorded would be a
    /// recording of one call. What capture claims is that the fixed-step loop
    /// is the same computation with its addresses frozen, so changing patches
    /// and noise must move both plans the same way — bit for bit, since
    /// nothing separates the two paths but the traversal being recorded.
    ///
    /// `RequireGraph`, not `PreferGraph`: a capture that fell back would make
    /// this eager-versus-eager and pass without testing capture at all.
    #[test]
    #[ignore = "requires MUSA and APXINF_SLA_TEST_CHECKPOINT"]
    fn captured_plan_matches_the_eager_plan_under_changed_inputs() {
        let (backend, runner) = load_test_runner(LoadOptions {
            model_variant: Some("bf16".into()),
            ..LoadOptions::default()
        });
        let spec = zero_inputs(&runner.config).0.inference_spec();
        let cases = [
            ("the captured inputs", 0.0, 0.0),
            ("changed inputs", 0.375, -0.5),
        ];
        let run_plan = |plan: &SlaPreparedInference, patch_value: f32, noise_value: f32| {
            let observation = Observation {
                vision: VisionObservation::Patches(host_tensor(
                    patch_shape(&runner.config),
                    patch_value,
                )),
                token_ids: vec![1; 10],
                state: None,
                action_mask: None,
            };
            let noise = host_tensor(noise_shape(&runner.config), noise_value);
            let request = VlaRequest::provided(&observation, &noise);
            action_bits(plan.run(&request).unwrap().tensor())
        };

        let eager = runner
            .build_prepared(&spec, ExecutionPolicy::Eager)
            .unwrap();
        let eager_bits: Vec<_> = cases
            .iter()
            .map(|(_, patch, noise)| run_plan(&eager, *patch, *noise))
            .collect();
        assert_eq!(
            run_plan(&eager, cases[0].1, cases[0].2),
            eager_bits[0],
            "the eager plan is not deterministic across its own runs"
        );

        let captured = runner
            .build_prepared(&spec, ExecutionPolicy::RequireGraph)
            .unwrap();
        assert_eq!(
            captured.status(),
            PreparationStatus::Ready {
                mode: ExecutionMode::Graph,
                fallback_reason: None
            },
            "the plan must capture; a fallback would compare eager with eager"
        );
        let ExecStrategy::Graph(graph) = &captured.strategy else {
            unreachable!("the status above says this plan captured");
        };
        // What the warm-up pass ran is what the graph is a record of. Every
        // shape on that list has to be one the eager plan runs too; the
        // difference in the other direction is the second traversals' own
        // bookkeeping, not a shape capture skipped.
        let warmed = graph.prepared_shapes();
        assert!(
            warmed
                .iter()
                .any(|shape| matches!(shape, backend::OperationShape::Gemm { .. })),
            "a SLA capture with no GEMM recorded is not this model"
        );
        assert!(
            warmed
                .iter()
                .any(|shape| matches!(shape, backend::OperationShape::Attention { .. })),
            "a SLA capture with no attention recorded is not this model"
        );
        let ExecStrategy::Eager(eager_inputs) = &eager.strategy else {
            unreachable!("this plan was built eager");
        };
        let eager_shapes = eager_inputs.session.prepared_shapes();
        for shape in &warmed {
            assert!(
                eager_shapes.contains(shape),
                "the graph warmed {shape}, which the eager traversal never ran"
            );
        }
        println!(
            "{} shapes warmed, workspace {} of {} bytes used",
            warmed.len(),
            graph.workspace_used_bytes(),
            graph.workspace_bytes()
        );

        let workspace = graph.workspace_used_bytes();
        let retained_output = graph.output().clone();
        let address = format!(
            "{:?}",
            DeviceBuffer::from_tensor(&retained_output)
                .unwrap()
                .address()
        );
        for (index, (label, patch, noise)) in cases.iter().enumerate() {
            let actual = run_plan(&captured, *patch, *noise);
            assert_eq!(
                actual, eager_bits[index],
                "eager and captured disagree on {label}"
            );
            assert_eq!(
                format!(
                    "{:?}",
                    DeviceBuffer::from_tensor(graph.output()).unwrap().address()
                ),
                address
            );
            assert_eq!(
                action_bits(&retained_output),
                actual,
                "retained graph outputs alias the latest replay, rather than snapshotting it"
            );
            assert_eq!(
                graph.workspace_used_bytes(),
                workspace,
                "a replay allocated from the arena: {label}"
            );
        }
        drop(captured);
        drop(eager);
        drop(runner);
        assert_eq!(
            action_bits(&retained_output),
            *eager_bits.last().unwrap(),
            "an output tensor must retain its storage after the plan and model drop"
        );
    }

    #[test]
    fn execution_policy_does_not_hide_capture_failure() {
        let failure = || Err::<(), _>(Error::Other("capture fixture failure".into()));
        assert!(select_graph(ExecutionPolicy::RequireGraph, failure).is_err());
        let (graph, reason) = select_graph(ExecutionPolicy::PreferGraph, failure).unwrap();
        assert!(graph.is_none());
        assert!(reason.unwrap().contains("capture fixture failure"));
        let eager = select_graph::<()>(ExecutionPolicy::Eager, || panic!("eager must not capture"));
        assert_eq!(eager.unwrap(), (None, None));
        assert_eq!(
            select_graph(ExecutionPolicy::RequireGraph, || Ok(7)).unwrap(),
            (Some(7), None)
        );
    }

    #[test]
    fn most_recent_cache_reuses_and_drops_before_replacement() {
        struct DropSpy(Rc<std::cell::Cell<usize>>);

        impl Drop for DropSpy {
            fn drop(&mut self) {
                self.0.set(self.0.get() + 1);
            }
        }

        let drops = Rc::new(std::cell::Cell::new(0));
        let mut cache = None;
        let first = cached_or_build(&mut cache, 1u8, || Ok(DropSpy(Rc::clone(&drops)))).unwrap();
        let reused =
            cached_or_build(&mut cache, 1u8, || panic!("must reuse cached value")).unwrap();
        assert!(Rc::ptr_eq(&first, &reused));

        drop(first);
        drop(reused);
        let replacement = cached_or_build(&mut cache, 2u8, || {
            assert_eq!(
                drops.get(),
                1,
                "old value must drop before replacement build"
            );
            Ok(DropSpy(Rc::clone(&drops)))
        })
        .unwrap();
        assert_eq!(cache.as_ref().map(|(key, _)| *key), Some(2));

        drop(replacement);
        drop(cache);
        assert_eq!(drops.get(), 2);
    }
}
