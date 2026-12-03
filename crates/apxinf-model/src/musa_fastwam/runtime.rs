use super::model::FastWamEagerOutput;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use apxinf_core::{DType, Device, Error, Graph, Result, Tensor};
use apxinf_musa::ops;
use apxinf_musa::transfers::to_cpu;
use apxinf_musa::tuning::without_autotune;

use crate::auto::{LoadOptions, ModelPrecision};
use crate::vla::ExecutionPolicy;

use super::{FastWamConfig, FastWamMode, FastWamModel, FastWamWeights, WanVae, WanVaeWeights};

const GRAPH_ARENA_BYTES: usize = 7 << 30;

pub struct FastWamRuntime {
    config: FastWamConfig,
    model: Rc<FastWamModel>,
    vae: Rc<WanVae>,
    execution_policy: ExecutionPolicy,
    bound: Option<FastWamPreparedInputs>,
    prepared: Option<FastWamPreparedPlan>,
    graph_setup_failed: bool,
}

/// Device-resident, fixed-profile inputs. The tensors are intentionally kept
/// alive for the lifetime of a captured graph because the graph records their
/// addresses, not their Rust handles.
#[derive(Clone)]
struct FastWamPreparedInputs {
    image: Tensor,
    context: Tensor,
    proprio: Tensor,
    action_noise: Tensor,
    video_noise: Option<Tensor>,
}

struct FastWamPreparedPlan {
    model: Rc<FastWamModel>,
    vae: Rc<WanVae>,
    inputs: FastWamPreparedInputs,
    vae_session: apxinf_musa::ExecutionSession,
    model_session: apxinf_musa::ExecutionSession,
    first_frame_bridge: Tensor,
    vae_graph: Option<apxinf_musa::CapturedGraph>,
    vae_graph_output: Option<Tensor>,
    graph: Option<apxinf_musa::CapturedGraph>,
    graph_output: Option<FastWamEagerOutput>,
}

pub struct FastWamRequest<'a> {
    pub image: &'a Tensor,
    pub context: &'a Tensor,
    pub context_mask: &'a [u8],
    pub proprio: &'a Tensor,
    pub action_noise: &'a Tensor,
    pub video_noise: Option<&'a Tensor>,
}

pub struct FastWamOutputs {
    pub action: Tensor,
    pub video_latents: Option<Tensor>,
    pub decoded_video: Option<Tensor>,
}

pub fn load(path: &Path, device: Device, options: &LoadOptions) -> Result<FastWamRuntime> {
    let Device::Musa(device_id) = device else {
        return Err(Error::Other(format!(
            "Fast-WAM requires MUSA, not {device}"
        )));
    };
    if !matches!(
        options.precision,
        ModelPrecision::Auto | ModelPrecision::Bf16
    ) {
        return Err(Error::Other(
            "MUSA Fast-WAM currently supports BF16 only".into(),
        ));
    }
    if options.synthetic.is_some() || options.calibration_path.is_some() {
        return Err(Error::Other(
            "MUSA Fast-WAM does not support synthetic or calibration loading".into(),
        ));
    }
    let mode = options
        .model_variant
        .as_deref()
        .unwrap_or("fast")
        .parse::<FastWamMode>()
        .map_err(|_| Error::Other("Fast-WAM model_variant must be fast, idm, or joint".into()))?;
    let config = FastWamConfig::libero_2cam224(mode);
    let root = if path.is_dir() {
        path
    } else {
        path.parent().unwrap_or_else(|| Path::new("."))
    };
    let model_path = options
        .assets
        .get("model")
        .cloned()
        .unwrap_or_else(|| root.join("model"));
    let vae_path = options
        .assets
        .get("vae")
        .cloned()
        .unwrap_or_else(|| root.join("vae"));
    let model_weights = FastWamWeights::from_safetensors(&config, &model_path)?;
    let vae_weights = WanVaeWeights::from_safetensors(&vae_path)?;
    let model = FastWamModel::from_host(device_id, config.clone(), model_weights)?;
    model.backend().install_tactics(options)?;
    let vae = WanVae::from_host(model.backend().clone(), &config, vae_weights)?;
    let execution_policy = options.execution_policy.unwrap_or(ExecutionPolicy::Eager);
    let runtime = FastWamRuntime {
        config,
        model: Rc::new(model),
        vae: Rc::new(vae),
        execution_policy,
        bound: None,
        prepared: None,
        graph_setup_failed: false,
    };
    Ok(runtime)
}

impl FastWamRuntime {
    pub fn bind(&mut self, request: FastWamRequest<'_>) -> Result<()> {
        if request.context_mask.len() != self.config.context_len
            || request.context_mask.contains(&0)
        {
            return Err(Error::Other(
                "Fast-WAM requires an all-valid 128-token context mask".into(),
            ));
        }
        if request.video_noise.is_some() != (self.config.mode != FastWamMode::Fast) {
            return Err(Error::Other(
                "video_noise is required for IDM/Joint and absent for Fast".into(),
            ));
        }
        let host = |tensor: &Tensor, shape: &[usize], name: &str| {
            if tensor.device() != Device::Cpu || tensor.shape().dims() != shape {
                return Err(Error::Other(format!(
                    "Fast-WAM {name} requires CPU input of shape {shape:?}"
                )));
            }
            to_bf16(tensor, name)
        };
        let image = host(request.image, &[1, 3, 224, 448], "image")?;
        let context = host(request.context, &[1, 128, 4096], "context")?;
        let proprio = host(request.proprio, &[1, 8], "proprio")?;
        let action_noise = host(request.action_noise, &[1, 32, 7], "action_noise")?;
        let video_noise = request
            .video_noise
            .map(|t| host(t, &[1, 48, 3, 14, 28], "video_noise"))
            .transpose()?;
        let backend = self.model.backend();
        backend.synchronize()?;
        let old = self.bound.take();
        let upload = |src: &Tensor, dst: Option<&Tensor>| -> Result<Tensor> {
            if let Some(dst) = dst {
                apxinf_musa::transfers::copy_cpu_to_device(src, dst)?;
                Ok(dst.clone())
            } else {
                backend.to_device(src)
            }
        };
        let updated = (|| {
            Ok(FastWamPreparedInputs {
                image: upload(&image, old.as_ref().map(|b| &b.image))?,
                context: upload(&context, old.as_ref().map(|b| &b.context))?,
                proprio: upload(&proprio, old.as_ref().map(|b| &b.proprio))?,
                action_noise: upload(&action_noise, old.as_ref().map(|b| &b.action_noise))?,
                video_noise: video_noise
                    .as_ref()
                    .map(|t| upload(t, old.as_ref().and_then(|b| b.video_noise.as_ref())))
                    .transpose()?,
            })
        })();
        match updated {
            Ok(inputs) => {
                self.bound = Some(inputs);
                Ok(())
            }
            Err(err) => {
                self.prepared = None;
                self.graph_setup_failed = false;
                Err(err)
            }
        }
    }

    fn run_device_with(
        model: &FastWamModel,
        vae: &WanVae,
        inputs: &FastWamPreparedInputs,
    ) -> Result<FastWamEagerOutput> {
        let first_frame = vae.encode_first_frame(&inputs.image)?;
        let output = model.infer_eager_from_latents(
            &inputs.context,
            &inputs.proprio,
            &first_frame,
            &inputs.action_noise,
            inputs.video_noise.as_ref(),
        )?;
        Ok(output)
    }

    fn build_prepared_plan(
        &self,
        inputs: FastWamPreparedInputs,
        policy: ExecutionPolicy,
    ) -> Result<FastWamPreparedPlan> {
        let (vae_session, model_session) =
            apxinf_musa::ExecutionSession::with_shared_bump_capacity(
                GRAPH_ARENA_BYTES,
                self.model.backend().device_id(),
            )?;

        let first_frame =
            ops::prepare_with_session(&vae_session, || self.vae.encode_first_frame(&inputs.image))
                .map_err(|error| Error::Other(format!("Fast-WAM VAE preflight failed: {error}")))?;
        self.model.backend().synchronize()?;

        let context = self.model.backend().context_arc();
        // Capture VAE immediately after its own preflight.  Keeping this
        // adjacent is important for muDNN: a later, unrelated DiT traversal
        // can touch stream-scoped vendor state before the VAE capture starts.
        let vae_captured = apxinf_musa::capture_isolated(Arc::clone(&context), || {
            without_autotune(|| {
                ops::with_session(&vae_session, || self.vae.encode_first_frame(&inputs.image))
            })
        });
        let (vae_graph, captured_first_frame) = match vae_captured {
            Ok((graph, output)) => (Some(graph), Some(output)),
            Err(error) if policy == ExecutionPolicy::RequireGraph => {
                return Err(Error::Other(format!(
                    "Fast-WAM VAE MUSA graph capture is required but failed: {error}"
                )));
            }
            Err(error) => {
                eprintln!(
                    "[apxinf] Fast-WAM VAE graph capture unavailable, using prepared eager: {error}"
                );
                (None, None)
            }
        };

        // A shared arena is reset when the DiT session is prepared. Keep the
        // VAE->DiT boundary tensor outside that reusable storage; otherwise
        // the first DiT allocation could overwrite the VAE latent before the
        // graph has consumed it.
        let source = captured_first_frame.as_ref().unwrap_or(&first_frame);
        let first_frame_bridge = self.model.backend().to_device(&Tensor::zeros(
            source.shape().dims().to_vec(), DType::BF16,
        ))?;
        apxinf_musa::transfers::copy_device_to_device(
            source, &first_frame_bridge, self.model.backend().context(),
        )?;
        self.model.backend().synchronize()?;
        if context.tuning().autotune_enabled() {
            if let Some(graph) = &vae_graph {
                graph.replay()?;
            }
        }

        // Prime DiT provider descriptors/tactics and lay out every temporary
        // before capture. Only this model traversal is recorded; request
        // latency still includes the prepared VAE traversal above.
        let eager_output = ops::prepare_with_session(&model_session, || {
            self.model.infer_eager_from_latents(
                &inputs.context,
                &inputs.proprio,
                &first_frame_bridge,
                &inputs.action_noise,
                inputs.video_noise.as_ref(),
            )
        })
        .map(|output| output.action)
        .map_err(|error| Error::Other(format!("Fast-WAM DiT graph preflight failed: {error}")))?;
        self.model.backend().synchronize()?;
        drop(eager_output);

        let mut captured_output = None;
        let captured = apxinf_musa::capture(context, || {
            captured_output = Some(without_autotune(|| {
                ops::with_session(&model_session, || {
                    self.model.infer_eager_from_latents(
                        &inputs.context,
                        &inputs.proprio,
                        &first_frame_bridge,
                        &inputs.action_noise,
                        inputs.video_noise.as_ref(),
                    )
                })
            })?);
            Ok(())
        });
        match captured {
            Ok(graph) => {
                eprintln!("[apxinf] Fast-WAM MUSA graph captured");
                Ok(FastWamPreparedPlan {
                    model: Rc::clone(&self.model),
                    vae: Rc::clone(&self.vae),
                    inputs,
                    vae_session,
                    model_session,
                    first_frame_bridge,
                    vae_graph,
                    vae_graph_output: captured_first_frame,
                    graph: Some(graph),
                    graph_output: Some(captured_output.expect("capture produced Fast-WAM output")),
                })
            }
            Err(error) if policy == ExecutionPolicy::PreferGraph => {
                let reason = error.to_string();
                eprintln!(
                    "[apxinf] Fast-WAM MUSA graph capture unavailable, using prepared eager: {reason}"
                );
                Ok(FastWamPreparedPlan {
                    model: Rc::clone(&self.model),
                    vae: Rc::clone(&self.vae),
                    inputs,
                    vae_session,
                    model_session,
                    first_frame_bridge,
                    vae_graph: None,
                    vae_graph_output: None,
                    graph: None,
                    graph_output: None,
                })
            }
            Err(error) => Err(Error::Other(format!(
                "Fast-WAM MUSA graph capture is required but failed: {error}"
            ))),
        }
    }

    fn run(&mut self) -> Result<FastWamEagerOutput> {
        let inputs = self
            .bound
            .as_ref()
            .ok_or_else(|| Error::Other("bind Fast-WAM inputs first".into()))?;
        if self.execution_policy == ExecutionPolicy::Eager || self.graph_setup_failed {
            return Self::run_device_with(&self.model, &self.vae, inputs);
        }
        if self.prepared.is_none() {
            match self.build_prepared_plan(inputs.clone(), self.execution_policy) {
                Ok(plan) => self.prepared = Some(plan),
                Err(error) if self.execution_policy == ExecutionPolicy::PreferGraph => {
                    eprintln!("[apxinf] Fast-WAM graph setup failed, using eager: {error}");
                    self.graph_setup_failed = true;
                    return Self::run_device_with(&self.model, &self.vae, inputs);
                }
                Err(error) => return Err(error),
            }
        }
        self.prepared.as_ref().unwrap().run()
    }

    pub fn action_to_host(&mut self) -> Result<Tensor> {
        let output = self.run()?;
        self.synchronize()?;
        to_cpu(&output.action)
    }

    pub fn outputs_to_host(&mut self) -> Result<FastWamOutputs> {
        let output = self.run()?;
        let decoded = output
            .video_latents
            .as_ref()
            .map(|t| self.vae.decode(t))
            .transpose()?;
        self.synchronize()?;
        Ok(FastWamOutputs {
            action: to_cpu(&output.action)?,
            video_latents: output.video_latents.as_ref().map(to_cpu).transpose()?,
            decoded_video: decoded.as_ref().map(to_cpu).transpose()?,
        })
    }

    pub fn synchronize(&self) -> Result<()> {
        self.model.backend().synchronize()
    }

    pub fn mode(&self) -> &'static str {
        match self.config.mode {
            FastWamMode::Fast => "fast",
            FastWamMode::Idm => "idm",
            FastWamMode::Joint => "joint",
        }
    }

    pub fn execution_mode(&self) -> &'static str {
        if self.prepared.as_ref().is_some_and(|p| p.graph.is_some()) {
            "musa-graph"
        } else {
            "no_graph"
        }
    }

    pub fn optimizations(&self) -> std::collections::BTreeMap<&'static str, bool> {
        self.model.optimizations.values()
    }
}

impl FastWamPreparedPlan {
    fn run(&self) -> Result<FastWamEagerOutput> {
        let first_frame = if let Some(graph) = &self.vae_graph {
            graph.replay()?;
            self.vae_graph_output
                .as_ref()
                .expect("captured Fast-WAM VAE graph has an output")
                .clone()
        } else {
            ops::with_session(&self.vae_session, || {
                self.vae.encode_first_frame(&self.inputs.image)
            })?
        };
        apxinf_musa::transfers::copy_device_to_device(
            &first_frame, &self.first_frame_bridge, self.model.backend().context(),
        )?;
        let output = if let Some(graph) = &self.graph {
            graph.replay()?;
            self.graph_output
                .as_ref()
                .expect("captured Fast-WAM graph has an output")
                .clone()
        } else {
            let output = ops::with_session(&self.model_session, || {
                self.model.infer_eager_from_latents(
                    &self.inputs.context,
                    &self.inputs.proprio,
                    &self.first_frame_bridge,
                    &self.inputs.action_noise,
                    self.inputs.video_noise.as_ref(),
                )
            })?;
            output
        };
        Ok(output)
    }
}

fn to_bf16(tensor: &Tensor, name: &str) -> Result<Tensor> {
    match tensor.dtype() {
        DType::BF16 => Ok(tensor.clone()),
        DType::F32 if tensor.device() == Device::Cpu => Tensor::from_bf16(
            tensor.shape().dims().to_vec(),
            &tensor
                .to_f32_vec()?
                .into_iter()
                .map(half::bf16::from_f32)
                .collect::<Vec<_>>(),
        ),
        dtype => Err(Error::Other(format!(
            "Fast-WAM {name} must be CPU f32 or bf16, got {dtype} on {}",
            tensor.device()
        ))),
    }
}
