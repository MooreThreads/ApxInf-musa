//! Prepared/‌captured execution for π0-FAST on MUSA.
//!
//! The fixed-shape path owns everything a replay reads: the arena, the patch
//! and token-id inputs, and the token output. Preparation runs the real
//! traversal once through [`ops::prepare_with_session`] (which allocates the
//! arena slices and warms the provider shapes a capture needs) and then records
//! it with [`apxinf_musa::capture`]. `PreferGraph` falls back to an eager plan
//! that reuses that warm session; `RequireGraph` reports the capture failure
//! instead.
//!
//! The graph starts *after* the FP32 patch GEMM: muBLAS's FP32 path is not
//! stream-capturable on this stack (the probe in `kernels/gemm/f32.rs` shows
//! the rejected capture), so every call first runs the eager projection into a
//! deterministic arena slice and then replays the rest — position epilogue,
//! vision tower, language prefix and the whole decode loop. That matches the
//! justified-partition fallback in `doc/model-execution-wiring.md`; the
//! partition boundary is device-resident.
//!
//! Unlike PI0.5 there is no request-carried noise: the decode loop feeds its
//! own argmax output back into the embedding lookup on device, so the captured
//! segment has no host round trip. The only host transfer left in `run` is the
//! public token output.

use std::cell::RefCell;
use std::sync::Arc;

use apxinf_core::{DType, Error, Graph, Result, Tensor};

use crate::vla::{
    Action, ExecutionMode, ExecutionPolicy, ImageLayout, InferenceSpec, Observation,
    PreparationStatus, PreparedInference, VisionObservation, VlaRequest,
};

use super::backend::{ops, DeviceBuffer as MusaBuffer};
use super::bf16_runtime::{arena_capacity, Pi0FastBf16Runtime};
use super::Pi0FastConfig;

/// Device buffers one prepared plan reads and writes in place.
struct PreparedInputs {
    raw_images: Option<MusaBuffer>,
    token_ids: MusaBuffer,
    tokens: MusaBuffer,
    token_count: usize,
    geometry: Option<ops::GatherPatchGeometry>,
}

impl PreparedInputs {
    /// Eager prologue: optional device patchification, then the FP32 patch
    /// GEMM. muBLAS's FP32 GEMM refuses stream capture on this stack, so this
    /// half of the patch embedding stays outside the graph.
    fn project(&self, runtime: &Pi0FastBf16Runtime, patches: &mut Tensor) -> Result<Tensor> {
        if let (Some(images), Some(geometry)) = (&self.raw_images, self.geometry) {
            ops::gather(
                runtime.ctx(),
                ops::GatherArgs::rgb_to_patches(images, patches, geometry),
            )?;
        }
        runtime.image_projection(patches)
    }

    /// The captured segment: position epilogue, vision tower, prefix and the
    /// whole decode loop.
    fn traverse(&self, runtime: &Pi0FastBf16Runtime, projection: &Tensor) -> Result<()> {
        runtime.infer_after_projection(
            projection,
            &self.token_ids,
            self.token_count,
            &self.tokens,
        )
    }
}

enum Strategy {
    /// The warm-up session reused for every call.
    Eager(ops::ExecutionSession),
    /// A recorded traversal. The session it was recorded on stays alive
    /// because the graph points into that arena.
    Graph {
        graph: Box<dyn Graph>,
        session: ops::ExecutionSession,
    },
}

pub(super) struct Pi0FastPreparedInference {
    spec: InferenceSpec,
    runtime: Arc<Pi0FastBf16Runtime>,
    inputs: PreparedInputs,
    /// `gather` writes the patch input in place, and `run` takes `&self`.
    patches: RefCell<Tensor>,
    strategy: Strategy,
    fallback_reason: Option<String>,
}

impl Pi0FastPreparedInference {
    /// Run the plan and hand back the generated action tokens.
    pub(super) fn run_tokens(&self, observation: &Observation) -> Result<Vec<u32>> {
        self.update_inputs(observation)?;
        match &self.strategy {
            Strategy::Eager(session) => {
                let mut patches = self.patches.borrow_mut();
                ops::with_session(session, || {
                    let projection = self.inputs.project(&self.runtime, &mut patches)?;
                    self.inputs.traverse(&self.runtime, &projection)
                })?;
            }
            Strategy::Graph { graph, session } => {
                // The eager prologue has to run first: it allocates the FP32
                // projection the graph reads, and a session reset is what makes
                // that allocation land on the address the graph was recorded
                // with.
                let mut patches = self.patches.borrow_mut();
                ops::with_session(session, || {
                    self.inputs
                        .project(&self.runtime, &mut patches)
                        .map(|_projection| ())
                })?;
                graph.replay()?;
            }
        }
        // Public output boundary: the ids are the one value that leaves the
        // device. `copy_to_host` is a blocking transfer, so it orders behind
        // the traversal it reads without a separate synchronisation.
        let mut bytes = vec![0u8; self.output_bytes()];
        self.inputs
            .tokens
            .copy_to_host(&mut bytes)
            .map_err(Error::Other)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|chunk| u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect())
    }

    /// Upload one observation into the stable input buffers.
    fn update_inputs(&self, observation: &Observation) -> Result<()> {
        observation.validate()?;
        if !self.spec.matches(observation) {
            return Err(Error::Other(format!(
                "π0-FAST prepared inference expects {:?}, got {:?}",
                self.spec,
                observation.inference_spec()
            )));
        }
        // A replayed graph may still be reading these buffers.
        self.runtime.ctx().synchronize()?;
        match &observation.vision {
            VisionObservation::Patches(tensor) => {
                if tensor.dtype() != DType::F32 {
                    return Err(Error::Other(format!(
                        "π0-FAST prepared inference expects FP32 patches, got {}",
                        tensor.dtype()
                    )));
                }
                apxinf_musa::transfers::copy_cpu_to_device(tensor, &self.patches.borrow())
            }
            VisionObservation::RgbU8 { bytes, .. } => {
                let images = self.inputs.raw_images.as_ref().ok_or_else(|| {
                    Error::Other("π0-FAST prepared inference was built for patch input".into())
                })?;
                if bytes.len() != images.len() {
                    return Err(Error::Other(format!(
                        "π0-FAST prepared inference expects {} image bytes, got {}",
                        images.len(),
                        bytes.len()
                    )));
                }
                images.copy_from_host(bytes).map_err(Error::Other)
            }
        }?;
        let ids: Vec<u8> = observation
            .token_ids
            .iter()
            .flat_map(|id| id.to_ne_bytes())
            .collect();
        self.inputs
            .token_ids
            .copy_from_host(&ids)
            .map_err(Error::Other)
    }

    fn output_bytes(&self) -> usize {
        self.runtime.config().max_action_tokens * std::mem::size_of::<u32>()
    }
}

impl PreparedInference for Pi0FastPreparedInference {
    fn spec(&self) -> &InferenceSpec {
        &self.spec
    }

    fn status(&self) -> PreparationStatus {
        match self.strategy {
            Strategy::Eager(_) => PreparationStatus::Ready {
                mode: ExecutionMode::Eager,
                fallback_reason: self.fallback_reason.clone(),
            },
            Strategy::Graph { .. } => PreparationStatus::Ready {
                mode: ExecutionMode::Graph,
                fallback_reason: None,
            },
        }
    }

    fn run(&self, request: &VlaRequest<'_>) -> Result<Action> {
        let tokens = self.run_tokens(request.observation)?;
        let values: Vec<f32> = tokens.iter().map(|token| *token as f32).collect();
        Ok(Action::new(Tensor::from_f32(vec![1, values.len()], &values)?))
    }
}

/// Build the fixed-shape plan for `spec`.
pub(super) fn build(
    runtime: &Arc<Pi0FastBf16Runtime>,
    spec: &InferenceSpec,
    policy: ExecutionPolicy,
) -> Result<Pi0FastPreparedInference> {
    spec.validate()?;
    let config = runtime.config();
    if spec.token_count > config.max_token_len + 1 {
        return Err(Error::Other(format!(
            "π0-FAST prepared inference token count {} exceeds {}",
            spec.token_count,
            config.max_token_len + 1
        )));
    }
    let device = runtime.ctx().device_id();

    let patch_width = 3 * config.patch_size * config.patch_size;
    let mut patches = apxinf_musa::transfers::to_device(
        &Tensor::zeros(vec![config.patch_tokens(), patch_width], DType::F32),
        device,
    )?;
    let raw_images = match spec.image_layout {
        Some(_) => Some(
            MusaBuffer::alloc_zeros(image_bytes(config)?, device).map_err(Error::Other)?,
        ),
        None => None,
    };
    let geometry = spec.image_layout.map(|layout| ops::GatherPatchGeometry {
        views: config.effective_views(),
        image_size: config.image_size,
        patch_size: config.patch_size,
        nhwc: matches!(layout, ImageLayout::Nhwc),
    });
    let token_ids = {
        let buffer = MusaBuffer::alloc(spec.token_count * 4, device).map_err(Error::Other)?;
        // Zero is in every vocabulary, so the warm-up lookup validates.
        buffer
            .copy_from_host(&vec![0u8; spec.token_count * 4])
            .map_err(Error::Other)?;
        buffer
    };
    let tokens = MusaBuffer::alloc(config.max_action_tokens * 4, device).map_err(Error::Other)?;
    let inputs = PreparedInputs {
        raw_images,
        token_ids,
        tokens,
        token_count: spec.token_count,
        geometry,
    };

    let session = warm_session(runtime, spec.token_count, &inputs, &mut patches)?;
    let (strategy, fallback_reason) = match policy {
        ExecutionPolicy::Eager => (Strategy::Eager(session), None),
        ExecutionPolicy::PreferGraph | ExecutionPolicy::RequireGraph => {
            match capture(runtime, &session, &inputs, &mut patches) {
                Ok(graph) => (
                    Strategy::Graph {
                        graph,
                        session,
                    },
                    None,
                ),
                Err(error) if policy == ExecutionPolicy::PreferGraph => {
                    eprintln!(
                        "[apxinf] π0-FAST graph capture unavailable, using eager: {error}"
                    );
                    (Strategy::Eager(session), Some(error.to_string()))
                }
                Err(error) => return Err(error),
            }
        }
    };
    Ok(Pi0FastPreparedInference {
        spec: *spec,
        runtime: Arc::clone(runtime),
        inputs,
        patches: RefCell::new(patches),
        strategy,
        fallback_reason,
    })
}

/// Warm the traversal and keep its arena. An under-estimated capacity is
/// retried once at twice the reservation; the bump allocator's sum bound is
/// exact, so only the pooled path can land here.
fn warm_session(
    runtime: &Arc<Pi0FastBf16Runtime>,
    token_count: usize,
    inputs: &PreparedInputs,
    patches: &mut Tensor,
) -> Result<ops::ExecutionSession> {
    let mut capacity = arena_capacity(runtime.config(), token_count);
    for attempt in 0..2 {
        let session = ops::ExecutionSession::with_capacity(capacity, runtime.ctx().device_id())?;
        let warmed = apxinf_musa::tuning::without_autotune(|| {
            ops::prepare_with_session(&session, || {
                let projection = inputs.project(runtime, patches)?;
                inputs.traverse(runtime, &projection)
            })
        });
        match warmed {
            Ok(()) => return Ok(session),
            Err(error) if apxinf_musa::is_workspace_exhaustion(&error) && attempt == 0 => {
                runtime.ctx().synchronize()?;
                drop(session);
                capacity = capacity.saturating_mul(2);
            }
            Err(error) => return Err(error),
        }
    }
    unreachable!("the retry loop returns on success and on the second failure")
}

fn capture(
    runtime: &Arc<Pi0FastBf16Runtime>,
    session: &ops::ExecutionSession,
    inputs: &PreparedInputs,
    patches: &mut Tensor,
) -> Result<Box<dyn Graph>> {
    // The graph has to start from the arena state a normal call leaves behind
    // it: one reset, the eager projection, then the recorded segment. Running
    // the projection inside `with_session` before opening the capture is what
    // fixes that state.
    let mut recorded: Option<Box<dyn Graph>> = None;
    ops::with_session(session, || {
        let projection = inputs.project(runtime, patches)?;
        let graph = apxinf_musa::tuning::without_autotune(|| {
            apxinf_musa::capture(Arc::clone(runtime.backend()), || {
                inputs.traverse(runtime, &projection)
            })
        })?;
        recorded = Some(Box::new(graph));
        Ok(())
    })?;
    Ok(recorded.expect("the session closure records the graph"))
}

fn image_bytes(config: &Pi0FastConfig) -> Result<usize> {
    config
        .effective_views()
        .checked_mul(3)
        .and_then(|bytes| bytes.checked_mul(config.image_size))
        .and_then(|bytes| bytes.checked_mul(config.image_size))
        .ok_or_else(|| Error::Other("π0-FAST raw image byte count overflow".into()))
}
