//! Prepared/‌captured execution for π0-FAST on MUSA.
//!
//! The fixed-shape path owns everything a replay reads: the arena, the patch
//! and token-id inputs, the token output and the decode counters. Preparation
//! runs the real traversal once through [`ops::prepare_with_session`] (which
//! allocates the arena slices and warms the provider shapes a capture needs)
//! and then records it with [`apxinf_musa::capture`]. `PreferGraph` falls back
//! to an eager plan that reuses that warm session; `RequireGraph` reports the
//! capture failure instead.
//!
//! Two graphs are recorded, not one. The **prefix** runs the vision tower, the
//! prompt and the first argmax. The **step** embeds one token, runs the
//! language stack against the KV caches and argmaxes the next one. The step is
//! the same launch sequence at every depth because nothing about the depth is
//! a launch argument: the RoPE row is read from a device counter, and the
//! attention kernel reads the valid KV length from a device word and masks the
//! rows past it. The caches are allocated to the longest sequence up front, so
//! that length is the only thing separating a valid row from an unwritten one.
//! One recorded step therefore replays at any depth, and the host decides after
//! each replay whether to go on: one 4-byte read per step when the caller has a
//! `stop_token`, and none at all when it has none.
//!
//! The recorded prefix is the whole traversal up to the first token,
//! patchification and the FP32 patch GEMM included: MUSA 5.2 captures muBLAS's
//! FP32 path (the probe in `kernels/gemm/f32.rs` pins that). A stack whose
//! capture rejects it simply takes the `PreferGraph`/`RequireGraph` fallback
//! below. The device-side KV length is the MP22 assembly's alone, so a build on
//! another attention route has no step to record and takes the same fallback.
//!
//! Unlike PI0.5 there is no request-carried noise: the decode loop feeds its
//! own argmax output back into the embedding lookup on device. The only host
//! transfer left in `run_tokens` is the stop check and the public token output.

use std::cell::RefCell;
use std::sync::Arc;

use apxinf_core::{DType, Error, Graph, Result, Shape, Tensor};

use crate::vla::{
    Action, ExecutionMode, ExecutionPolicy, ImageLayout, InferenceSpec, Observation,
    PreparationStatus, PreparedInference, VisionObservation, VlaRequest,
};

use super::backend::{ops, DeviceBuffer as MusaBuffer};
use super::bf16_executor::DecodePosition;
use super::bf16_runtime::{arena_capacity, DecodeOutput, Pi0FastBf16Runtime};
use super::Pi0FastConfig;

/// Device buffers one prepared plan reads and writes in place.
struct PreparedInputs {
    raw_images: Option<MusaBuffer>,
    token_ids: MusaBuffer,
    token_count: usize,
    geometry: Option<ops::GatherPatchGeometry>,
    /// Every generated id, `[max_action_tokens]` int32.
    tokens: MusaBuffer,
    /// The last id sampled, one int32 the next step embeds.
    slot: MusaBuffer,
    /// How many ids `tokens` holds, one int32.
    step: MusaBuffer,
    /// Valid rows of every KV cache for the step being run, one int32.
    kv_len: MusaBuffer,
}

impl PreparedInputs {
    /// Patchify raw images, when the caller passes bytes.
    fn gather(&self, runtime: &Pi0FastBf16Runtime, patches: &mut Tensor) -> Result<()> {
        if let (Some(images), Some(geometry)) = (&self.raw_images, self.geometry) {
            ops::gather(
                runtime.ctx(),
                ops::GatherArgs::rgb_to_patches(images, patches, geometry),
            )?;
        }
        Ok(())
    }

    /// The decode loop's device words, as the tensors the runtime reads and
    /// writes. A view of the same storage each time, so what a graph records
    /// and what a later call hands the runtime are the same addresses.
    fn output(&self, max_action_tokens: usize) -> Result<DecodeOutput> {
        let word = |buffer: &MusaBuffer| {
            buffer
                .as_tensor(Shape::new(vec![1]), DType::I32)
                .map_err(Error::Other)
        };
        Ok(DecodeOutput {
            slot: word(&self.slot)?,
            tokens: self
                .tokens
                .as_tensor(Shape::new(vec![max_action_tokens]), DType::I32)
                .map_err(Error::Other)?,
            step: word(&self.step)?,
            kv_len: word(&self.kv_len)?,
        })
    }
}

enum Strategy {
    /// The warm-up session reused for every call.
    Eager(ops::ExecutionSession),
    /// A recorded prefix and a recorded step. The session they were recorded
    /// on stays alive because both graphs point into that arena.
    Graph {
        prefix: Box<dyn Graph>,
        step: Box<dyn Graph>,
        #[allow(dead_code)]
        session: ops::ExecutionSession,
    },
}

pub(super) struct Pi0FastPreparedInference {
    spec: InferenceSpec,
    runtime: Arc<Pi0FastBf16Runtime>,
    inputs: PreparedInputs,
    /// `gather` writes the patch input in place, and `run_tokens` takes `&self`.
    patches: RefCell<Tensor>,
    strategy: Strategy,
    fallback_reason: Option<String>,
}

impl Pi0FastPreparedInference {
    /// Run the plan and hand back the generated action tokens, up to and
    /// including `stop_token` when it is emitted.
    pub(super) fn run_tokens(
        &self,
        observation: &Observation,
        stop_token: Option<u32>,
    ) -> Result<Vec<u32>> {
        self.update_inputs(observation)?;
        let inputs = &self.inputs;
        let produced = match &self.strategy {
            Strategy::Eager(session) => {
                let mut patches = self.patches.borrow_mut();
                ops::prepare_with_session(session, || {
                    inputs.gather(&self.runtime, &mut patches)?;
                    let output = inputs.output(self.runtime.config().max_action_tokens)?;
                    let state = self.runtime.prefix(
                        &patches,
                        &inputs.token_ids,
                        inputs.token_count,
                        &output,
                    )?;
                    // The eager step knows its depth on the host.
                    self.drive(stop_token, || Ok(()), |consumed| {
                        self.runtime.decode_step(
                            &state,
                            &DecodePosition::Host(state.prefix_len + consumed),
                            &output,
                        )
                    })
                })?
            }
            Strategy::Graph { prefix, step, .. } => {
                self.drive(stop_token, || prefix.replay(), |_| step.replay())?
            }
        };
        // Public output boundary: the ids are the one value that leaves the
        // device. `copy_to_host` is a blocking transfer, so it orders behind
        // the traversal it reads without a separate synchronisation.
        let mut bytes = vec![0u8; produced * std::mem::size_of::<u32>()];
        self.inputs
            .tokens
            .copy_to_host(&mut bytes)
            .map_err(Error::Other)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|chunk| u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect())
    }

    /// Run the prefix, then steps until `stop_token` comes up or the stream is
    /// full. Returns how many ids were produced.
    ///
    /// `step(at)` consumes the id at index `at` and produces the one after it.
    /// The prefix produces the first id, so a full stream is
    /// `max_action_tokens - 1` steps and the last id is never fed back.
    fn drive(
        &self,
        stop_token: Option<u32>,
        mut prefix: impl FnMut() -> Result<()>,
        // `step` receives the index of the id it consumes: the prefix produces
        // id 0, so replay `at` feeds `tokens[at]` and produces `tokens[at + 1]`.
        mut step: impl FnMut(usize) -> Result<()>,
    ) -> Result<usize> {
        let total = self.runtime.config().max_action_tokens;
        prefix()?;
        let Some(stop) = stop_token else {
            // Nothing comes home before the end.
            for consumed in 0..total - 1 {
                step(consumed)?;
            }
            return Ok(total);
        };
        if self.sampled_id()? == stop {
            return Ok(1);
        }
        for produced in 2..=total {
            // `produced` ids exist, so the step consumes the last of them.
            step(produced - 2)?;
            if self.sampled_id()? == stop {
                return Ok(produced);
            }
        }
        Ok(total)
    }

    /// The id the last argmax left in the slot.
    fn sampled_id(&self) -> Result<u32> {
        // `copy_to_host` is a blocking transfer, so it orders after the work
        // that wrote the slot; no separate `synchronize` is needed.
        let mut raw = [0u8; 4];
        self.inputs.slot.copy_to_host(&mut raw).map_err(Error::Other)?;
        Ok(u32::from_ne_bytes(raw))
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
        let tokens = self.run_tokens(request.observation, None)?;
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
    if spec.token_count > config.max_token_len {
        return Err(Error::Other(format!(
            "π0-FAST prepared inference token count {} exceeds {}",
            spec.token_count, config.max_token_len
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
    let word = || MusaBuffer::alloc_zeros(4, device).map_err(Error::Other);
    let inputs = PreparedInputs {
        raw_images,
        token_ids,
        token_count: spec.token_count,
        geometry,
        tokens: MusaBuffer::alloc_zeros(config.max_action_tokens * 4, device)
            .map_err(Error::Other)?,
        slot: word()?,
        step: word()?,
        kv_len: word()?,
    };

    let session = warm_session(runtime, spec.token_count, &inputs, &mut patches)?;
    let (strategy, fallback_reason) = match policy {
        ExecutionPolicy::Eager => (Strategy::Eager(session), None),
        ExecutionPolicy::PreferGraph | ExecutionPolicy::RequireGraph => {
            let recorded = if apxinf_musa::kernels::attention::mqa_key_length_on_device() {
                capture(runtime, &session, &inputs, &mut patches)
            } else {
                Err(Error::Other(
                    "π0-FAST single-step graph needs the MP22 assembly attention route, \
                     which reads the KV length from device memory"
                        .into(),
                ))
            };
            match recorded {
                Ok(Recorded { prefix, step }) => (
                    Strategy::Graph {
                        prefix,
                        step,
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

/// The position of a recorded step: every launch argument the depth would
/// change is replaced by a device word the graph reads and advances.
///
/// `step` counts the ids produced so far, so the step that consumes id `at`
/// writes cache row `prefix_len + at`; `kv_len` is maintained alongside it.
fn device_position(output: &DecodeOutput, prefix_len: usize) -> DecodePosition {
    DecodePosition::Device {
        row: output.step.clone(),
        row_bias: prefix_len,
        kv_len: output.kv_len.clone(),
    }
}

/// Warm the traversal and keep its arena. An under-estimated capacity is
/// retried once at twice the reservation; the bump allocator's sum bound is
/// exact, so only the pooled path can land here.
///
/// The warm-up is the prefix plus one step rather than the whole stream: every
/// step has the first step's shape once its depth comes from device memory, so
/// one of them registers every provider shape and every metadata entry the
/// capture meets.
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
                inputs.gather(runtime, patches)?;
                let output = inputs.output(runtime.config().max_action_tokens)?;
                let state = runtime.prefix(patches, &inputs.token_ids, inputs.token_count, &output)?;
                let position = if apxinf_musa::kernels::attention::mqa_key_length_on_device() {
                    device_position(&output, state.prefix_len)
                } else {
                    DecodePosition::Host(state.prefix_len)
                };
                runtime.decode_step(&state, &position, &output)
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

struct Recorded {
    prefix: Box<dyn Graph>,
    step: Box<dyn Graph>,
}

/// Record the prefix and one step.
///
/// Both are recorded inside one [`ops::with_session`] scope. The graph has to
/// start from the arena state a normal call leaves behind it -- one reset, then
/// the recorded traversal -- and the two recordings have to share that reset:
/// the caches the prefix fills are allocated while it is recorded, and the
/// step's own intermediates are allocated after them, from memory the prefix
/// no longer needs. Keeping the caches alive across both recordings is what
/// keeps the step off them; they are dropped once the step is recorded, and
/// nothing allocates from this session again.
fn capture(
    runtime: &Arc<Pi0FastBf16Runtime>,
    session: &ops::ExecutionSession,
    inputs: &PreparedInputs,
    patches: &mut Tensor,
) -> Result<Recorded> {
    ops::with_session(session, || {
        let mut caches = None;
        let prefix = apxinf_musa::tuning::without_autotune(|| {
            apxinf_musa::capture(Arc::clone(runtime.backend()), || {
                inputs.gather(runtime, patches)?;
                let output = inputs.output(runtime.config().max_action_tokens)?;
                caches = Some(runtime.prefix(
                    patches,
                    &inputs.token_ids,
                    inputs.token_count,
                    &output,
                )?);
                Ok(())
            })
        })?;
        let state = caches.take().expect("the prefix closure stores its caches");
        let step = apxinf_musa::tuning::without_autotune(|| {
            apxinf_musa::capture(Arc::clone(runtime.backend()), || {
                let output = inputs.output(runtime.config().max_action_tokens)?;
                runtime.decode_step(&state, &device_position(&output, state.prefix_len), &output)
            })
        })?;
        drop(state);
        Ok(Recorded {
            prefix: Box::new(prefix),
            step: Box::new(step),
        })
    })
}

fn image_bytes(config: &Pi0FastConfig) -> Result<usize> {
    config
        .effective_views()
        .checked_mul(3)
        .and_then(|bytes| bytes.checked_mul(config.image_size))
        .and_then(|bytes| bytes.checked_mul(config.image_size))
        .ok_or_else(|| Error::Other("π0-FAST raw image byte count overflow".into()))
}
