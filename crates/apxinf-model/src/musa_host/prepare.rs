//! Fixed-profile HOST execution, including both denoising loops.
use super::{Loaded, ModelRunner, ProfileKey};
use crate::musa_host::runtime::{FixedProfile, HostInputs};
use crate::vla::{
    Action, ExecutionMode, ExecutionPolicy, InferenceSpec, PreparationStatus, PreparedInference,
    VlaRequest,
};
use apxinf_core::{Error, Graph, Result, Tensor};
use apxinf_musa::{
    capture, is_workspace_exhaustion, tuning::without_autotune, CapturedGraph, ExecutionSession,
};
use std::{cell::RefCell, rc::Rc};

pub(super) struct Plan {
    // Graph destruction orders any outstanding replay before freeing its inputs and weights.
    graph: Option<(CapturedGraph, Tensor)>,
    session: ExecutionSession,
    inputs: HostInputs,
    fixed: FixedProfile,
    cached_task: RefCell<Option<Tensor>>,
    cached_ids: RefCell<Option<Tensor>>,
    loaded: Rc<Loaded>,
    key: ProfileKey,
    generation: u64,
    fallback: Option<String>,
}

impl Plan {
    pub(super) fn new(
        loaded: Rc<Loaded>,
        host: &HostInputs,
        key: ProfileKey,
        policy: ExecutionPolicy,
    ) -> Result<(Self, Action)> {
        let ctx = &loaded.ctx;
        let inputs = host.upload(ctx)?;
        let fixed = FixedProfile::new(ctx, &loaded.model, &inputs, key.steps, key.progress_steps)?;
        let predict = || loaded.model.predict(ctx, &inputs, &fixed);
        let prepare = || {
            without_autotune(|| {
                loaded.model.update_text(ctx, &inputs.token_ids, &fixed)?;
                loaded.model.update_task(ctx, &inputs.task_video, &fixed)
            })?;
            predict()
        };
        // For the 448x224 VAE the T=21 input alone peaks at 1.05 GiB. Start
        // near the measured requirement and grow only after arena exhaustion.
        let mut capacity = (256 << 20).max(key.task_frames.saturating_mul(56 << 20));
        let (session, warm) = loop {
            let session = ExecutionSession::with_capacity(capacity, ctx.device_id())?;
            let generation = ctx.tuning().generation();
            let prepared = session.prepare(prepare).and_then(|warm| {
                if ctx.tuning().generation() == generation {
                    return Ok(warm);
                }
                drop(warm);
                ctx.synchronize()?;
                without_autotune(|| session.prepare(prepare))
            });
            match prepared {
                Ok(warm) => break (session, warm),
                Err(error) => {
                    ctx.synchronize()?;
                    if !is_workspace_exhaustion(&error) {
                        return Err(error);
                    }
                    capacity = capacity.checked_mul(2).ok_or(error)?;
                }
            }
        };
        ctx.synchronize()?;
        let mut graph = None;
        let mut fallback = None;
        let output = if policy == ExecutionPolicy::Eager {
            warm
        } else {
            drop(warm);
            let mut output = None;
            let result = capture(ctx.clone(), || {
                output = Some(without_autotune(|| session.run(predict))?);
                Ok(())
            });
            match result {
                Ok(recorded) => {
                    let out = output.expect("successful HOST capture produced an output");
                    recorded.replay()?;
                    graph = Some((recorded, out.clone()));
                    out
                }
                Err(error) if policy == ExecutionPolicy::PreferGraph => {
                    fallback = Some(error.to_string());
                    eprintln!("[apxinf] HOST graph capture failed; using eager: {error}");
                    // A failed capture may replace the context stream. Rewarm its handles.
                    without_autotune(|| session.prepare(prepare))?
                }
                Err(error) => return Err(error),
            }
        };
        let generation = ctx.tuning().generation();
        Ok((
            Self {
                graph,
                session,
                inputs,
                fixed,
                cached_task: RefCell::new(Some(host.task_video.clone())),
                cached_ids: RefCell::new(Some(host.token_ids.clone())),
                loaded,
                key,
                generation,
                fallback,
            },
            Action::new(output),
        ))
    }

    pub(super) fn matches(&self, key: ProfileKey) -> bool {
        self.key == key && self.generation == self.loaded.ctx.tuning().generation()
    }

    pub(super) fn mode(&self) -> &'static str {
        if !self.matches(self.key) {
            "invalidated"
        } else if self.graph.is_some() {
            "graph"
        } else {
            "eager"
        }
    }

    pub(super) fn run_inputs(&self, inputs: &HostInputs) -> Result<Action> {
        let ctx = &self.loaded.ctx;
        ctx.synchronize()?;
        let clip = &inputs.task_video;
        let mut cached = self.cached_task.borrow_mut();
        // Compare the bound CPU bytes. The array behind a caller's stable
        // address can change between requests, including between graph replays.
        if !cached
            .as_ref()
            .is_some_and(|old| old.storage().as_cpu() == clip.storage().as_cpu())
        {
            *cached = None;
            apxinf_musa::transfers::copy_cpu_to_device(clip, &self.inputs.task_video)?;
            without_autotune(|| {
                self.session.run(|| {
                    self.loaded
                        .model
                        .update_task(ctx, &self.inputs.task_video, &self.fixed)
                })
            })?;
            *cached = Some(clip.clone());
        }
        let ids = &inputs.token_ids;
        let mut cached_ids = self.cached_ids.borrow_mut();
        if !cached_ids
            .as_ref()
            .is_some_and(|old| old.storage().as_cpu() == ids.storage().as_cpu())
        {
            *cached_ids = None;
            apxinf_musa::transfers::copy_cpu_to_device(ids, &self.inputs.token_ids)?;
            without_autotune(|| {
                self.session.run(|| {
                    self.loaded
                        .model
                        .update_text(ctx, &self.inputs.token_ids, &self.fixed)
                })
            })?;
            *cached_ids = Some(ids.clone());
        }
        self.inputs.copy_from_host(inputs)?;
        let action = if let Some((graph, output)) = &self.graph {
            graph.replay()?;
            output.clone()
        } else {
            without_autotune(|| {
                self.session
                    .run(|| self.loaded.model.predict(ctx, &self.inputs, &self.fixed))
            })?
        };
        Ok(Action::new(action))
    }
}

impl PreparedInference for Plan {
    fn spec(&self) -> &InferenceSpec {
        &self.key.spec
    }

    fn status(&self) -> PreparationStatus {
        if !self.matches(self.key) {
            return PreparationStatus::Invalidated;
        }
        PreparationStatus::Ready {
            mode: if self.graph.is_some() {
                ExecutionMode::Graph
            } else {
                ExecutionMode::Eager
            },
            fallback_reason: self.fallback.clone(),
        }
    }

    fn run(&self, request: &VlaRequest<'_>) -> Result<Action> {
        let (inputs, key) = ModelRunner::bind(request, self.loaded.horizon)?;
        if !self.matches(key) {
            return Err(Error::Other(
                "HOST prepared profile or tuning generation changed".into(),
            ));
        }
        self.run_inputs(&inputs)
    }
}
