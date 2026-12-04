//! Two-stage HOST inference on native device tensors.
use super::{
    action_rotations,
    vae::HostVae,
    video::{pin_frame, time_embedding, time_rows},
    video_rotations, ActionProjections, ExpertCondition, HostConditioningHeads, HostSchedules,
    HostTextEncoder, HostVisionEncoder, MixtureOfTransformers, VideoExpert,
};
use apxinf_core::{DType, Error, Result, Tensor};
use apxinf_loader::safetensors::CheckpointReader;
use apxinf_musa::{kernels::elementwise, transfers, MusaContext};

use std::path::Path;

const GRID: usize = 14 * 7;

pub(super) struct HostInputs {
    pub current: Tensor,
    pub task_video: Tensor,
    pub state: Tensor,
    pub token_ids: Tensor,
    pub progress_noise: Tensor,
    pub video_noise: Tensor,
    pub action_noise: Tensor,
}

/// The same shapes hold CPU input values at the boundary and fixed device inputs during execution.
impl HostInputs {
    fn dynamic_inputs(&self) -> [&Tensor; 5] {
        [
            &self.current,
            &self.state,
            &self.progress_noise,
            &self.video_noise,
            &self.action_noise,
        ]
    }

    pub(super) fn upload(&self, ctx: &MusaContext) -> Result<Self> {
        let upload = |t: &Tensor| transfers::to_device(t, ctx.device_id());
        Ok(Self {
            current: upload(&self.current)?,
            task_video: upload(&self.task_video)?,
            state: upload(&self.state)?,
            token_ids: upload(&self.token_ids)?,
            progress_noise: upload(&self.progress_noise)?,
            video_noise: upload(&self.video_noise)?,
            action_noise: upload(&self.action_noise)?,
        })
    }

    pub(super) fn copy_from_host(&self, host: &Self) -> Result<()> {
        for (source, destination) in host.dynamic_inputs().into_iter().zip(self.dynamic_inputs()) {
            transfers::copy_cpu_to_device(source, destination)?;
        }
        Ok(())
    }
}

/// Fixed addresses and schedule for a clip shape, generated length and solver configuration.
pub(super) struct FixedProfile {
    schedule: HostSchedules,
    times: Option<FixedTimes>,
    task_rows: usize,
    task_tokens: Tensor,
    text_tokens: Tensor,
    frames: usize,
    progress_rot: Tensor,
    joint_rot: Tensor,
    action_rot: Tensor,
}

struct FixedTimes {
    zero_mod: Tensor,
    progress_times: Vec<Tensor>,
    joint_times: Vec<(Tensor, Tensor, Option<Tensor>)>,
}

impl FixedProfile {
    pub(super) fn new(
        ctx: &MusaContext,
        model: &HostModel,
        inputs: &HostInputs,
        steps: usize,
        progress_steps: usize,
    ) -> Result<Self> {
        let task_frames = 1 + inputs.task_video.shape().dims()[1] / 4;
        let frames = inputs.video_noise.shape().dims()[2];
        let task_rows = task_frames * GRID;
        let positions = |agent_frames| {
            std::iter::once([task_frames + frames, 0, 0])
                .chain(grid(task_frames))
                .chain(grid(agent_frames))
                .collect::<Vec<_>>()
        };
        let schedule = HostSchedules::new(steps, progress_steps)?;
        let times = if model.optimize {
            let (clean_time, zero_mod) = model.video.time(ctx, 0.)?;
            let mut progress_times = Vec::with_capacity(schedule.progress.len());
            for step in &schedule.progress {
                let (_, noisy) = model.video.time(ctx, step.timestep)?;
                progress_times.push(time_rows(ctx, &noisy, &zero_mod, 1, 2)?);
            }
            let mut joint_times = Vec::with_capacity(schedule.joint.len());
            for (i, step) in schedule.joint.iter().enumerate() {
                let (noisy_time, noisy_mod) = model.video.time(ctx, step.timestep)?;
                let condition = time_rows(ctx, &zero_mod, &noisy_mod, 1, 2)?;
                let action = model
                    .action
                    .time_modulation(ctx, &time_embedding(ctx, step.timestep)?)?;
                let head = if i + 1 < schedule.joint.len() {
                    Some(time_rows(
                        ctx,
                        &clean_time,
                        &noisy_time,
                        GRID,
                        frames * GRID,
                    )?)
                } else {
                    None
                };
                joint_times.push((condition, action, head));
            }
            Some(FixedTimes {
                zero_mod,
                progress_times,
                joint_times,
            })
        } else {
            None
        };
        Ok(Self {
            text_tokens: ctx.allocate_output(
                (inputs.token_ids.numel(), super::text::WIDTH).into(),
                DType::BF16,
            )?,
            task_tokens: ctx.allocate_output((task_rows, 3072).into(), DType::BF16)?,
            schedule,
            times,
            task_rows,
            frames,
            progress_rot: video_rotations(ctx, &positions(1))?,
            joint_rot: video_rotations(ctx, &positions(frames))?,
            action_rot: action_rotations(ctx, inputs.action_noise.shape().dims()[0])?,
        })
    }
}

pub(super) struct HostModel {
    optimize: bool,
    vae: HostVae,
    vision: HostVisionEncoder,
    text: HostTextEncoder,
    heads: HostConditioningHeads,
    video: VideoExpert,
    action: ActionProjections,
    mot: MixtureOfTransformers,
}

fn rows(ctx: &MusaContext, t: &Tensor, start: usize, length: usize) -> Result<Tensor> {
    elementwise::contiguous_rows(ctx, t, start, length)
}

fn cat(ctx: &MusaContext, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    elementwise::concat_rows_bf16(ctx, a, b)
}

fn grid(frames: usize) -> impl Iterator<Item = [usize; 3]> {
    (0..frames).flat_map(|t| (0..14).flat_map(move |y| (0..7).map(move |x| [t, y, x])))
}

impl HostModel {
    pub(super) fn load(root: &Path, ctx: &MusaContext, optimize: bool) -> Result<Self> {
        let mut r = CheckpointReader::open(root).map_err(Error::Other)?;
        let model = Self {
            vae: HostVae::load(ctx, &mut r)?,
            optimize,
            vision: HostVisionEncoder::load(ctx, &mut r)?,
            text: HostTextEncoder::load(ctx, &mut r)?,
            heads: HostConditioningHeads::load(ctx, &mut r)?,
            video: VideoExpert::load(ctx, &mut r)?,
            action: ActionProjections::load(ctx, &mut r)?,
            mot: MixtureOfTransformers::load(ctx, &mut r, optimize)?,
        };
        r.release_page_cache();
        Ok(model)
    }

    pub(super) fn update_text(
        &self,
        ctx: &MusaContext,
        ids: &Tensor,
        profile: &FixedProfile,
    ) -> Result<()> {
        let text = self.text.encode(ctx, ids)?;
        let src = apxinf_musa::MusaBuffer::from_tensor(&text).map_err(Error::Other)?;
        apxinf_musa::MusaBuffer::from_tensor(&profile.text_tokens)
            .and_then(|dst| dst.copy_from_device_async(&src, src.len(), ctx.stream()))
            .map_err(Error::Other)
    }

    pub(super) fn update_task(
        &self,
        ctx: &MusaContext,
        clip: &Tensor,
        profile: &FixedProfile,
    ) -> Result<()> {
        let patches = self.video.patch(ctx, &self.vae.encode(ctx, clip)?)?;
        let source = apxinf_musa::MusaBuffer::from_tensor(&patches).map_err(Error::Other)?;
        apxinf_musa::MusaBuffer::from_tensor(&profile.task_tokens)
            .and_then(|dst| dst.copy_from_device_async(&source, source.len(), ctx.stream()))
            .map_err(Error::Other)
    }

    pub(super) fn predict(
        &self,
        ctx: &MusaContext,
        inputs: &HostInputs,
        profile: &FixedProfile,
    ) -> Result<Tensor> {
        let task_rows = profile.task_rows;
        let frames = profile.frames;
        let video_rows = frames * GRID;
        let first = self.vae.encode(ctx, &inputs.current)?;
        let task = &profile.task_tokens;
        let clean = cat(ctx, task, &self.video.patch(ctx, &first)?)?;
        // UMT5 and both cross-attention blocks mask every padding key.
        let text = &profile.text_tokens;
        let visual = self.vision.forward(ctx, &inputs.current)?;
        let proprio = self.heads.encode_proprio(ctx, &inputs.state)?;
        let context = cat(
            ctx,
            &cat(ctx, text, &proprio.reshape(vec![1, 4096])?)?,
            &visual,
        )?;
        let video_context = self.video.text_context(ctx, &context)?;
        let action_context = self.action.text_context(ctx, &context)?;
        // Text, proprioception and camera tokens stay fixed during both solvers.
        let video_kv = self
            .mot
            .context_kv(ctx, &video_context, super::Expert::Video)?;
        let action_kv = self
            .mot
            .context_kv(ctx, &action_context, super::Expert::Action)?;
        let zero_mod = match &profile.times {
            Some(times) => times.zero_mod.clone(),
            None => self.video.time(ctx, 0.)?.1,
        };
        let clean_projection = if profile.schedule.progress.len() > 1 {
            let rot = rows(ctx, &profile.progress_rot, 1, clean.shape().dims()[0])?;
            Some(
                self.mot
                    .clean_progress_projection(ctx, &clean, &rot, &zero_mod)?,
            )
        } else {
            None
        };
        let mut progress = inputs.progress_noise.clone();
        for (i, step) in profile.schedule.progress.iter().enumerate() {
            let time = match &profile.times {
                Some(times) => times.progress_times[i].clone(),
                None => time_rows(
                    ctx,
                    &self.video.time(ctx, step.timestep)?.1,
                    &zero_mod,
                    1,
                    1 + task_rows + GRID,
                )?,
            };
            let tok = self
                .heads
                .encode_progress(ctx, &progress)?
                .reshape(vec![1, 3072])?;
            let result = self.mot.run_progress(
                ctx,
                &cat(ctx, &tok, &clean)?,
                &ExpertCondition {
                    rotations: &profile.progress_rot,
                    time: &time,
                    split: self.optimize.then_some(1),
                },
                &video_kv,
                clean_projection.as_ref(),
            )?;
            let x0 = self
                .heads
                .decode_progress(ctx, &rows(ctx, &result, 0, 1)?)?
                .reshape(vec![1, 2])?;
            progress = step.sample(ctx, &progress, &x0)?;
        }
        let progress_token = self
            .heads
            .encode_progress(ctx, &progress)?
            .reshape(vec![1, 3072])?;
        let prefix = cat(ctx, &progress_token, task)?;
        let prefix_rows = 1 + task_rows;
        let clean = if profile.times.is_none() {
            Some(self.video.time(ctx, 0.)?.0)
        } else {
            None
        };
        let mut video = pin_frame(ctx, &inputs.video_noise, &first)?;
        let mut action = inputs.action_noise.clone();
        for (i, step) in profile.schedule.joint.iter().enumerate() {
            let (vt, at, head_time) = match &profile.times {
                Some(times) => times.joint_times[i].clone(),
                None => {
                    let (noisy, modulation) = self.video.time(ctx, step.timestep)?;
                    let vt = time_rows(
                        ctx,
                        &zero_mod,
                        &modulation,
                        prefix_rows + GRID,
                        prefix_rows + video_rows,
                    )?;
                    let at = self
                        .action
                        .time_modulation(ctx, &time_embedding(ctx, step.timestep)?)?;
                    let head = if i + 1 < profile.schedule.joint.len() {
                        Some(time_rows(
                            ctx,
                            clean.as_ref().unwrap(),
                            &noisy,
                            GRID,
                            video_rows,
                        )?)
                    } else {
                        None
                    };
                    (vt, at, head)
                }
            };
            let (v, a) = self.mot.joint_with_first_frame(
                ctx,
                &cat(ctx, &prefix, &self.video.patch(ctx, &video)?)?,
                &self.action.encode(ctx, &action)?,
                &ExpertCondition {
                    rotations: &profile.joint_rot,
                    time: &vt,
                    split: self.optimize.then_some(1 + task_rows + GRID),
                },
                &ExpertCondition {
                    rotations: &profile.action_rot,
                    time: &at,
                    split: None,
                },
                prefix_rows,
                GRID,
                (&video_kv, &action_kv),
            )?;
            if let Some(head_time) = head_time {
                let velocity = self.video.output(
                    ctx,
                    &rows(ctx, &v, prefix_rows, video_rows)?,
                    &head_time,
                    frames,
                )?;
                video = pin_frame(ctx, &step.video(ctx, &video, &velocity)?, &first)?;
            }
            action = step.sample(ctx, &action, &self.action.decode(ctx, &a)?)?;
        }
        Ok(action)
    }
}
