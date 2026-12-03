//! Eager Fast-WAM DiT/MoT composition on safe MUSA operations.
//!
//! The block split follows upstream `mot.py` at revision
//! `7faa71108368fbb3b6885649f112af607427a2d4`: build expert Q/K/V after
//! token-wise AdaLN and RoPE, perform one masked mixed attention, then apply
//! expert-local output projection, cross attention and GELU-tanh FFN.

use apxinf_core::{DType, Error, Result, Tensor};
use apxinf_musa::ops;
use ops::spatial::{self, ConvolutionArgs};
use ops::tensor::{self, BinaryOp, UnaryOp};
use ops::tensor::block::{apply as block_epilogue, kv_with_prefix, qkv_post, Epilogue};
use std::cell::RefCell;

use super::optimizations::Optimizations;
use super::weights::{
    AttentionWeights, DiTBlockWeights, EmbeddingWeights, ExpertWeights, LinearWeights, QkvWeights,
};
use super::{
    sinusoidal_embedding_1d, FastWamBackend, FastWamConfig, FastWamGeometry, FastWamWeights,
    FlowMatchSchedule, RopeTable,
};

pub(crate) struct ExpertPrepared {
    pub(crate) tokens: Tensor,
    pub(crate) time: Tensor,
    pub(crate) modulation: Tensor,
    pub(crate) context: Tensor,
    pub(crate) context_mask: Tensor,
}

struct ExpertAttentionIo {
    query: Tensor,
    key: Tensor,
    value: Tensor,
    residual: Tensor,
    gate_msa: Tensor,
    shift_mlp: Tensor,
    scale_mlp: Tensor,
    gate_mlp: Tensor,
}

pub(crate) struct VideoKvCache {
    layers: Vec<(Tensor, Tensor)>,
    video_tokens: usize,
}

#[derive(Clone)]
pub(crate) struct FastWamEagerOutput {
    pub(crate) action: Tensor,
    pub(crate) video_latents: Option<Tensor>,
}

pub(crate) struct FastWamModel {
    pub(super) optimizations: Optimizations,
    config: FastWamConfig,
    geometry: FastWamGeometry,
    backend: FastWamBackend,
    weights: FastWamWeights,
    video_rope_cos: Tensor,
    video_rope_sin: Tensor,
    action_rope_cos: Tensor,
    action_rope_sin: Tensor,
    video_attention_mask: Tensor,
    mot_attention_mask: Tensor,
    video_ones: Tensor,
    action_ones: Tensor,
    video_context_mask: Tensor,
    action_context_mask: Tensor,
    preserve_future_mask: Tensor,
    video_time_sinusoids: Vec<Tensor>,
    action_time_sinusoids: Vec<Tensor>,
    video_zero_sinusoid: Tensor,
    video_deltas: Vec<Tensor>,
    action_deltas: Vec<Tensor>,
    first_frame_zero_rows: RefCell<Option<Tensor>>,
    // Fixed-address state buffers.  Denoise-step temporaries are rewound after
    // each step; these ping-pong buffers are the only state that crosses the
    // rewind boundary.
    video_state_a: Tensor,
    video_state_b: Tensor,
    video_state_c: Tensor,
    action_state_a: Tensor,
    action_state_b: Tensor,
    action_cross_cache: Vec<(Tensor, Tensor)>,
    video_cross_cache: Vec<(Tensor, Tensor)>,
    video_self_cache: Vec<(Tensor, Tensor)>,
    final_prefix_tokens: Option<Tensor>,
}

impl FastWamModel {
    pub(crate) fn from_host(
        device_id: usize,
        config: FastWamConfig,
        mut weights: FastWamWeights,
    ) -> Result<Self> {
        config.validate()?;
        let geometry = FastWamGeometry::new(&config)?;
        let backend = FastWamBackend::new(device_id)?;
        let fast = config.mode == super::FastWamMode::Fast;
        let optimizations = Optimizations::from_env(config.mode)?;
        eprintln!("[apxinf] Fast-WAM {optimizations:?}");
        for (pack, expert) in [
            (optimizations.action_packed_qkv_post, &mut weights.action.expert),
            (
                optimizations.video_packed_qkv_last_layer_kv_only,
                &mut weights.video.expert,
            ),
        ] {
            if pack {
                for block in &mut expert.blocks {
                    block.self_attention.pack_qkv()?;
                }
            }
        }
        if optimizations.video_cross_kv {
            for block in &mut weights.video.expert.blocks {
                block.cross_attention.pack_cross_kv()?;
            }
        }
        let weights = weights.into_device(&backend)?;
        let video_rope = geometry.video_rope(config.mode)?;
        let action_rope = geometry.action_rope()?;
        let video_rope_cos = upload_rope(&backend, &video_rope, true)?;
        let video_rope_sin = upload_rope(&backend, &video_rope, false)?;
        let action_rope_cos = upload_rope(&backend, &action_rope, true)?;
        let action_rope_sin = upload_rope(&backend, &action_rope, false)?;
        let video_tokens = geometry.inference_video_tokens(config.mode);
        let video_mask = geometry.video_attention_mask(video_tokens)?;
        let mot_mask = geometry.mot_attention_mask(config.mode)?;
        let video_attention_mask = backend.to_device(&Tensor::from_i8(
            vec![video_mask.rows(), video_mask.cols()],
            video_mask.values(),
        )?)?;
        let mot_attention_mask = backend.to_device(&Tensor::from_i8(
            vec![mot_mask.rows(), mot_mask.cols()],
            mot_mask.values(),
        )?)?;
        let video_ones = upload_ones(&backend, config.video_hidden_dim)?;
        let action_ones = upload_ones(&backend, config.action_hidden_dim)?;
        let video_schedule = FlowMatchSchedule::new(
            config.num_inference_steps,
            config.num_train_timesteps,
            config.video_shift,
        )?;
        let action_schedule = FlowMatchSchedule::new(
            config.num_inference_steps,
            config.num_train_timesteps,
            config.action_shift,
        )?;
        let context_tokens = config.context_len + 1;
        let video_context_mask = upload_true_mask(&backend, video_tokens, context_tokens)?;
        let action_context_mask = upload_true_mask(
            &backend,
            config.action_horizon,
            context_tokens,
        )?;
        let mut preserve_future = vec![half::bf16::ONE; config.video_latent_shape().iter().product()];
        let frame_elements = config.latent_height * config.latent_width;
        for channel in 0..config.latent_channels {
            let start = channel * config.latent_temporal * frame_elements;
            preserve_future[start..start + frame_elements].fill(half::bf16::ZERO);
        }
        let preserve_future_mask = backend.to_device(&Tensor::from_bf16(
            config.video_latent_shape().to_vec(),
            &preserve_future,
        )?)?;
        let video_time_sinusoids = video_schedule
            .timesteps()
            .iter()
            .filter(|_| !fast)
            .map(|&timestep| {
                upload_sinusoid(
                    &backend,
                    config.freq_dim,
                    &geometry.video_token_timesteps(config.mode, timestep),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let action_time_sinusoids = action_schedule
            .timesteps()
            .iter()
            .map(|&timestep| upload_sinusoid(&backend, config.freq_dim, &[timestep]))
            .collect::<Result<Vec<_>>>()?;
        let zero_positions = if optimizations.video_single_time_row {
            vec![0.0]
        } else {
            geometry.video_token_timesteps(config.mode, 0.0)
        };
        let video_zero_sinusoid = upload_sinusoid(&backend, config.freq_dim, &zero_positions)?;
        let video_deltas = upload_scalars(&backend, video_schedule.deltas())?;
        let action_deltas = upload_scalars(&backend, action_schedule.deltas())?;
        let video_state_a = backend.to_device(&Tensor::zeros(
            config.video_latent_shape().to_vec(),
            DType::BF16,
        ))?;
        let video_state_b = backend.to_device(&Tensor::zeros(
            config.video_latent_shape().to_vec(),
            DType::BF16,
        ))?;
        let video_state_c = backend.to_device(&Tensor::zeros(
            config.video_latent_shape().to_vec(),
            DType::BF16,
        ))?;
        let action_shape = vec![config.action_horizon, config.action_dim];
        let action_state_a = backend.to_device(&Tensor::zeros(action_shape.clone(), DType::BF16))?;
        let action_state_b = backend.to_device(&Tensor::zeros(action_shape, DType::BF16))?;
        let allocate_cache = |enabled, rows| {
            let allocate = || backend.to_device(&Tensor::zeros(
                vec![1, config.num_heads, rows, config.head_dim], DType::BF16,
            ));
            (0..if enabled { config.num_layers } else { 0 })
                .map(|_| Ok((allocate()?, allocate()?))).collect::<Result<Vec<_>>>()
        };
        let action_cross_cache = allocate_cache(optimizations.action_cross_kv_cache, context_tokens)?;
        let video_cross_cache = allocate_cache(optimizations.video_cross_kv_cache, context_tokens)?;
        let video_self_cache = allocate_cache(optimizations.first_frame_self_kv, video_tokens)?;
        let final_prefix_tokens = optimizations.first_frame_self_kv.then(|| backend.to_device(&Tensor::zeros(
            vec![geometry.tokens_per_frame, config.video_hidden_dim], DType::BF16,
        ))).transpose()?;
        Ok(Self {
            optimizations,
            config,
            geometry,
            backend,
            weights,
            video_rope_cos,
            video_rope_sin,
            action_rope_cos,
            action_rope_sin,
            video_attention_mask,
            mot_attention_mask,
            video_ones,
            action_ones,
            video_context_mask,
            action_context_mask,
            preserve_future_mask,
            video_time_sinusoids,
            action_time_sinusoids,
            video_zero_sinusoid,
            video_deltas,
            action_deltas,
            first_frame_zero_rows: RefCell::new(None),
            video_state_a,
            video_state_b,
            video_state_c,
            action_state_a,
            action_state_b,
            action_cross_cache,
            video_cross_cache,
            video_self_cache,
            final_prefix_tokens,
        })
    }

    pub(crate) fn backend(&self) -> &FastWamBackend {
        &self.backend
    }

    /// Execute the fixed official eager profile starting from VAE latents and
    /// deterministic reference noise. Image encode/decode is owned by the VAE
    /// module and intentionally remains outside this DiT method.
    pub(crate) fn infer_eager_from_latents(
        &self,
        raw_context: &Tensor,
        proprio: &Tensor,
        first_frame_latents: &Tensor,
        action_noise: &Tensor,
        video_noise: Option<&Tensor>,
    ) -> Result<FastWamEagerOutput> {
        let raw_context = raw_context.reshape(vec![self.config.context_len, self.config.text_dim])?;
        let proprio = proprio.reshape(vec![1, self.config.proprio_dim])?;
        let proprio_token = self.linear(&proprio, &self.weights.proprio_encoder)?;
        let context = ops::concat_rows(self.backend.context(), &raw_context, &proprio_token)?;
        let action = action_noise.reshape(vec![self.config.action_horizon, self.config.action_dim])?;
        let fixed_video_context = if self.optimizations.video_cross_kv_cache {
            let expert = &self.weights.video.expert;
            let embedded = self.embedding(&context, &expert.text_embedding, UnaryOp::GeluTanh)?;
            apxinf_musa::with_step_scratch(|| self.fill_cross_cache(&embedded, expert, &self.video_cross_cache))?;
            Some(embedded)
        } else { None };

        match self.config.mode {
            super::FastWamMode::Fast => {
                let video = self.prepare_video(
                    first_frame_latents,
                    &self.video_zero_sinusoid,
                    &context,
                    fixed_video_context.as_ref(),
                )?;
                let cache = self.prefill_video_cache(video)?;
                let action = self.denoise_action(action, &context, &cache)?;
                Ok(FastWamEagerOutput {
                    action: action.reshape(vec![1, self.config.action_horizon, self.config.action_dim])?,
                    video_latents: None,
                })
            }
            super::FastWamMode::Idm => {
                let noise = video_noise.ok_or_else(|| {
                    Error::Other("Fast-WAM IDM requires deterministic video_noise".into())
                })?;
                let mut video = self.video_state_a.clone();
                let mut next_video = self.video_state_b.clone();
                let mut frame_video = self.video_state_c.clone();
                self.copy_state(noise, &video)?;
                apxinf_musa::with_step_scratch(|| self.set_first_frame_into(&video, first_frame_latents, &next_video))?;
                std::mem::swap(&mut video, &mut next_video);
                for step in 0..self.config.num_inference_steps {
                    apxinf_musa::with_step_scratch(|| {
                        let prepared = self.prepare_video(
                            &video,
                            &self.video_time_sinusoids[step],
                            &context,
                            fixed_video_context.as_ref(),
                        )?;
                        let flow = self.forward_video(prepared, step)?;
                        self.euler_update_into(
                            &video,
                            &flow,
                            &self.video_deltas[step],
                            &next_video,
                        )?;
                        self.set_first_frame_into(&next_video, first_frame_latents, &frame_video)?;
                        Ok(())
                    })?;
                    // current <- frame-constrained output, next <- old current,
                    // frame <- old next (three fixed buffers, no aliasing).
                    std::mem::swap(&mut video, &mut frame_video);
                    std::mem::swap(&mut next_video, &mut frame_video);
                }
                let prepared = self.prepare_video(
                    &video,
                    &self.video_zero_sinusoid,
                    &context,
                    fixed_video_context.as_ref(),
                )?;
                let cache = self.prefill_video_cache(prepared)?;
                let action = self.denoise_action(action, &context, &cache)?;
                Ok(FastWamEagerOutput {
                    action: action.reshape(vec![1, self.config.action_horizon, self.config.action_dim])?,
                    video_latents: Some(video),
                })
            }
            super::FastWamMode::Joint => {
                let noise = video_noise.ok_or_else(|| {
                    Error::Other("Fast-WAM Joint requires deterministic video_noise".into())
                })?;
                let mut video = self.video_state_a.clone();
                let mut next_video = self.video_state_b.clone();
                let mut frame_video = self.video_state_c.clone();
                let mut action = self.action_state_a.clone();
                let mut next_action = self.action_state_b.clone();
                self.copy_state(noise, &video)?;
                self.copy_state(&action_noise.reshape(vec![self.config.action_horizon, self.config.action_dim])?, &action)?;
                let fixed_context = self.fixed_action_context(&context)?;
                apxinf_musa::with_step_scratch(|| self.set_first_frame_into(&video, first_frame_latents, &next_video))?;
                std::mem::swap(&mut video, &mut next_video);
                for step in 0..self.config.num_inference_steps {
                    apxinf_musa::with_step_scratch(|| {
                        let video_prepared = self.prepare_video(
                            &video,
                            &self.video_time_sinusoids[step],
                            &context,
                            fixed_video_context.as_ref(),
                        )?;
                        let action_prepared = self.prepare_step_action(&action, step, &context, fixed_context.as_ref())?;
                        let (video_flow, action_flow) =
                            self.forward_joint(video_prepared, action_prepared, step)?;
                        self.euler_update_into(
                            &video,
                            &video_flow,
                            &self.video_deltas[step],
                            &next_video,
                        )?;
                        self.set_first_frame_into(&next_video, first_frame_latents, &frame_video)?;
                        self.euler_update_into(
                            &action,
                            &action_flow,
                            &self.action_deltas[step],
                            &next_action,
                        )?;
                        Ok(())
                    })?;
                    std::mem::swap(&mut video, &mut frame_video);
                    std::mem::swap(&mut next_video, &mut frame_video);
                    std::mem::swap(&mut action, &mut next_action);
                }
                Ok(FastWamEagerOutput {
                    action: action.reshape(vec![1, self.config.action_horizon, self.config.action_dim])?,
                    video_latents: Some(video),
                })
            }
        }
    }

    fn denoise_action(
        &self,
        action: Tensor,
        context: &Tensor,
        cache: &VideoKvCache,
    ) -> Result<Tensor> {
        let action_state = self.action_state_a.clone();
        let mut next_action = self.action_state_b.clone();
        // The source argument is the fixed input noise; copy it into the
        // persistent state before the first step.  Keeping the state outside
        // the session arena lets the step scratch be rewound safely.
        self.copy_state(&action, &action_state)?;
        let mut action = action_state;
        let fixed_context = self.fixed_action_context(context)?;
        for step in 0..self.config.num_inference_steps {
            apxinf_musa::with_step_scratch(|| {
                let prepared = self.prepare_step_action(&action, step, context, fixed_context.as_ref())?;
                let flow = self.forward_action_with_video_cache(prepared, cache)?;
                self.euler_update_into(
                    &action,
                    &flow,
                    &self.action_deltas[step],
                    &next_action,
                )?;
                Ok(())
            })?;
            std::mem::swap(&mut action, &mut next_action);
        }
        Ok(action)
    }

    fn euler_update_into(
        &self,
        state: &Tensor,
        flow: &Tensor,
        delta: &Tensor,
        output: &Tensor,
    ) -> Result<()> {
        let scaled = tensor::binary_bf16(
            self.backend.context(),
            flow,
            delta,
            BinaryOp::Multiply,
        )?;
        tensor::binary_bf16_into(
            self.backend.context(),
            state,
            &scaled,
            output,
            BinaryOp::Add,
        )
    }

    fn copy_state(&self, source: &Tensor, destination: &Tensor) -> Result<()> {
        apxinf_musa::transfers::copy_device_to_device(
            source,
            destination,
            self.backend.context(),
        )
    }

    fn set_first_frame_into(
        &self,
        state: &Tensor,
        first_frame: &Tensor,
        output: &Tensor,
    ) -> Result<()> {
        let future = tensor::binary_bf16(
            self.backend.context(),
            state,
            &self.preserve_future_mask,
            BinaryOp::Multiply,
        )?;
        let [batch, channels, frames, height, width] = first_frame.shape().dims() else {
            return Err(Error::Other("Fast-WAM first frame must be NCTHW".into()));
        };
        let row_width = *batch * *channels * *height * *width;
        let rows = tensor::permute_bf16(self.backend.context(), first_frame, &[2, 0, 1, 3, 4])?
            .reshape(vec![*frames, row_width])?;
        let cached_zero = self.first_frame_zero_rows.borrow().as_ref().cloned();
        let zero = if let Some(zero) = cached_zero {
            zero
        } else {
            let zero = self.backend.to_device(&Tensor::zeros(
                vec![self.config.latent_temporal - 1, row_width],
                DType::BF16,
            ))?;
            *self.first_frame_zero_rows.borrow_mut() = Some(zero.clone());
            zero
        };
        let rows = ops::concat_rows(self.backend.context(), &rows, &zero)?;
        let first = tensor::permute_bf16(
            self.backend.context(),
            &rows.reshape(vec![
                self.config.latent_temporal,
                *batch,
                *channels,
                *height,
                *width,
            ])?,
            &[1, 2, 0, 3, 4],
        )?;
        let expected = output.shape().dims();
        if expected != state.shape().dims() {
            return Err(Error::Other("Fast-WAM state output shape mismatch".into()));
        }
        tensor::binary_bf16_into(self.backend.context(), &future, &first, output, BinaryOp::Add)
    }

    fn fixed_action_context(&self, context: &Tensor) -> Result<Option<Tensor>> {
        self.optimizations.action_context_cache.then(||
            self.embedding(context, &self.weights.action.expert.text_embedding, UnaryOp::GeluTanh)
        ).transpose()
    }

    fn prepare_step_action(&self, action: &Tensor, step: usize, raw_context: &Tensor, embedded: Option<&Tensor>) -> Result<ExpertPrepared> {
        let time_sinusoid = &self.action_time_sinusoids[step];
        let context_mask = &self.action_context_mask;
        require_matrix(action, self.config.action_horizon, self.config.action_dim, "action")?;
        require_matrix(time_sinusoid, 1, self.config.freq_dim, "action time sinusoid")?;
        let context_tokens = matrix_rows(raw_context, self.config.text_dim, "action context")?;
        require_mask(
            context_mask,
            self.config.action_horizon,
            context_tokens,
            "action context mask",
        )?;
        let weights = &self.weights.action;
        let tokens = self.linear(action, &weights.action_encoder)?;
        let (time, modulation) = self.time_condition(time_sinusoid, &weights.expert)?;
        let context = match embedded {
            Some(context) => context.clone(),
            None => self.embedding(raw_context, &weights.expert.text_embedding, UnaryOp::GeluTanh)?,
        };
        if self.optimizations.action_cross_kv_cache && step == 0 {
            self.fill_cross_cache(&context, &weights.expert, &self.action_cross_cache)?;
        }
        Ok(ExpertPrepared { tokens, time, modulation, context, context_mask: context_mask.clone() })
    }

    pub(crate) fn prepare_video(
        &self,
        latents: &Tensor,
        token_time_sinusoid: &Tensor,
        raw_context: &Tensor,
        embedded: Option<&Tensor>,
    ) -> Result<ExpertPrepared> {
        let context_mask = &self.video_context_mask;
        let video_tokens = self.geometry.inference_video_tokens(self.config.mode);
        let expected_frames = video_tokens / self.geometry.tokens_per_frame;
        let expected_latents = [
            self.config.batch_size,
            self.config.latent_channels,
            expected_frames,
            self.config.latent_height,
            self.config.latent_width,
        ];
        if latents.shape().dims() != expected_latents {
            return Err(Error::Other(format!(
                "Fast-WAM video latents must be {expected_latents:?}, got {:?}",
                latents.shape().dims()
            )));
        }
        require_matrix(
            token_time_sinusoid,
            if self.optimizations.video_single_time_row && token_time_sinusoid.shape().dims() == [1, self.config.freq_dim] { 1 } else { video_tokens },
            self.config.freq_dim,
            "video token time sinusoid",
        )?;
        let context_tokens = matrix_rows(raw_context, self.config.text_dim, "video context")?;
        require_mask(
            context_mask,
            video_tokens,
            context_tokens,
            "video context mask",
        )?;
        let weights = &self.weights.video;
        let patches = spatial::convolution_bf16(
            self.backend.context(),
            ConvolutionArgs {
                input: latents,
                weight: &weights.patch_embedding_weight,
                bias: Some(&weights.patch_embedding_bias),
                padding: &[0, 0, 0],
                stride: &self.config.patch_size,
                dilation: &[1, 1, 1],
                groups: 1,
            },
        )?;
        let tokens = tensor::permute_bf16(self.backend.context(), &patches, &[0, 2, 3, 4, 1])?
            .reshape(vec![video_tokens, self.config.video_hidden_dim])?;
        let (time, modulation) = self.time_condition(token_time_sinusoid, &weights.expert)?;
        Ok(ExpertPrepared {
            tokens,
            time,
            modulation,
            context: match embedded {
                Some(context) => context.clone(),
                None => self.embedding(raw_context, &weights.expert.text_embedding, UnaryOp::GeluTanh)?,
            },
            context_mask: context_mask.clone(),
        })
    }

    fn dit_attention(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        mask: &Tensor,
    ) -> Result<Tensor> {
        let ctx = self.backend.context();
        if self.optimizations.dit_flash {
            ops::masked_flash_attention_bf16(ctx, query, key, value, mask)
        } else {
            ops::masked_math_attention_bf16(ctx, query, key, value, mask)
        }
    }

    pub(crate) fn prefill_video_cache(
        &self,
        mut prepared: ExpertPrepared,
    ) -> Result<VideoKvCache> {
        let tokens = prepared.tokens.shape().dims()[0];
        if self.video_attention_mask.shape().dims() != [tokens, tokens] {
            return Err(Error::Other("Fast-WAM video prefill mask/token mismatch".into()));
        }
        let mut layers = Vec::with_capacity(self.config.num_layers);
        for (layer_index, block) in self.weights.video.expert.blocks.iter().enumerate() {
            let io = self.build_attention_io(
                &prepared.tokens,
                &prepared.modulation,
                block,
                &self.video_ones,
                &self.video_rope_cos,
                &self.video_rope_sin,
                None,
            )?;
            layers.push(if self.optimizations.action_fixed_video_kv {
                kv_with_prefix(self.backend.context(), &io.key, &io.value, self.config.action_horizon)?
            } else {
                (io.key.clone(), io.value.clone())
            });
            if self.optimizations.video_packed_qkv_last_layer_kv_only
                && layer_index + 1 == self.config.num_layers
            {
                continue;
            }
            let mixed = self.dit_attention(
                &io.query,
                &io.key,
                &io.value,
                &self.video_attention_mask,
            )?;
            prepared.tokens = self.video_post(io, &mixed, &prepared, layer_index)?;
        }
        Ok(VideoKvCache {
            layers,
            video_tokens: tokens,
        })
    }

    fn video_step_inputs(&self, video: &mut ExpertPrepared, mask: &Tensor, step: usize) -> Result<(Tensor, Tensor, Tensor)> {
        if !self.optimizations.first_frame_self_kv || step == 0 {
            return Ok((self.video_rope_cos.clone(), self.video_rope_sin.clone(), mask.clone()));
        }
        let first = self.geometry.tokens_per_frame;
        let suffix = |matrix: &Tensor| ops::contiguous_rows(self.backend.context(), matrix, first, matrix.shape().dims()[0] - first);
        video.tokens = suffix(&video.tokens)?;
        video.context_mask = suffix(&video.context_mask)?;
        let width = self.config.video_hidden_dim;
        video.modulation = suffix(&video.modulation.reshape(vec![self.geometry.video_tokens, 6 * width])?)?
            .reshape(vec![self.geometry.video_tokens - first, 6, width])?;
        Ok((suffix(&self.video_rope_cos)?, suffix(&self.video_rope_sin)?, suffix(mask)?))
    }

    fn forward_video(&self, mut prepared: ExpertPrepared, step: usize) -> Result<Tensor> {
        let (cos, sin, mask) = self.video_step_inputs(&mut prepared, &self.video_attention_mask, step)?;
        for (layer, block) in self.weights.video.expert.blocks.iter().enumerate() {
            let io = self.build_attention_io(
                &prepared.tokens,
                &prepared.modulation,
                block,
                &self.video_ones,
                &cos,
                &sin,
                self.video_self_cache.get(layer),
            )?;
            let mixed = self.dit_attention(
                &io.query,
                &io.key,
                &io.value,
                &mask,
            )?;
            prepared.tokens = self.video_post(io, &mixed, &prepared, layer)?;
        }
        self.video_head(&prepared.tokens, &prepared.time)
    }

    pub(crate) fn forward_action_with_video_cache(
        &self,
        mut prepared: ExpertPrepared,
        cache: &VideoKvCache,
    ) -> Result<Tensor> {
        let action_tokens = prepared.tokens.shape().dims()[0];
        let total_tokens = cache.video_tokens + action_tokens;
        let action_mask = ops::contiguous_rows(
            self.backend.context(),
            &self.mot_attention_mask,
            cache.video_tokens,
            action_tokens,
        )?;
        if action_mask.shape().dims() != [action_tokens, total_tokens]
            || cache.layers.len() != self.config.num_layers
        {
            return Err(Error::Other("Fast-WAM action cache geometry mismatch".into()));
        }
        for (layer, block) in self.weights.action.expert.blocks.iter().enumerate() {
            let layer_cache = &cache.layers[layer];
            let joined = self.optimizations.action_fixed_video_kv.then_some(layer_cache);
            let io = self.build_attention_io(
                &prepared.tokens,
                &prepared.modulation,
                block,
                &self.action_ones,
                &self.action_rope_cos,
                &self.action_rope_sin,
                joined,
            )?;
            let (key, value) = if joined.is_some() {
                (io.key.clone(), io.value.clone())
            } else {
                (self.join_heads(&layer_cache.0, &io.key)?, self.join_heads(&layer_cache.1, &io.value)?)
            };
            let mixed = self.dit_attention(
                &io.query,
                &key,
                &value,
                &action_mask,
            )?;
            prepared.tokens = self.action_post(io, &mixed, &prepared, layer)?;
        }
        self.linear(&prepared.tokens, &self.weights.action.head)
    }

    fn forward_joint(
        &self,
        mut video: ExpertPrepared,
        mut action: ExpertPrepared,
        step: usize,
    ) -> Result<(Tensor, Tensor)> {
        let (cos, sin, mask) = self.video_step_inputs(&mut video, &self.mot_attention_mask, step)?;
        let video_tokens = video.tokens.shape().dims()[0];
        let action_tokens = action.tokens.shape().dims()[0];
        if mask.shape().dims()
            != [video_tokens + action_tokens, self.geometry.video_tokens + action_tokens]
        {
            return Err(Error::Other("Fast-WAM joint mask/token mismatch".into()));
        }
        for layer in 0..self.config.num_layers {
            let video_block = &self.weights.video.expert.blocks[layer];
            let action_block = &self.weights.action.expert.blocks[layer];
            let video_io = self.build_attention_io(
                &video.tokens,
                &video.modulation,
                video_block,
                &self.video_ones,
                &cos,
                &sin,
                self.video_self_cache.get(layer),
            )?;
            let action_io = self.build_attention_io(
                &action.tokens,
                &action.modulation,
                action_block,
                &self.action_ones,
                &self.action_rope_cos,
                &self.action_rope_sin,
                None,
            )?;
            let query = self.join_heads(&video_io.query, &action_io.query)?;
            let key = self.join_heads(&video_io.key, &action_io.key)?;
            let value = self.join_heads(&video_io.value, &action_io.value)?;
            let mixed = self.dit_attention(
                &query,
                &key,
                &value,
                &mask,
            )?;
            let mixed_rows = tensor::permute_bf16(self.backend.context(), &mixed, &[0, 2, 1, 3])?
                .reshape(vec![video_tokens + action_tokens, self.config.num_heads * self.config.head_dim])?;
            let mixed_video = ops::contiguous_rows(
                self.backend.context(),
                &mixed_rows,
                0,
                video_tokens,
            )?
            .reshape(vec![1, video_tokens, self.config.num_heads, self.config.head_dim])?;
            let mixed_video = tensor::permute_bf16(self.backend.context(), &mixed_video, &[0, 2, 1, 3])?;
            let mixed_action = ops::contiguous_rows(
                self.backend.context(),
                &mixed_rows,
                video_tokens,
                action_tokens,
            )?
            .reshape(vec![1, action_tokens, self.config.num_heads, self.config.head_dim])?;
            let mixed_action = tensor::permute_bf16(self.backend.context(), &mixed_action, &[0, 2, 1, 3])?;
            video.tokens = self.video_post(video_io, &mixed_video, &video, layer)?;
            action.tokens = self.action_post(action_io, &mixed_action, &action, layer)?;
        }
        Ok((
            self.video_head(&video.tokens, &video.time)?,
            self.linear(&action.tokens, &self.weights.action.head)?,
        ))
    }

    fn join_heads(&self, prefix: &Tensor, suffix: &Tensor) -> Result<Tensor> {
        if self.optimizations.join_heads {
            block_epilogue(self.backend.context(), prefix, Epilogue::JoinHeads { suffix })
        } else {
            concat_attention_rows(self.backend.context(), prefix, suffix)
        }
    }

    fn action_post(&self, io: ExpertAttentionIo, mixed: &Tensor, action: &ExpertPrepared, layer: usize) -> Result<Tensor> {
        self.apply_post_with_cross_cache(io, mixed, &action.context, &action.context_mask,
            &self.weights.action.expert.blocks[layer], &self.action_ones,
            self.action_cross_cache.get(layer))
    }

    fn build_attention_io(
        &self,
        tokens: &Tensor,
        time_modulation: &Tensor,
        block: &DiTBlockWeights,
        ones: &Tensor,
        rope_cos: &Tensor,
        rope_sin: &Tensor,
        joined: Option<&(Tensor, Tensor)>,
    ) -> Result<ExpertAttentionIo> {
        let rows = tokens.shape().dims()[0];
        let hidden = tokens.shape().dims()[1];
        let mod_rows = time_modulation.shape().dims()[0];
        if time_modulation.shape().dims() != [mod_rows, 6, hidden] {
            return Err(Error::Other(format!(
                "Fast-WAM t_mod must be [M,6,D], got {:?}",
                time_modulation.shape().dims()
            )));
        }
        let modulation = tensor::binary_bf16(
            self.backend.context(),
            time_modulation,
            &block.modulation,
            BinaryOp::Add,
        )?;
        let modulation = if mod_rows == 1 {
            modulation
        } else {
            tensor::permute_bf16(self.backend.context(), &modulation, &[1, 0, 2])?
        }.reshape(vec![6 * mod_rows, hidden])?;
        let part = |index| {
            ops::contiguous_rows(
                self.backend.context(),
                &modulation,
                index * mod_rows,
                mod_rows,
            )
        };
        let shift_msa = part(0)?;
        let scale_msa = part(1)?;
        let gate_msa = part(2)?;
        let shift_mlp = part(3)?;
        let scale_mlp = part(4)?;
        let gate_mlp = part(5)?;
        if mod_rows != 1 && mod_rows != rows {
            return Err(Error::Other(format!(
                "Fast-WAM t_mod rows must be 1 or token count {rows}, got {mod_rows}"
            )));
        }
        let attention_input = self.norm_modulate(tokens, &shift_msa, &scale_msa, ones)?;
        let attention = &block.self_attention;
        let (query, key, value) = match &attention.qkv {
            QkvWeights::Packed(packed) => {
                let projection = self.linear(&attention_input, packed)?;
                qkv_post(self.backend.context(), &projection,
                    [&attention.query_norm, &attention.key_norm], rope_cos, rope_sin, self.config.norm_eps, joined)?
            }
            QkvWeights::Split([query, key, value]) => {
                let query = self.attention_projection(&attention_input, query, &attention.query_norm, rope_cos, rope_sin)?;
                let key = self.attention_projection(&attention_input, key, &attention.key_norm, rope_cos, rope_sin)?;
                let value = self.linear(&attention_input, value)?
                    .reshape(vec![1, rows, self.config.num_heads, self.config.head_dim])?;
                (query, key, tensor::permute_bf16(self.backend.context(), &value, &[0, 2, 1, 3])?)
            }
            QkvWeights::QueryPackedKv { .. } => {
                return Err(Error::Other("packed cross-KV weights used for self attention".into()));
            }
        };
        Ok(ExpertAttentionIo {
            query,
            key,
            value,
            residual: tokens.clone(),
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        })
    }

    fn video_post(&self, io: ExpertAttentionIo, mixed: &Tensor, video: &ExpertPrepared, layer: usize) -> Result<Tensor> {
        self.apply_post_with_cross_cache(io, mixed, &video.context, &video.context_mask,
            &self.weights.video.expert.blocks[layer], &self.video_ones, self.video_cross_cache.get(layer))
    }

    fn apply_post_with_cross_cache(
        &self,
        io: ExpertAttentionIo,
        mixed: &Tensor,
        context: &Tensor,
        context_mask: &Tensor,
        block: &DiTBlockWeights,
        ones: &Tensor,
        cached: Option<&(Tensor, Tensor)>,
    ) -> Result<Tensor> {
        let rows = io.residual.shape().dims()[0];
        let attention_width = self.config.num_heads * self.config.head_dim;
        let mixed = tensor::permute_bf16(self.backend.context(), mixed, &[0, 2, 1, 3])?;
        let projected = self.linear(
            &mixed.reshape(vec![rows, attention_width])?,
            &block.self_attention.output,
        )?;
        let mut hidden = self.gate_residual(&projected, &io.gate_msa, &io.residual)?;
        let cross_input = tensor::layer_norm_bf16(
            self.backend.context(),
            &hidden,
            Some(&block.cross_attention_input_norm.weight),
            Some(&block.cross_attention_input_norm.bias),
            f64::from(self.config.norm_eps),
        )?;
        let computed;
        let (key, value) = match cached {
            Some(pair) => pair,
            None => {
                computed = self.cross_kv(context, &block.cross_attention)?;
                &computed
            }
        };
        let mixed_cross = self.cross_attention_cached(&cross_input, key, value, context_mask, &block.cross_attention)?;
        let output = &block.cross_attention.output;
        hidden = if self.optimizations.cross_output_residual {
            ops::mudnn_bf16_bias_residual(self.backend.context(), &mixed_cross, &output.weight, &output.bias, &hidden)?
        } else {
            let projected = self.linear(&mixed_cross, output)?;
            tensor::binary_bf16(self.backend.context(), &hidden, &projected, BinaryOp::Add)?
        };
        let mlp_input = self.norm_modulate(&hidden, &io.shift_mlp, &io.scale_mlp, ones)?;
        let mlp = self.linear(&mlp_input, &block.feed_forward_input)?;
        // Fast-WAM applies tanh-GELU to the BF16-rounded GEMM+bias result.
        // Keep GELU separate: muDNN 5.3 RunLt(GELU_BIAS) gave erf-like results
        // even with bias alone, so the difference is not just intermediate rounding.
        let mlp = tensor::unary_bf16(self.backend.context(), &mlp, UnaryOp::GeluTanh)?;
        let mlp = self.linear(&mlp, &block.feed_forward_output)?;
        self.gate_residual(&mlp, &io.gate_mlp, &hidden)
    }

    fn fill_cross_cache(&self, context: &Tensor, expert: &ExpertWeights, cache: &[(Tensor, Tensor)]) -> Result<()> {
        for (block, (key_out, value_out)) in expert.blocks.iter().zip(cache) {
            let (key, value) = self.cross_kv(context, &block.cross_attention)?;
            self.copy_state(&key, key_out)?;
            self.copy_state(&value, value_out)?;
        }
        Ok(())
    }

    fn cross_kv(&self, context: &Tensor, weights: &AttentionWeights) -> Result<(Tensor, Tensor)> {
        let context_tokens = context.shape().dims()[0];
        let (key, value) = if let QkvWeights::QueryPackedKv { key_value, .. } = &weights.qkv {
            let projection = self.linear(context, key_value)?
                .reshape(vec![context_tokens, 2, self.config.num_heads * self.config.head_dim])?;
            let projection = tensor::permute_bf16(self.backend.context(), &projection, &[1, 0, 2])?
                .reshape(vec![2 * context_tokens, self.config.num_heads * self.config.head_dim])?;
            let key_projection = ops::contiguous_rows(self.backend.context(), &projection, 0, context_tokens)?;
            let value_projection = ops::contiguous_rows(self.backend.context(), &projection, context_tokens, context_tokens)?;
            let key = self.normalized_attention_tensor(&key_projection, &weights.key_norm)?;
            let value = value_projection
                .reshape(vec![1, context_tokens, self.config.num_heads, self.config.head_dim])?;
            (key, tensor::permute_bf16(self.backend.context(), &value, &[0, 2, 1, 3])?)
        } else {
            let [_, key_weight, value_weight] = weights.split()?;
            let key = self.normalized_attention_projection(context, key_weight, &weights.key_norm)?;
            let value = self
                .linear(context, value_weight)?
                .reshape(vec![1, context_tokens, self.config.num_heads, self.config.head_dim])?;
            (key, tensor::permute_bf16(self.backend.context(), &value, &[0, 2, 1, 3])?)
        };
        Ok((key, value))
    }

    fn cross_attention_cached(
        &self,
        input: &Tensor,
        key: &Tensor,
        value: &Tensor,
        mask: &Tensor,
        weights: &AttentionWeights,
    ) -> Result<Tensor> {
        let query_tokens = input.shape().dims()[0];
        let context_tokens = key.shape().dims()[2];
        require_mask(mask, query_tokens, context_tokens, "cached cross-attention mask")?;
        let query_weight = weights.query_weight()?;
        let query = self.normalized_attention_projection(input, query_weight, &weights.query_norm)?;
        let mixed = self.dit_attention(&query, key, value, mask)?;
        tensor::permute_bf16(self.backend.context(), &mixed, &[0, 2, 1, 3])?.reshape(vec![
            query_tokens, self.config.num_heads * self.config.head_dim,
        ])
    }

    fn normalized_attention_projection(
        &self,
        input: &Tensor,
        linear: &LinearWeights,
        norm_weight: &Tensor,
    ) -> Result<Tensor> {
        let projection = self.linear(input, linear)?;
        self.normalized_attention_tensor(&projection, norm_weight)
    }

    fn normalized_attention_tensor(&self, projection: &Tensor, norm_weight: &Tensor) -> Result<Tensor> {
        let rows = projection.shape().dims()[0];
        let projection = tensor::rms_norm_bf16(
            self.backend.context(),
            projection,
            f64::from(self.config.norm_eps),
        )?;
        let projected = tensor::binary_bf16(
            self.backend.context(),
            &projection,
            norm_weight,
            BinaryOp::Multiply,
        )?
        .reshape(vec![1, rows, self.config.num_heads, self.config.head_dim])?;
        tensor::permute_bf16(self.backend.context(), &projected, &[0, 2, 1, 3])
    }

    fn attention_projection(
        &self,
        input: &Tensor,
        linear: &LinearWeights,
        norm_weight: &Tensor,
        rope_cos: &Tensor,
        rope_sin: &Tensor,
    ) -> Result<Tensor> {
        if self.optimizations.rms_rope {
            let projection = self.linear(input, linear)?;
            return block_epilogue(self.backend.context(), &projection, Epilogue::RmsRope {
                weight: norm_weight, cosine: rope_cos, sine: rope_sin, eps: self.config.norm_eps,
            });
        }
        let projection = self.normalized_attention_projection(input, linear, norm_weight)?;
        tensor::pairwise_rope_bf16(self.backend.context(), &projection, rope_cos, rope_sin)
    }

    fn time_condition(&self, sinusoid: &Tensor, weights: &ExpertWeights) -> Result<(Tensor, Tensor)> {
        let time = self.embedding(sinusoid, &weights.time_embedding, UnaryOp::Silu)?;
        let activated = tensor::unary_bf16(self.backend.context(), &time, UnaryOp::Silu)?;
        let modulation = self.linear(&activated, &weights.time_projection)?
            .reshape(vec![time.shape().dims()[0], 6, time.shape().dims()[1]])?;
        Ok((time, modulation))
    }

    fn embedding(
        &self,
        input: &Tensor,
        weights: &EmbeddingWeights,
        activation: UnaryOp,
    ) -> Result<Tensor> {
        let hidden = self.linear(input, &weights.input)?;
        let hidden = tensor::unary_bf16(self.backend.context(), &hidden, activation)?;
        self.linear(&hidden, &weights.output)
    }

    fn linear(&self, input: &Tensor, weights: &LinearWeights) -> Result<Tensor> {
        self.backend.linear(input, &weights.weight, &weights.bias)
    }

    fn gate_residual(&self, input: &Tensor, gate: &Tensor, residual: &Tensor) -> Result<Tensor> {
        let ctx = self.backend.context();
        if self.optimizations.gate_residual {
            return block_epilogue(ctx, input, Epilogue::GateAdd { gate, residual });
        }
        let gated = tensor::binary_bf16(ctx, input, gate, BinaryOp::Multiply)?;
        tensor::binary_bf16(ctx, residual, &gated, BinaryOp::Add)
    }

    fn norm_modulate(&self, input: &Tensor, shift: &Tensor, scale: &Tensor, ones: &Tensor) -> Result<Tensor> {
        let ctx = self.backend.context();
        let eps = self.config.norm_eps;
        if self.optimizations.action_layer_mod && input.shape().dims() == [32, 1024] {
            return block_epilogue(ctx, input, Epilogue::LayerMod { scale, shift, eps });
        }
        let normalized = tensor::layer_norm_bf16(ctx, input, None, None, f64::from(eps))?;
        self.modulate(&normalized, shift, scale, ones)
    }

    fn modulate(
        &self,
        input: &Tensor,
        shift: &Tensor,
        scale: &Tensor,
        ones: &Tensor,
    ) -> Result<Tensor> {
        let scale = tensor::binary_bf16(
            self.backend.context(),
            scale,
            ones,
            BinaryOp::Add,
        )?;
        let scaled = tensor::binary_bf16(
            self.backend.context(),
            input,
            &scale,
            BinaryOp::Multiply,
        )?;
        tensor::binary_bf16(self.backend.context(), &scaled, shift, BinaryOp::Add)
    }

    fn video_head(&self, tokens: &Tensor, time: &Tensor) -> Result<Tensor> {
        let full_tokens;
        let tokens = if let Some(prefix) = &self.final_prefix_tokens {
            if tokens.shape().dims()[0] == self.geometry.video_tokens {
                let first = ops::contiguous_rows(self.backend.context(), tokens, 0, self.geometry.tokens_per_frame)?;
                self.copy_state(&first, prefix)?;
                tokens
            } else {
                full_tokens = ops::concat_rows(self.backend.context(), prefix, tokens)?;
                &full_tokens
            }
        } else { tokens };
        let rows = tokens.shape().dims()[0];
        if time.shape().dims() != [rows, self.config.video_hidden_dim] {
            return Err(Error::Other("Fast-WAM video head time/token mismatch".into()));
        }
        let modulation = tensor::binary_bf16(
            self.backend.context(),
            &time.reshape(vec![rows, 1, self.config.video_hidden_dim])?,
            &self.weights.video.head_modulation,
            BinaryOp::Add,
        )?;
        let modulation = tensor::permute_bf16(self.backend.context(), &modulation, &[1, 0, 2])?
            .reshape(vec![2 * rows, self.config.video_hidden_dim])?;
        let shift = ops::contiguous_rows(self.backend.context(), &modulation, 0, rows)?;
        let scale = ops::contiguous_rows(self.backend.context(), &modulation, rows, rows)?;
        let normalized = tensor::layer_norm_bf16(
            self.backend.context(),
            tokens,
            None,
            None,
            f64::from(self.config.norm_eps),
        )?;
        let hidden = self.modulate(&normalized, &shift, &scale, &self.video_ones)?;
        let patches = self.linear(&hidden, &self.weights.video.head)?;
        let [pt, ph, pw] = self.config.patch_size;
        let [frames, height, width] = self.geometry.video_grid;
        tensor::permute_bf16(
            self.backend.context(),
            &patches.reshape(vec![
                1,
                frames,
                height,
                width,
                pt,
                ph,
                pw,
                self.config.latent_channels,
            ])?,
            &[0, 7, 1, 4, 2, 5, 3, 6],
        )?
        .reshape(vec![
            1,
            self.config.latent_channels,
            frames * pt,
            height * ph,
            width * pw,
        ])
    }
}

fn concat_attention_rows(
    ctx: &apxinf_musa::MusaContext,
    first: &Tensor,
    second: &Tensor,
) -> Result<Tensor> {
    let first_dims = first.shape().dims();
    let second_dims = second.shape().dims();
    let [1, heads, first_tokens, head_dim] = first_dims else {
        return Err(Error::Other(format!(
            "Fast-WAM attention concat expects first [1,H,T,D], got {first_dims:?}"
        )));
    };
    let [1, second_heads, second_tokens, second_dim] = second_dims else {
        return Err(Error::Other(format!(
            "Fast-WAM attention concat expects second [1,H,T,D], got {second_dims:?}"
        )));
    };
    if heads != second_heads || head_dim != second_dim {
        return Err(Error::Other("Fast-WAM attention concat head mismatch".into()));
    }
    let first = tensor::permute_bf16(ctx, first, &[0, 2, 1, 3])?
        .reshape(vec![*first_tokens, heads * head_dim])?;
    let second = tensor::permute_bf16(ctx, second, &[0, 2, 1, 3])?
        .reshape(vec![*second_tokens, heads * head_dim])?;
    let rows = ops::concat_rows(
        ctx,
        &first,
        &second,
    )?;
    let rows = rows.reshape(vec![1, first_tokens + second_tokens, *heads, *head_dim])?;
    tensor::permute_bf16(ctx, &rows, &[0, 2, 1, 3])
}

fn upload_rope(backend: &FastWamBackend, rope: &RopeTable, cosine: bool) -> Result<Tensor> {
    let values = if cosine { rope.cos() } else { rope.sin() };
    backend.to_device(&Tensor::from_f32(
        vec![rope.tokens(), rope.pairs_per_head()],
        values,
    )?)
}

fn upload_ones(backend: &FastWamBackend, width: usize) -> Result<Tensor> {
    backend.to_device(&Tensor::from_bf16(
        vec![width],
        &vec![half::bf16::ONE; width],
    )?)
}

fn upload_true_mask(backend: &FastWamBackend, rows: usize, cols: usize) -> Result<Tensor> {
    backend.to_device(&Tensor::from_i8(vec![rows, cols], &vec![1; rows * cols])?)
}

fn upload_sinusoid(backend: &FastWamBackend, dim: usize, positions: &[f32]) -> Result<Tensor> {
    let values = sinusoidal_embedding_1d(dim, positions)?
        .into_iter()
        .map(half::bf16::from_f32)
        .collect::<Vec<_>>();
    backend.to_device(&Tensor::from_bf16(vec![positions.len(), dim], &values)?)
}

fn upload_scalars(backend: &FastWamBackend, values: &[f32]) -> Result<Vec<Tensor>> {
    values
        .iter()
        .map(|&value| {
            backend.to_device(&Tensor::from_bf16(
                vec![1],
                &[half::bf16::from_f32(value)],
            )?)
        })
        .collect()
}

fn require_matrix(tensor: &Tensor, rows: usize, cols: usize, name: &str) -> Result<()> {
    if tensor.dtype() != DType::BF16 || tensor.shape().dims() != [rows, cols] {
        return Err(Error::Other(format!(
            "Fast-WAM {name} must be BF16 [{rows},{cols}], got {} {:?}",
            tensor.dtype(),
            tensor.shape().dims()
        )));
    }
    Ok(())
}

fn matrix_rows(tensor: &Tensor, cols: usize, name: &str) -> Result<usize> {
    let [rows, actual_cols] = tensor.shape().dims() else {
        return Err(Error::Other(format!(
            "Fast-WAM {name} must be a matrix, got {:?}",
            tensor.shape().dims()
        )));
    };
    if tensor.dtype() != DType::BF16 || *actual_cols != cols {
        return Err(Error::Other(format!(
            "Fast-WAM {name} must be BF16 [L,{cols}], got {} {:?}",
            tensor.dtype(),
            tensor.shape().dims()
        )));
    }
    Ok(*rows)
}

fn require_mask(mask: &Tensor, rows: usize, cols: usize, name: &str) -> Result<()> {
    if mask.dtype() != DType::I8 || mask.shape().dims() != [rows, cols] {
        return Err(Error::Other(format!(
            "Fast-WAM {name} must be I8 [{rows},{cols}], got {} {:?}",
            mask.dtype(),
            mask.shape().dims()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rectangular_context_mask_contract_is_explicit() {
        let mask = Tensor::zeros(vec![32, 129], DType::I8);
        require_mask(&mask, 32, 129, "action context mask").unwrap();
        assert!(require_mask(&mask, 98, 129, "video context mask").is_err());
    }
}
