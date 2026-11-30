//! Native MUSA Qwen3.8 checkpoint loading, hybrid model blocks and request runner.
pub mod model;
pub mod request;
pub mod runner;
mod config;
mod mtp;
mod vision;
mod weights;
pub(crate) use config::Qwen38Config;

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use apxinf_core::{
    Backend, DType, Device, Error, NextTokenLogits, Result, Tensor, TokenSample, TokenSampler,
    TokenSamplingInit, TokenSamplingParams, TokenSamplingSpec,
};
use apxinf_loader::ModelConfig;
use apxinf_musa::MusaContext;
use apxinf_musa::tuning::{TuningMode, TuningPaths};

use crate::auto::{LoadOptions, LoadedModel, ModelPrecision};
use crate::llm_trait::{GeneratedToken, TokenSequence};
use crate::{LlmCapabilities, LlmInput, LlmTrait};

pub(crate) fn load(
    path: &Path,
    device: Device,
    backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    let Device::Musa(index) = device else {
        return Err(Error::UnsupportedDevice(device));
    };
    if options.model_name.as_deref() != Some("musa_qwen38") {
        return Err(Error::Other(
            "MUSA Qwen3.8 requires explicit --model-name musa_qwen38".into(),
        ));
    }
    if !matches!(options.precision, ModelPrecision::Auto | ModelPrecision::Bf16)
        || options.text_weight_dtype.is_some_and(|dtype| dtype != DType::BF16)
        || options.synthetic.is_some()
        || options.config.is_some()
        || !options.assets.is_empty()
        || options.calibration_path.is_some()
        || options.uniform_fp8_scale.is_some()
    {
        return Err(Error::Other(
            "MUSA Qwen3.8 requires an original BF16 checkpoint without auxiliary assets or calibration".into(),
        ));
    }
    if options.autotune && options.tuning_path.is_none() {
        return Err(Error::Other(
            "MUSA Qwen3.8 autotuning requires an explicit tuning directory".into(),
        ));
    }
    let tuning = options.tuning_path.as_ref().map(|directory| {
        let mode = if options.autotune {
            TuningMode::AutoTune
        } else {
            TuningMode::Inference
        };
        (mode, TuningPaths::for_directory(directory))
    });
    let capacity = options.text_sequence_capacity.unwrap_or(5120);
    let mut runner = runner::EagerRunner::load_with_tuning(path, index, capacity, tuning)?;
    runner.prepare_prefill()?;
    Ok(LoadedModel::text(Box::new(TextRunner {
        runner,
        backend,
        capacity,
        reset_error: None,
    })))
}

struct TextRunner {
    runner: runner::EagerRunner,
    backend: Arc<dyn Backend>,
    capacity: usize,
    reset_error: Option<String>,
}

struct HostSampler {
    context: Arc<MusaContext>,
    sampler: Box<dyn TokenSampler>,
}

impl TokenSampler for HostSampler {
    fn spec(&self) -> TokenSamplingSpec {
        self.sampler.spec()
    }

    fn begin(&mut self, init: TokenSamplingInit<'_>) -> Result<()> {
        self.sampler.begin(init)
    }

    fn sample(&mut self, logits: NextTokenLogits<'_>) -> Result<TokenSample> {
        self.context.synchronize()?;
        let host = apxinf_musa::transfers::to_cpu(logits.tensor())?;
        self.sampler.sample(NextTokenLogits::row(&host, logits.row_index(), logits.vocab_size())?)
    }
}

struct SampledSequence<'runner> {
    runner: &'runner mut runner::EagerRunner,
    sampler: Box<dyn TokenSampler>,
    first: Option<Tensor>,
    previous: Option<u32>,
}

impl TokenSequence for SampledSequence<'_> {
    fn next(&mut self, _remaining: usize) -> Result<GeneratedToken> {
        let sample = if let Some(logits) = self.first.take() {
            self.sampler.sample(NextTokenLogits::last(&logits, config::VOCAB)?)?
        } else {
            self.runner.forward_sampled(
                self.previous.expect("previous generated token"),
                self.runner.position(),
                |_, logits| self.sampler.sample(NextTokenLogits::last(logits, config::VOCAB)?),
            )?
        };
        self.previous = Some(sample.token_id);
        Ok(GeneratedToken {
            token_id: sample.token_id,
            logprob: sample.logprob,
        })
    }

    fn finish(self: Box<Self>, _published: usize) -> Result<()> {
        Ok(())
    }
}

impl TextRunner {
    fn ensure_reset(&self) -> Result<()> {
        match &self.reset_error {
            Some(error) => Err(Error::Other(format!("MUSA Qwen3.8 reset failed: {error}"))),
            None => Ok(()),
        }
    }
}

impl LlmTrait for TextRunner {
    fn load(_config: ModelConfig, _weights: HashMap<String, Tensor>, _device: Device) -> Result<Self> {
        Err(Error::Other(
            "MUSA Qwen3.8 loads directly from a checkpoint directory".into(),
        ))
    }

    fn forward(&mut self, tokens: &[u32], start_pos: u32) -> Result<Tensor> {
        self.ensure_reset()?;
        let logits = self.runner.forward(tokens, start_pos as usize)?;
        apxinf_musa::transfers::to_cpu(&logits)
    }

    fn prefill(&mut self, input: LlmInput<'_>) -> Result<Tensor> {
        self.ensure_reset()?;
        match input.image {
            Some(image) => self.runner.prefill_with_image(input.token_ids, image),
            None => self.runner.prefill(input.token_ids, 0),
        }
    }

    fn prefill_for_generation(
        &mut self,
        input: LlmInput<'_>,
        sampling: &TokenSamplingParams,
        max_new_tokens: usize,
    ) -> Result<Tensor> {
        self.ensure_reset()?;
        if input.image.is_none()
            && *sampling == TokenSamplingParams::greedy()
            && max_new_tokens >= 3
            && self.runner.mtp_loaded()
        {
            return self.runner.prefill_mtp(input.token_ids);
        }
        self.prefill(input)
    }

    fn prepare_token_sampler(
        &self,
        spec: TokenSamplingSpec,
        init: TokenSamplingInit<'_>,
    ) -> Result<Box<dyn TokenSampler>> {
        let context = self.runner.context();
        if let Some(sampler) =
            apxinf_musa::kernels::qwen38::create_token_sampler(context.clone(), spec, init)?
        {
            return Ok(sampler);
        }
        let mut sampler = self.backend.create_token_sampler(spec)?;
        sampler.begin(init)?;
        Ok(Box::new(HostSampler {
            context: context.clone(),
            sampler,
        }))
    }

    fn token_sequence<'runner>(
        &'runner mut self,
        first: Tensor,
        sampler: Box<dyn TokenSampler>,
        _params: &TokenSamplingParams,
        _prompt_end: u32,
    ) -> Result<Box<dyn TokenSequence + 'runner>> {
        if self.runner.mtp_ready() {
            return Ok(Box::new(mtp::MtpSequence::new(&mut self.runner, first)));
        }
        Ok(Box::new(SampledSequence {
            runner: &mut self.runner,
            sampler,
            first: Some(first),
            previous: None,
        }))
    }

    fn backend(&self) -> &dyn Backend {
        self.backend.as_ref()
    }

    fn reset(&mut self) {
        self.reset_error = self.runner.reset().err().map(|error| error.to_string());
    }

    fn sequence_capacity(&self) -> Option<usize> {
        Some(self.capacity)
    }

    fn capabilities(&self) -> LlmCapabilities {
        LlmCapabilities { image: self.vision_contract().is_some() }
    }

    fn vision_contract(&self) -> Option<&crate::vision_preprocess::VisionContract> {
        self.runner.vision_contract()
    }

    fn vocab_size(&self) -> usize {
        config::VOCAB
    }
}

/// Load the native MUSA Qwen3.8 runner directly.
pub fn load_eager_runner(
    path: impl AsRef<Path>,
    device_id: usize,
    capacity: usize,
) -> Result<runner::EagerRunner> {
    runner::EagerRunner::load(path, device_id, capacity)
}

/// Validate an in-memory HF tensor map without constructing a runtime.
pub fn inspect_hf_weights(tensors: HashMap<String, Tensor>) -> Result<usize> {
    let weights = weights::from_hf_map(tensors)?;
    Ok(weights.root.len() + weights.layers.iter().map(|l| l.gdn.as_ref().map_or(0, |x| x.tensors.len()) + l.attention.as_ref().map_or(0, |x| x.tensors.len())).sum::<usize>())
}
