use std::sync::Arc;

use apxinf_core::{Result, TokenSampler, TokenSamplingInit, TokenSamplingSpec};

use crate::MusaContext;

#[cfg(apxinf_musa_available)]
use {
    super::argmax_bf16,
    apxinf_core::{
        uniform_f32, DType, Device, Error, NextTokenLogits, RngKey, Shape, Tensor, TokenSample,
        TokenSamplingParams, TokenSelection,
    },
    crate::{
        ffi,
        kernels::{check_native, contracts::tensor_ptr},
        MusaBuffer,
    },
};

#[cfg(apxinf_musa_available)]
const SAMPLE_TILE: usize = 1024;
#[cfg(apxinf_musa_available)]
const MAX_TOP_K: usize = 32;

#[cfg(apxinf_musa_available)]
struct MusaTokenSampler {
    context: Arc<MusaContext>,
    spec: TokenSamplingSpec,
    params: TokenSamplingParams,
    sequence_len: usize,
    rng: RngKey,
    output: Tensor,
    scratch: Option<Tensor>,
}

#[cfg(apxinf_musa_available)]
fn random_top_k(params: &TokenSamplingParams) -> Option<usize> {
    match params.selection {
        TokenSelection::Random { top_k: Some(top_k), .. }
            if top_k <= MAX_TOP_K && params.penalties == Default::default() =>
        {
            Some(top_k)
        }
        _ => None,
    }
}

#[cfg(apxinf_musa_available)]
impl TokenSampler for MusaTokenSampler {
    fn spec(&self) -> TokenSamplingSpec {
        self.spec
    }

    fn begin(&mut self, init: TokenSamplingInit<'_>) -> Result<()> {
        init.params.validate(self.spec.vocab_size)?;
        if init.params != &self.params {
            return Err(Error::Other(
                "MUSA sampler requires its prepared sampling parameters".into(),
            ));
        }
        if init.prompt_token_ids.len() > self.spec.max_sequence_len
            || init.prompt_token_ids.iter().any(|&id| id as usize >= self.spec.vocab_size)
        {
            return Err(Error::Other("invalid MUSA sampler prompt history".into()));
        }
        self.rng = init.rng;
        self.sequence_len = init.prompt_token_ids.len();
        Ok(())
    }

    fn sample(&mut self, logits: NextTokenLogits<'_>) -> Result<TokenSample> {
        if self.sequence_len >= self.spec.max_sequence_len {
            return Err(Error::Other("MUSA sampler reached sequence capacity".into()));
        }
        let input = logits.tensor();
        if logits.vocab_size() != self.spec.vocab_size
            || input.dtype() != DType::BF16
            || input.device() != Device::Musa(self.context.device_id())
        {
            return Err(Error::Other(
                "MUSA sampler requires BF16 vocabulary logits on its device".into(),
            ));
        }
        let mut next_rng = self.rng;
        next_rng.advance()?;
        let launch = match self.params.selection {
            TokenSelection::Greedy => {
                let row = MusaBuffer::from_tensor(input)
                    .map_err(crate::error::musa_error)?
                    .view(logits.row_offset() * 2, logits.vocab_size() * 2)
                    .map_err(crate::error::musa_error)?
                    .as_tensor(Shape::new(vec![logits.vocab_size()]), DType::BF16)
                    .map_err(crate::error::musa_error)?;
                argmax_bf16(&self.context, &row, &mut self.output)
            }
            TokenSelection::Random { temperature, top_k: Some(top_k), top_p } => {
                let scratch = self.scratch.as_ref().expect("prepared top-k workspace");
                unsafe {
                    check_native(
                        ffi::custom::apxinf_musa_qwen38_sample_bf16(
                            tensor_ptr(input)?.cast::<u16>().add(logits.row_offset()).cast(),
                            logits.vocab_size() as i32,
                            temperature,
                            top_k as i32,
                            top_p,
                            uniform_f32(self.rng, 0),
                            tensor_ptr(scratch)?,
                            tensor_ptr(&self.output)?,
                            self.context.stream().handle(),
                        ),
                        "Qwen3.8 BF16 top-k/top-p sampling",
                    )
                }
            }
            TokenSelection::Random { top_k: None, .. } => unreachable!("prepared top-k sampler"),
        };
        let completion = self.context.synchronize();
        launch?;
        completion?;
        let mut bytes = [0u8; 8];
        let byte_count = self.output.numel() * 4;
        MusaBuffer::from_tensor(&self.output)
            .map_err(crate::error::musa_error)?
            .copy_to_host(&mut bytes[..byte_count])
            .map_err(crate::error::musa_error)?;
        let token_id = u32::from_ne_bytes(bytes[..4].try_into().unwrap());
        if token_id as usize >= self.spec.vocab_size {
            return Err(Error::Other("MUSA logits contain no valid token distribution".into()));
        }
        self.rng = next_rng;
        self.sequence_len += 1;
        Ok(TokenSample {
            token_id,
            logprob: self.params.return_logprob
                .then(|| f32::from_ne_bytes(bytes[4..].try_into().unwrap())),
        })
    }
}

#[cfg(apxinf_musa_available)]
pub fn create_token_sampler(
    context: Arc<MusaContext>,
    spec: TokenSamplingSpec,
    init: TokenSamplingInit<'_>,
) -> Result<Option<Box<dyn TokenSampler>>> {
    spec.validate()?;
    init.params.validate(spec.vocab_size)?;
    if spec.vocab_size > i32::MAX as usize - SAMPLE_TILE {
        return Ok(None);
    }
    let scratch = if init.params == &TokenSamplingParams::greedy() {
        None
    } else if let Some(top_k) = random_top_k(init.params) {
        let tiles = spec.vocab_size.div_ceil(SAMPLE_TILE);
        Some(context.allocate_output(Shape::new(vec![tiles, top_k, 2]), DType::I32)?)
    } else {
        return Ok(None);
    };
    let output_size = if scratch.is_some() { 2 } else { 1 };
    let output = context.allocate_output(Shape::new(vec![output_size]), DType::I32)?;
    let mut sampler = MusaTokenSampler {
        context,
        spec,
        params: init.params.clone(),
        sequence_len: 0,
        rng: RngKey::default(),
        output,
        scratch,
    };
    sampler.begin(init)?;
    Ok(Some(Box::new(sampler)))
}

#[cfg(not(apxinf_musa_available))]
pub fn create_token_sampler(
    _context: Arc<MusaContext>,
    _spec: TokenSamplingSpec,
    _init: TokenSamplingInit<'_>,
) -> Result<Option<Box<dyn TokenSampler>>> {
    Err(crate::kernels::native_unavailable("Qwen3.8 token sampling"))
}
