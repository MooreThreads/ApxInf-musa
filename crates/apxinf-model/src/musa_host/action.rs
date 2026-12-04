//! Input, condition and output projections of the released HOST action expert.
use super::projection::Linear;
use apxinf_core::{Result, Tensor};
use apxinf_loader::safetensors::CheckpointReader;
use apxinf_musa::{kernels::activation, MusaContext};

pub struct ActionProjections {
    input: Linear,
    output: Linear,
    time: [Linear; 2],
    time_modulation: Linear,
    text: [Linear; 2],
}

impl ActionProjections {
    pub fn load(ctx: &MusaContext, reader: &mut CheckpointReader) -> Result<Self> {
        let mut linear = |name: &str, input, output| {
            Linear::load(
                ctx,
                reader,
                &format!("mot.mixtures.action.{name}"),
                input,
                output,
            )
        };
        Ok(Self {
            input: linear("action_encoder", 22, 1024)?,
            output: linear("head", 1024, 22)?,
            time: [
                linear("time_embedding.0", 256, 1024)?,
                linear("time_embedding.2", 1024, 1024)?,
            ],
            time_modulation: linear("time_projection.1", 1024, 6144)?,
            text: [
                linear("text_embedding.0", 4096, 1024)?,
                linear("text_embedding.2", 1024, 1024)?,
            ],
        })
    }

    pub fn encode(&self, ctx: &MusaContext, action: &Tensor) -> Result<Tensor> {
        self.input.forward(ctx, action)
    }

    pub fn decode(&self, ctx: &MusaContext, tokens: &Tensor) -> Result<Tensor> {
        self.output.forward(ctx, tokens)
    }

    pub fn text_context(&self, ctx: &MusaContext, context: &Tensor) -> Result<Tensor> {
        let hidden = self.text[0].forward(ctx, context)?;
        self.text[1].forward(ctx, &activation::bias_gelu_bf16(ctx, &hidden, None)?)
    }

    /// Input contains one 256-channel sinusoidal embedding per timestep.
    pub fn time_modulation(&self, ctx: &MusaContext, embedding: &Tensor) -> Result<Tensor> {
        let h = self.time[0].forward(ctx, embedding)?;
        let t = self.time[1].forward(ctx, &activation::silu_bf16(ctx, &h)?)?;
        let modulation = self
            .time_modulation
            .forward(ctx, &activation::silu_bf16(ctx, &t)?)?;
        modulation.reshape(vec![embedding.shape().dims()[0], 6, 1024])
    }
}
