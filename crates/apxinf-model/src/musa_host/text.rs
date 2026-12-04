//! The released policy's 24-layer Wan UMT5-XXL text encoder.
use super::projection::{matrix_weight, weight};
use apxinf_core::{Error, Result, Tensor};
use apxinf_loader::safetensors::CheckpointReader;
use apxinf_musa::{
    kernels::{elementwise, embedding, gemm, norm, umt5},
    transfers, MusaBuffer, MusaContext,
};

pub(crate) const WIDTH: usize = 4096;
const FFN: usize = 10240;
const VOCAB: usize = 256384;
const LIMIT: usize = 512;

struct Block {
    attention_norm: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    output: Tensor,
    bias: Tensor,
    ffn_norm: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
}

fn norm_weight(ctx: &MusaContext, reader: &mut CheckpointReader, name: &str) -> Result<Tensor> {
    let t = weight(reader, name, &[WIDTH])?;
    transfers::to_device(&t, ctx.device_id())
}

impl Block {
    fn load(ctx: &MusaContext, reader: &mut CheckpointReader, layer: usize) -> Result<Self> {
        let base = format!("text_encoder.blocks.{layer}");
        let read = |reader: &mut CheckpointReader, name, input, output| {
            matrix_weight(ctx, reader, &format!("{base}.{name}"), input, output)
        };
        Ok(Self {
            attention_norm: norm_weight(ctx, reader, &format!("{base}.norm1.weight"))?,
            q: read(reader, "attn.q", WIDTH, WIDTH)?,
            k: read(reader, "attn.k", WIDTH, WIDTH)?,
            v: read(reader, "attn.v", WIDTH, WIDTH)?,
            output: read(reader, "attn.o", WIDTH, WIDTH)?,
            bias: transfers::to_device(
                &weight(
                    reader,
                    &format!("{base}.pos_embedding.embedding.weight"),
                    &[32, 64],
                )?,
                ctx.device_id(),
            )?,
            ffn_norm: norm_weight(ctx, reader, &format!("{base}.norm2.weight"))?,
            gate: read(reader, "ffn.gate.0", WIDTH, FFN)?,
            up: read(reader, "ffn.fc1", WIDTH, FFN)?,
            down: read(reader, "ffn.fc2", FFN, WIDTH)?,
        })
    }

    fn forward(&self, ctx: &MusaContext, x: &Tensor, ones: &Tensor) -> Result<Tensor> {
        let h = normalize(ctx, x, ones, &self.attention_norm)?;
        let q = gemm::bf16(ctx, &h, &self.q)?;
        let k = gemm::bf16(ctx, &h, &self.k)?;
        let v = gemm::bf16(ctx, &h, &self.v)?;
        let attn = umt5::attention(ctx, &q, &k, &v, &self.bias)?;
        let x = elementwise::add(ctx, x, &gemm::bf16(ctx, &attn, &self.output)?)?;
        let h = normalize(ctx, &x, ones, &self.ffn_norm)?;
        let gate = gemm::bf16(ctx, &h, &self.gate)?;
        let up = gemm::bf16(ctx, &h, &self.up)?;
        let gated = umt5::gelu_gate(ctx, &gate, &up)?;
        elementwise::add(ctx, &x, &gemm::bf16(ctx, &gated, &self.down)?)
    }
}

// The reference casts the normalized vector to BF16 before applying weight.
fn normalize(ctx: &MusaContext, x: &Tensor, ones: &Tensor, scale: &Tensor) -> Result<Tensor> {
    let unit = norm::rms_bf16(ctx, x, ones, 1e-6)?;
    elementwise::mul_channels_bf16(ctx, &unit, scale)
}

pub(super) fn token_tensor(ids: &[u32]) -> Result<Tensor> {
    if !(1..=LIMIT).contains(&ids.len()) || ids.iter().any(|&id| id as usize >= VOCAB) {
        return Err(Error::Other(
            "HOST text requires 1..=512 valid UMT5 ids".into(),
        ));
    }
    Tensor::from_i32(
        vec![ids.len()],
        &ids.iter().map(|&id| id as i32).collect::<Vec<_>>(),
    )
}

pub struct HostTextEncoder {
    embeddings: Tensor,
    ones: Tensor,
    blocks: Vec<Block>,
    final_norm: Tensor,
}

impl HostTextEncoder {
    pub fn load(ctx: &MusaContext, reader: &mut CheckpointReader) -> Result<Self> {
        Ok(Self {
            embeddings: transfers::to_device(
                &weight(
                    reader,
                    "text_encoder.token_embedding.weight",
                    &[VOCAB, WIDTH],
                )?,
                ctx.device_id(),
            )?,
            ones: transfers::to_device(
                &Tensor::from_bf16(vec![WIDTH], &vec![half::bf16::ONE; WIDTH])?,
                ctx.device_id(),
            )?,
            blocks: (0..24)
                .map(|n| Block::load(ctx, reader, n))
                .collect::<Result<_>>()?,
            final_norm: norm_weight(ctx, reader, "text_encoder.norm.weight")?,
        })
    }

    /// All ids (including EOS) must be valid attention positions. The trained
    /// text mask excludes every padded key in every layer, so computing just
    /// this prefix yields the context used by cross-attention.
    pub(super) fn encode(&self, ctx: &MusaContext, ids: &Tensor) -> Result<Tensor> {
        let buffer = MusaBuffer::from_tensor(ids).map_err(Error::Other)?;
        let mut h = embedding::lookup(ctx, &self.embeddings, &buffer, ids.numel())?;
        for block in &self.blocks {
            h = block.forward(ctx, &h, &self.ones)?;
        }
        normalize(ctx, &h, &self.ones, &self.final_norm)
    }
}
