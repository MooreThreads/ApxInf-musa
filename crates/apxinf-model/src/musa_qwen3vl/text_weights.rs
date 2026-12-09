//! Host-side text weights for the MUSA executor.

use super::weights::transpose_2d;
use std::collections::HashMap;

use apxinf_core::{Error, Result, Tensor};

use super::config::Qwen3VLConfig;

/// Text projections are transposed to the native GEMM layout `[in, out]`.
pub struct Qwen3VLTextWeights {
    pub fused_post: bool,
    /// `[vocab_size, hidden_size]`. Doubles as the lm_head weight when the
    /// checkpoint has no separate output projection (tied embeddings).
    pub token_embedding: Tensor,
    /// Separate output projection for untied checkpoints, transposed to
    /// `[hidden, vocab]`. `None` means tied.
    ///
    /// Presence is decided by the checkpoint, not by the `tie_word_embeddings`
    /// config key: several shipped configs omit the key while still shipping a
    /// real `lm_head.weight`, and trusting the key there yields logits that
    /// are uncorrelated with the reference.
    pub lm_head: Option<Tensor>,
    pub head_nt: Option<Tensor>,
    pub use_head_nt: bool,
    pub layers: Vec<Qwen3VLLayer>,
    pub output_norm_weight: Tensor,
}

pub struct Qwen3VLLayer {
    pub attn_norm_weight: Tensor,
    /// `[hidden, n_heads * head_dim]` — transposed q_proj.
    pub wq: Tensor,
    /// Optional contiguous checkpoint rows [Q; K; V] for single-token graph GEMV.
    pub w_qkv_nt: Option<Tensor>,
    /// `[hidden, n_kv_heads * head_dim]` — transposed k_proj.
    pub wk: Tensor,
    /// `[hidden, n_kv_heads * head_dim]` — transposed v_proj.
    pub wv: Tensor,
    /// `[n_heads * head_dim, hidden]` — transposed o_proj.
    pub wo: Tensor,
    pub wo_nt: Option<Tensor>,
    pub use_wo_nt: bool,
    /// `[head_dim]` — per-head RMSNorm applied to Q after projection.
    pub q_norm_weight: Tensor,
    /// `[head_dim]` — per-head RMSNorm applied to K after projection.
    pub k_norm_weight: Tensor,
    pub ffn_norm_weight: Tensor,
    /// `[hidden, intermediate]` — transposed gate_proj.
    pub w_gate: Tensor,
    /// `[hidden, intermediate]` — transposed up_proj.
    pub w_up: Tensor,
    /// `[intermediate, hidden]` — transposed down_proj.
    pub w_down: Tensor,
    /// Optional checkpoint-layout `[hidden, intermediate]` for graph GEMV only.
    pub w_down_nt: Option<Tensor>,
    pub w_gate_up_nt: Option<Tensor>, // checkpoint rows: gate, then up
    pub gate_up_mode: u8,

}

impl Qwen3VLTextWeights {
    pub fn from_map(cfg: &Qwen3VLConfig, mut tensors: HashMap<String, Tensor>) -> Result<Self> {
        let n_layers = cfg.text.n_layers;
        let qkv_nt = std::env::var("APXINF_QWEN3VL_GRAPH_QKV").as_deref() == Ok("merged");
        let down_nt = std::env::var("APXINF_QWEN3VL_GRAPH_DOWN_NT").as_deref() == Ok("1");
        let mut layers = Vec::with_capacity(n_layers);

        let mode=match std::env::var("APXINF_QWEN3VL_GRAPH_GATE_UP").as_deref(){Ok("split")=>1,Ok("merged")=>2,_=>0};
        for i in 0..n_layers {
            let p = format!("model.language_model.layers.{i}");
            let take = |name: &str, map: &mut HashMap<String, Tensor>| -> Result<Tensor> {
                map.remove(name).ok_or_else(|| Error::Other(format!("missing {name}")))
            };
            let down = take(&format!("{p}.mlp.down_proj.weight"), &mut tensors)?;
            let gate=take(&format!("{p}.mlp.gate_proj.weight"), &mut tensors)?;
            let up=take(&format!("{p}.mlp.up_proj.weight"), &mut tensors)?;
            let packed=if mode!=0 && gate.dtype()==apxinf_core::DType::BF16 && up.dtype()==gate.dtype() && gate.shape().dims()==[12288,4096] && up.shape()==gate.shape(){
                let mut data=Vec::with_capacity(2*12288*4096); data.extend_from_slice(gate.as_bf16()?); data.extend_from_slice(up.as_bf16()?); Some(Tensor::from_bf16(vec![24576,4096],&data)?)
            }else{None};
            let wo=take(&format!("{p}.self_attn.o_proj.weight"), &mut tensors)?;
            let use_wo_nt=std::env::var("APXINF_QWEN3VL_GRAPH_O_NT").as_deref()==Ok("1") && wo.dtype()==apxinf_core::DType::BF16;
            let q = take(&format!("{p}.self_attn.q_proj.weight"), &mut tensors)?;
            let k = take(&format!("{p}.self_attn.k_proj.weight"), &mut tensors)?;
            let v = take(&format!("{p}.self_attn.v_proj.weight"), &mut tensors)?;
            let tc = &cfg.text;
            let q_rows = tc.n_heads * tc.head_dim;
            let kv_rows = tc.n_kv_heads * tc.head_dim;
            let w_qkv_nt = if qkv_nt && [(&q, q_rows), (&k, kv_rows), (&v, kv_rows)]
                .iter().all(|(w, rows)| w.dtype() == apxinf_core::DType::BF16 && w.shape().dims() == [*rows, tc.hidden_size]) {
                let rows = q_rows + 2 * kv_rows;
                let mut data = Vec::with_capacity(rows * tc.hidden_size);
                for w in [&q, &k, &v] { data.extend_from_slice(w.as_bf16()?); }
                Some(Tensor::from_bf16(vec![rows, tc.hidden_size], &data)?)
            } else { None };
            layers.push(Qwen3VLLayer {
                attn_norm_weight:  take(&format!("{p}.input_layernorm.weight"), &mut tensors)?,
                wq: transpose_2d(&q)?,
                wk: transpose_2d(&k)?,
                wv: transpose_2d(&v)?,
                w_qkv_nt,
                wo: transpose_2d(&wo)?, wo_nt: use_wo_nt.then_some(wo), use_wo_nt,
                q_norm_weight:     take(&format!("{p}.self_attn.q_norm.weight"), &mut tensors)?,
                k_norm_weight:     take(&format!("{p}.self_attn.k_norm.weight"), &mut tensors)?,
                ffn_norm_weight:   take(&format!("{p}.post_attention_layernorm.weight"), &mut tensors)?,
                w_gate: transpose_2d(&gate)?,
                w_up: transpose_2d(&up)?,
                gate_up_mode: if packed.is_some(){mode}else{0}, w_gate_up_nt:packed,
                w_down: transpose_2d(&down)?,
                w_down_nt: keep_decode_down(down_nt, down.dtype(), down.shape().dims()).then_some(down),
            });
        }

        let token_embedding = tensors.remove("model.language_model.embed_tokens.weight")
            .ok_or_else(|| Error::Other("missing model.language_model.embed_tokens.weight".into()))?;
        let output_norm_weight = tensors.remove("model.language_model.norm.weight")
            .ok_or_else(|| Error::Other("missing model.language_model.norm.weight".into()))?;
        // Untied checkpoints carry their own output projection. Transpose it
        // to [hidden, vocab] so it drops into the same GEMM as the tied path.
        let original=tensors.remove("lm_head.weight");
        let lm_head = match original.as_ref() {
            Some(t) => Some(transpose_2d(&t)?),
            None => None,
        };

        let use_head_nt=std::env::var("APXINF_QWEN3VL_GRAPH_HEAD_NT").as_deref()==Ok("1") && original.as_ref().is_some_and(|t|t.dtype()==apxinf_core::DType::BF16);
        let head_nt=original.filter(|_|use_head_nt);
        let fused_post = std::env::var("APXINF_QWEN3VL_GRAPH_QKV_FUSED").as_deref() == Ok("1");
        Ok(Self { fused_post, token_embedding, lm_head, layers, output_norm_weight, head_nt,use_head_nt })
    }
}
fn keep_decode_down(enabled: bool, dtype: apxinf_core::DType, dims: &[usize]) -> bool {
    enabled && dtype == apxinf_core::DType::BF16 && dims == [4096, 12288]
}

#[cfg(test)]
mod down_tests {
    use super::*;

    #[test]
    fn decode_layout_requires_opt_in_and_exact_bf16_shape() {
        for (enabled, dtype, dims, expected) in [
            (true, apxinf_core::DType::BF16, [4096, 12288], true),
            (false, apxinf_core::DType::BF16, [4096, 12288], false),
            (true, apxinf_core::DType::F32, [4096, 12288], false),
            (true, apxinf_core::DType::BF16, [12288, 4096], false),
        ] {
            assert_eq!(keep_decode_down(enabled, dtype, &dims), expected);
        }
    }
}
