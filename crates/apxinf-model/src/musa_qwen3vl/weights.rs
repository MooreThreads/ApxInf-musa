use super::{config::Qwen3VLConfig, text_weights::Qwen3VLTextWeights, vision_weights::Qwen3VLVisionWeights};
use apxinf_core::{Error, Result, Tensor};
use std::collections::HashMap;

/// Host-side checkpoint representation consumed by the native executor.
/// Device copies are created by the executor so this type does not depend on
/// the generic Backend trait.
pub struct NativeQwenWeights {
    pub config: Qwen3VLConfig,
    pub text: Qwen3VLTextWeights,
    pub vision: Qwen3VLVisionWeights,
    pub lm_head: Tensor,
}

impl NativeQwenWeights {
    pub fn from_map(config: Qwen3VLConfig, tensors: HashMap<String, Tensor>) -> Result<Self> {
        let (vision_tensors, text_tensors): (HashMap<_, _>, HashMap<_, _>) = tensors
            .into_iter()
            .partition(|(key, _)| key.starts_with("model.visual."));
        let text = Qwen3VLTextWeights::from_map(&config, text_tensors)?;
        let vision = Qwen3VLVisionWeights::from_map(&config, vision_tensors)?;
        let lm_head = match &text.lm_head {
            Some(t) => t.clone(),
            None => transpose_2d(&text.token_embedding)?,
        };
        Ok(Self {
            config,
            text,
            vision,
            lm_head,
        })
    }
}

impl NativeQwenWeights {
    pub fn to_device(self, runtime: &super::runtime::MusaQwenRuntime) -> Result<Self> {
        fn copy(runtime: &super::runtime::MusaQwenRuntime, t: &Tensor) -> Result<Tensor> {
            runtime.to_device(t)
        }
        let mut text = self.text;
        text.token_embedding = copy(runtime, &text.token_embedding)?;
        text.output_norm_weight = copy(runtime, &text.output_norm_weight)?;
        text.head_nt=text.head_nt.as_ref().map(|t|copy(runtime,t)).transpose()?;
        let lm_head = copy(runtime, &self.lm_head)?;
        if text.lm_head.is_some() {
            text.lm_head = Some(lm_head.clone());
        }
        for layer in &mut text.layers {
            layer.attn_norm_weight = copy(runtime, &layer.attn_norm_weight)?;
            layer.wq = copy(runtime, &layer.wq)?;
            layer.wk = copy(runtime, &layer.wk)?;
            layer.wv = copy(runtime, &layer.wv)?;
            layer.wo_nt=layer.wo_nt.as_ref().map(|t|copy(runtime,t)).transpose()?;
            layer.w_qkv_nt = layer.w_qkv_nt.as_ref().map(|w| copy(runtime, w)).transpose()?;
            layer.wo = copy(runtime, &layer.wo)?;
            layer.q_norm_weight = copy(runtime, &layer.q_norm_weight)?;
            layer.k_norm_weight = copy(runtime, &layer.k_norm_weight)?;
            layer.ffn_norm_weight = copy(runtime, &layer.ffn_norm_weight)?;
            layer.w_gate = copy(runtime, &layer.w_gate)?;
            layer.w_up = copy(runtime, &layer.w_up)?;
            layer.w_down = copy(runtime, &layer.w_down)?;
            layer.w_gate_up_nt = layer.w_gate_up_nt.as_ref().map(|w|copy(runtime,w)).transpose()?;
            layer.w_down_nt = layer.w_down_nt.as_ref().map(|w| copy(runtime, w)).transpose()?;
        }
        let mut vision = self.vision;
        vision.patch_embed_weight = copy(runtime, &vision.patch_embed_weight)?;
        vision.patch_embed_bias = copy(runtime, &vision.patch_embed_bias)?;
        vision.pos_embed = copy(runtime, &vision.pos_embed)?;
        for block in &mut vision.blocks {
            block.norm1_w = copy(runtime, &block.norm1_w)?;
            block.norm1_b = copy(runtime, &block.norm1_b)?;
            block.qkv_w = copy(runtime, &block.qkv_w)?;
            block.qkv_b = copy(runtime, &block.qkv_b)?;
            block.proj_w = copy(runtime, &block.proj_w)?;
            block.proj_b = copy(runtime, &block.proj_b)?;
            block.norm2_w = copy(runtime, &block.norm2_w)?;
            block.norm2_b = copy(runtime, &block.norm2_b)?;
            block.fc1_w = copy(runtime, &block.fc1_w)?;
            block.fc1_b = copy(runtime, &block.fc1_b)?;
            block.fc2_w = copy(runtime, &block.fc2_w)?;
            block.fc2_b = copy(runtime, &block.fc2_b)?;
        }
        for merger in std::iter::once(&mut vision.merger).chain(vision.deepstack_mergers.iter_mut())
        {
            merger.norm_w = copy(runtime, &merger.norm_w)?;
            merger.norm_b = copy(runtime, &merger.norm_b)?;
            merger.fc1_w = copy(runtime, &merger.fc1_w)?;
            merger.fc1_b = copy(runtime, &merger.fc1_b)?;
            merger.fc2_w = copy(runtime, &merger.fc2_w)?;
            merger.fc2_b = copy(runtime, &merger.fc2_b)?;
        }
        Ok(Self {
            config: self.config,
            text,
            vision,
            lm_head,
        })
    }
}

pub(super) fn transpose_2d(tensor: &Tensor) -> Result<Tensor> {
    let dims = tensor.shape().dims();
    if dims.len() != 2 {
        return Err(Error::Other(format!(
            "transpose_2d expected 2D tensor, got {}D",
            dims.len()
        )));
    }
    let [rows, cols] = [dims[0], dims[1]];
    match tensor.dtype() {
        apxinf_core::DType::F32 => {
            let data = tensor.as_f32()?;
            let mut out = vec![0.0f32; rows * cols];
            for i in 0..rows {
                for j in 0..cols {
                    out[j * rows + i] = data[i * cols + j];
                }
            }
            Tensor::from_f32(vec![cols, rows], &out)
        }
        apxinf_core::DType::BF16 => {
            let data = tensor.as_bf16()?;
            let mut out = vec![half::bf16::from_f32(0.0); rows * cols];
            for i in 0..rows {
                for j in 0..cols {
                    out[j * rows + i] = data[i * cols + j];
                }
            }
            Tensor::from_bf16(vec![cols, rows], &out)
        }
        dtype => Err(Error::Other(format!(
            "Qwen3-VL weight transpose does not support {dtype}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_moves_embedding_and_preserves_tied_and_explicit_heads() -> Result<()> {
        for tied in [true, false] {
            let mut cfg = Qwen3VLConfig::from_json_str(
                r#"{
                "text_config":{"num_hidden_layers":0,"hidden_size":2,"vocab_size":3,
                    "rope_scaling":{"mrope_section":[1,0,0]}},
                "vision_config":{"depth":0,"hidden_size":1,"in_channels":1,
                    "patch_size":1,"temporal_patch_size":1}
            }"#,
            )?;
            cfg.text.tie_word_embeddings = tied;
            let embedding = Tensor::from_f32(vec![3, 2], &[1., 2., 3., 4., 5., 6.])?;
            let original = embedding.as_f32()?.as_ptr();
            let mut map = HashMap::from([
                ("model.language_model.embed_tokens.weight".into(), embedding),
                (
                    "model.language_model.norm.weight".into(),
                    Tensor::from_f32(vec![2], &[1., 1.])?,
                ),
            ]);
            for suffix in [
                "patch_embed.proj.weight",
                "patch_embed.proj.bias",
                "pos_embed.weight",
            ] {
                map.insert(
                    format!("model.visual.{suffix}"),
                    Tensor::from_f32(vec![1, 1], &[7.])?,
                );
            }
            for prefix in [
                "merger",
                "deepstack_merger_list.0",
                "deepstack_merger_list.1",
                "deepstack_merger_list.2",
            ] {
                for suffix in [
                    "norm.weight",
                    "norm.bias",
                    "linear_fc1.weight",
                    "linear_fc1.bias",
                    "linear_fc2.weight",
                    "linear_fc2.bias",
                ] {
                    map.insert(
                        format!("model.visual.{prefix}.{suffix}"),
                        Tensor::from_f32(vec![1, 1], &[1.])?,
                    );
                }
            }
            if !tied {
                map.insert(
                    "lm_head.weight".into(),
                    Tensor::from_f32(vec![3, 2], &[6., 5., 4., 3., 2., 1.])?,
                );
            }
            let w = NativeQwenWeights::from_map(cfg, map)?;
            assert_eq!(w.text.token_embedding.as_f32()?.as_ptr(), original);
            assert_eq!(w.vision.pos_embed.as_f32()?, &[7.]);
            assert_eq!(w.lm_head.shape().dims(), &[2, 3]);
            assert_eq!(
                w.lm_head.as_f32()?,
                if tied {
                    &[1., 3., 5., 2., 4., 6.]
                } else {
                    &[6., 4., 2., 5., 3., 1.]
                }
            );
        }
        Ok(())
    }
}
