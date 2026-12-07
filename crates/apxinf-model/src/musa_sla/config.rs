use std::path::Path;

use apxinf_core::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemmaVariantConfig {
    pub width: usize,
    pub depth: usize,
    pub mlp_dim: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
}

impl GemmaVariantConfig {
    pub const GEMMA_2B: Self = Self {
        width: 2048,
        depth: 18,
        mlp_dim: 16_384,
        num_heads: 8,
        num_kv_heads: 1,
        head_dim: 256,
    };

    pub const GEMMA_300M: Self = Self {
        width: 1024,
        depth: 18,
        mlp_dim: 4096,
        num_heads: 8,
        num_kv_heads: 1,
        head_dim: 256,
    };
}

#[derive(Clone, Debug, PartialEq)]
pub struct SlaConfig {
    pub action_dim: usize,
    pub action_horizon: usize,
    pub max_token_len: usize,
    pub num_flow_steps: usize,
    pub flow_start_time: f32,
    pub num_views: usize,
    pub image_size: usize,
    pub patch_size: usize,
    pub vision_width: usize,
    pub vision_depth: usize,
    pub vision_mlp_dim: usize,
    pub vision_heads: usize,
    pub vision_head_dim: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub layer_norm_eps: f32,
    pub rope_theta: f32,
    pub time_min_period: f32,
    pub time_max_period: f32,
    pub discrete_state_input: bool,
    pub language: GemmaVariantConfig,
    pub action_expert: GemmaVariantConfig,
}

impl Default for SlaConfig {
    fn default() -> Self {
        Self {
            action_dim: 32,
            action_horizon: 50,
            max_token_len: 200,
            num_flow_steps: 10,
            flow_start_time: 1.0,
            num_views: 3,
            image_size: 224,
            patch_size: 14,
            vision_width: 1152,
            vision_depth: 27,
            vision_mlp_dim: 4304,
            vision_heads: 16,
            vision_head_dim: 72,
            vocab_size: 257_152,
            rms_norm_eps: 1e-6,
            layer_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            time_min_period: 4e-3,
            time_max_period: 4.0,
            discrete_state_input: true,
            language: GemmaVariantConfig::GEMMA_2B,
            action_expert: GemmaVariantConfig::GEMMA_300M,
        }
    }
}

impl SlaConfig {
    /// The two-view capture shape the device tests drive.
    #[cfg(test)]
    pub(crate) fn two_view_config() -> Self {
        Self {
            num_views: 2,
            action_horizon: 10,
            num_flow_steps: 10,
            ..Self::default()
        }
    }

    /// The three-view capture shape the device tests drive.
    #[cfg(test)]
    pub(crate) fn three_view_config() -> Self {
        Self {
            num_views: 3,
            action_horizon: 10,
            num_flow_steps: 10,
            ..Self::default()
        }
    }

    pub fn from_json_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| Error::Other(format!("read {}: {e}", path.display())))?;
        Self::from_json_str(&raw)
    }

    /// Parse the converted standard SLA checkpoint configuration.
    /// Architecture constants deliberately retain the validated SLA values
    /// when older checkpoints omit them.
    pub fn from_json_str(raw: &str) -> Result<Self> {
        let v: serde_json::Value =
            serde_json::from_str(raw).map_err(|e| Error::Other(format!("sla config json: {e}")))?;
        let mut cfg = Self::default();
        if v.get("model_type").and_then(|v| v.as_str()) != Some("sla") {
            return Err(Error::Other("SLA requires model_type=sla".into()));
        }
        if v.get("extra_frames_first").and_then(|v| v.as_bool()) == Some(true) {
            return Err(Error::Other(
                "SLA Memory checkpoints are unsupported".into(),
            ));
        }
        for (key, expected) in [
            ("paligemma_variant", "gemma_2b"),
            ("action_expert_variant", "gemma_300m"),
        ] {
            if let Some(value) = v.get(key) {
                if value.as_str() != Some(expected) {
                    return Err(Error::Other(format!("SLA requires {key}={expected}")));
                }
            }
        }
        if v.get("pi05")
            .is_some_and(|value| value.as_bool() != Some(true))
        {
            return Err(Error::Other(
                "SLA requires pi05=true adaptive action conditioning".into(),
            ));
        }

        cfg.action_dim = usize_field(&v, &["max_action_dim", "action_dim"], cfg.action_dim);
        cfg.action_horizon = usize_field(&v, &["chunk_size", "action_horizon"], cfg.action_horizon);
        cfg.max_token_len = usize_field(
            &v,
            &["tokenizer_max_length", "max_token_len"],
            cfg.max_token_len,
        );
        cfg.num_flow_steps = usize_field(
            &v,
            &["num_inference_steps", "num_flow_steps"],
            cfg.num_flow_steps,
        );
        cfg.flow_start_time = f32_field(&v, "flow_start_time", cfg.flow_start_time);
        cfg.num_views = resolve_num_views(&v, cfg.num_views);
        cfg.discrete_state_input = v
            .get("discrete_state_input")
            .and_then(|x| x.as_bool())
            .unwrap_or(cfg.discrete_state_input);
        cfg.time_min_period = f32_field(&v, "min_period", cfg.time_min_period);
        cfg.time_max_period = f32_field(&v, "max_period", cfg.time_max_period);

        if let Some(resolution) = v.get("image_resolution") {
            if resolution != &serde_json::json!([224, 224]) {
                return Err(Error::Other(
                    "SLA requires image_resolution=[224,224]".into(),
                ));
            }
        }

        cfg.validate()?;
        Ok(cfg)
    }

    pub fn patches_per_view(&self) -> usize {
        let side = self.image_size / self.patch_size;
        side * side
    }

    pub fn max_prefix_len(&self) -> usize {
        self.num_views * self.patches_per_view() + self.max_token_len
    }

    /// Arena bytes for one allocation-free full inference capture, before the
    /// BF16 factor.
    ///
    /// The current graph intentionally gives every intermediate a stable
    /// address. A later liveness planner can reuse slots and reduce this
    /// reservation without changing the captured execution contract.
    fn graph_workspace_bytes(&self, token_count: usize) -> Result<usize> {
        if token_count == 0 || token_count > self.max_token_len {
            return Err(Error::Other(format!(
                "sla token count must be in 1..={}, got {token_count}",
                self.max_token_len
            )));
        }
        const ALIGNMENT: u128 = 256;
        const SAFETY_MARGIN: u128 = 1024 * 1024;
        let mut total = 0u128;
        let mut allocate = |bytes: usize| {
            total = (total + ALIGNMENT - 1) & !(ALIGNMENT - 1);
            total += bytes as u128;
        };

        let patches = self.num_views * self.patches_per_view();
        let patch_width = 3 * self.patch_size * self.patch_size;
        let vision = self.vision_width;
        allocate(patches * patch_width * 2);
        allocate(patches * vision * 2);
        allocate(patches * vision * 2);
        for _ in 0..self.vision_depth {
            allocate(patches * vision);
            allocate(patches * 3 * vision * 2);
            for _ in 0..3 {
                allocate(patches * vision * 2);
            }
            allocate(patches * vision * 2);
            allocate(patches * vision);
            allocate(patches * vision * 2);
            allocate(patches * vision * 2);
            allocate(patches * vision * 2);
            allocate(patches * vision * 2);
            allocate(patches * vision);
            allocate(patches * self.vision_mlp_dim * 2);
            allocate(patches * self.vision_mlp_dim * 2);
            allocate(patches * self.vision_mlp_dim);
            allocate(patches * vision * 2);
            allocate(patches * vision * 2);
        }
        allocate(patches * vision);
        allocate(patches * vision * 2);
        allocate(patches * self.language.width * 2);
        allocate(patches * self.language.width * 2);

        allocate(token_count * self.language.width * 2);
        let prefix = patches + token_count;
        allocate(prefix * self.language.width * 2);
        let language_q = self.language.num_heads * self.language.head_dim;
        let language_kv = self.language.num_kv_heads * self.language.head_dim;
        let language_qkv = language_q + 2 * language_kv;
        for layer_index in 0..self.language.depth {
            allocate(prefix * self.language.width);
            allocate(prefix * language_qkv * 2);
            allocate(prefix * language_q * 2);
            allocate(prefix * language_kv * 2);
            allocate(prefix * language_kv * 2);
            allocate(prefix * self.language.width * 2);
            if layer_index + 1 < self.language.depth {
                allocate(prefix * language_q * 2);
                allocate(prefix * self.language.num_heads * std::mem::size_of::<f32>());
                allocate(prefix * language_q);
                allocate(prefix * self.language.width * 2);
                allocate(prefix * self.language.width * 2);
                allocate(prefix * self.language.width * 2);
                allocate(prefix * self.language.width);
                allocate(prefix * 2 * self.language.mlp_dim * 2);
                allocate(prefix * self.language.mlp_dim);
                allocate(prefix * self.language.width * 2);
                allocate(prefix * self.language.width * 2);
            }
            allocate((prefix + self.action_horizon) * language_kv * 2);
            allocate((prefix + self.action_horizon) * language_kv * 2);
        }

        let horizon = self.action_horizon;
        let action = self.action_expert.width;
        let action_q = self.action_expert.num_heads * self.action_expert.head_dim;
        let action_kv = self.action_expert.num_kv_heads * self.action_expert.head_dim;
        let action_qkv = action_q + 2 * action_kv;
        for _ in 0..self.num_flow_steps {
            allocate(horizon * self.action_dim);
            allocate(horizon * action * 2);
            allocate(horizon * action * 2);
            allocate(horizon * action * 2);
            for _ in 0..self.action_expert.depth {
                allocate(horizon * action);
                allocate(horizon * action_qkv * 2);
                allocate(horizon * action_q * 2);
                allocate(horizon * action_q * 2);
                allocate(horizon * action_q);
                allocate(horizon * action * 2);
                allocate(horizon * action * 2);
                allocate(horizon * action * 2);
                allocate(horizon * action * 2);
                allocate(horizon * action);
                allocate(horizon * 2 * self.action_expert.mlp_dim * 2);
                allocate(horizon * self.action_expert.mlp_dim);
                allocate(horizon * action * 2);
                allocate(horizon * action * 2);
            }
            allocate(horizon * action);
            allocate(horizon * self.action_dim * 2);
            allocate(horizon * self.action_dim * 2);
            allocate(horizon * self.action_dim * 2);
        }

        total += SAFETY_MARGIN;
        usize::try_from(total)
            .map_err(|_| Error::Other("sla graph workspace exceeds address space".into()))
    }

    /// Conservative arena reservation for the native-BF16 graph.
    ///
    /// Every intermediate is two bytes wide; the schedule's bound is doubled
    /// once here, so the shape calculation stays in one place.
    pub fn graph_workspace_bytes_bf16(&self, token_count: usize) -> Result<usize> {
        self.graph_workspace_bytes(token_count)?
            .checked_mul(2)
            .ok_or_else(|| Error::Other("sla BF16 workspace exceeds address space".into()))
    }

    pub fn validate(&self) -> Result<()> {
        if !self.time_min_period.is_finite()
            || !self.time_max_period.is_finite()
            || self.time_min_period <= 0.0
            || self.time_max_period < self.time_min_period
        {
            return Err(Error::Other(
                "SLA timestep periods must be finite, positive and ordered".into(),
            ));
        }
        if self.patch_size != 14 || self.image_size != 224 || self.action_dim != 32 {
            return Err(Error::Other(
                "SLA requires 224x224 images, patch size 14 and action_dim=32".into(),
            ));
        }
        if !(1..=3).contains(&self.num_views) || self.max_token_len == 0 || self.max_token_len > 200
        {
            return Err(Error::Other(
                "SLA requires 1..=3 views and 1..=200 text tokens".into(),
            ));
        }
        if !self.discrete_state_input {
            return Err(Error::Other("SLA requires discrete state input".into()));
        }
        if self.image_size % self.patch_size != 0 {
            return Err(Error::Other(format!(
                "sla image size {} is not divisible by patch size {}",
                self.image_size, self.patch_size
            )));
        }
        if self.action_horizon == 0 || self.action_horizon > 50 {
            return Err(Error::Other(format!(
                "sla action_horizon must be in 1..=50, got {}",
                self.action_horizon
            )));
        }
        if self.num_flow_steps == 0 {
            return Err(Error::Other("sla num_flow_steps must be non-zero".into()));
        }
        if !(self.flow_start_time.is_finite()
            && self.flow_start_time > 0.0
            && self.flow_start_time <= 1.0)
        {
            return Err(Error::Other(format!(
                "sla flow_start_time must be in (0, 1], got {}",
                self.flow_start_time
            )));
        }
        if self.language.depth != self.action_expert.depth
            || self.language.num_heads != self.action_expert.num_heads
            || self.language.num_kv_heads != self.action_expert.num_kv_heads
            || self.language.head_dim != self.action_expert.head_dim
        {
            return Err(Error::Other(
                "sla language and action experts must share depth/head geometry".into(),
            ));
        }
        Ok(())
    }
}

fn usize_field(v: &serde_json::Value, names: &[&str], default: usize) -> usize {
    names
        .iter()
        .find_map(|name| v.get(*name).and_then(|x| x.as_u64()))
        .map(|x| x as usize)
        .unwrap_or(default)
}

/// Resolve the number of real camera views the checkpoint expects.
///
/// Precedence: an explicit `num_views` override wins (back-compat and bench
/// overrides); otherwise the count of `VISUAL` entries in LeRobot
/// `input_features` is used. `empty_cameras` is deliberately ignored — absent
/// cameras are never sent to the runtime, so it only ever sees real views. That
/// is numerically equivalent to openpi padding + masking a trailing empty
/// camera (a masked trailing view contributes nothing and occupies no RoPE
/// position), while avoiding the wasted compute and the unmasked-padding bug.
fn resolve_num_views(v: &serde_json::Value, default: usize) -> usize {
    if let Some(explicit) = v.get("num_views").and_then(|x| x.as_u64()) {
        return explicit as usize;
    }
    if let Some(features) = v.get("input_features").and_then(|x| x.as_object()) {
        let visual = features
            .values()
            .filter(|f| f.get("type").and_then(|t| t.as_str()) == Some("VISUAL"))
            .count();
        if visual > 0 {
            return visual;
        }
    }
    default
}

fn f32_field(v: &serde_json::Value, name: &str, default: f32) -> f32 {
    v.get(name)
        .and_then(|x| x.as_f64())
        .map(|x| x as f32)
        .unwrap_or(default)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_base_configuration_and_unsupported_architectures() {
        let config = SlaConfig::from_json_str(r#"{"model_type":"sla","pi05":true}"#).unwrap();
        assert_eq!(config.action_horizon, 50);
        assert_eq!(config.num_views, 3);
        for extra in [
            r#""extra_frames_first":true"#,
            r#""pi05":false"#,
            r#""paligemma_variant":"gemma_7b""#,
            r#""action_expert_variant":"gemma_2b""#,
            r#""image_resolution":[224,256]"#,
            r#""min_period":0"#,
            r#""action_dim":16"#,
        ] {
            assert!(
                SlaConfig::from_json_str(&format!(r#"{{"model_type":"sla",{extra}}}"#)).is_err(),
                "{extra}"
            );
        }
    }
}
