use std::ffi::OsString;

use apxinf_core::{Error, Result};
use super::FastWamMode;

macro_rules! optimization_flags {
    ($($name:ident),+ $(,)?) => {
        #[derive(Debug, Default)]
        pub(super) struct Optimizations { $(pub $name: bool),+ }

        impl Optimizations {
            pub(super) fn values(&self) -> std::collections::BTreeMap<&'static str, bool> {
                [$( (stringify!($name), self.$name) ),+].into()
            }
        }
    };
}

optimization_flags! {
    rms_rope, action_layer_mod, join_heads, gate_residual, action_cross_kv_cache,
    action_packed_qkv_post, action_context_cache, action_fixed_video_kv, video_single_time_row,
    cross_output_residual, video_packed_qkv_last_layer_kv_only, video_cross_kv, dit_flash, video_cross_kv_cache,
    first_frame_self_kv,
}

impl Optimizations {
    pub(super) fn from_env(mode: FastWamMode) -> Result<Self> {
        Self::read(mode, |name| std::env::var_os(name))
    }

    fn read(mode: FastWamMode, get: impl Fn(&str) -> Option<OsString>) -> Result<Self> {
        for old in ["APXINF_FASTWAM_ACTION_PACKED_QKV", "APXINF_FASTWAM_ACTION_QKV_POST"] {
            if get(old).is_some() {
                return Err(Error::Other(format!("unset {old}; use APXINF_FASTWAM_ACTION_PACKED_QKV_POST instead")));
            }
        }
        for old in ["APXINF_FASTWAM_FUSION_STAGE", "APXINF_FASTWAM_OPT_STAGE"] {
            if get(old).is_some() {
                return Err(Error::Other(format!("{old} was removed; unset it and use the individual switches in scripts/fastwam/README.md")));
            }
        }
        let flag = |name: &str, default: bool| match get(name) {
            None => Ok(default),
            Some(value) if value == "0" => Ok(false),
            Some(value) if value == "1" => Ok(true),
            _ => Err(Error::Other(format!("{name} expects 0 or 1"))),
        };
        let flags = Self {
            rms_rope: flag("APXINF_FASTWAM_RMS_ROPE", mode == FastWamMode::Fast)?,
            action_layer_mod: flag("APXINF_FASTWAM_ACTION_LAYER_MOD", false)?,
            join_heads: flag("APXINF_FASTWAM_JOIN_HEADS", false)?,
            gate_residual: flag("APXINF_FASTWAM_GATE_RESIDUAL", false)?,
            action_cross_kv_cache: flag("APXINF_FASTWAM_ACTION_CROSS_KV_CACHE", false)?,
            action_packed_qkv_post: flag("APXINF_FASTWAM_ACTION_PACKED_QKV_POST", false)?,
            action_context_cache: flag("APXINF_FASTWAM_ACTION_CONTEXT_CACHE", false)?,
            action_fixed_video_kv: mode != FastWamMode::Joint && flag("APXINF_FASTWAM_ACTION_FIXED_VIDEO_KV", false)?,
            video_single_time_row: mode != FastWamMode::Joint && flag("APXINF_FASTWAM_VIDEO_SINGLE_TIME_ROW", false)?,
            cross_output_residual: flag("APXINF_FASTWAM_CROSS_OUTPUT_RESIDUAL", false)?,
            video_packed_qkv_last_layer_kv_only: flag(
                "APXINF_FASTWAM_VIDEO_PACKED_QKV_LAST_LAYER_KV_ONLY", false
            )?,
            video_cross_kv: flag("APXINF_FASTWAM_VIDEO_CROSS_KV", false)?,
            video_cross_kv_cache: mode != FastWamMode::Fast && flag("APXINF_FASTWAM_VIDEO_CROSS_KV_CACHE", false)?,
            first_frame_self_kv: mode != FastWamMode::Fast && flag("APXINF_FASTWAM_FIRST_FRAME_SELF_KV", false)?,
            dit_flash: flag("APXINF_FASTWAM_DIT_FLASH", mode == FastWamMode::Fast)?,
        };
        if flags.action_fixed_video_kv && !flags.action_packed_qkv_post {
            return Err(Error::Other("ACTION_FIXED_VIDEO_KV requires ACTION_PACKED_QKV_POST=1".into()));
        }
        if flags.first_frame_self_kv && !flags.video_packed_qkv_last_layer_kv_only {
            return Err(Error::Other("FIRST_FRAME_SELF_KV requires VIDEO_PACKED_QKV_LAST_LAYER_KV_ONLY=1".into()));
        }
        Ok(flags)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_switches_and_constraints() {
        let names = [
            "RMS_ROPE",
            "ACTION_LAYER_MOD",
            "JOIN_HEADS",
            "GATE_RESIDUAL",
            "ACTION_CROSS_KV_CACHE",
            "ACTION_PACKED_QKV_POST",
            "ACTION_CONTEXT_CACHE",
            "ACTION_FIXED_VIDEO_KV",
            "VIDEO_SINGLE_TIME_ROW",
            "CROSS_OUTPUT_RESIDUAL",
            "VIDEO_PACKED_QKV_LAST_LAYER_KV_ONLY",
            "VIDEO_CROSS_KV",
        ];
        let bits = |flags: Optimizations| {
            [
                flags.rms_rope,
                flags.action_layer_mod,
                flags.join_heads,
                flags.gate_residual,
                flags.action_cross_kv_cache,
                flags.action_packed_qkv_post,
                flags.action_context_cache,
                flags.action_fixed_video_kv,
                flags.video_single_time_row,
                flags.cross_output_residual,
                flags.video_packed_qkv_last_layer_kv_only,
                flags.video_cross_kv,
            ]
        };
        let defaults = Optimizations::read(FastWamMode::Fast, |_| None).unwrap();
        assert!(defaults.dit_flash);
        assert_eq!(bits(defaults), std::array::from_fn(|index| index == 0));
        for mask in 0..(1 << names.len()) {
            let expected = std::array::from_fn(|index| mask & (1 << index) != 0);
            let result = Optimizations::read(FastWamMode::Fast, |name| {
                let suffix = name.strip_prefix("APXINF_FASTWAM_")?;
                let index = names.iter().position(|&item| item == suffix)?;
                Some(if expected[index] { "1" } else { "0" }.into())
            });
            if expected[7] && !expected[5] {
                assert!(result.is_err());
            } else {
                assert_eq!(bits(result.unwrap()), expected);
            }
        }
        for mode in [FastWamMode::Idm, FastWamMode::Joint] {
            let defaults = Optimizations::read(mode, |_| None).unwrap();
            assert!(!defaults.dit_flash);
            assert_eq!(bits(defaults), [false; 12]);
            let expected = std::array::from_fn(|i| mode != FastWamMode::Joint || !matches!(names[i], "ACTION_FIXED_VIDEO_KV" | "VIDEO_SINGLE_TIME_ROW"));
            let enabled = Optimizations::read(mode, |key| key.strip_prefix("APXINF_FASTWAM_").filter(|name|
                names.contains(name) || matches!(*name, "DIT_FLASH" | "VIDEO_CROSS_KV_CACHE" | "FIRST_FRAME_SELF_KV")).map(|_| "1".into())).unwrap();
            assert!(enabled.dit_flash && enabled.video_cross_kv_cache && enabled.first_frame_self_kv);
            assert_eq!(bits(enabled), expected);
            assert!(Optimizations::read(mode, |key| (key == "APXINF_FASTWAM_FIRST_FRAME_SELF_KV").then(|| "1".into())).is_err());
        }
        for (name, value) in [
            ("APXINF_FASTWAM_GATE_RESIDUAL", "2"),
            ("APXINF_FASTWAM_OPT_STAGE", "0"),
            ("APXINF_FASTWAM_ACTION_PACKED_QKV", "1"),
            ("APXINF_FASTWAM_ACTION_QKV_POST", "0"),
        ] {
            assert!(
                Optimizations::read(FastWamMode::Fast, |key| (key == name).then(|| value.into()))
                .is_err()
            );
        }
    }
}
