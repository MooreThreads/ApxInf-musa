//! Source contract for the dual adaLN E4M3 width specializations.
//!
//! The 1536 branch is GR00T N1.7's FP8 hot path: its DiT hidden width is 1536,
//! and each inference executes one dual adaLN per layer per flow step (16
//! layers x 4 timesteps). Removing that branch silently falls back to the
//! generic three-pass kernel; on S5000 it cost 0.9 ms and pushed
//! `fp8/require-graph` from 16.05 ms to 16.98 ms, past the 16.6667 ms (60 Hz)
//! gate. This test keeps the three width branches from being deleted again.

use std::path::Path;

#[test]
fn the_adaptive_dual_adaLN_keeps_its_width_specializations() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("adapters/custom_kernels.mu");
    let source = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()));

    let start = source
        .find("apxinf_musa_adaptive_layer_norm_bf16_e4m3_dual(")
        .expect("the adaptive dual adaLN entry point is missing");
    let end = source[start..]
        .find("\n}\n")
        .map(|offset| start + offset)
        .unwrap_or(source.len());
    let body = &source[start..end];

    for width in ["1024", "1536", "2048"] {
        assert!(
            body.contains(&format!("if (cols == {width})")),
            "the adaptive dual adaLN lost its cols == {width} specialization"
        );
    }
    assert!(
        body.contains("adaptive_layer_norm_bf16_e4m3_dual_block_t_kernel<384, 1>"),
        "the 1536 branch no longer selects the 384-thread, one-chunk block kernel"
    );
}
