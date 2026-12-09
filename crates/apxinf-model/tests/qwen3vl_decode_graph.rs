#![cfg(feature = "musa")]
use apxinf_model::musa_qwen3vl::Qwen3VlMusaExecutor;
use std::path::PathBuf;

#[test]
#[ignore = "requires an M1000 and BF16 checkpoint"]
fn replay_advances_and_reset_does_not_leak() -> apxinf_core::Result<()> {
    let path = PathBuf::from(std::env::var_os("APXINF_QWEN3VL_MODEL_DIR").unwrap());
    let mut model = Qwen3VlMusaExecutor::load(0, &path)?;
    // Same 128 input IDs as the three-length performance baseline.
    let short = std::iter::once(785)
        .chain((0..127).map(|i| 1000 + (i * 37) % 10000))
        .collect::<Vec<u32>>();
    let prompts = [short, vec![32, 785, 13]];
    let mut reference = Vec::new();
    for graph in [false, true] {
        model.set_decode_graph_enabled(graph)?;
        for (case, prompt) in prompts.iter().enumerate() {
            model.reset()?;
            let mut logits = model.prefill_text(prompt)?;
            let mut tokens = Vec::new();
            let mut steps = Vec::new();
            for i in 0..16 {
                let token = model.greedy_token(&logits)?;
                tokens.push(token);
                if i < 15 {
                    let start = std::time::Instant::now();
                    logits = model.decode_one(token)?;
                    model.synchronize()?;
                    steps.push(start.elapsed().as_secs_f64() * 1000.);
                }
            }
            eprintln!("graph={graph} case={case} decode_ms={steps:?}");
            if graph {
                assert_eq!(tokens, reference[case]);
            } else {
                reference.push(tokens);
            }
        }
    }
    assert!(model.decode_graph_replays() >= 28);
    Ok(())
}
