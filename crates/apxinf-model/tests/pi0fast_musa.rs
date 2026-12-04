#![cfg(feature = "musa")]
//! Device tests for the π0-FAST MUSA runtime.
//!
//! These need a M1000 and a pi0-FAST checkpoint. Point `APXINF_PI0FAST_CKPT`
//! at the checkpoint directory (or its `model.safetensors`) and run:
//!
//! ```text
//! APXINF_PI0FAST_CKPT=/ckpt/pi0fast cargo test -p apxinf-model --features musa \
//!     --test pi0fast_musa -- --ignored --nocapture
//! ```
//!
//! What they pin down is the prepared plan: the review of the original port
//! asked for a fixed-shape path that is compared against the eager traversal
//! before anyone times it, and that is exactly `prepared_graph_matches_...`
//! below. `prepared_plan_reads_new_inputs` then checks the other half of the
//! contract -- a plan owns its buffers, so a second request must overwrite
//! them rather than replay the first answer. `matches_the_torch_eager_reference`
//! closes the review's other accuracy question by comparing the port's stream
//! with a PyTorch PaliGemma eager reference recorded by
//! `scripts/pi0fast_torch_reference.py`.

use std::path::PathBuf;

use apxinf_core::{Device, RngKey, Tensor};
use apxinf_model::auto::{AutoModel, LoadOptions, LoadedModel};
use apxinf_model::vla::{
    ExecutionMode, ExecutionPolicy, InitialLatent, Observation, PreparationStatus, VlaContract,
    VlaMetadata, VlaRequest, VlaRuntime, VisionObservation,
};

fn load() -> Box<dyn VlaRuntime> {
    let path = PathBuf::from(
        std::env::var("APXINF_PI0FAST_CKPT")
            .expect("set APXINF_PI0FAST_CKPT to a π0-FAST checkpoint"),
    );
    // The checkpoint's `config.json` says `"type": "pi0_fast"`, not
    // `model_type`, so the auto loader needs the registry name the same way the
    // Python `ModelRunner` gets it from its caller.
    let options = LoadOptions {
        model_name: Some("pi0_fast-cuda".into()),
        ..LoadOptions::default()
    };
    let loaded = AutoModel::load_model(Device::Musa(0), &path, &options)
        .expect("load π0-FAST on MUSA");
    match loaded {
        LoadedModel::Vla(runtime) => runtime,
        _ => panic!("the checkpoint did not load as a VLA runtime"),
    }
}

fn request(observation: &Observation) -> VlaRequest<'_> {
    VlaRequest {
        observation,
        initial_latent: InitialLatent::Generate {
            rng: RngKey::new(7, 0, 0),
        },
        metadata: VlaMetadata::default(),
    }
}

/// A deterministic observation in the contract's own geometry.
fn rgb_observation(contract: &VlaContract, nonzero: bool) -> Observation {
    let bytes = contract.num_views * 3 * contract.image_size * contract.image_size;
    let pixels: Vec<u8> = (0..bytes)
        .map(|index| {
            let value = ((index * 37 + (index >> 5) * 11) % 256) as u8;
            if nonzero {
                value
            } else {
                0
            }
        })
        .collect();
    Observation {
        vision: VisionObservation::RgbU8 {
            bytes: pixels,
            layout: apxinf_model::vla::ImageLayout::Nhwc,
        },
        // The checkpoint's own prompt fixed by the policy layer; a constant
        // prefix is enough to keep the shape and the decode path identical.
        token_ids: vec![2, 3, 4, 5],
        state: None,
        action_mask: None,
    }
}

fn ids(tensor: &Tensor) -> Vec<u32> {
    tensor
        .to_f32_vec()
        .expect("token tensor is host f32")
        .into_iter()
        .map(|value| value as u32)
        .collect()
}

/// The observation the PyTorch reference was recorded on: the deterministic
/// pattern above plus the reference's "smoke" prompt, a run of newline tokens
/// that decodes a varied stream instead of the constant `1`s a four-token
/// prompt produces.
fn reference_observation(contract: &VlaContract) -> Observation {
    let mut observation = rgb_observation(contract, true);
    observation.token_ids = std::iter::once(2)
        .chain(std::iter::repeat(235248).take(38))
        .chain(std::iter::once(2))
        .collect();
    observation
}

/// Tokens the PyTorch-eager PaliGemma reference decodes for
/// [`reference_observation`]:
///
/// ```text
/// python scripts/pi0fast_torch_reference.py --checkpoint <ckpt> \
///   --steps 32 --image pattern --prompt smoke --attn eager
/// ```
///
/// The reference is `transformers`' PaliGemma with the SigLIP patch projection
/// at FP32 and the tower, projector and Gemma stack at the checkpoint's BF16.
/// It runs the same two-view prefix, pruned action-token window and greedy
/// loop, and resolves BF16 ties on the higher column index, the port's argmax
/// rule. With the `smoke` prompt the stream opens with eight action tokens and
/// then settles on pad, which is where the port lands too.
const REFERENCE_TOKENS: [u32; 32] = [
    255020, 255551, 255689, 255560, 255682, 255374, 255077, 255467, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
];

#[test]
#[ignore = "needs a MUSA device and APXINF_PI0FAST_CKPT"]
fn matches_the_torch_eager_reference_token_for_token() {
    let runtime = load();
    let contract = runtime.contract();
    let observation = reference_observation(&contract);
    let decoded = ids(
        &runtime
            .infer_action_tokens(&request(&observation), Some(u32::MAX))
            .expect("π0-FAST inference"),
    );
    assert_eq!(decoded.len(), contract.action_shape[1]);
    let window = REFERENCE_TOKENS.len();
    assert_eq!(
        &decoded[..window],
        REFERENCE_TOKENS.as_slice(),
        "the port must decode the PyTorch-eager reference's stream"
    );
    println!("reference tokens: {:?}", &decoded[..window]);
}

#[test]
#[ignore = "needs a MUSA device and APXINF_PI0FAST_CKPT"]
fn prepared_graph_matches_the_eager_path_token_for_token() {
    let runtime = load();
    let contract = runtime.contract();
    // The reference prompt: a four-token prompt decodes a run of pad ids whose
    // near-tied logits are no basis for an exact comparison.
    let observation = reference_observation(&contract);
    let spec = observation.inference_spec();

    // The reference is an explicitly eager plan: the implicit plan the public
    // entry point builds is the path under test, not the reference.
    let eager_plan = runtime
        .prepare_with_policy(&spec, ExecutionPolicy::Eager)
        .expect("π0-FAST eager plan");
    assert!(
        matches!(
            eager_plan.status(),
            PreparationStatus::Ready {
                mode: ExecutionMode::Eager,
                ..
            }
        ),
        "ExecutionPolicy::Eager must produce an eager plan, got {:?}",
        eager_plan.status()
    );
    let eager_ids = ids(
        &eager_plan
            .run(&request(&observation))
            .expect("eager π0-FAST inference")
            .tensor(),
    );
    assert_eq!(eager_ids.len(), contract.action_shape[1]);
    assert_eq!(
        &eager_ids[..REFERENCE_TOKENS.len()],
        REFERENCE_TOKENS.as_slice(),
        "the eager plan must decode the PyTorch-eager reference's stream"
    );

    let plan = runtime
        .prepare_with_policy(&spec, ExecutionPolicy::RequireGraph)
        .expect("π0-FAST graph capture");
    assert_eq!(plan.spec(), &spec);
    assert!(
        matches!(
            plan.status(),
            PreparationStatus::Ready {
                mode: ExecutionMode::Graph,
                ..
            }
        ),
        "RequireGraph must produce a captured plan, got {:?}",
        plan.status()
    );

    let prepared = plan
        .run(&request(&observation))
        .expect("prepared π0-FAST inference");
    assert_eq!(
        ids(&prepared.tensor()),
        eager_ids,
        "the captured traversal must reproduce the eager tokens exactly"
    );
    println!("prepared graph tokens: {:?}", &eager_ids[..eager_ids.len().min(8)]);
}

#[test]
#[ignore = "needs a MUSA device and APXINF_PI0FAST_CKPT"]
fn prepared_plan_reads_new_inputs_and_is_repeatable() {
    let runtime = load();
    let contract = runtime.contract();
    let first_observation = rgb_observation(&contract, true);
    let second_observation = rgb_observation(&contract, false);
    assert_eq!(
        first_observation.inference_spec(),
        second_observation.inference_spec()
    );

    let plan = runtime
        .prepare_with_policy(&first_observation.inference_spec(), ExecutionPolicy::PreferGraph)
        .expect("π0-FAST prepared plan");

    let first = ids(
        &plan
            .run(&request(&first_observation))
            .expect("prepared run")
            .into_tensor(),
    );
    let second = ids(
        &plan
            .run(&request(&second_observation))
            .expect("prepared run")
            .into_tensor(),
    );
    assert_ne!(
        first, second,
        "a captured plan must read the new image bytes, not replay the first answer"
    );
    let repeat = ids(
        &plan
            .run(&request(&first_observation))
            .expect("prepared run")
            .into_tensor(),
    );
    assert_eq!(
        repeat, first,
        "replaying the same observation must be deterministic"
    );
}

#[test]
#[ignore = "needs a MUSA device and APXINF_PI0FAST_CKPT"]
fn stop_token_ends_the_replayed_decode_early() {
    let runtime = load();
    let contract = runtime.contract();
    let observation = reference_observation(&contract);
    let full = ids(
        &runtime
            .infer_action_tokens(&request(&observation), Some(u32::MAX))
            .expect("π0-FAST inference"),
    );
    assert_eq!(full.len(), contract.action_shape[1]);
    // The no-stop entry point shares the plan and must decode the same stream.
    assert_eq!(
        ids(
            &runtime
                .infer(&request(&observation))
                .expect("π0-FAST inference")
                .tensor(),
        ),
        full
    );
    // Both plans reach this through the same implicit graph plan, stop token or
    // not: one recorded step, replayed until the host reads the terminator.
    let run = |stop| {
        ids(
            &runtime
                .infer_action_tokens(&request(&observation), Some(stop))
                .expect("π0-FAST inference with a stop token"),
        )
    };
    // First id: the prefix's own sample, before any step is replayed.
    assert_eq!(run(full[0]), vec![full[0]]);
    // Mid-stream: several replays, then the stream stops on the id.
    assert_eq!(run(full[7]), full[..8].to_vec());
}
