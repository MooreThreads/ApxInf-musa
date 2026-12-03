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
//! them rather than replay the first answer.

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

#[test]
#[ignore = "needs a MUSA device and APXINF_PI0FAST_CKPT"]
fn prepared_graph_matches_the_eager_path_token_for_token() {
    let runtime = load();
    let contract = runtime.contract();
    let observation = rgb_observation(&contract, true);
    let spec = observation.inference_spec();

    // A stop id that never occurs keeps the eager label but runs every step.
    let eager = runtime
        .infer_action_tokens(&request(&observation), Some(u32::MAX))
        .expect("eager π0-FAST inference");
    let eager_ids = ids(&eager);
    assert_eq!(eager_ids.len(), contract.action_shape[1]);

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
fn eager_stop_token_truncates_the_decoded_stream() {
    let runtime = load();
    let contract = runtime.contract();
    let observation = rgb_observation(&contract, true);
    let full = ids(
        &runtime
            .infer_action_tokens(&request(&observation), Some(u32::MAX))
            .expect("eager π0-FAST inference"),
    );
    let stop = full[0];
    let truncated = ids(
        &runtime
            .infer_action_tokens(&request(&observation), Some(stop))
            .expect("eager π0-FAST inference with a stop token"),
    );
    assert_eq!(truncated, vec![stop]);
}
