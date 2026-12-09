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
//! What they pin down is the eager traversal, which is the only decode path
//! this port has: `matches_the_torch_eager_reference` compares its stream with a
//! PyTorch PaliGemma eager reference recorded by
//! `scripts/pi0fast_torch_reference.py`, `eager_run_reads_new_inputs` checks
//! that a second request's pixels replace the first answer,
//! `stop_token_ends_the_decode_early` pins the terminator behaviour on the
//! synthetic frame, and
//! `terminator_ends_the_stream_at_the_reference_step_and_a_limit_shortens_it`
//! compares the early stop and the `max_new_tokens` budget with a reference
//! whose stream reaches the FAST terminator on a real LIBERO frame.
//!
//! Every test takes [`serial`] before loading, because two live copies of the
//! checkpoint exceed this machine's memory and the default parallel test runner
//! would otherwise be OOM-killed.

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

use apxinf_core::{Device, RngKey, Tensor};
use apxinf_model::auto::{AutoModel, LoadOptions, LoadedModel};
use apxinf_model::vla::{
    InitialLatent, Observation, VlaContract, VlaMetadata, VlaRequest, VlaRuntime,
    VisionObservation,
};

/// Serialise the device tests: each one loads the full checkpoint, and the
/// allocator keeps it alive for the whole test.
fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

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

/// The PyTorch-eager PaliGemma reference's stream for [`reference_observation`],
/// recorded whole:
///
/// ```text
/// python scripts/pi0fast_torch_reference.py --checkpoint <ckpt> \
///   --steps 256 --image pattern --prompt smoke --attn eager --decode recompute
/// ```
///
/// The fixture also records the checkpoint's SHA-256 and that command.
///
/// The reference is `transformers`' PaliGemma with the SigLIP patch projection
/// at FP32 from the checkpoint's own tensors and the tower, projector and Gemma
/// stack at the checkpoint's BF16. It runs the same two-view prefix, pruned
/// action-token window and greedy loop, with the upstream `torch.argmax` rule
/// (the first maximum wins a tie). The port keeps the higher index, as the CUDA
/// kernel does; within the pinned prefix the stream ties once and both rules
/// land on the same id, so that prefix compares exactly. The streams fork later,
/// at step 146 — see `matches_the_torch_eager_reference_token_for_token`.
const REFERENCE: &str = include_str!("fixtures/pi0fast_reference_smoke.json");

fn reference_tokens() -> Vec<u32> {
    let document: serde_json::Value =
        serde_json::from_str(REFERENCE).expect("the reference fixture is JSON");
    document["tokens"]
        .as_array()
        .expect("the reference fixture carries a token array")
        .iter()
        .map(|token| token.as_u64().expect("token ids are integers") as u32)
        .collect()
}

#[test]
#[ignore = "needs a MUSA device and APXINF_PI0FAST_CKPT"]
fn matches_the_torch_eager_reference_token_for_token() {
    let _serial = serial();
    // The two sides agree id for id over the first 146 steps of this frame and
    // then fork. Step 146 is numerically undecidable in BF16, not a port bug:
    // the same `transformers` model with a KV cache instead of a prefix
    // recompute (`--decode cache`) also leaves this stream at exactly step 146,
    // and at that step the three orders pick three ids from one top-3 cluster
    // (255693 recompute, 255692 cache, pad port) within 0.19; the cache's own
    // top two are exactly tied there. The pinned
    // length stops well before that fork; the checked-in fixture still carries
    // the whole budget, and the compare script prints where the fork lands.
    const COMPARED_TOKENS: usize = 128;
    let runtime = load();
    let contract = runtime.contract();
    let observation = reference_observation(&contract);
    let reference = reference_tokens();
    assert_eq!(
        reference.len(),
        contract.action_shape[1],
        "the reference must cover the whole action budget"
    );
    let decoded = ids(
        &runtime
            .infer_action_tokens(&request(&observation), Some(u32::MAX))
            .expect("π0-FAST inference"),
    );
    assert_eq!(decoded.len(), contract.action_shape[1]);
    assert_eq!(
        &decoded[..COMPARED_TOKENS],
        &reference[..COMPARED_TOKENS],
        "the port must decode the PyTorch-eager reference's stream"
    );
    println!("reference tokens: {:?}", &decoded[..12]);
}

#[test]
#[ignore = "needs a MUSA device and APXINF_PI0FAST_CKPT"]
fn eager_run_reads_new_inputs_and_is_repeatable() {
    let _serial = serial();
    let runtime = load();
    let contract = runtime.contract();
    let first_observation = rgb_observation(&contract, true);
    let second_observation = rgb_observation(&contract, false);
    assert_eq!(
        first_observation.inference_spec(),
        second_observation.inference_spec()
    );

    let run = |observation: &Observation| {
        ids(
            &runtime
                .infer_action_tokens(&request(observation), Some(u32::MAX))
                .expect("π0-FAST inference"),
        )
    };
    let first = run(&first_observation);
    let second = run(&second_observation);
    assert_ne!(
        first, second,
        "a run must read the new image bytes, not replay the first answer"
    );
    let repeat = run(&first_observation);
    assert_eq!(
        repeat, first,
        "running the same observation must be deterministic"
    );
}

#[test]
#[ignore = "needs a MUSA device and APXINF_PI0FAST_CKPT"]
fn stop_token_ends_the_decode_early() {
    let _serial = serial();
    let runtime = load();
    let contract = runtime.contract();
    let observation = reference_observation(&contract);
    let full = ids(
        &runtime
            .infer_action_tokens(&request(&observation), Some(u32::MAX))
            .expect("π0-FAST inference"),
    );
    assert_eq!(full.len(), contract.action_shape[1]);
    // The no-stop entry point must decode the same stream.
    assert_eq!(
        ids(
            &runtime
                .infer(&request(&observation))
                .expect("π0-FAST inference")
                .tensor(),
        ),
        full
    );
    let run = |stop| {
        ids(
            &runtime
                .infer_action_tokens(&request(&observation), Some(stop))
                .expect("π0-FAST inference with a stop token"),
        )
    };
    // First id: the prefix's own sample, before any decode step runs.
    assert_eq!(run(full[0]), vec![full[0]]);
    // Mid-stream: several steps, then the stream stops on the id.
    assert_eq!(run(full[7]), full[..8].to_vec());
}

/// The two camera views of a real LIBERO episode, resized by the policy's own
/// `ResizeWithPadNoAntialias` to the 224x224 the contract takes. The synthetic
/// pattern above is far enough out of distribution that its stream never emits
/// the FAST terminator; these frames decode a real action chunk.
const TERMINATOR_BASE: &[u8] = include_bytes!("fixtures/pi0fast_terminator_base.png");
const TERMINATOR_WRIST: &[u8] = include_bytes!("fixtures/pi0fast_terminator_wrist.png");

/// The eager reference for those frames on the policy's prompt for this episode
/// (`Task: put the white mug on the left plate and put the yellow and white mug
/// on the right plate, State: <32 bins>;\n`, then `Action: `), with the
/// reference's own first 21 action ids appended to the prompt. Decoding from
/// there emits `|` (235371) on its second step; the from-zero run that supplied
/// the seed reached `|` at its 23rd generated token, inside the 12-30 range
/// real requests terminate in.
///
/// The prompt is teacher-forced because this checkpoint's BF16 action stream
/// leaves gaps of 0.01-0.2 between adjacent action ids on real frames, so a
/// from-scratch decode forks between the reference and the port within the
/// first few steps (`matches_the_torch_eager_reference_token_for_token` pins a
/// step-146 fork on the synthetic frame for the same reason). Seeding the
/// prompt with the reference's own ids keeps the comparison on a recorded
/// tail; `fixtures/pi0fast_terminator_trace.txt` logs every step's top two and
/// gap (0.039 at step 0, 6.16 at the terminator) so its margins are auditable.
/// The fixture records the exact command, the prompt ids, the seed's stage-1
/// provenance and the checkpoint/frame digests.
const TERMINATOR_REFERENCE: &str =
    include_str!("fixtures/pi0fast_reference_terminator.json");

fn terminator_reference() -> (Vec<u32>, Vec<u32>) {
    let document: serde_json::Value =
        serde_json::from_str(TERMINATOR_REFERENCE).expect("the terminator reference is JSON");
    let read = |pointer: &str| -> Vec<u32> {
        document
            .pointer(pointer)
            .and_then(|value| value.as_array())
            .expect("the fixture carries its token arrays")
            .iter()
            .map(|token| token.as_u64().expect("token ids are integers") as u32)
            .collect()
    };
    (read("/tokens"), read("/input/token_ids"))
}

fn png_rgb(bytes: &[u8]) -> Vec<u8> {
    image::load_from_memory(bytes)
        .expect("the fixture frame decodes")
        .to_rgb8()
        .into_raw()
}

fn terminator_observation(prompt: &[u32]) -> Observation {
    let mut bytes = png_rgb(TERMINATOR_BASE);
    bytes.extend_from_slice(&png_rgb(TERMINATOR_WRIST));
    Observation {
        vision: VisionObservation::RgbU8 {
            bytes,
            layout: apxinf_model::vla::ImageLayout::Nhwc,
        },
        token_ids: prompt.to_vec(),
        state: None,
        action_mask: None,
    }
}

/// The terminator path on a real frame: the stopped stream must equal the
/// reference up to and including `|`, and the CUDA `max_new_tokens` rule must
/// shorten the loop by exactly its budget.
#[test]
#[ignore = "needs a MUSA device and APXINF_PI0FAST_CKPT"]
fn terminator_ends_the_stream_at_the_reference_step_and_a_limit_shortens_it() {
    let _serial = serial();
    let runtime = load();
    let (reference, prompt) = terminator_reference();
    const TERMINATOR: u32 = 235371;
    let position = reference
        .iter()
        .position(|&token| token == TERMINATOR)
        .expect("the recorded stream contains the FAST terminator");
    assert!(
        position + 1 < reference.len(),
        "the fixture must continue past the terminator"
    );

    let observation = terminator_observation(&prompt);
    let run = |stop, limit| {
        ids(
            &runtime
                .infer_action_tokens_with_limit(&request(&observation), stop, limit)
                .expect("π0-FAST inference"),
        )
    };

    // The plain entry point decodes the same stopped stream as the reference.
    assert_eq!(
        ids(
            &runtime
                .infer_action_tokens(&request(&observation), Some(TERMINATOR))
                .expect("π0-FAST inference with a stop token"),
        ),
        reference[..=position].to_vec(),
        "the stopped stream must match the reference through the terminator"
    );
    // `None` keeps the whole action budget.
    assert_eq!(
        run(Some(TERMINATOR), None),
        reference[..=position].to_vec()
    );

    // A budget that ends at the terminator's own step cannot emit it; one more
    // step can. This is the CUDA port's `max_new_tokens` behaviour.
    assert_eq!(
        run(Some(TERMINATOR), Some(position)),
        reference[..position].to_vec()
    );
    assert_eq!(
        run(Some(TERMINATOR), Some(position + 1)),
        reference[..=position].to_vec()
    );

    // Same range as CUDA's `decode_token_limit`: 1..=256.
    assert!(runtime
        .infer_action_tokens_with_limit(&request(&observation), Some(TERMINATOR), Some(0))
        .is_err());
    assert!(runtime
        .infer_action_tokens_with_limit(&request(&observation), Some(TERMINATOR), Some(257))
        .is_err());
}
