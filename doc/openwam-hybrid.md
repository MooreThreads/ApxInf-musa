# OpenWAM fixed-shape BF16 hybrid inference

This experimental interface replaces the 30-layer joint video/action transformer
body with the MUSA native core. The official PyTorch architecture still owns input
preparation, text/VAE encoding, output heads, diffusion scheduling and optional
video decoding. It is a C ABI benchmark integration, not a registered end-to-end
`VlaModel` or a replacement for the official policy/WebSocket server.

The model-specific core is in `apxinf-model::musa_openwam_hybrid`; the
`apxinf-openwam-c` crate only owns the C ABI. Generic operations remain in
`apxinf-musa`. Existing model entry points are unchanged.

## Supported contract

| Property | Supported value |
|---|---|
| Batch / dtype | 1 / BF16 |
| Layers | 30 |
| Video tokens / hidden size | 1080 / 3072 |
| Action tokens / hidden size | 32 / 1024 |
| Joint attention | 24 heads, head dimension 128 |
| Context tokens | 513 |
| Schedule exercised by the benchmark | 10 steps, shifts 5/5 |
| Example observation / prediction | 384×320, 33 frames |

The deployed action dimension comes from the checkpoint; it is distinct from the
internal action hidden size. The validated raw fixture uses 80 action dimensions.
It is not a robot control contract or a task-success evaluation.

The resource bundle binds checkpoint, checkpoint configuration, inference
configuration, input image, prompt/proprio conditions and reference implementation
to hashes. Context, masks and positional data are request-specific. Re-run resource
preparation after changing them. A changed prompt is rejected rather than silently
reusing stale native context. Fixed shape does not imply arbitrary prompt support.

`prepare.py` compares every exported block tensor with the corresponding tensor in
the specified checkpoint after BF16 conversion. All 2D weight matrices are transposed from checkpoint [out,in] to native contiguous [in,out] storage. Positional tables use FP32 (1080×64 for video, 32×64 for actions); they are not BF16 duplicates. Shape, dtype, layout and byte counts required
by the native reader are checked before benchmarking. The manifest additionally
records source tensor names, shapes, dtypes and content hashes. It is a consistency
record, not a cryptographic signature from a trusted model publisher.

## Prerequisites and resources

Use the upstream MUSA build environment described in [musa-backend.md](musa-backend.md).
The exercised environment is MUSA SDK 5.2, torch/torch_musa 2.11 and Python 3.10.
Install the Python dependencies required by the official OpenWAM checkout, plus
NumPy, Pillow, safetensors and OmegaConf. This repository does not install or bundle
model weights, datasets or SDK binaries.

Use a reference checkout of [OpenWAM](https://github.com/OpenWAM-Official/OpenWAM)
at `1dcaeea76501f2431286b511284a671778645996` for the exercised adapter API.
The manifest fingerprints its `openwam/**/*.py` inference source, excluding
`openwam/train`; modifications affecting inference invalidate the bundle. The
recorded Git revision alone is not treated as proof of a clean checkout.

Obtain a checkpoint and its configuration from the model publisher or your own
training run; see the [official resource and deployment instructions](https://github.com/OpenWAM-Official/OpenWAM/blob/main/assets/openwam_usage_docs/train-and-deploy.md).
Do not invent missing normalization statistics or pair a task checkpoint with
unrelated statistics. Publisher licenses and access terms still apply.

The numerical fixture used during development was a local step-100 training
checkpoint with a foundation configuration and **no active normalizer**. It is not
claimed to be the official RTX 5090 benchmark checkpoint. Its hash and all effective
configuration hashes belong in the run manifest. Users without that checkpoint can
run the pipeline on their own compatible checkpoint; this is not a promise of
identical numerical outputs or latency.

Create an input directory containing:

- `first_frame.png`: one RGB observation.
- `conditions.json`: the actual prompt and proprioception, preserving the batch
  shape expected by that checkpoint. Optional provenance should identify task,
  episode and frame; use `unknown` when unavailable.

Example JSON (replace the illustrative proprio vector with the real required
dimension; three values are not a valid substitute for an 80D checkpoint):

```json
{"prompt":"your task instruction","proprio":[[0.0,0.0,0.0]],
 "provenance":{"task":"unknown","episode":"unknown","frame":"unknown"}}
```

Stage the checkpoint configuration without changing model dimensions or normalization semantics. If its `model_paths` refer to another machine, retain the original and remap only those resource locations in a staging copy. The loader may need base model/tokenizer assets to instantiate the architecture even when checkpoint tensors overwrite the parameters. Pass the desired inference
configuration separately with `--config`; both are hashed. A configured normalizer
requires the matching `normalization_stats.npy`. For intentionally raw numerical
validation only, explicitly pass `--allow-raw-actions` when no normalizer is active.
Only the no-normalizer raw fixture was exercised in this acceptance; enabled
normalizer metadata checks are not evidence of downstream robot task success.
Raw output must not be presented as executable robot commands. The benchmark also
does not execute the policy server's action postprocessing.

## Reproduce from a new directory

Set these paths to your own resources; none is a repository-specific absolute path:

```bash
export OPENWAM_REFERENCE_SOURCE=/path/to/OpenWAM
export CHECKPOINT_DIR=/path/to/checkpoint-directory
export CHECKPOINT_NAME=checkpoint_step_100.safetensors
export INFERENCE_CONFIG=/path/to/inference.yaml
export INPUT_DIR=/path/to/input-directory
export RUN_ROOT=/path/to/new-output-directory
export PYTHONPATH="$OPENWAM_REFERENCE_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
export MUSA_VISIBLE_DEVICES=0
export CARGO_TARGET_DIR="$RUN_ROOT/cargo-target"
```

Choose an unoccupied device. `musa:0` means the first device exposed to the process,
not necessarily physical GPU0. Output directories must be new; failed exports are
left intact for diagnosis and a new directory should be used for the next attempt.

Build the library with the MUSA toolchain configuration from the backend guide:

```bash
cargo build --release -p apxinf-openwam-c
export OPENWAM_NATIVE_LIBRARY="$CARGO_TARGET_DIR/release/libapxinf_openwam_c.so"
```

If your SDK requires `APXINF_MUSA_ROOT` or toolchain overrides, use the same explicit
settings as your normal MUSA build. Record them. The benchmark loads `--library`
explicitly; changing `CARGO_TARGET_DIR` alone does not select a runtime library.

Prepare and verify new native resources (loads the model and uses one device):

```bash
python3 scripts/openwam/prepare.py \
  --checkpoint-dir "$CHECKPOINT_DIR" --checkpoint-name "$CHECKPOINT_NAME" \
  --config "$INFERENCE_CONFIG" --input-dir "$INPUT_DIR" \
  --reference-source "$OPENWAM_REFERENCE_SOURCE" \
  --out "$RUN_ROOT/bundle" --allow-raw-actions
```

Omit `--allow-raw-actions` for a properly configured normalizer. The preparation
step exports weights and captures shared conditions before the 30-layer body; it
does not substitute captured final actions for computation. Hashing and preparation
are outside the steady-state latency measurement.

Generate a PyTorch reference independently, without loading the native library:

```bash
python3 scripts/openwam/benchmark.py \
  --resources "$RUN_ROOT/bundle" --checkpoint-dir "$CHECKPOINT_DIR" \
  --config "$INFERENCE_CONFIG" --input-dir "$INPUT_DIR" \
  --reference-source "$OPENWAM_REFERENCE_SOURCE" \
  --path ref --out "$RUN_ROOT/gold" --warmup 1 --repeats 2 --graph off
```

Validate and measure both paths:

```bash
export APXINF_OPENWAM_JOINT_FA=1
export APXINF_OPENWAM_CTX_SLICE=1
export APXINF_MUSA_ALLOC_CACHE=1
unset APXINF_OPENWAM_PROFILE_OPS
python3 scripts/openwam/benchmark.py \
  --resources "$RUN_ROOT/bundle" --checkpoint-dir "$CHECKPOINT_DIR" \
  --config "$INFERENCE_CONFIG" --input-dir "$INPUT_DIR" \
  --reference-source "$OPENWAM_REFERENCE_SOURCE" \
  --library "$OPENWAM_NATIVE_LIBRARY" --out "$RUN_ROOT/both" \
  --path both --modes baseline,deploy_nocache,deploy_cache \
  --warmup 3 --repeats 10 --graph off --alloc-cache on --trace-cache
```

The output includes raw per-run timings, summaries, action tensors, matched
reference/candidate metrics, repeatability checks and cache traces. Inspect the
exit code and `metrics.json` gate, not only the final timing table. Repeating the
same fixture checks numerical repeatability, not performance over many tasks.

## Timing and validation boundaries

- `baseline` performs video decoding; the benchmark saves actions, not MP4 files.
- `deploy_nocache` and `deploy_cache` still compute video latents but skip future
  video decoding. They return actions without claiming a video pixel comparison.
- `loop` measures joint denoising. `total` includes input-side processing, encoding,
  denoising and action export/synchronization; baseline additionally includes decode.
- Model loading and native initialization are recorded separately. Warmup is
  excluded. Cache trace diagnostic requests are outside measured samples.
- The reference is MUSA PyTorch eager execution; compilation is explicitly disabled.
  This is not the official compiled/CUDA-Graph RTX 5090 deployment configuration.
- Graph is experimental and defaults off; no stable Graph speedup is claimed.
  The acceptance described here exercises Graph off, not the Graph-on path.
- A valid action comparison requires shape/finite checks, cosine >= 0.999 and
  fixed-input repeatability. Report max absolute error and relative L2 as well.
  A ULP distance at only the largest absolute error is not full-tensor max ULP.
- Modes must be nonempty, supported and unique; warmup must be nonnegative and
  measured repeats must be positive. With one repeat, repeatability is not tested.
- Every requested path/mode must have a measured sample. Non-finite outputs in
  any warmup or measured request fail the gate, including reference-only runs.
- Empty/non-finite comparisons have null error metrics and fail matched accuracy.
  Two all-zero arrays use cosine 1 and relative L2 0; one zero vector uses cosine 0.
  Relative L2 against a zero reference with nonzero error is null (undefined).
- Cache approximation versus no cache is a separate behavior change from native
  numerical error. Report actual forward/skip counts and traces.
- Neither action cosine nor repeatability proves robot task success. This PR does
  not claim closed-loop control accuracy, video pixel equivalence or universal input
  support.

## CPU checks

```bash
python3 scripts/openwam/test_resources.py
python3 -O scripts/openwam/test_resources.py
OPENWAM_REFERENCE_SOURCE="$OPENWAM_REFERENCE_SOURCE" \
  python3 scripts/openwam/test_benchmark_semantics.py
python3 -m compileall -q scripts/openwam
git diff --check
```

Both CLI `--help` paths work without importing torch. The resource tests exercise
identity mismatch, corruption, absent normalization metadata, shape/dtype contract
and path traversal. The semantic tests verify cache decisions, warmup selection,
statistics and Graph environment handling against the reference implementation.

The tested full checkpoint contains 2089 BF16 tensors, including the text encoder
and VAE. The manifest hashes the full checkpoint, not just the native body.
Tokenizer assets are not separately fingerprinted in this first interface; the
fixed input and realized context are bound and checked. Do not infer support for
arbitrary tokenizer changes or prompts from the single-fixture acceptance.
