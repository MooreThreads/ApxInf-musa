# Standard SLA on MUSA

`musa_sla` runs non-Memory `SLA_base` with native MUSA operators, independently
of other model families and without executing a PyTorch network. Initial
computation was adapted from MUSA PI0.5 at `a773729`; preparation follows the
pooled workspace ladder from `74ecf32`. This change adds no backend kernels.

| Device | Supported variants |
| --- | --- |
| M1000 / MP22 | `bf16` (default), `mlp_int8` |
| S5000 / MP31 | `bf16` |

`auto` selects BF16. SLA Memory and separate state/action-mask tensors are
unsupported. State is encoded into prompt tokens by the policy.

## Checkpoint and inputs

Reference: Spatial-Forcing SLA revision
`db09d6141f58b113261aaba840a835df5883c2cc`, standard `SLA_base` pretraining
weights. Export Orbax weights to reference PyTorch SafeTensors names. Supply
`model.safetensors` (BF16 also supports shards) and `config.json`:

```json
{
  "model_type": "sla",
  "pi05": true,
  "paligemma_variant": "gemma_2b",
  "action_expert_variant": "gemma_300m",
  "action_dim": 32,
  "action_horizon": 50,
  "precision": "bfloat16"
}
```

The export contains 811 inference tensors, excluding training alignment heads.
The reference converter must take its PI0.5 adaptive-norm branch regardless of
checkpoint folder name. The native loader transposes projections, packs QKV and
gate/up weights, and prepares Gemma RMSNorm scales at load time.

Defaults: three ordered 224×224 RGB views, 14×14 patches, up to 200 prompt/state
tokens, 50×32 actions and 10 reverse-time Euler steps. Inputs are resized RGB or
canonical patches, token IDs and explicit or seed-generated noise. Input shapes
must match the checkpoint configuration.

## Usage

Build the extension and install the Python frontend from the same checkout;
see the [MUSA guide](musa-backend.md#enabling-it).

```python
from apxinf import AutoPolicy

policy = AutoPolicy.from_pretrained(
    "SLA_BASE_BF16_DIR", device="musa:0", model_variant="bf16",
    execution="require-graph", tokenizer_path="paligemma_tokenizer.model",
    image_keys=("front", "left_wrist", "right_wrist"),
    state_key="state", normalized=True,
)
actions = policy.infer({
    "front": front_rgb, "left_wrist": left_rgb, "right_wrist": right_rgb,
    "state": normalized_state, "prompt": "Pick up the cup.",
}, noise=fixed_noise)["actions"]  # optional float32 noise [50, 32]
```

`normalized=True` accepts normalized state and returns normalized 32-channel
actions. For raw state and decoded actions, omit it and supply explicit OpenPI
quantiles via `norm_stats=".../norm_stats.json"`. Robot-specific delta/absolute
transforms belong to the application.

Graph plans cover image canonicalization, vision, prefix KV and all action
steps. `require-graph` fails on capture errors; `prefer-graph` reports fallback.
Tuning changes invalidate prepared plans. Native graph outputs alias the latest
replay; copy them when retaining a snapshot. Seeded Philox noise is generated on
the host and uploaded before inference; explicit noise skips that sampling.

## MLP INT8 on MP22

```python
from apxinf import ModelRunner

runner = ModelRunner.load(
    "sla", "SLA_BASE_BF16_DIR", device="musa:0",
    model_variant="mlp_int8", calibration="sla-calibration.json",
    execution="require-graph",
)
```

Quantized sites: prefix MLP up projections, vision MLP down projections, and
action MLP up/down projections. QKV, attention output projections and nonlinear
operations remain on the BF16 path. Vision MLP weights are padded from 4304 to
4352 at load time. BF16 source weights remain allocated alongside INT8 weights.

Calibration requires a single SafeTensors file and an explicit JSON artifact:

- `schema`: `apxinf.sla.w8a8.calibration.v1`; `model`: `sla_base`.
- `boundary`: `native_folded_rmsnorm`; `checkpoint_sha256`: matching weight file.
- `sites`: exactly `prefix.0.gate_up` through `prefix.16.gate_up`, each with
  2048 finite factors in `[1e-4, 1e4]`. The last prefix layer supplies KV only.

Use `c = clamp(amax(A)^0.3 / amax(W_folded)^0.7, 1e-4, 1e4)`, flooring maxima
at `1e-5`. `A` is the native unit-scale normalized BF16 activation; `W_folded`
is the BF16 weight after folding learned RMSNorm multipliers. Aggregate maxima
over representative calibration inputs, not the unfolded PyTorch MLP input.
Factors are fixed at load time. MP31 muDNN INT8 remains an excluded experiment.

## Benchmark and autotune

```sh
python scripts/bench_sla_musa.py --checkpoint SLA_CHECKPOINT \
  --inputs INPUT_BUNDLE/inputs.npz --model-variant bf16 \
  --layer l0 --execution require-graph --warmup 3 --samples 15 \
  --out RESULTS/sla-graph.json
```

For MP22 INT8, use `--model-variant mlp_int8 --calibration CALIBRATION.json`.
The bundle supplies normalized NCHW images, tokens, noise and solver schedule.
Images are rounded to RGB bytes; references must use the same conversion.
PI0.5 bundles can supply inputs, but their reference actions cannot score SLA.
Separate bundle state is not passed; tokens must already encode prompt/state.

- **L0**: precomputed host FP32 patches/tokens/noise → host actions.
- **L1** (default): host uint8 RGB/tokens/noise → host actions.

Both include transfers and bindings; loading, preprocessing outside the chosen
boundary, preparation and warmup are excluded. Reports include hashes, samples,
execution mode and exported actions. Existing results are not overwritten.
Repeat bitwise equality is a determinism check, not a reference accuracy score.

BF16 autotune requires an explicit directory. Run with
`--execution eager --autotune --tactics DIRECTORY`, then a fresh process with
`--execution require-graph --tactics DIRECTORY`. Graph plus autotune is rejected.
This tunes BF16 providers only. Rebuild extensions after source changes and
regenerate tactics when their kernel build identity no longer matches.

## Recorded results

### PR branch verification (2026-12-04)

Final source is integrated on `musa-dev` revision `1658914`, with no backend or
shared tactic changes. Release extensions were rebuilt separately on each device.
Same two-view L0 inputs as below, three warmups and 15 samples, required Graph:

| Device / variant | P50 ms | P95 ms | Cosine | Relative L2 | Max absolute error |
| --- | ---: | ---: | ---: | ---: | ---: |
| M1000 BF16 | 499.565 | 502.908 | 0.99994565 | 0.013206 | 0.046299 |
| M1000 MLP INT8 | 432.868 | 434.985 | 0.99995140 | 0.017922 | 0.049421 |
| S5000 tuned BF16 | 31.033 | 31.116 | 0.99990330 | 0.015672 | 0.053832 |

All passed the action gates against saved same-input official SLA Torch outputs;
the Torch reference was not regenerated in this run. RGB bytes, tokens and noise
were checked against its input fixture. Repeated outputs were bitwise equal;
S5000 eager and graph outputs also matched bitwise. S5000 tactics were generated
in a private directory for this build. Earlier results below use older sources
and should not be substituted for this branch's latency.

### Two-view L0 measurements (2026-12-04)

Fixed diagnostic PI0.5-bundle inputs: two 224×224 views, 10 prompt/state tokens,
10×32 actions, 10 flow steps; three warmups and 15 samples. Input SHA256:
`d2894972765edb7636280f756bbbc561bee3edc1b95d1326c114f77d4517d030`.

| Device / variant | Execution | P50 ms | P95 ms |
| --- | --- | ---: | ---: |
| M1000 BF16, default muBLAS | eager | 524.216 | 553.804 |
| M1000 BF16, default muBLAS | graph | 500.910 | 503.363 |
| M1000 MLP INT8, MP22 assembly | eager | 441.027 | 445.819 |
| M1000 MLP INT8, MP22 assembly | graph | 433.159 | 434.917 |
| S5000 BF16, untuned | graph | 62.238 | 62.715 |
| S5000 BF16, tuned | eager | 33.849 | 34.427 |
| S5000 BF16, tuned | graph | 31.043 | 31.137 |

M1000: driver 5.3.1-M1000, MUSA runtime 5.2; INT8 graph P50 decreased 13.5%.
All four runs had bitwise repeat outputs; this latency retest did not rescore
against Torch. Weight SHA256:
`f495f5c8d68518cadb38eea6adc4c8e0d8f36cc1c3c8536324bdec206eb4af00`;
calibration SHA256:
`058c8e96304c33e531c89fdb8cfd6dd0793f355b9d2626df0b65542bc294b5f1`.

S5000 GPU 0: MUSA 5.2.0, muDNN 3.4.0, muBLAS 1.13.0; tuned graph P50 decreased
50.1%. Against official SLA Torch: cosine 0.9999033047, relative L2 0.01567183,
max absolute error 0.05383205; eager/graph outputs were bitwise equal.
Weight SHA256: `afe5eef6cfb117af7ecdabf57bc62f343d382d2d07c57727b2700c4a2d311ab3`.
These runs predate backend-patch removal and have not been rerun on the final
source. The excluded S5000 INT8 experiment measured 39.318 ms graph P50;
it is not a supported variant in this PR. Raw reports remain in `devlocal/`.

### Earlier KE300 baseline (2026-11-30)

M1000/MP22, driver 5.1.1-M1000, SDK 5.1.1 (toolkit 5.1.0), muDNN 3.3.0;
Torch 2.9.0, torch_musa 2.9.0+d3e9b11, transformers 4.53.2, no compilation.
The M1000 weight hash above applies. MolmoAct household episode 0, revision
`857e34c4d81fba3a3a45aa4982deec7fd11a5d3c`, frames 0/83/166 passed all action
gates (cosine 0.999960358 / 0.999988661 / 0.999987325).

Three valid real views, 40 tokens and fixed noise; five warmups, 20 samples.
Frame-0 host RGB-to-host-actions mean: Torch eager **3033.581 ms**, native eager
**1420.379 ms**, native graph **1420.057 ms**. These diagnostic inputs do not
reproduce the dataset adapter's missing-view mask. Numerical checks are not a
robot-task success evaluation, and this geometry differs from the two-view run.

## Validation and source ownership

```sh
cargo run -p apxinf-model --features musa --example sla_validate_weights -- MODEL_DIR --upload
cargo run -p apxinf-model --features musa --example sla_smoke -- MODEL_DIR --graph
cargo test -p apxinf-model --features musa musa_sla --lib
APXINF_SLA_TEST_CHECKPOINT=MODEL_DIR cargo test -p apxinf-model --features musa \
  musa_sla::model_runner::runner::tests --lib -- --ignored --test-threads=1 \
  --skip official_reference_stages_match
```

Action gates: cosine ≥ 0.999, relative L2 ≤ 0.05, max absolute error ≤ 0.125.
`official_reference_stages_match` also requires `APXINF_SLA_REFERENCE_FIXTURE`
with `rgb`, `tokens`, `noise` and `expected` stage arrays. The complete INT8 gate,
`mlp_int8_matches_reference`, uses `rgb`, `tokens`, `noise`, `reference` actions
and `APXINF_SLA_CALIBRATION`. Hardware tests are opt-in; runner tests cover
capture failure, invalidation, changed-input replay and retained output lifetime.

`model/` owns construction and computation; `weights/` owns checkpoint conversion
and quantized weights; `model_runner/` owns eager/graph execution and resources.
`math.rs` supplies fixed timestep embeddings. Prompt/state processing belongs
to the Python policy. Per-group quantization ablation stays in `devlocal/`.

A fresh S5000 autotune restored three action GEMMs `(M,N,K)` =
`(10,2560,1024)`, `(10,1024,2048)` and `(10,32,1024)` from muBLAS to muDNN.
With the same extension and inputs, a sequential check reproduced 38.678 ms
P50 with the earlier tactics and 31.042 ms with the refreshed tactics. The
initial 38.839 ms result therefore reflects the earlier provider choices, not
a required slowdown from removing the INT8 backend. The cause of the earlier
autotune choices was not isolated. Shipped tactics remain unchanged.
