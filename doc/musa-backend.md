# MUSA backend

`crates/apxinf-musa` runs ApxInf on Moore Threads MUSA devices. Its runtime was
ported from the former `apxinf-cuda` backend, but the two are independent now:
the current CUDA runtime is `apxinf-cuda-new`, and MUSA owns its allocation,
stream, tensor, workspace and graph contracts through `musaMalloc`, `musart`
and `mublas`.

PI0.5, π0-FAST and GR00T reach it through `crates/apxinf-model/src/musa_pi05/`,
`crates/apxinf-model/src/musa_pi0fast/` and `crates/apxinf-model/src/musa_gr00t/`,
backend-native ports that **copy** what they need instead of sharing the CUDA
families' code. That placement is the rule in
[model-layer-architecture](model-layer-architecture.md#where-backend-native-model-code-lives),
and it is what makes an upstream change to a CUDA family unable to alter the
MUSA port's numbers. `musa_qwen3vl/` is a standalone experimental executor
(`Qwen3VlMusaExecutor::load`), not wired into `AutoModel`, the CLI or the Python
binding, so Qwen3-VL 2B has no MUSA entry point yet; graph capture and GPU token
sampling are also unsupported.

What is measured on M1000 (mp_22), PI0.5 BF16, 2 views, H = 10, 10 flow steps,
against the `torch-eager-gold.v1` bundle recorded on Orin:

| | captured graph | eager |
|---|---|---|
| p50, 15 samples after 3 warm-ups | 507.6 ± 1.3 ms | 512.6 ± 9.5 ms |
| vs Orin `raw_actions` | cosine 0.99995867, max abs 0.0128611 | same |

Both policies are bit-identical to each other, and repeated replays are
bit-identical to the first. Read the numbers with
[the benchmark caveats](#measuring-a-change) below; they move with host load,
which is why every figure here names the run it came from.

π0-FAST is BF16 only: `auto` and `bf16` resolve to the same compute path, and
the family refuses FP8 because its argmax decoder has no error budget for a
guessed activation scale.

It has no prepared or captured execution, matching `pi0fast` on CUDA: `prepare`
returns an error, every request takes the eager traversal, and `load` rejects
`execution=require-graph` instead of silently ignoring it. A fixed-shape plan
would be keyed on the prompt token count, and the policy's prompt
(`Task: …, State: …`) changes length from frame to frame, so the plan would be
rebuilt whenever the state string does. The graph saved single-digit
milliseconds on a ~500 ms request, which does not pay for that machinery.

Measured on M1000 (mp_22), π0-FAST BF16, 2 views, 40-token prompt, through the
Python binding's policy entry point on a random frame. A random frame never
emits the FAST terminator, so the stop rows use the stream's own ids:

| measurement | eager |
|---|---|
| `stop_token` on the 1st id (prefix only), p50 of 20 | 0.392 s |
| `stop_token` on the 8th id, p50 of 20 | 0.75 s |
| whole 256-id budget, p50 of 5 | 13.79 s |

These were taken with an ad-hoc same-process harness, so read them with
[the benchmark caveats](#measuring-a-change) below; the eager path has not
changed since. The 40-token prompt is the benchmark's fixed frame, not the
policy's real prompt: the policy's `Task: …, State: …` prompts run
133–149 tokens. At 140 tokens the prefix-only path is 0.417 s p50 of 20 on the
same harness; the difference from the 40-token row is prefill rows, not decode.

An idle decode step is about 52.5 ms, and most of that is the 18-layer GEMMs,
not attention: the attention loop stops at the valid KV length, so a step at
depth `d` costs `ceil(d / 64)` tiles of 64 rows -- 31 µs of attention per call
at one valid row and 217 µs at the 808-row capacity on the M1000. The decode
cache is reserved at full capacity and narrowed on the host to the rows written
so far, because the eager path hands attention exactly the buffer it should
read.

`stop_token_ends_the_decode_early` in `crates/apxinf-model/tests/pi0fast_musa.rs`
checks that the stream stops on the first id and on a mid-stream id, after as
many steps as there are ids before it.

The decoded stream is checked against a PyTorch reference rather than only
against a second run of the port. `scripts/pi0fast_torch_reference.py` loads the
same checkpoint into `transformers'` PaliGemma and runs the FAST recipe: the
SigLIP patch projection at FP32 from the checkpoint's own tensors (the port
uploads those F32 tensors unchanged; converting the model to BF16 first and
widening the weight back would run a rounded one), with the tower, projector and
Gemma stack at the checkpoint's BF16, image embeddings unscaled and
prompt/generated ids scaled by `bf16(sqrt(2048))`, the two-view prefix, and the
pruned action window under the upstream `torch.argmax` rule (the first maximum
wins a tie). The checkpoint stores those three patch tensors as F32 and they are
not on the BF16 grid, so the reference keeps the originals rather than a
rounded-then-widened-back copy; on this frame that leaves the ids unchanged,
but the code no longer depends on the rounding being harmless.

The port's own argmax keeps the higher index on an exact tie, as the CUDA kernel
does, so the two rules can disagree in principle. On the recorded stream they do
not: the reference has no ties, and the port's single tie (step 3, between
255686 and 255689) resolves to the id the reference ranks strictly highest.

The reference's 256-token output is checked in as
`crates/apxinf-model/tests/fixtures/pi0fast_reference_smoke.json`, together with
the checkpoint's SHA-256 and the command that produced it; the script also
asserts its hand-built config against the checkpoint's LeRobot `config.json`
(variant, resolution, empty-camera count, action budget). The port reproduces
the stream id for id over the first 146 steps and then forks. Step 146 is
numerically undecidable in BF16, not a port bug: running the same `transformers`
model with a `DynamicCache` instead of recomputing the prefix (`--decode cache`)
leaves the recompute stream at exactly step 146, and the port agrees with both
references up to that step. At 146 the three orders pick three ids from one
top-3 cluster (255693 for recompute, 255692 for the cache, pad for the port)
whose spread is at most 0.19; the cache's own top two there are exactly tied.
`matches_the_torch_eager_reference_token_for_token` therefore pins the first
128 ids -- well before that fork -- and the fixture still carries the whole
budget; `scripts/pi0fast_musa_compare.py --compare-tokens 256` prints where the
fork lands.

The window's `|` terminator is 235371, and the from-zero stream on the
synthetic prompt never emits it. `terminator_ends_the_stream_at_the_reference_step_and_a_limit_shortens_it`
therefore uses a second fixture recorded from a real LIBERO frame, with the
prompt teacher-forced: the policy's prompt for that episode plus `Action: `
plus the reference's own first 21 action ids. Decoding from there, the
reference emits `|` on its second generated token; the from-zero run that
supplied the seed reached `|` at its 23rd generated token, inside the 12-30
range real requests terminate in. The port reproduces the short teacher-forced
stream exactly. `pi0fast_terminator_trace.txt` records every step's top two and
gap (0.039 at step 0, 6.16 at the terminator), so the margins behind that
comparison are auditable instead of asserted. The same test pins the CUDA
`max_new_tokens` rule: a budget ending one token before `|` cannot emit it, one
more step includes it, and 0/257 are rejected. `stop_token_ends_the_decode_early`
covers the same seam on the synthetic frame. Both fixtures record the exact
command and the checkpoint/frame digests; `scripts/pi0fast_musa_compare.py`
replays them through the Python binding, including the image-backed one.

## Enabling it

`musa` is an additive feature. It coexists with the other backends in one
binary, but this distribution builds and ships the MUSA path.

```bash
export MUSA_PATH=<path-to-musa-toolkit>
export APXINF_MUSA_ARCH=mp_22          # M1000; use mp_31 for S5000
CARGO_TARGET_DIR=target/wheel maturin build --release --features musa \
  --auditwheel skip -m crates/apxinf-py/Cargo.toml
pip install --force-reinstall --no-deps target/wheel/wheels/apxinf_py-*.whl
```

`--features musa-mttx` links the MTTX range markers; `--features musa-tilelang`
generates the TileLang operators and needs the TileLang toolchain. The wheel
path opts into TileLang explicitly because the model layer's dependency turns
the crate's defaults off. With the feature on and the toolchain missing, the
build fails naming what to install instead of silently shipping without the
kernels.

With `MUSA_PATH` unset or pointing nowhere, the crate builds a no-device
configuration, warns, and exposes `MUSA_AVAILABLE = false`. That configuration
still type-checks every feature combination; it is what a CI job or a checkout
on another machine gets.

A device is `musa` or `musa:<index>` anywhere a device string is taken —
`ModelRunner.load(..., device="musa:0")`, `--device`, the Python API. The model
name is `pi05`; `pi05-musa` is the backend-qualified spelling, admission only:
the device decides which backend runs.

`ModelRunner.load(..., execution=...)` accepts `eager`, `prefer-graph` and
`require-graph` for MUSA PI0.5. Omitting it keeps `prefer-graph`. The CUDA
`weight_layout_budget_bytes` option does not control MUSA allocations.

## Offload target

The kernels are compiled for one generation, chosen at build time:
`APXINF_MUSA_ARCH` if set, else a probe of the installed toolkit. A machine can
hold two generations, and launching one generation's image on another is a
driver-level failure, not a degraded run. The build refuses an unknown explicit
value rather than guessing; a failed probe is advisory and keeps the default.
`MusaContext::new` re-checks at run time and refuses a binary built for another
generation, naming both values.

## Generations

`MusaArchFamily` classifies a compute-capability number: `Mp22` (M1000; BF16 MMA
uses a `32x32x16` atom, no TMA or cluster unit), `Mp31` (S5000/S4000, which add
TME and SQMMA), and `Other(n)`. `Other` answers capability questions `false` on
purpose and prints one line per process, so an unused kernel is visible rather
than silent.

### Fast transcendentals

`__musa_exp_f`, `__musa_tanh_f` and `__sincosf` are MP31 fast paths. On MP22
they are not a drop-in replacement for the libm call: substituting them unguarded
produced NaN in PI0.5 BF16 and failed the accuracy gate. Shared kernels route
through `apxinf_exp_f`, `apxinf_tanh_f` and `apxinf_sincosf` in
[`kernels/custom/math.cuh`](../crates/apxinf-musa/kernels/custom/math.cuh),
which take the intrinsic only under `__MUSA_ARCH__ >= 310`;
`kernels/mp31_fp8/` and `kernels/mp31_attention/` keep their local guards.
`scripts/check_musa_fast_math.py` enforces the rule for `kernels/custom/`.

## Performance

Measured on commit `7bca333`, two camera views. PI0.5 is L0 model-layer p50;
GR00T N1.7 is model-core p50. Measured p50 by precision:

| Model | Device | Precision | p50 | Accuracy |
|---|---|---|---:|---|
| PI0.5 | M1000 `mp_22` | `bf16`, graph | 456.41 ms | cosine 0.99996157 |
| PI0.5 | M1000 `mp_22` | `int8_dynamic`, graph+tactics | **306.13 ms** | cosine 0.99936157 |
| PI0.5 | MTT S5000 `mp_31` | `bf16`, graph | 35.05 ms | cosine 0.99995741 |
| PI0.5 | MTT S5000 `mp_31` | `fp8_static`, graph | **21.88 ms** | cosine 0.99931780 |
| GR00T N1.7 | M1000 `mp_22` | `bf16`, require-graph | 269.0079 ms | cosine 0.99999710 |
| GR00T N1.7 | MTT S5000 `mp_31` | `bf16`, require-graph | 21.8372 ms | cosine 0.99999597 |
| GR00T N1.7 | MTT S5000 `mp_31` | `fp8`, require-graph | **16.0338 ms** | cosine 0.99994476 |

Conditions:

- PI0.5: warmup 5 / samples 20, 10 PaliGemma tokens, 10 flow steps, action
  horizon 10; M1000 and S5000 both measured 2026-12-05.
- GR00T: warmup 10 / iterations 100, 3 repetitions, 145-token preprocessed fixture;
  M1000 and S5000 both measured 2026-12-05.
- M1000 data: MTT E300 64 GB module with compute-only high-performance mode
  enabled; the card held ~6.4 GiB at measurement time (preflight busy, 0%
  utilization). S5000 results on an idle card.
- Kernel build id: `musa-kb3-c843cd1fd1b9bc8fc12ce5b88d950665` (M1000),
  `musa-kb3-beb000d8664d26d79e9d05cefaf4730c` (S5000).
- Tactics: `configs/tuning/musa/m1000-mp22/tactics.json` (8 records, sha256
  `1d6c8050…`); `configs/tuning/musa/mtt-s5000-mp31/tactics.json` (48 records,
  sha256 `3f3abc13…`). Both files were regenerated on their target machines
  with the new kernel build id: the S5000 PI0.5 autotune produced the 18
  PI0.5 records, and the GR00T BF16 autotune merged the 30 GR00T records into
  the same file.
- Accuracy gate: PI0.5 needs cosine ≥ 0.999; GR00T's recorded gates pass 12/12.
- PI0.5 still misses 16.67 ms / 60 Hz on both devices. GR00T N1.7 FP8 passes
  60 Hz with +0.6329 ms margin.

Result records use `apxinf.pi05.latency.v2` and
`apxinf.gr00t-n1.7.benchmark.v2`. They are not part of this repository; the
commit, kernel build ids, tactics shas and sampling above are the provenance a
reader can check against the tree.

## PI0.5 on MUSA

`crates/apxinf-model/src/musa_pi05/` is self-contained: 24 files, no import of
`crate::pi05`. The BF16 layers follow the upstream operator order and rounding
points; the INT8 and FP8 routes are described below. Immutable weights are
registered once at load by `prepare_assembly_weights`; there is no per-call
candidate cache. Decode GEMMs use the MP22 assembly tiles and the encode path
takes the registered variant; both are prepared at load. Per-step modulation is
a model constant built once at load, which is also what makes it safe to
capture.

The execution modes are `eager`, `prefer-graph` and `require-graph`; the
benchmark's default is `prefer-graph`, and the published numbers use
`require-graph`. Capture is described under [Capture](#capture).

### INT8 (W8A8)

`model_variant=int8_dynamic` and `int8_dynamic_no_encode` run the W8A8 route.
`auto` never selects INT8: whether a projection can be quantized is a per-shape
question. The route is measured on `mp_22`; `mp_31`'s 8-bit route is static FP8.
The port adds:

- FP16 dequantization scales with a 512-entry zero pad, rendered once by the
  weight packer; the row quantizer writes the activation half in the same form.
- `geglu(gate_up)` and its row quantization run as one kernel for the down
  projection, reproducing the materialized chain's BF16 rounding in registers.
- Language-layer RMSNorm and vision-layer normalization fuse into the row
  quantizer; fused producers are used only when the consuming projection is
  quantized and the width/alignment matches.
- NN/NT decode images rendered from the BF16 GEMM template; gate/up's KN weight
  copy is packed once at load.
- A projection no tile serves keeps BF16 arithmetic: the ViT patch embedding
  (`k = 588`), the action input and the action head; the ViT MLP is zero padded
  from 4304 to 4352.

Full-encode quantization needs per-channel equalization to clear the 0.999 gate.
`APXINF_INT8_EQUALIZATION` names
`configs/pi05_int8_equalization_q50_g60_d60.json`; the fold costs one multiply
per lane inside the quantizer. The table is built by
`scripts/build_pi05_int8_equalization.py` from `APXINF_PI05_INT8_STATS` row
levels. `int8_dynamic_no_encode` keeps four language projections in BF16 and
needs no calibration; it exists for accuracy, not speed, and is not part of the
2026-12 matrix.

A real-checkpoint `int8_dynamic` load streams SafeTensors shards: the reader
parses shard headers and reads one tensor's bytes on demand, folds in F32,
quantizes and uploads, then drops the host copy. It runs the same shape
validation as the whole-file loader.

The graph workspace is pooled and the reservation is a ladder, not a constant:
`GraphWorkspace` reuses a slice once the last tensor reading it drops, and
`with_capacity_ladder` starts at `max(required/8, 256 MiB)`, doubles, and ends at
the modeled bound. Only `"static inference workspace exhausted"` advances the
ladder; a capture failure is never retried. `APXINF_MUSA_WORKSPACE_POOL=0`
restores the monotonic allocator; `APXINF_MUSA_WORKSPACE_REPORT=1` prints one
line per successful plan.

### FP8 (static E4M3)

`model_variant=fp8_static` is the `mp_31` route. `mp_22` refuses it before
weights load: its 8-bit tensor-core path is INT8 `s8mma` assembly, it has no
E4M3 MMA, and the port has no emulation fallback. The loader rejects
`fp8_static` when `FP8_ROUTE` is `unsupported` or the device family is not
`mp_31`; the FP8 kernel additionally requires `MusaArchFamily::has_native_fp8`.

The GEMM is muDNN's FP8 MatMul: E4M3 operands, f32 accumulation, one `alpha`
(`input_scale * weight_scale`) and a BF16 result. Weights carry one per-tensor
absmax scale (`max_abs / 448`), host F32 amax → F16 rounding → device
`FixedScaleE4M3`; activations carry one calibrated per-tensor scale per site.
`uniform:<scale>` is accepted for bring-up but does not clear the accuracy gate.
Runtime intermediates stay BF16, so the GEMM's one rounding is BF16. The
calibration schema and site names are compatible with the CUDA-generated
profile.

The producer quantizers are fused where the profile showed the extra pass
mattered: GeGLU and the adaptive-gate residual RMSNorm write E4M3 directly,
rounding to BF16 before conversion so the bytes match the composed pair. The
attention-output quantize and the prefix/vision norm producers still compose.
On `mp_31`, decode attention uses the unpacked `TileM=16` MATE render for 9–16
query rows; the native BF16 QK/PV path is enabled for the PI0.5 decoder shape
`(T=10, q_heads=8, kv_heads=1, head_dim=256, valid_kv=532)`, with BN64 and
split-KV=5. Unsupported shapes keep the MATE fallback.

The measured PI0.5 S5000 result is 21.88 ms `fp8_static` graph against 35.05 ms
BF16 graph, cosine 0.99931780. It still misses 16.67 ms / 60 Hz.

## TileLang operators

Assembly, MUSA-C and the vendor libraries are the standing operator sources;
TileLang adds a fourth, generated. `crates/apxinf-musa/kernels/tilelang/` holds
the definitions, and `tools/tilelang/gen.py` (driven from `build.rs`) compiles
them and emits the shape-exact `TILELANG_GEMMS` inventory. TileLang is opt-in:
`--features tilelang` (or `musa-tilelang` through the model layer) enables it,
and a missing toolchain with the feature on is a hard error. `tools/tilelang/gen.py`
is part of the kernel build id, so changing the generator changes the id even
though the recipes are generated. At run time `launch_quantized` consults the table before the assembly tiles;
`APXINF_TILELANG=off` empties the route without a rebuild. See
[TileLang kernels](tilelang-kernels.md).

## GR00T N1.7 on MUSA

`crates/apxinf-model/src/musa_gr00t/` is the independent MUSA port. Its
validated slice is BF16 on MP22/M1000 and MP31/S5000, and calibrated static FP8
on MP31/S5000, with batch 1, two camera grids, official preprocessed tensors,
explicit initial noise, and dynamic text lengths. FP8 needs native E4M3 hardware
and the muDNN route; MP22 and route-less builds reject it at load. INT8 is
rejected on MUSA.

The FP8 executor mirrors the static-FP8 boundaries: each backbone, vision and
action-head linear gets a per-tensor E4M3 weight scale and a per-consumer
activation scale from the `apxinf.fp8-calibration.v1` profile; the GEMM's
single `alpha` is `activation_scale * weight_scale`, and biases, normalization,
attention and intermediates stay BF16. The profile is produced on the target by
the model-neutral Python `CalibrationRunner` through
`ModelRunner._calibrate_preprocessed`; the Rust loader recomputes the checkpoint
identity.

Measured on commit `7bca333`, 145-token preprocessed fixture, two views,
`require-graph`, 3 repetitions of warmup 10 / iterations 100:

| Device | Precision | p50 (median of 3) | Accuracy |
|---|---|---:|---|
| M1000 `mp_22` | BF16 | 269.0079 ms | cosine 0.99999710 |
| MTT S5000 `mp_31` | BF16 | 21.8372 ms | cosine 0.99999597 |
| MTT S5000 `mp_31` | static FP8 | **16.0338 ms** | cosine 0.99994476 |

FP8 passes 60 Hz with +0.6329 ms margin; its p50 is 16.0338 ms against
21.8372 ms BF16 on S5000.
The 48-record S5000 tactics database covers the GR00T BF16 shapes that the
18-record PI0.5 subset did not; those shapes therefore stay on the tuned
provider instead of falling back to muBLAS.

Build and run:

```bash
APXINF_MUSA_ARCH=mp_31 cargo build --release -p apxinf-model --features musa \
  --example gr00t_bench_musa

python scripts/gr00t/bench_apxinf_musa_rust.py --precision fp8 \
  --binary target/release/examples/gr00t_bench_musa --device 0 \
  --checkpoint <checkpoint> --backbone <backbone> --fixture <fixture> \
  --calibration <profile> --execution require-graph \
  --warmup 10 --iterations 100 --reference <debug.npz> \
  --output <out>/gr00t-s5000-fp8-r1.json
```

For M1000 use `APXINF_MUSA_ARCH=mp_22` and `--precision bf16`. Repeat three
times and take the median. The timing boundary starts with the preprocessed host
tensors and ends after action D2H; it excludes processor work and action
decoding.

Library callers default to `prefer-graph`; benchmark entry points request
`require-graph`. A capture failure is an error in `require-graph`; with
`prefer-graph` it prints a warning and falls back to prepared eager.
`APXINF_GR00T_PREPARED_ARENA=0` makes the prepared path eager without a warning.
Fixed-profile plans use a single-active-plan contract per model instance:
building a replacement synchronizes and invalidates the previous plan;
`PreparationStatus::Invalidated` rejects `run`; `clear_prepared` evicts only the
implicit cached plan.

GR00T BF16 batched vision attention: two independent 256-token vision segments
with 16 heads and head dimension 64 run as one muDNN Flash call, producing a
contiguous `[512, 1024]` output. The backend enables this route for `mp_22`;
other architectures and unmeasured shapes keep the segmented path.

## Serving on MUSA

The websocket policy server runs unchanged: `WebsocketPolicyServer` is transport
for any `Policy`, and `--device musa:0` reaches the same `ModelRunner.load`. The
engine handle is `unsendable`, so inference is serial, one request at a time;
run one server per card and use `--device musa:N` to pick the card.

Consecutive identical requests do not return identical actions: the policy draws
a fresh flow-matching latent per request. Send `"noise"` in the observation to
make a request reproducible; two calls with the same latent are bit-identical
within one server. The device index reaches every layer. Use
`cargo run -p apxinf-musa --example device_report N` to check a build without
loading a model.

The OpenPI export `pi05_libero_pytorch` has no `config.json` `type` and no
`metadata.pt`, so `scripts/pi05_openpi_websocket_server.py`'s preflight refuses
it. The example server has no preflight and serves the same model:

```bash
python python/apxinf/examples/openpi_server.py \
  --model-dir <checkpoint> --device musa:0 --model-variant bf16 \
  --tokenizer <path-to-paligemma_tokenizer.model> \
  --image-keys observation/image,observation/wrist_image \
  --state-key observation/state \
  --policy-options '{"model_type":"pi05","num_views":2,
     "norm_stats":"<checkpoint>/assets/physical-intelligence/libero/norm_stats.json"}'
```

Every flag is load-bearing: without `model_type` the policy cannot dispatch; the
tokenizer is not in the checkpoint; without `norm_stats` actions come back in
the normalized domain; and `num_views` must agree with the client's keys.

## Capture

Capture is the contract to read before changing an operator. Vendor state
(per-stream handles, per-shape descriptors and plans) is created on first use
and only outside capture, so a graph records a traversal that has already run
once on the same stream. `ExecutionSession::prepare` is that pass;
`ExecutionSession::run` refuses a GEMM or attention shape the prepare pass never
reached, naming the shape, and `prepared_shapes()` lists what it covered. A
capture failure is not retried; `PreferGraph` falls back to eager in the same
session.

## Tuning database

A GEMM shape's provider is chosen from a MUSA tactics database. Both shipped
databases are hardware-only directories:

```text
configs/tuning/musa/m1000-mp22/tactics.json       8 records
configs/tuning/musa/mtt-s5000-mp31/tactics.json  48 records
```

They contain only `tactics.json`; no `tuning_report.json` or version-qualified
subdirectory is shipped. Records are bound to `kernel_build_id`, the MP
generation, the device name and the toolkit version numbers. A database that
does not match is ignored with a printed reason rather than silently used. A
clean checkout has both files; `TuningPaths::resolve_for_device` resolves
`configs/tuning` against the process working directory, so run benchmarks from
the repository root.

The unversioned `<device>-mp<mp>/` directory loaded through the default device
path is **portable**: the machine-local `library_versions.binaries`
fingerprints are skipped, while `kernel_build_id`, the MP generation, the
device name and the `musa`/`mublas_lt` version numbers are still checked. A
version-qualified `musa<ver>-mublaslt<ver>/` directory and an explicit
`--tactics`/`from_tactics` path are **strict** and also compare the binary
fingerprints. Because `kernel_build_id` covers the kernel sources and the
toolkit's `version.json`, changing either invalidates the database whole; each
machine regenerates its own file after such a change.

`scripts/bench_pi05_musa.py --autotune` (or `ModelRunner.load(autotune=True)`)
writes a database; `--tactics DIR` names one explicitly. Autotune in eager mode:
captured graphs hide the shapes. The M1000 database is within noise of the
graph-only row; it is shipped for reproducibility. The S5000 database's 30
GR00T BF16 records are what keep those shapes off the muBLAS fallback.

## Operator policies

`GemmPolicy` and `AttentionPolicy` are enforced at the operator entry point:

- `accumulation_dtype` must be F32.
- `workspace_limit` bounds the bytes the operator allocates for itself; vendor
  libraries allocate their own workspaces outside this accounting.
- `allow_fallback = false` requires a tactic record measured at the exact shape;
  a bucket extrapolation or the muBLAS default is refused. On attention it
  requires the packed decode route for a decode-shaped call.
- `deterministic = true` is refused: there is no bitwise-determinism contract
  across the available providers.
- `graph_safe` is accepted either way: MUSA routes are capture-safe.

## Measuring a change

Run from the repository root, serially, on a card you are not using for another
measurement. The published PI0.5 numbers are L0 p50, warmup 5 / samples 20,
`require-graph`; GR00T is warmup 10 / iterations 100, 3 repetitions.

```bash
# PI0.5 M1000 INT8 W8A8; the equalization table is required for the gate.
APXINF_INT8_EQUALIZATION=configs/pi05_int8_equalization_q50_g60_d60.json \
python scripts/bench_pi05_musa.py --layer l0,l1 \
  --checkpoint <checkpoint> --device musa:0 --model-variant int8_dynamic \
  --execution require-graph --tactics configs/tuning/musa/m1000-mp22 \
  --warmup 5 --samples 20 --reference <gold-bundle> \
  --out <out>/pi05-m1000-int8.json

# PI0.5 MTT S5000 static FP8.
python scripts/bench_pi05_musa.py --layer l0,l1 \
  --checkpoint <checkpoint> --device musa:0 --model-variant fp8_static \
  --calibration <calibration.json> --execution require-graph \
  --warmup 5 --samples 20 --reference <gold-bundle> \
  --out <out>/pi05-s5000-fp8.json
```

`--execution` defaults to `prefer-graph`, so a run without the flag times the
captured path when capture succeeds; `execution.fallback` in the report says
whether it did. Pass `--execution eager` for the eager baseline and
`require-graph` to turn a capture failure into a refusal. The gate scores the
engine's `raw_actions` against a `torch-eager-gold.v1` bundle named by
`--reference` (a directory holding `inputs.npz`, `debug.npz` and
`manifest.json`). L1 and L2 are latency only when a bundle is used; their deltas
are not boundary promises.

GR00T: build the example and run the wrapper as shown under
[GR00T N1.7 on MUSA](#gr00t-n17-on-musa); repeat three times and take the
median. The result schemas are `apxinf.pi05.latency.v2` and
`apxinf.gr00t-n1.7.benchmark.v2`.

Two caveats. Eager and captured must be measured in the same session and
compared as p50 with their spread, because the device is memory-bound and host
load moves the result. The wheel must be rebuilt after any change to
`crates/apxinf-musa` or the model ports; a stale wheel measures the previous
build.

## Verifying the port's own tests

```bash
export MUSA_PATH=<path-to-musa-toolkit>
cargo test -p apxinf-model --features musa --lib musa_pi05::
APXINF_PI05_TEST_CHECKPOINT=<checkpoint> \
  cargo test -p apxinf-model --features musa --lib -- --ignored
```

The first runs without a checkpoint; the second includes the capture acceptance
test. The shared-kernel parity tests are device-only and serial:

```bash
cargo test -p apxinf-musa --test device_parity -- --ignored --test-threads=1 --nocapture
cargo test -p apxinf-musa --lib -- --ignored --test-threads=1
python3 scripts/check_musa_fast_math.py
```

The MP31 barrier protocol passed a 60-second, four-process stress run on two
S5000 cards with no errors or output drift. That is a stability check, not the
60 Hz acceptance; GR00T N1.7 FP8 meets 60 Hz, PI0.5 does not.
