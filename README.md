<div align="center">
  <img src="https://media.githubusercontent.com/media/apxinf/apxinf.brand/refs/heads/main/logo.png" alt="apxinf-logo" width="512"/>
</div>

# ApxInf

ApxInf is a Rust edge inference engine for embodied AI. This repository is the
Moore Threads MUSA distribution: it targets MTT M1000 (`mp_22`) and MTT S5000
(`mp_31`), with BF16, INT8 and static FP8 inference.

- Rust engine with a Python frontend and OpenPI-compatible serving
- Graph capture, prepared weights and MUSA-native kernels
- PI0.5, GR00T N1.7 and Qwen3-VL 2B (experimental) on MUSA


## Support matrix

| Model | MTT M1000 (`mp_22`) | MTT S5000 (`mp_31`) |
|---|---|---|
| PI0.5 | BF16, INT8 W8A8 | BF16, static FP8 |
| GR00T N1.7 | BF16 | BF16, static FP8 |
| Qwen3-VL 2B | BF16 (experimental) | BF16 (experimental) |


## Performance

Measured p50 on commit `8e0fac0`; PI0.5 is L0 model latency and GR00T is
model-core latency, both with two camera views:

| Model | Device | Precision | p50 |
|---|---|---|---:|
| PI0.5 | M1000 (`mp_22`) | BF16, graph | 454.97 ms |
| PI0.5 | M1000 (`mp_22`) | INT8 W8A8, graph+tactics | **304.96 ms** |
| PI0.5 | MTT S5000 (`mp_31`) | BF16, graph | 35.10 ms |
| PI0.5 | MTT S5000 (`mp_31`) | static FP8, graph | **21.92 ms** |
| GR00T N1.7 | M1000 (`mp_22`) | BF16, graph | 266.735 ms |
| GR00T N1.7 | MTT S5000 (`mp_31`) | BF16, graph | 21.8226 ms |
| GR00T N1.7 | MTT S5000 (`mp_31`) | static FP8, graph | **16.0896 ms** |

Conditions: PI0.5 warmup 5 / samples 20 (2026-12-02), GR00T warmup 10 /
iterations 100, 3 repetitions (M1000 2026-12-02, S5000 2026-12-03). PI0.5 uses 10
PaliGemma tokens, 10 flow steps and action horizon 10; GR00T uses the 145-token
preprocessed fixture. Accuracy cosine: PI0.5 INT8
0.99936157 / FP8 0.99931780; GR00T FP8 0.99994476 (gate 0.999). PI0.5 remains
above 16.67 ms on both devices. M1000 data: MTT E300 64 GB module with
compute-only high-performance mode enabled. Full matrix, tactics provenance and
measurement commands: [MUSA backend](doc/musa-backend.md#performance).

## Build

Prerequisites: a Linux x86_64 host, a MUSA driver and toolkit, and a Rust
toolchain. `MUSA_PATH` selects the toolkit; without it `apxinf-musa` builds an
inert no-device configuration and reports `MUSA_AVAILABLE = false`. The build
targets one generation: set `APXINF_MUSA_ARCH=mp_22` for M1000 or `mp_31` for
S5000; an unknown explicit value is refused rather than guessed.

```bash
export MUSA_PATH=<path-to-musa-toolkit>
export APXINF_MUSA_ARCH=mp_22          # or mp_31
cargo build --release --features musa  # CLI / Rust examples
```

Build and install the Python wheel:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install maturin
CARGO_TARGET_DIR=target/wheel maturin build --release --features musa \
  --auditwheel skip -m crates/apxinf-py/Cargo.toml
pip install --force-reinstall --no-deps target/wheel/wheels/apxinf_py-*.whl
pip install -e "python/apxinf[serving]"
```

Feature variants:

- `musa-mttx` links the MTTX range markers for profiling; see
  [MUSA profiling with MTTX](doc/pi05-mttx.md).
- `musa-tilelang` generates the TileLang operators and requires the TileLang
  toolchain; a missing toolchain with the feature on is a hard error.

Confirm the build reaches the card without loading weights:

```bash
cargo run -p apxinf-musa --example device_report 0
```

## Quick start

A device is `musa` or `musa:<index>` wherever a device string is taken. Use one
card per process; the MUSA execution context belongs to the thread that created
it.

### L1 — native ModelRunner

```python
from apxinf import ModelRunner

runner = ModelRunner.load(
    "pi05",
    "<path-to-model>/model.safetensors",
    model_variant="bf16",   # bf16 | int8_dynamic | fp8_static
    device="musa:0",
)

# rgb: uint8 [views, H, W, 3] at runner.image_size; tokens: uint32; noise: float32
actions = runner.infer_rgb(rgb, "nhwc", token_ids, noise)   # (H, action_dim)
runner.action_horizon, runner.num_views, runner.image_size
```

### L2 — policy

```python
import numpy as np
from apxinf import AutoPolicy

policy = AutoPolicy.from_pretrained(
    "<path-to-model>",
    model_variant="bf16",
    device="musa:0",
)

observation = {
    key: np.zeros((256, 256, 3), np.uint8)
    for key in policy.metadata["image_keys"]
}
observation[policy.metadata["prompt_key"]] = "put both moka pots on the stove"
if state_key := policy.metadata.get("state_key"):
    observation[state_key] = np.zeros(policy.metadata["state_dim"], np.float32)

result = policy.infer(observation)
result["actions"]      # (H, policy.action_dim) float32, unnormalized
result["timing"]       # model_ms / total_ms
```

For INT8 W8A8, set the equalization table before loading:

```bash
export APXINF_INT8_EQUALIZATION=configs/pi05_int8_equalization_q50_g60_d60.json
```

For static FP8, pass the calibration profile:

```python
policy = AutoPolicy.from_pretrained(
    "<path-to-model>",
    model_variant="fp8_static",
    device="musa:0",
    calibration="<path-to-calibration.json>",
)
```

### OpenPI-compatible serving

```bash
python python/apxinf/examples/openpi_server.py \
  --model-dir <path-to-model> --device musa:0 --model-variant bf16 --port 8000 \
  --tokenizer <path-to-paligemma_tokenizer.model> \
  --image-keys observation/image,observation/wrist_image \
  --state-key observation/state \
  --policy-options '{"model_type":"pi05","num_views":2,
     "norm_stats":"<path-to-model>/assets/physical-intelligence/libero/norm_stats.json"}'
```

The server is serial (one request at a time) because the engine handle is
thread-bound; run one server per card. A request that carries a fixed `"noise"`
latent is reproducible within that server. See
[MUSA serving](doc/musa-backend.md#serving-on-musa) for the load-bearing flags
on OpenPI exports.

## Benchmarks

Run benchmarks from the repository root so `configs/tuning` resolves. Use
`--execution require-graph` for the published numbers and do not run two
measurements on the same card concurrently.

PI0.5, M1000, INT8 W8A8 (best):

```bash
APXINF_INT8_EQUALIZATION=configs/pi05_int8_equalization_q50_g60_d60.json \
python scripts/bench_pi05_musa.py --layer l0,l1 \
  --checkpoint <checkpoint> --device musa:0 --model-variant int8_dynamic \
  --execution require-graph --tactics configs/tuning/musa/m1000-mp22 \
  --warmup 5 --samples 20 --reference <gold-bundle> \
  --out <out>/pi05-m1000-int8.json
```

PI0.5, MTT S5000, static FP8 (best):

```bash
python scripts/bench_pi05_musa.py --layer l0,l1 \
  --checkpoint <checkpoint> --device musa:0 --model-variant fp8_static \
  --calibration <calibration.json> --execution require-graph \
  --warmup 5 --samples 20 --reference <gold-bundle> \
  --out <out>/pi05-s5000-fp8.json
```

GR00T N1.7, MTT S5000, static FP8 (best; repeat three times and take the median):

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

For M1000 use `APXINF_MUSA_ARCH=mp_22` and `--precision bf16`. The shared
database at `configs/tuning/musa/` is loaded by default; pass `--tactics` only
to name a different directory. The scripts write JSON reports; generated
results are not part of this repository.

## LIBERO evaluation

The evaluator runs the policy in process:

```bash
python scripts/eval_libero.py --backend in-process --device musa:0 \
  --model-dir <checkpoint> \
  --norm-stats <path-to-norm-stats.json> \
  --precision bf16 --action-horizon 10 \
  --suite libero_10 --tasks all --trials-per-task 50 \
  --results-jsonl <out>/results.jsonl --summary-json <out>/summary.json
```

The published accuracy uses `lerobot/pi05_libero_base`; its normalization
statistics were lost upstream, so download OpenPI's LIBERO `norm_stats.json`
and pass it with `--norm-stats`. FP8 evaluation uses `--precision fp8_static
--calibration <profile>`. No MUSA LIBERO success-rate result is published here.

## Documentation

MUSA-specific authorities:

- [MUSA backend](doc/musa-backend.md) — build, generations, BF16/INT8/FP8 routes, capture, tactics and performance.
- [GR00T N1.7](doc/gr00t-n1.7.md) — model scope, MUSA runner, FP8 calibration and benchmark.
- [PI0.5 FP8 calibration](doc/pi05-fp8-calibration.md) — calibration JSON, observation sampling and loading.
- [TileLang kernels](doc/tilelang-kernels.md) — definitions, generation, inventory and dispatch.
- [MUSA profiling with MTTX](doc/pi05-mttx.md) — markers, `msys` capture and known reading defects.
- [apxinf-musa status](crates/apxinf-musa/README.md) — backend status summary.
- [Tuning databases](configs/tuning/README.md) — layout, binding and autotune.

## License

Apache 2.0. Vendored third-party components retain their own licenses; see
`LICENSE` and `NOTICE`.

### OpenWAM hybrid core (experimental)

A fixed-shape BF16 joint video/action transformer core and thin C ABI are available
for hybrid OpenWAM validation. Resource preparation, checkpoint identity checks,
reference generation and benchmark commands are documented in
[OpenWAM hybrid inference](doc/openwam-hybrid.md). This is a fixed-condition
benchmark integration, not a replacement for the official robot policy server.

## OpenWAM fixed-shape BF16 hybrid core (experimental)

This repository includes an experimental MUSA hybrid inference path for OpenWAM.
It replaces the fixed-shape 30-layer joint video/action transformer body with a
MUSA-native core while keeping OpenWAM responsible for input preparation, output
heads, diffusion scheduling, and optional VAE decoding. A thin C ABI connects the
native body to the official PyTorch pipeline.

The validated contract is BF16, batch size 1, 30 layers, 1080 video tokens, 32
action tokens, 513 context tokens, and the 384×320 / 33-frame fixture. The current
acceptance uses a local step-100 numerical checkpoint without an active normalizer;
raw actions are not executable robot commands. Model weights, fixtures, and MUSA
SDK binaries are not committed.

Resource preparation, checkpoint/layout/hash validation, an independent PyTorch
gold path, build commands, benchmark commands, measured boundaries, and known
limitations are documented in [OpenWAM hybrid inference](doc/openwam-hybrid.md).
This integration does not replace the official OpenWAM policy server and does not
claim arbitrary dynamic prompts, video-pixel equivalence, closed-loop task success,
or RTX 5090-equivalent performance.
