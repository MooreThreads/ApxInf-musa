# Fast-WAM MUSA wheel benchmark

`bench_apxinf_musa_wheel.py` is the fixed-profile benchmark and correctness
checker for the installed `apxinf_py` wheel. It intentionally has no prompt
option: the current profile consumes the cached `context` and `context_mask`
captured by the official Torch eager reference.

The script accepts all three execution paths (`fast`, `idm`, `joint`), verifies
that fixture/reference inputs and fixed noise are identical, discards warmups,
reports the Rust-reported synchronized action latency, checks exact repeated
outputs, and compares only the complete request's final normalized actions.
Video latent/decoded-video values may remain in reference artifacts for
diagnostics, but are not correctness gates.

The Fast-WAM model and Python binding are implemented for the fixed BF16
profile. The binding exposes:

```python
model = apxinf_py.ModelRunner.load("fastwam", checkpoint, ...)
model._infer_fastwam_preprocessed(
    input_image, context, context_mask, proprio, action_noise,
    video_noise=video_noise_or_none,
)
```

`ModelRunner.load("fastwam", ...)` returns a MUSA `FastWamRunner`, not a VLA
runner. Rust callers use `apxinf_model::musa_fastwam::load` and `FastWamRequest`
instead of `AutoModel::load_model` and `VlaMetadata`. Bind CPU inputs once with
`bind` (Python: `prepare_fastwam_preprocessed`); binding another sample updates
the same device addresses before replay. Fast requires no video noise; IDM and
Joint require it. Both action-only and full-output inference honor `execution`;
only the full-output method decodes/transfers video, outside the action benchmark.

For tuned BF16 benchmarks pass `--tactics path/to/tactics.json` (a file, not
a directory). To measure from scratch use a new file and add `--autotune`.
With `--execution require-graph` missing shapes are measured during preflight,
not capture or replay; the first warmup then includes tuning. Keep per-run
files separate from the shipped hardware baseline.

The return value may be actions, `(actions, video)`, or a mapping containing
`normalized_actions` and an optional `video_latents`/`decoded_video`. All
returned arrays must be synchronized NumPy arrays; otherwise the wall-clock
measurement would only cover asynchronous launch.

Select the fixed profile by mode; architecture JSON and PI0.5 overrides are rejected. For example:

```bash
cd path/to/ApxInf
python scripts/fastwam/bench_apxinf_musa_wheel.py \
  --checkpoint devlocal/fastwam-apxinf \
  --mode joint \
  --fixture devlocal/reference/joint-musa-uncond \
  --reference devlocal/reference/joint-musa-uncond \
  --device 0 --execution eager \
  --output devlocal/fastwam-musa/results/joint-musa-wheel.json
```

From the same repository root, with the ApxInf Python environment active:

```bash
python -m unittest discover -s scripts/fastwam/tests -v
```

The action gates match the existing BF16 GR00T wheel benchmark. The wheel
benchmark prepares inputs once on MUSA and reports timing from Rust, so the timed interval
includes action D2H just like the official `infer_action()` return path, but excludes
PyO3 input conversion, H2D, Python call overhead, NumPy materialization, and video
auxiliary transfers. Set `MUSA_VISIBLE_DEVICES` to
one currently idle physical GPU and keep `--device 0`; `musa:0` is the process-local
logical device, not a request for physical GPU0.

The prepared plan captures the Wan VAE encoder and DiT separately. In all three modes
the two sessions run serially over one fixed 7 GiB arena. There is no workspace-size
setting. The VAE latent is copied to a stable buffer outside the arena before DiT
reuses the storage. The arena size is not the process's total device memory. The VAE
keeps math SDPA; Fast DiT defaults to
muDNN masked `RunFlash`, and IDM/Joint can opt in. All three modes request BF16 Linear with bias, independently
of architecture or toolkit version. muDNN uses its bias epilogue when supported;
otherwise Linear keeps the selected GEMM provider and adds the bias separately,
including on the muBLAS `GemmEx` path. Activation and residual operations are unchanged.
The VAE
implements zero padding by concatenating zero rows cached during preflight.
`--execution require-graph` requires both captures to succeed; `prefer-graph`
allows eager fallback, and `eager` disables capture. Use MUSA 5.3.0 consistently for Torch
reference generation and ApxInf execution; references generated with MUSA 5.1/5.2
must be regenerated before parity or performance comparison.

### Fast optimization switches

The model reads these `APXINF_FASTWAM_` variables at load time (`0` = off, `1` = on). The table describes Fast; the benchmark JSON `optimizations` records the runtime's effective flags, not the caller's environment.

All switches default off in IDM/Joint. IDM supports all Fast switches: `VIDEO_SINGLE_TIME_ROW` and last-layer trimming only affect its final zero-time cache prefill, not its 20 video updates. Joint ignores `ACTION_FIXED_VIDEO_KV` and `VIDEO_SINGLE_TIME_ROW`; `VIDEO_PACKED_QKV_LAST_LAYER_KV_ONLY` selects packed video QKV + post only (Joint has no cache prefill and never trims the last layer). Joint joins both experts' Q/K/V per layer each step. Both modes can reuse action text/proprio context and its cross K/V within a request; Joint never caches evolving video self K/V across steps.

| Suffix | Path | Default |
|---|---|---:|
| `DIT_FLASH` | Masked Flash instead of math for DiT self/mixed and cross attention only | 1 in Fast, otherwise 0 |
| `RMS_ROPE` | Self Q/K RMSNorm, learned weight, RoPE and output layout | 1 in Fast, otherwise 0 |
| `ACTION_LAYER_MOD` | Action LayerNorm and modulation | 0 |
| `JOIN_HEADS` | Head-wise video/action K and V joins | 0 |
| `GATE_RESIDUAL` | Gated residual add | 0 |
| `ACTION_CROSS_KV_CACHE` | Cache action cross-attention K/V per request | 0 |
| `ACTION_PACKED_QKV_POST` | Action self-attention: upload only packed QKV weights, run one wide GEMM, then one fused Q/K RMSNorm + RoPE and V layout kernel | 0 |
| `VIDEO_PACKED_QKV_LAST_LAYER_KV_ONLY` | Use packed video QKV plus fused post-processing; on the last prefill layer keep its K/V cache write while skipping video self-attention and all post-attention blocks | 0 |
| `VIDEO_CROSS_KV` | Pack video cross-attention context K/V projections into one GEMM, then split the result before K normalization and V layout conversion | 0 |
| `VIDEO_CROSS_KV_CACHE` | IDM/Joint only: embed video text/proprio context once per request and refresh one fixed cross K/V pair per layer, including on Graph replay; independent of packed projections. Never caches video self K/V. | 0 |
| `FIRST_FRAME_SELF_KV` | IDM/Joint video denoising only; requires packed video QKV. Step 0 refreshes full per-layer K/V and the final observation-frame tokens for this request. Later steps recompute only future rows inside the blocks, using the original RoPE positions and all keys. The video head and IDM final prefill retain full geometry. | 0 |
| `ACTION_CONTEXT_CACHE` | Compute action condition embedding once per request | 0 |
| `ACTION_FIXED_VIDEO_KV` | Requires `ACTION_PACKED_QKV_POST=1`. Write each layer’s video prefix once per request; the fused post writes the action suffix directly each step | 0 |
| `VIDEO_SINGLE_TIME_ROW` | Evaluate the Fast observed frame's uniform zero time on one row; broadcast only its modulation, not the video tokens | 0 |
| `CROSS_OUTPUT_RESIDUAL` | Fast video/action cross output only: select muDNN `RunWithBiasAdd` with a separate residual (`beta=1`) and output. Off keeps the selected Linear provider and separate BF16 Add. Not bitwise equivalent. | 0 |

All three modes compute the time embedding once per expert preparation and pass it directly to the modulation projection; there is no cross-timestep cache.
For a single modulation row, all three modes view `[1,6,D]` as `[6,D]` without moving data. Multiple rows still require a permutation.

Switch selection does not check GPU generation or MUSA runtime version. Test the selected kernels on the target device; set `APXINF_FASTWAM_DIT_FLASH=0` to explicitly select math attention if needed. An expert with its packed QKV switch off uploads only split self-attention Q/K/V weights and immediately post-processes each projection. Unset the retired `APXINF_FASTWAM_ACTION_PACKED_QKV`, `APXINF_FASTWAM_ACTION_QKV_POST`, `APXINF_FASTWAM_FUSION_STAGE`, and `APXINF_FASTWAM_OPT_STAGE` when using a new wheel.

Convert the two official pickle checkpoints once in the trusted Torch eager
environment before loading them from Rust. From the repository root, set
`checkpoints` to the directory containing the official checkpoint files:

```bash
checkpoints=path/to/checkpoints
python scripts/fastwam/convert_checkpoint.py \
  --model "$checkpoints/fastwam_release/libero_uncond_2cam224.pt" \
  --vae "$checkpoints/Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth" \
  --output devlocal/fastwam-apxinf
```

The converter rejects topology/dtype drift, verifies the released model hash,
transposes only verified Linear matrices to ApxInf's `[input,output]` layout,
casts the official F32 VAE source to the official BF16 inference dtype, and
writes separate indexed `model/` and `vae/` SafeTensors assets plus
`fastwam-conversion.json`. Product inference never evaluates PyTorch pickle.

The timing boundary also follows the official Fast-WAM
[`scripts/dryrun_fastwam.py`](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/scripts/dryrun_fastwam.py):
warm up first, synchronize before and after each inference, and report repeated
host-observed completion times. The official script uses random Torch/CUDA
inputs; this wheel script adds fixed MUSA eager artifacts and parity checks.
