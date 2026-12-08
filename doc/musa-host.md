# HOST inference on MUSA

ApxInf runs the Fairino Self-Grounded Predictor on KE300 M1000 (MP22) and S5000 (MP31). The default BF16 policy uses a 32-step action horizon, two progress denoising steps and twelve joint steps. It returns a normalized `[32,22]` action array.

## Prepare the checkpoint

With the MUSA SDK, Rust and maturin in the active environment, install the frontend and build the extension. Use `mp_31` on S5000 or `mp_22` on M1000.

~~~sh
python -m pip install -e ./python/apxinf
(cd crates/apxinf-py && APXINF_MUSA_ARCH=mp_31 maturin develop --release --no-default-features --features musa,extension-module)
~~~

Export the HOST model directory (model.pt and config.yaml), the Wan directory containing the VAE and UMT5 weights, and the UMT5 tokenizer into a new or empty output directory.

~~~sh
python scripts/prepare_host_checkpoint.py ./host-fairino ./wan ./umt5-tokenizer ./host-checkpoint
~~~

## Run the default policy

```python
from apxinf import AutoPolicy

policy = AutoPolicy.from_pretrained("./host-checkpoint")
actions = policy.infer({
    "current": current_rgb, "task_video": task_rgb,
    "prompt": instruction, "state": state,
})["actions"]
policy.close()
```

The RGB input layouts are `[2,224,224,3]` for current views and `[T,2,224,224,3]` for the reference clip. Use uint8, left camera first, T = 4k+1, and 20 normalized state values. The policy tokenizes the prompt and applies the checkpoint’s vision preprocessing. Use the originating dataset's normalization statistics to convert actions to actuator units.

## Implementation

- The native runner encodes both camera views with DINO and SigLIP, reference frames with the causal Wan VAE, and the prompt with UMT5. Video and action experts execute both stages of the model on MUSA.
- The runner caches time conditioning for the fixed schedule and writes grouped attention outputs directly into their destination rows. On MP22, the optimized joint video FFN down projection uses a shape-specific BF16 assembly kernel.
- Autotuning measures missing BF16 denoising GEMM shapes before graph capture. A matching device and toolkit reuse the strategy cache under `$XDG_CACHE_HOME/apxinf/host` (or `~/.cache/apxinf/host`). MP31 selects between muBLAS and muDNN. Graph replay updates current inputs and reuses unchanged prompt and reference-video conditioning.

## Default and reference measurements

H=32, 21 reference frames, fixed RGB inputs and noise. L1 measures RGB request to CPU actions after 3 warmups, using 15 timed requests. Cosine similarity is computed over all 704 action values against the same device’s PyTorch BF16 10+20 action. The M1000 rows are archived baseline measurements.

| Device | BF16 configuration | L1 P50 (ms) | Cosine |
|---|---|---:|---:|
| S5000 GPU 7 | PyTorch eager 10+20 | 4649.378 | 1 |
| S5000 GPU 7 | ApxInf graph 10+20 baseline | 2825.720 | 0.99998420 |
| S5000 GPU 7 | **ApxInf graph 2+12 default** | **940.576** | **0.99922142** |
| M1000 | PyTorch eager 10+20 | 97956 | 1 |
| M1000 | ApxInf graph 10+20 baseline | 47949 | 0.99998705 |

Run the default benchmark with fixtures and a PyTorch reference from the same device:

```bash
python scripts/bench_host_rgb.py --checkpoint ./host-checkpoint \
  --inputs reference-inputs.npz --noise noise-h32.npz \
  --reference-action torch-h32-10-20.npy --output default.json
```

To reproduce the ApxInf BF16 baseline, use the same command with `--output baseline.json` and add `--progress-steps 10 --joint-steps 20 --no-host-optimize --no-autotune`. In Python the corresponding options are `progress_steps=10, num_steps=20, host_optimize=False, autotune=False`.
