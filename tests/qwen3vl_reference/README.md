# qwen3vl reference dumps

HuggingFace-transformers reference activations + greedy token IDs used by
ApxInf unit tests as the bit-exact/bf16-tolerance correctness gate.

Regenerate with:
```
python scripts/hf_reference_dump.py
```
Requires `transformers`, `torch`, `accelerate`, `pillow`, and a CUDA GPU.

## Files

| File | Prompt | Notes |
|------|--------|-------|
| `tinyllama_text.npz` | "The capital of Canada is" | Sanity baseline: fp32 model in bf16 dtype. |
| `qwen3vl_text.npz`   | "The capital of Canada is" (chat-templated) | Text-only path through Qwen3-VL. |
| `qwen3vl_image.npz`  | Synthetic 336×336 image + "Describe this image in one short sentence." | End-to-end vision + text. |

## Keys per file

Every file:
- `tokens[int64, seq]` — input token IDs (already chat-templated where applicable).
- `post_embedding_last[f32, hidden]` — post-`embed_tokens` at the final position.
- `hidden_L{i}_last[f32, hidden]` — per-layer hidden state (last position) at `i` = 0, mid, last.
- `layer_indexes[int64, 3]` — the three layer indexes captured, sorted.
- `post_final_norm_last[f32, hidden]` — post-final-RMSNorm at the final position.
- `logits_last[f32, vocab]` — full logits at the final position.
- `greedy_tokens[int64, 10]` — first 10 greedy tokens after the prompt.
- `prompt[U*]`, `decoded[U*]` — human-readable strings for debugging.

`qwen3vl_image.npz` additionally has:
- `image_pixel_values[f32, tokens*t, 3*p*p]` — preprocessor output.
- `image_grid_thw[int64, 1, 3]` — the `[T, H, W]` grid.
- `vision_primary[f32, tokens_after_merge, out_hidden]` — primary vision embedding sequence.
- `vision_deepstack_{k}[f32, tokens_after_merge, out_hidden]` — deepstack embeddings for k=0,1,2.

## Tolerances

- Post-embedding: exact match.
- Per-layer hidden state: max_abs < 5e-2, mean_abs < 5e-3 in bf16.
- Final logits: argmax exact; top-5 overlap.
- Greedy tokens: exact match for the first 10.

## Reproduce the native M1000 regression suite (2B BF16)

Use the same Qwen3-VL-2B-Instruct checkpoint for reference generation and native
inference. There are **two different oracles**: Hugging Face for accuracy, and
an older generic-MUSA implementation for the saved-baseline comparison.

From the current repository root, fetch the pinned legacy runner and prepare a
directory for the fixtures:

```bash
export FIX="$PWD/devlocal/qwen3vl/native-fixtures"
mkdir -p "$FIX"
git fetch --no-tags https://github.com/MooreThreads/ApxInf-musa.git refs/pull/11/head
export QWEN_LEGACY_REV=106634cde0c8a2621388fbf62b4dc5eefe49a7f8
```

Prepare the HF NPZs. In a CUDA environment
with the Python dependencies above, run `python scripts/hf_reference_dump.py
--only qwen3vl_text` and `python scripts/hf_reference_dump.py --only qwen3vl_image`
(with `APXINF_QWEN3VL_MODEL_DIR` set there), then copy the NPZs to the M1000.
Alternatively, use the corrected text reference from PR #11 and the repository
image reference **without overwriting either**:

```bash
git show "$QWEN_LEGACY_REV:tests/qwen3vl_reference/qwen3vl_text.npz" > "$FIX/text.npz"
cp tests/qwen3vl_reference/qwen3vl_image.npz "$FIX/image.npz"
```

If you regenerated them on CUDA, put them at `$FIX/text.npz` and `$FIX/image.npz`
instead. The original text NPZ in the repository root's reference directory
predates the cached-decode `cache_position` fix; do not use it as the 10-token
text oracle. The conversion below requires only Python and NumPy:

```bash
python scripts/check_qwen3vl_musa.py "$FIX/text.npz" --export-native "$FIX"
python scripts/check_qwen3vl_musa.py "$FIX/image.npz" --export-native "$FIX"
export APXINF_QWEN3VL_MODEL_DIR=/path/to/Qwen3-VL-2B-Instruct
export QWEN_GENERATION_FIXTURES="$FIX"            # text/image JSON and <f4 logits
export QWEN_VISION_FIXTURE_DIR="$FIX/vision"      # input.json, primary + three DeepStack <f4 files
export QWEN_IMAGE_INPUT="$FIX/image.json"
export QWEN_IMAGE_BASELINE="$FIX/legacy-image.json"
```

On M1000 with the MUSA SDK/toolchain configured, generate the **legacy** JSON
using the pinned generic runner, not the code under test or HF logits. Use a
separate Cargo target directory to avoid stale native objects across revisions:

```bash
legacy=$(mktemp -d "$FIX/legacy-src.XXXXXX")
git archive "$QWEN_LEGACY_REV" | tar -x -C "$legacy"
(cd "$legacy" && CARGO_TARGET_DIR="$FIX/legacy-target" cargo run --release \
  -p apxinf-model --features musa --example qwen3vl_musa_check -- \
  "$APXINF_QWEN3VL_MODEL_DIR" "$QWEN_IMAGE_INPUT" "$QWEN_IMAGE_BASELINE")
cargo test --release -p apxinf-model --features musa --test qwen3vl_musa_native \
  -- --include-ignored --test-threads=1 --nocapture
```

The generation test checks the full last-position HF logits (cosine > 0.999),
argmax, top-five membership, and the greedy sequence for both modalities. The
saved-baseline test separately compares against the pinned MUSA run. Generated
files and old build outputs belong under `devlocal/`, not in the source diff.
