#!/usr/bin/env python3
"""Compare the MUSA π0-FAST runtime against the PyTorch-eager reference tokens.

The reference JSON comes from `scripts/pi0fast_torch_reference.py`; this builds
the same observation (the two views the caller supplies, NHWC) and runs
`infer_action_tokens_rgb`, then compares the prefix of the decoded stream token
by token. A reference recorded with `--image-file` carries its PNGs under
`input.image_files`, resolved from the repository root. It needs the
`apxinf_py` wheel on the machine that owns the M1000. The two streams fork at
step 146 of the checked-in synthetic frame (the reference itself is undecidable
there); pass `--expect-fork 146 --compare-tokens 256` to accept that fork as
known.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import apxinf_py

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_png_views(files: list[str], views: int, image_size: int) -> np.ndarray:
    from PIL import Image

    paths = files * views if len(files) == 1 else files
    if len(paths) != views:
        raise SystemExit(f"need one or {views} image files, got {len(paths)}")
    frames = []
    for path in paths:
        resolved = Path(path)
        if not resolved.is_absolute():
            resolved = REPO_ROOT / resolved
        with Image.open(resolved) as handle:
            frame = handle.convert("RGB")
            if frame.size != (image_size, image_size):
                raise SystemExit(
                    f"{resolved} is {frame.size}, expected {image_size}x{image_size}"
                )
            frames.append(np.asarray(frame, dtype=np.uint8))
    return np.stack(frames)


def build_rgb(views: int, image_size: int, document: dict) -> np.ndarray:
    image = document["image"]
    if image == "file":
        files = document.get("image_files")
        if not files:
            raise SystemExit("reference says image=file but carries no image_files")
        return load_png_views(files, views, image_size)
    size = views * image_size * image_size * 3
    if image == "const":
        return np.full(size, 128, np.uint8).reshape(views, image_size, image_size, 3)
    index = np.arange(size, dtype=np.uint64)
    return (((index * 37 + (index >> 5) * 11) % 256).astype(np.uint8)).reshape(
        views, image_size, image_size, 3
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--device", default="musa:0")
    # The port and the reference fork at step 146 of this frame: the reference
    # itself is unstable there -- its KV-cache and recompute variants pick
    # different ids -- so compare before the fork and still report where it
    # lands.
    parser.add_argument("--compare-tokens", type=int, default=128)
    parser.add_argument(
        "--expect-fork",
        type=int,
        default=None,
        help="accept a first divergence at this step as the known BF16 fork",
    )
    args = parser.parse_args()

    with open(args.reference) as handle:
        reference = json.load(handle)
    expected = reference["tokens"]
    document = reference["input"]

    started = time.time()
    model = apxinf_py.ModelRunner.load("pi0_fast-cuda", args.checkpoint, device=args.device)
    print(f"load {time.time() - started:.1f}s views={model.num_views} image={model.image_size}", flush=True)

    rgb = build_rgb(model.num_views, model.image_size, document)
    ids = np.asarray(document["token_ids"], np.uint32)
    started = time.time()
    decoded = np.asarray(model.infer_action_tokens_rgb(rgb, "nhwc", ids, stop_token=None))
    print(f"infer {time.time() - started:.1f}s n={decoded.size}", flush=True)
    # No stop token is passed, so a short stream is a decode bug, not an early
    # stop; comparing the shared prefix would otherwise report MATCH.
    if decoded.size < len(expected):
        print(
            f"MISMATCH: decoded {decoded.size} of {len(expected)} tokens; "
            "no stop token was requested"
        )
        return 1

    steps = min(len(expected), decoded.size)
    compared = min(steps, args.compare_tokens)
    actual = decoded[:steps].tolist()
    print("reference:", expected[:compared])
    print("musa     :", actual[:compared])
    fork = next((index for index in range(steps) if expected[index] != actual[index]), None)
    print(f"first divergence: step {fork}" if fork is not None else "no divergence")
    if args.expect_fork is not None:
        if fork is None and decoded.size >= compared:
            print(f"MATCH: {compared} compared tokens; no divergence")
            return 0
        if fork == args.expect_fork and decoded.size >= compared:
            print(f"MATCH: {compared} compared tokens; known fork at step {fork} as expected")
            return 0
        got = "no divergence" if fork is None else f"step {fork}"
        print(
            f"MISMATCH: expected the first divergence at step {args.expect_fork}, "
            f"got {got} (decoded {decoded.size} of {compared})"
        )
        return 1
    mismatches = [
        (index, want, got)
        for index, (want, got) in enumerate(zip(expected[:compared], actual[:compared]))
        if want != got
    ]
    if mismatches or decoded.size < compared:
        print(f"MISMATCH: {len(mismatches)} of {compared} steps differ, decoded {decoded.size} tokens")
        for index, want, got in mismatches[:16]:
            print(f"  step {index}: reference {want}, musa {got}")
        return 1
    print(f"MATCH: {compared} of {compared} tokens")
    return 0


if __name__ == "__main__":
    sys.exit(main())
