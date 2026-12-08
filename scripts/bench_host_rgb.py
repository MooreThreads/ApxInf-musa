#!/usr/bin/env python3
"""HOST L1 benchmark: fixed uint8 RGB to CPU actions, 3 warmups and 15 graph replays."""
import argparse
import hashlib
import html
import json
import time
from pathlib import Path

import numpy as np

from apxinf import AutoPolicy
from apxinf._bench import stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('checkpoint', 'inputs', 'noise', 'output'):
        parser.add_argument('--' + arg, required=True, type=Path)
    parser.add_argument('--progress-steps', type=int, default=2)
    parser.add_argument('--joint-steps', type=int, default=12)
    parser.add_argument('--reference-action', type=Path)
    parser.add_argument('--device-label', default='musa:0', help='Device name recorded in the result JSON')
    parser.add_argument('--action-horizon', type=int, choices=(24, 32), default=32)
    parser.add_argument('--host-optimize', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--autotune", action=argparse.BooleanOptionalAction, default=True,
                        help="Measure missing BF16 GEMM shapes before graph capture (default: enabled)")
    parser.add_argument("--tactics-dir", type=Path, help="Read or update tactics.json in this directory")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--samples", type=int, default=15)
    args = parser.parse_args()
    if args.warmup < 0 or args.samples < 1:
        parser.error("warmup must be nonnegative and samples must be positive")
    p, j = args.progress_steps, args.joint_steps

    with np.load(args.inputs) as obs:
        image, clip = obs['image'], obs['task_video']
        if image.dtype != np.uint8 or clip.dtype != np.uint8:
            raise ValueError("L1 inputs must contain original uint8 RGB pixels")
        if image.shape != (1, 3, 448, 224) or clip.ndim != 4 or clip.shape[0] != 3 or clip.shape[2:] != (448, 224):
            raise ValueError("Expected current [1,3,448,224] and task video [3,T,448,224]")
        current = np.ascontiguousarray(image[0].transpose(1, 2, 0).reshape(2, 224, 224, 3))
        video = np.ascontiguousarray(clip.transpose(1, 2, 3, 0).reshape(-1, 2, 224, 224, 3))
        state = np.ascontiguousarray(obs['state'].reshape(1, 20), dtype=np.float32)
        prompt = str(obs['prompt'].item())
    with np.load(args.noise) as noise:
        kw = {k + '_noise': np.ascontiguousarray(noise[k], dtype=np.float32) for k in ('video', 'action', 'progress')}
    if kw['action_noise'].shape != (args.action_horizon, 22):
        raise ValueError("action noise must match the requested horizon")
    start = time.perf_counter()
    policy = AutoPolicy.from_pretrained(str(args.checkpoint), model_type='host-musa', precision='bf16',
        autotune=args.autotune, tactics=args.tactics_dir,
        host_optimize=args.host_optimize,
        execution='require-graph', action_horizon=args.action_horizon, num_video_frames=5, progress_steps=p, num_steps=j)
    load_s = time.perf_counter() - start
    try:
        try:
            from ftfy import fix_text
        except ImportError:
            pass
        else:
            prompt = fix_text(prompt)
        ids = list(policy.tokenizer.encode_with_special_tokens(' '.join(html.unescape(html.unescape(prompt)).split()), True))
        if len(ids) > 512:
            ids = ids[:511] + [1]
        kw.update(num_video_frames=5, progress_steps=p, num_steps=j)
        runner = policy.model_runner
        first = None
        warm, samples = [], []
        for i in range(args.warmup + args.samples):
            start = time.perf_counter()
            action = runner.infer_host_rgb(current, video, state, ids, **kw)
            ms = 1000 * (time.perf_counter() - start)
            assert runner.execution_mode == 'graph' and action.shape == (args.action_horizon, 22) and np.isfinite(action).all()
            if first is None:
                first = action.copy()
            else:
                np.testing.assert_array_equal(first, action)
            (warm if i < args.warmup else samples).append(ms)
            print(json.dumps({'case': 'warmup' if i < args.warmup else 'sample', 'i': i, 'ms': ms}), flush=True)
        timing = stats(samples)
        del timing['p95']
        result = dict(model='HOST', device=args.device_label, precision='bf16', model_variant=runner.model_variant, host_optimize=args.host_optimize, execution=runner.execution_mode,
            autotune=args.autotune, tactics_dir=str(args.tactics_dir) if args.tactics_dir else None,
            layer='L1_rust_rgb', samples_unit='ms', progress_steps=p, joint_steps=j, load_s=load_s, warmup_ms=warm,
            samples_ms=samples, **timing, reference_frames=len(video), token_count=len(ids),
            action_horizon=args.action_horizon, action_shape=list(first.shape), normalized_rgb_path_bitwise_equal=True,
            action_sha256=hashlib.sha256(first.tobytes()).hexdigest())
        if args.reference_action:
            ref = np.load(args.reference_action).astype(np.float64)
            assert ref.shape == first.shape
            values = first.astype(np.float64)
            cosine = float(np.vdot(values, ref) / (np.linalg.norm(values) * np.linalg.norm(ref)))
            delta = values - ref
            result['reference_comparison'] = dict(
                file=args.reference_action.name, max_abs=float(np.max(np.abs(delta))),
                cosine=cosine, cosine_gate=0.999, passed=cosine >= 0.999,
            )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.output.with_suffix('.npy'), first)
        args.output.write_text(json.dumps(result, indent=2) + '\n')
        if args.reference_action and not result['reference_comparison']['passed']:
            raise RuntimeError(f"Action cosine {cosine:.8f} is below 0.999")
    finally:
        policy.close()


if __name__ == '__main__':
    main()
