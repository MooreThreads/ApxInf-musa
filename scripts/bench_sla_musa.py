#!/usr/bin/env python3
"""SLA L0/L1 latency from explicit bundle inputs; never scores PI0.5 debug outputs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_inputs(path, config):
    with np.load(path, allow_pickle=False) as data:
        images = data['images']
        tokens = data['token_ids']
        noise = data['noise']
        if images.shape != (config['num_views'], 3, 224, 224):
            raise ValueError('bundle image geometry does not match SLA checkpoint')
        if not np.isfinite(images).all() or np.any(np.abs(images) > 1):
            raise ValueError('images must be finite normalized RGB in [-1, 1]')
        if tokens.ndim != 1 or not tokens.size or tokens.dtype.kind not in 'iu':
            raise ValueError('token_ids must be a nonempty integer vector')
        if np.any(tokens < 0) or np.any(tokens >= 257152):
            raise ValueError('token_ids outside SLA vocabulary')
        if noise.shape != (config['action_horizon'], config['action_dim']) or not np.isfinite(noise).all():
            raise ValueError('noise shape or values invalid')
        steps = config.get('num_inference_steps', config.get('num_flow_steps', 10))
        start = config.get('flow_start_time', 1.0)
        if (int(data['num_flow_steps']) != steps or
                not np.isclose(float(data['flow_start_time']), start) or
                not np.isclose(float(data['dt']), -start / steps)):
            raise ValueError('bundle solver schedule does not match checkpoint')
        # Same conversion as the PI0.5 L1 benchmark; reference must use these bytes.
        rgb = np.ascontiguousarray(np.rint((images.transpose(0, 2, 3, 1).astype(np.float32) + 1) * 127.5).clip(0, 255).astype(np.uint8))
        return rgb, np.ascontiguousarray(tokens, dtype=np.uint32), np.ascontiguousarray(noise, dtype=np.float32)


def patches_from_rgb(rgb, patch_size=14):
    """Precompute L0 patches from the exact RGB bytes used by L1, outside timing."""
    images = rgb.astype(np.float32).transpose(0, 3, 1, 2) / np.float32(255) * np.float32(2) - np.float32(1)
    views, channels, height, width = images.shape
    split = images.reshape(views, channels, height // patch_size, patch_size, width // patch_size, patch_size)
    return np.ascontiguousarray(split.transpose(0, 2, 4, 1, 3, 5).reshape(-1, channels * patch_size * patch_size))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--model-variant', choices=['bf16', 'mlp_int8'], default='bf16')
    parser.add_argument('--calibration', type=Path)
    parser.add_argument('--autotune', action='store_true')
    parser.add_argument('--tactics', type=Path)
    parser.add_argument('--inputs', type=Path, required=True, help='inputs.npz only; not a PI0.5 gold reference')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--layer', choices=['l0', 'l1'], default='l1')
    parser.add_argument('--execution', choices=['eager', 'require-graph'], default='require-graph')
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--samples', type=int, default=15)
    args = parser.parse_args()
    if args.warmup < 1 or args.samples < 1:
        parser.error('warmup and samples must be positive')
    if args.out.exists() or args.out.with_suffix('.npy').exists():
        parser.error('output exists; select a new result path')
    if args.autotune and (args.execution != 'eager' or args.tactics is None):
        parser.error('autotune requires --execution eager and --tactics DIRECTORY')
    config_path = args.checkpoint / 'config.json'
    config = json.loads(config_path.read_text())
    rgb, tokens, noise = load_inputs(args.inputs, config)
    from apxinf import ModelRunner
    from apxinf._bench import time_loop, stats
    import os
    import apxinf_py
    report = {
        'schema': 'apxinf.sla.latency.v1', 'family': 'sla', 'model_variant': args.model_variant,
        'layer': args.layer,
        'boundary': ('L0 host precomputed FP32 patches/tokens/noise to host actions; includes transfers' if args.layer == 'l0' else 'L1 host RGB/tokens/noise to host actions'),
        'calibration_sha256': digest(args.calibration) if args.calibration else None,
        'input_sha256': digest(args.inputs), 'config_sha256': digest(config_path),
        'weights_sha256': digest(args.checkpoint / 'model.safetensors'),
        'extension_sha256': digest(apxinf_py.__file__),
        'sla_environment': {k: v for k, v in os.environ.items() if k.startswith('SLA_')},
        'rgb_conversion': 'normalized NCHW float -> round((x+1)*127.5) -> NHWC uint8',
        'state_contract': 'state is already represented by supplied tokens; separate bundle state is not passed',
        'warmup': args.warmup, 'samples': args.samples,
        'autotune': args.autotune, 'tactics': str(args.tactics) if args.tactics else None,
        'accuracy': 'unscored; requires same-input SLA reference, not PI0.5 actions',
    }
    runner = ModelRunner.load('sla', args.checkpoint, device='musa:0', model_variant=args.model_variant, calibration=args.calibration, execution=args.execution, autotune=args.autotune, tactics=str(args.tactics) if args.tactics else None)
    patches = patches_from_rgb(rgb, config.get('patch_size', 14)) if args.layer == 'l0' else None
    infer = (lambda: runner._infer_patches(patches, tokens, noise)) if args.layer == 'l0' else (lambda: runner.infer_rgb(rgb, 'nhwc', tokens, noise))
    timings, outputs = time_loop(infer, args.warmup, args.samples)
    for output in outputs:
        if output.shape != noise.shape or not np.isfinite(output).all():
            raise RuntimeError('invalid actions')
        np.testing.assert_array_equal(output, outputs[0])
    actual = str(runner.execution_mode)
    if actual != ('graph' if args.execution == 'require-graph' else 'eager'):
        raise RuntimeError('unexpected execution mode')
    report.update(execution=actual, stats_ms=stats(timings), samples_ms=timings, repeat_bitwise=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out.with_suffix('.npy'), outputs[0])
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
