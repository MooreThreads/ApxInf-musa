"""Prepare Guangyan/HOST and its Wan conditioning weights for CheckpointReader.

Run offline on the conversion host with CPU PyTorch, PyYAML and safetensors.
The tokenizer directory is the checkpoint's google/umt5-xxl directory.
"""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import torch
import yaml
from safetensors.torch import save_file


def load_state(path):
    return torch.load(path, mmap=True, weights_only=True, map_location="cpu")


def tensors(host_dir, wan_dir):
    state = load_state(host_dir / "model.pt")
    for group in ("mot", "proprio_encoder", "progress_encoder", "progress_decoder", "visual_encoder"):
        for key, tensor in state[group].items():
            yield f"{group}.{key}", tensor

    vae = load_state(wan_dir / "Wan2.2_VAE.pth")
    for key, tensor in vae.get("model_state", vae).items():
        yield f"vae.model.{key}", tensor

    encoder = load_state(wan_dir / "models_t5_umt5-xxl-enc-bf16.pth")
    for key, tensor in encoder.items():
        yield f"text_encoder.{key}", tensor


def write_shards(items, directory):
    index = {}
    shard = {}
    used = 0
    number = 0

    def flush():
        nonlocal number
        number += 1
        filename = f"model-{number:05d}.safetensors"
        save_file(shard, directory / filename)
        index.update(dict.fromkeys(shard, filename))
        shard.clear()

    for name, tensor in items:
        if name in index or name in shard:
            raise ValueError(f"duplicate HOST tensor {name}")
        if tensor.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"unexpected dtype for {name}: {tensor.dtype}")
        size = tensor.numel() * tensor.element_size()
        if shard and used + size > 512 * 1024**2:
            flush()
            used = 0
        shard[name] = tensor.contiguous()
        used += size
    if shard:
        flush()
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host_dir", "wan_dir", "tokenizer_dir", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    config = yaml.safe_load((args.host_dir / "config.yaml").read_text())
    target = config["model"]["_target_"]
    if target != "self_grounded_prediction.runtime.create_self_grounded_predictor":
        raise ValueError(f"unsupported HOST constructor {target!r}")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        package = Path(temp) / "checkpoint"
        package.mkdir()
        (package / "config.json").write_text(json.dumps({**config, "model_type": "host"}, indent=2))
        for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "spiece.model"):
            shutil.copyfile(args.tokenizer_dir / name, package / name)
        write_shards(tensors(args.host_dir, args.wan_dir), package)
        os.rename(package, args.output)


if __name__ == "__main__":
    main()
