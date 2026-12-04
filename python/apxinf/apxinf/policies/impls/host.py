"""HOST normalized-action policy for two vertically stacked camera views on MUSA."""
from __future__ import annotations

import html
import time
from pathlib import Path
from typing import Mapping

import numpy as np

from ..registry import register_policy


def _normalized_rgb(value):
    image = np.asarray(value)
    if image.dtype == np.uint8:
        return np.ascontiguousarray(image.astype(np.float32) / 127.5 - 1)
    if not np.issubdtype(image.dtype, np.floating) or not np.isfinite(image).all():
        raise ValueError("HOST images must be uint8 RGB or finite normalized floats")
    if image.min() < -1 or image.max() > 1:
        raise ValueError("normalized HOST images must be in [-1,1]")
    return np.ascontiguousarray(image, dtype=np.float32)


def _views(current, task_video):
    current, task_video = np.asarray(current), np.asarray(task_video)
    if current.shape == (2, 224, 224, 3):
        current = current.reshape(448, 224, 3).transpose(2, 0, 1)[None]
    if current.shape != (1, 3, 448, 224):
        raise ValueError("HOST current must be [2,224,224,3] or [1,3,448,224]")
    if task_video.ndim == 5 and task_video.shape[1:] == (2, 224, 224, 3):
        task_video = task_video.reshape(-1, 448, 224, 3).transpose(3, 0, 1, 2)
    if (task_video.ndim != 4 or task_video.shape[0] != 3
            or task_video.shape[2:] != (448, 224) or task_video.shape[1] % 4 != 1):
        raise ValueError("HOST task_video must be [T,2,224,224,3] or [3,T,448,224], T=4k+1")
    return _normalized_rgb(current), _normalized_rgb(task_video)


@register_policy("host")
@register_policy("host-musa")
class HOSTPolicy:
    """Run HOST with normalized 20-D proprioception and return normalized action chunks.

    Each observation supplies `current`, `task_video`, `state` and `prompt`.
    The two views are ordered top first. Pass the already selected task video
    window. Inputs may supply pretokenized UMT5 `token_ids` in place of a prompt.
    Outputs use the checkpoint's normalized action representation.
    """

    def __init__(self, model_runner, *, tokenizer=None, num_steps=12, num_video_frames=5, progress_steps=2):
        if num_steps < 1 or progress_steps < 1 or num_video_frames % 4 != 1 or num_video_frames < 1:
            raise ValueError("HOST requires positive steps and 4k+1 generated frames")
        self.model_runner = model_runner
        self.tokenizer = tokenizer
        self.progress_steps = progress_steps
        self.num_steps = num_steps
        self.num_video_frames = num_video_frames
        self.metadata = {"model_type": "host", "action_horizon": getattr(model_runner, "action_horizon", 32), "action_dim": 22,
                         "num_views": 2, "action_domain": "normalized"}

    @classmethod
    def from_pretrained(cls, model_dir, *, model_runner=None, tokenizer=None,
                        device="musa:0", precision="bf16", seed=0,
                        num_steps=12, num_video_frames=5, execution="require-graph", progress_steps=2, action_horizon=None,
                        host_optimize=True, autotune=True, tactics=None):
        """Load a directory produced by scripts/prepare_host_checkpoint.py."""
        if model_runner is None:
            from apxinf_py import ModelRunner
            model_runner = ModelRunner.load("host", str(model_dir), device=device,
                                            precision=precision, sampling_seed=seed, execution=execution,
                                            action_horizon=action_horizon,
                                            autotune=autotune, tactics=tactics, host_optimize=host_optimize)
        if tokenizer is None:
            from apxinf_py import HfTokenizer
            tokenizer = HfTokenizer.from_file(Path(model_dir) / "tokenizer.json")
        return cls(model_runner, tokenizer=tokenizer, num_steps=num_steps,
                   num_video_frames=num_video_frames, progress_steps=progress_steps)

    def infer(self, observation: Mapping, *, noise=None, seed=None):
        """An optional noise mapping contains exact video, action and progress arrays."""
        start = time.perf_counter()
        current, task = _views(observation["current"], observation["task_video"])
        state = np.asarray(observation["state"], dtype=np.float32)
        if state.shape not in ((20,), (1, 20)) or not np.isfinite(state).all():
            raise ValueError("HOST state must contain 20 finite normalized features")
        if "token_ids" in observation:
            ids = list(observation["token_ids"])
        else:
            prompt = observation["prompt"]
            if not isinstance(prompt, str):
                raise ValueError("HOST prompt must be a string")
            try:
                from ftfy import fix_text
            except ImportError:
                pass
            else:
                prompt = fix_text(prompt)
            prompt = " ".join(html.unescape(html.unescape(prompt)).split())
            ids = self.tokenizer.encode_with_special_tokens(prompt, True)
            if len(ids) > 512:
                ids = ids[:511] + [1]
        if not 1 <= len(ids) <= 512 or ids[-1] != 1:
            raise ValueError("HOST requires 1..512 UMT5 token IDs ending with EOS")
        kwargs = {}
        if noise is not None:
            if seed is not None or set(noise) != {"video", "action", "progress"}:
                raise ValueError("provide a seed or the three HOST noise arrays")
            for name, values in noise.items():
                kwargs[name + "_noise"] = np.ascontiguousarray(values, dtype=np.float32)
        model_start = time.perf_counter()
        actions = self.model_runner.infer_host(
            current, task, np.ascontiguousarray(state.reshape(1, 20)), ids,
            num_steps=self.num_steps, num_video_frames=self.num_video_frames, progress_steps=self.progress_steps,
            seed=seed, **kwargs,
        )
        end = time.perf_counter()
        return {"actions": actions, "timing": {"model_ms": 1000 * (end - model_start),
                                               "total_ms": 1000 * (end - start)}}

    def close(self):
        self.model_runner = None
