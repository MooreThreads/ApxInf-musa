"""Standard SLA policy; native BF16 inference and explicit observation transforms.

The base checkpoint predicts normalized actions. Embodiment statistics are
optional only when the caller explicitly selects the normalized-domain API.
SLA Memory and robot-specific delta-action transforms are outside this policy.
"""

from pathlib import Path
import json
from collections.abc import Mapping

import numpy as np

from ...checkpoints import resolve_tokenizer
from ...processors import (
    ImageStack, Normalizer, ParseImage, Pipeline, PromptTokenizer,
    ResizeWithPad, Tokenize, Trim, Unnormalizer,
)
from ...processors.transforms import (
    ACTIONS, NORMALIZED, OBSERVATION, PROMPT, RGB, TOKEN_IDS, TRIMMED,
    Unnormalize, lookup_key,
)
from ..base import VIEW_SLOTS
from ..registry import register_policy


@register_policy("sla")
class SlaPolicy:
    """Observation → SLA native runner → action chunk, without a Python network."""

    def __init__(self, model_runner, *, input_pipeline, output_pipeline,
                 image_keys, state_key, prompt_key="prompt", action_dim,
                 normalized=False):
        self.model_runner = model_runner
        self.input_pipeline = input_pipeline
        self.output_pipeline = output_pipeline
        self.image_keys = tuple(image_keys)
        self.state_key = state_key
        self.prompt_key = prompt_key
        self.action_dim = action_dim
        self.metadata = {
            "model_type": "sla", "model_variant": "bf16",
            "action_horizon": model_runner.action_horizon,
            "action_dim": action_dim, "model_action_dim": model_runner.action_dim,
            "image_keys": list(self.image_keys), "state_key": state_key,
            "prompt_key": prompt_key, "discrete_state": True,
            "action_domain": "normalized" if normalized else "unnormalized",
        }

    @classmethod
    def from_pretrained(cls, model_dir, *, model_runner=None, device="musa:0",
                        model_variant="bf16", execution=None, tokenizer_path=None,
                        image_keys=None, state_key=None, prompt_key="prompt",
                        norm_stats=None, normalized=False, seed=0):
        """Load converted SLA weights. ``normalized=True`` requires normalized state.

        Otherwise ``norm_stats`` must explicitly name the intended embodiment's
        OpenPI quantile statistics. The policy never guesses a robot from base
        checkpoint assets. Camera keys are ordered by the checkpoint view slots.
        """
        root = Path(model_dir)
        config = json.loads((root / "config.json").read_text())
        if config.get("model_type") != "sla" or config.get("extra_frames_first"):
            raise ValueError("SlaPolicy requires a standard, non-Memory SLA checkpoint")
        if model_variant not in ("auto", "bf16"):
            raise ValueError("SLA supports BF16 only")
        if normalized and norm_stats is not None:
            raise ValueError("normalized=True and norm_stats are mutually exclusive")
        if not normalized and norm_stats is None:
            raise ValueError("name norm_stats for your embodiment, or use normalized=True")
        tokenizer = PromptTokenizer(resolve_tokenizer(root, tokenizer_path),
                                    max_token_len=config.get("max_token_len", 200),
                                    discrete_state=True)
        state_normalizer = None
        if norm_stats is not None:
            state_normalizer = Normalizer.from_norm_stats(
                path=norm_stats, key="state", dtype=np.float64)
            unnormalizer = Unnormalizer.from_norm_stats(
                path=norm_stats, key="actions", dtype=np.float64)
        if model_runner is None:
            from apxinf import ModelRunner
            model_runner = ModelRunner.load(
                "sla", root, device=device, model_variant=model_variant,
                execution=execution, sampling_seed=seed)
        keys = tuple(VIEW_SLOTS[:model_runner.num_views] if image_keys is None else image_keys)
        if len(keys) != model_runner.num_views or len(set(keys)) != len(keys):
            raise ValueError("image_keys must name each loaded SLA camera exactly once")
        if not state_key:
            raise ValueError("SLA requires a state_key for discrete state conditioning")
        width = model_runner.action_dim if normalized else unnormalizer.width
        if width > model_runner.action_dim:
            raise ValueError("action statistics are wider than the model output")
        image_pipeline = Pipeline([
            ("parse", ParseImage()), ("resize", ResizeWithPad(model_runner.image_size)),
        ])
        inputs = Pipeline([
            ("image_stack", ImageStack(image_pipeline, keys, model_runner.image_size)),
            ("tokenize", Tokenize(tokenizer, state_normalizer, state_key)),
        ])
        outputs = [("trim", Trim(width))]
        if not normalized:
            outputs.append(("unnormalize", Unnormalize(unnormalizer)))
        return cls(model_runner, input_pipeline=inputs, output_pipeline=Pipeline(outputs),
                   image_keys=keys, state_key=state_key, prompt_key=prompt_key,
                   action_dim=width, normalized=normalized)

    @property
    def action_horizon(self):
        return self.model_runner.action_horizon

    def infer(self, observation, *, noise=None):
        if not isinstance(observation, Mapping):
            raise TypeError("SLA observation must be a mapping")
        state = np.asarray(lookup_key(observation, self.state_key))
        if state.ndim != 1 or not 0 < state.size <= self.model_runner.action_dim:
            raise ValueError("SLA state must be a vector of at most 32 values")
        if not np.isfinite(state).all():
            raise ValueError("SLA state must be finite")
        data = self.input_pipeline({OBSERVATION: observation,
                                    PROMPT: lookup_key(observation, self.prompt_key)})
        if noise is None:
            noise = observation.get("noise")
        expected = (self.action_horizon, self.model_runner.action_dim)
        if noise is not None:
            noise = np.ascontiguousarray(noise, dtype=np.float32)
            if noise.shape != expected or not np.isfinite(noise).all():
                raise ValueError(f"SLA noise must be finite with shape {expected}")
        result = np.asarray(self.model_runner.infer_rgb(
            data[RGB], "nhwc", data[TOKEN_IDS], noise), dtype=np.float32)
        if result.shape != expected or not np.isfinite(result).all():
            raise ValueError("SLA returned an invalid action chunk")
        output = self.output_pipeline({NORMALIZED: result, OBSERVATION: observation})
        return {"actions": output.get(ACTIONS, output[TRIMMED]), "normalized_actions": result,
                "token_ids": data[TOKEN_IDS], "metadata": self.metadata}

    __call__ = infer

    def close(self):
        close = getattr(self.model_runner, "close", None)
        if callable(close):
            close()
