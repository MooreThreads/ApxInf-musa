"""SLA public observation semantics, independently of GPU availability."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from apxinf.policies import AutoPolicy
from apxinf.policies.impls import sla


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "sla"}))
    monkeypatch.setattr(sla, "resolve_tokenizer", lambda *args: tmp_path / "tokenizer.model")
    class Tokenizer:
        discrete_state = True
        def __init__(self, *args, **kwargs):
            pass
        def __call__(self, prompt, state):
            self.state = np.asarray(state).copy()
            return np.array([2, 100], dtype=np.uint32)
    monkeypatch.setattr(sla, "PromptTokenizer", Tokenizer)
    return tmp_path


def runner():
    return SimpleNamespace(num_views=3, image_size=224, action_dim=32,
                           action_horizon=50,
                           infer_rgb=lambda *args: np.zeros((50, 32), np.float32))


def observation():
    return {**{key: np.zeros((224, 224, 3), np.uint8) for key in sla.VIEW_SLOTS},
            "state": np.zeros(14), "prompt": "pick up the cup"}


def test_auto_policy_normalized_domain_and_runner_injection(checkpoint):
    native = runner()
    policy = AutoPolicy.from_pretrained(checkpoint, model_runner=native, state_key="state", normalized=True)
    assert policy.model_runner is native
    result = policy.infer(observation(), noise=np.zeros((50, 32)))
    assert result["actions"].shape == (50, 32)
    np.testing.assert_array_equal(result["actions"], result["normalized_actions"])
    assert result["metadata"]["action_domain"] == "normalized"


def test_explicit_statistics_normalize_state_and_decode_actions(checkpoint):
    stats = checkpoint / "stats.json"
    stats.write_text(json.dumps({"norm_stats": {
        "state": {"q01": [0.] * 14, "q99": [2.] * 14},
        "actions": {"q01": [-2.] * 14, "q99": [4.] * 14},
    }}))
    policy = AutoPolicy.from_pretrained(checkpoint, model_runner=runner(), state_key="state", norm_stats=stats)
    result = policy.infer(observation())
    np.testing.assert_allclose(result["actions"], np.ones((50, 14)), atol=1e-6)
    np.testing.assert_array_equal(policy.input_pipeline["tokenize"].tokenizer.state,
                                  -np.ones(14))


def test_base_policy_does_not_guess_embodiment_statistics(checkpoint):
    with pytest.raises(ValueError, match="norm_stats"):
        AutoPolicy.from_pretrained(checkpoint, model_runner=runner())


def test_invalid_observation_is_rejected_before_inference(checkpoint):
    policy = AutoPolicy.from_pretrained(checkpoint, model_runner=runner(), state_key="state", normalized=True)
    for state in (np.zeros((1, 14)), np.zeros(33), np.full(14, np.nan)):
        with pytest.raises(ValueError, match="state"):
            policy.infer({**observation(), "state": state})
    with pytest.raises(ValueError, match="noise"):
        policy.infer(observation(), noise=np.zeros((49, 32)))


def test_memory_and_non_bf16_are_rejected(checkpoint):
    with pytest.raises(ValueError, match="BF16"):
        AutoPolicy.from_pretrained(checkpoint, model_runner=runner(),
                                   normalized=True, model_variant="int8_dynamic")
    (checkpoint / "config.json").write_text(json.dumps({
        "model_type": "sla", "extra_frames_first": True,
    }))
    with pytest.raises(ValueError, match="non-Memory"):
        AutoPolicy.from_pretrained(checkpoint, model_runner=runner(), state_key="state", normalized=True)
