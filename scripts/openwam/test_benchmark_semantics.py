import math
import torch
#!/usr/bin/env python3
"""Targeted CPU tests for the official-baseline benchmark.

Covers the official ``DiTVelocityCache`` semantics, sample selection, and the
pure accuracy/gate aggregation. No model load and no MUSA call, so it runs
while the GPU is busy.
"""
import sys
import unittest

import torch

from pathlib import Path
import importlib.util
import os
cache_path=Path(os.environ['OPENWAM_REFERENCE_SOURCE'])/'openwam/deploy/optimizations/dit_cache.py'
spec=importlib.util.spec_from_file_location('openwam_cache_cpu_reference',cache_path)
cache_module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=cache_module
spec.loader.exec_module(cache_module)
DiTVelocityCache=cache_module.DiTVelocityCache  # noqa: E402

import benchmark_impl as bench
from pathlib import Path
for module in (bench,bench.base,bench.hybrid):
    if Path(module.__file__).resolve().parent != Path(__file__).resolve().parent:
        raise RuntimeError('wrong module source: '+module.__file__)  # noqa: E402


def with_config_main():
    sys.argv += ["--config", "/unused/config.yaml", "--checkpoint-name", "model.safetensors"]
    return bench.main()

class OfficialCacheSemanticsTest(unittest.TestCase):
    def test_first_two_steps_recompute(self):
        c = DiTVelocityCache(cosine_threshold=0.99, max_consecutive_skips=3)
        v = torch.ones(4, 4)
        self.assertTrue(c.should_recompute(1.0))
        c.update(v, 1.0)
        # Only one stored prediction so far: no previous value to compare with.
        self.assertTrue(c.should_recompute(0.9))
        c.update(v, 0.9)
        self.assertFalse(c.should_recompute(0.8))
        self.assertEqual(c.stats["total_steps"], 3)
        self.assertEqual(c.stats["total_skips"], 1)

    def test_max_consecutive_skips_forces_recompute(self):
        c = DiTVelocityCache(cosine_threshold=0.99, max_consecutive_skips=3)
        v = torch.ones(4, 4)
        for _ in range(2):
            c.should_recompute(1.0)
            c.update(v, 1.0)
        decisions = []
        for _ in range(5):
            skip = not c.should_recompute(0.5)
            decisions.append(skip)
            if not skip:
                c.update(v, 0.5)
        self.assertEqual(decisions, [True, True, True, False, True])
        self.assertEqual(c.stats["total_skips"], 4)

    def test_cosine_threshold_rejects_dissimilar_velocity(self):
        c = DiTVelocityCache(cosine_threshold=0.99, max_consecutive_skips=3)
        c.should_recompute(1.0)
        c.update(torch.tensor([1.0, 0.0]), 1.0)
        c.should_recompute(0.9)
        c.update(torch.tensor([0.0, 1.0]), 0.9)
        self.assertTrue(c.should_recompute(0.8))

    def test_action_branch_gate(self):
        c = DiTVelocityCache(cosine_threshold=0.99, max_consecutive_skips=3)
        video = torch.ones(4)
        a1 = torch.tensor([1.0, 0.0])
        a2 = torch.tensor([0.0, 1.0])
        c.should_recompute(1.0, require_action=True)
        c.update(video, 1.0, action_velocity=a1)
        c.should_recompute(0.9, require_action=True)
        c.update(video, 0.9, action_velocity=a2)
        # Video is identical but the action prediction is orthogonal: a joint
        # skip would return a stale action velocity, so the cache recomputes.
        self.assertTrue(c.should_recompute(0.8, require_action=True))
        # Without the action requirement the same state may skip.
        self.assertFalse(c.should_recompute(0.7, require_action=False))

    def test_reset_drops_state_between_requests(self):
        c = DiTVelocityCache(cosine_threshold=0.99, max_consecutive_skips=3)
        v = torch.ones(4)
        c.should_recompute(1.0)
        c.update(v, 1.0)
        c.should_recompute(0.9)
        c.update(v, 0.9)
        c.should_recompute(0.8)
        c.reset()
        self.assertIsNone(c._cached_velocity)
        self.assertIsNone(c._prev_velocity)
        self.assertEqual(c.stats["total_steps"], 0)
        self.assertTrue(c.should_recompute(0.8))
        self.assertEqual(c.stats["total_skips"], 0)

    def test_reused_instance_resets_without_retaining_previous_request(self):
        c = DiTVelocityCache(cosine_threshold=0.99, max_consecutive_skips=3)
        v = torch.ones(4)
        for _ in range(2):
            c.should_recompute(1.0)
            c.update(v, 1.0)
        self.assertFalse(c.should_recompute(0.9))
        c.reset()
        # A second request must start from the two mandatory recomputes.
        self.assertTrue(c.should_recompute(1.0))
        c.update(v, 1.0)
        self.assertTrue(c.should_recompute(0.9))


class SampleSelectionTest(unittest.TestCase):
    def _run(self, total, loop, warmup=False, forward_count=4, skips=6):
        return {
            "path": "ref", "mode": "deploy_cache", "warmup": warmup,
            "total_s": total, "loop_s": loop, "preprocess_s": None,
            "decode_s": None, "forward_s": [loop / forward_count] * forward_count,
            "forward_count": forward_count, "step_s": [loop / 10] * 10,
            "components": None,
            "cache_stats": {"total_steps": 10, "total_skips": skips},
        }

    def test_warmup_is_excluded_from_every_statistic(self):
        runs = [self._run(9.0, 8.0, warmup=True),
                self._run(1.0, 0.9), self._run(2.0, 1.9), self._run(3.0, 2.9)]
        summary = bench.build_summary(runs, ["ref"], ["deploy_cache"])
        entry = summary["ref/deploy_cache"]
        self.assertEqual(entry["warmup_total_s"], [9.0])
        self.assertEqual(entry["total_s"]["n"], 3)
        self.assertEqual(entry["total_s"]["median"], 2.0)
        self.assertEqual(entry["loop_s"]["median"], 1.9)
        self.assertEqual(entry["total_s"]["min"], 1.0)
        self.assertEqual(entry["total_s"]["max"], 3.0)
        self.assertIsNone(entry["preprocess_s"])

    def test_p90_uses_nearest_rank(self):
        self.assertEqual(bench.pct([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0.90), 9)
        self.assertEqual(bench.pct([1, 2], 0.90), 2)

    def test_forward_count_and_skips_are_reported(self):
        summary = bench.build_summary([self._run(1.0, 0.9)],
                                      ["ref"], ["deploy_cache"])
        entry = summary["ref/deploy_cache"]
        self.assertEqual(entry["forward_count"], [4])
        self.assertEqual(entry["cache_skips"], [6])


class MetricsAndGateTest(unittest.TestCase):
    def _finals(self, modes=("deploy_nocache",), scale=1.0):
        torch.manual_seed(0)
        base = torch.randn(8, 4)
        finals = {}
        for mode in modes:
            finals[("ref", mode)] = base
            finals[("cand", mode)] = base * scale
        return finals

    def test_compare_arrays_identical(self):
        e = bench.compare_arrays(torch.ones(2, 3), torch.ones(2, 3))
        self.assertTrue(e["shape_match"])
        self.assertAlmostEqual(e["cosine"], 1.0, places=6)
        self.assertEqual(e["relative_l2"], 0.0)
        self.assertEqual(e["max_abs"], 0.0)

    def test_only_deploy_modes_gate_on_matched_outputs(self):
        finals = self._finals(("deploy_nocache", "deploy_cache"))
        metrics = bench.build_metrics(finals, ["deploy_nocache", "deploy_cache"])
        self.assertIn("matched/deploy_nocache", metrics)
        self.assertIn("matched/deploy_cache", metrics)
        self.assertNotIn("matched/baseline", metrics)
        self.assertNotIn("cand/deploy_nocache_vs_ref_baseline", metrics)
        gate = bench.evaluate_gate(metrics, ["deploy_nocache", "deploy_cache"],
                                   {("cand", "deploy_nocache"): True,
                                    ("cand", "deploy_cache"): True})
        self.assertEqual(gate["status"], "passed")
        self.assertTrue(gate["passed"])
        self.assertEqual(set(gate["checks"]),
                         {"accuracy/deploy_nocache", "accuracy/deploy_cache",
                          "repeat/cand/deploy_nocache", "repeat/cand/deploy_cache"})

    def test_any_below_threshold_fails_the_merged_gate(self):
        finals = self._finals(("deploy_nocache",))
        # Cosine is scale-invariant, so perturb the direction, not the scale.
        torch.manual_seed(1)
        ref = finals[("ref", "deploy_nocache")]
        finals[("cand", "deploy_nocache")] = ref + 0.5 * torch.randn_like(ref)
        metrics = bench.build_metrics(finals, ["deploy_nocache"])
        self.assertLess(metrics["matched/deploy_nocache"]["cosine"], 0.999)
        gate = bench.evaluate_gate(metrics, ["deploy_nocache"],
                                   {("cand", "deploy_nocache"): True})
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["status"], "failed")

    def test_repeat_inconsistency_fails_the_gate(self):
        finals = self._finals(("deploy_nocache",))
        metrics = bench.build_metrics(finals, ["deploy_nocache"])
        gate = bench.evaluate_gate(metrics, ["deploy_nocache"],
                                   {("cand", "deploy_nocache"): False})
        self.assertFalse(gate["passed"])

    def test_single_path_is_not_applicable_not_failure(self):
        finals = {("cand", "deploy_nocache"): torch.randn(8, 4)}
        metrics = bench.build_metrics(finals, ["deploy_nocache"])
        gate = bench.evaluate_gate(metrics, ["deploy_nocache"],
                                   {("cand", "deploy_nocache"): True},
                                   paths=("cand",))
        self.assertEqual(gate["status"], "not_applicable")
        self.assertTrue(gate["passed"])
        self.assertFalse(gate["require_matched"])
        self.assertEqual(gate["missing_matched"], ["deploy_nocache"])

    def test_no_matched_with_repeat_failure_still_fails(self):
        # A single-path diagnostic has no accuracy result, but a mismatch
        # between repeated requests must not be hidden by not_applicable.
        gate = bench.evaluate_gate({}, ["deploy_nocache"],
                                   {("cand", "deploy_nocache"): False},
                                   paths=("cand",))
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["status"], "failed")
        self.assertTrue(gate["accuracy_not_applicable"])

    def test_no_matched_with_repeats_ok_is_not_applicable(self):
        gate = bench.evaluate_gate({}, ["deploy_nocache"],
                                   {("cand", "deploy_nocache"): True},
                                   paths=("cand",))
        self.assertTrue(gate["passed"])
        self.assertEqual(gate["status"], "not_applicable")

    def test_both_paths_require_every_requested_mode_to_match(self):
        # deploy_nocache matches; deploy_cache has no reference output.
        base = torch.randn(8, 4)
        finals = {("ref", "deploy_nocache"): base,
                  ("cand", "deploy_nocache"): base.clone(),
                  ("cand", "deploy_cache"): torch.randn(8, 4)}
        modes = ["deploy_nocache", "deploy_cache"]
        metrics = bench.build_metrics(finals, modes)
        gate = bench.evaluate_gate(metrics, modes,
                                   {("cand", "deploy_nocache"): True,
                                    ("cand", "deploy_cache"): True},
                                   paths=("ref", "cand"))
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["status"], "failed")
        self.assertEqual(gate["missing_matched"], ["deploy_cache"])
        self.assertFalse(gate["checks"]["accuracy/deploy_cache"])
        self.assertTrue(gate["checks"]["accuracy/deploy_nocache"])

    def test_require_matched_can_be_forced_on_and_off(self):
        base = torch.randn(8, 4)
        metrics = bench.build_metrics(
            {("ref", "deploy_nocache"): base,
             ("cand", "deploy_nocache"): base.clone()},
            ["deploy_nocache", "deploy_cache"])
        repeats = {("cand", "deploy_nocache"): True,
                   ("cand", "deploy_cache"): True}
        forced_on = bench.evaluate_gate(metrics, ["deploy_nocache", "deploy_cache"],
                                        repeats, paths=("cand",), require_matched=True)
        self.assertFalse(forced_on["passed"])
        forced_off = bench.evaluate_gate(metrics, ["deploy_nocache", "deploy_cache"],
                                         repeats, paths=("ref", "cand"),
                                         require_matched=False)
        # Missing deploy_cache is tolerated in diagnostic mode, but the present
        # matched mode still has to pass.
        self.assertTrue(forced_off["passed"])
        self.assertFalse(forced_off["require_matched"])
        self.assertTrue(forced_off["checks"]["accuracy/deploy_nocache"])

    def test_require_matched_true_with_no_matched_results_fails(self):
        gate = bench.evaluate_gate({}, ["deploy_nocache"],
                                   {("cand", "deploy_nocache"): True},
                                   paths=("cand",), require_matched=True)
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["status"], "failed")

    def test_cache_approximation_is_separate_from_the_gate(self):
        finals = self._finals(("deploy_nocache", "deploy_cache"))
        torch.manual_seed(2)
        delta = 0.5 * torch.randn_like(finals[("ref", "deploy_nocache")])
        # Same perturbation on both implementations: cached candidate still
        # matches cached reference, but cached differs from uncached.
        finals[("cand", "deploy_cache")] = finals[("cand", "deploy_nocache")] + delta
        finals[("ref", "deploy_cache")] = finals[("ref", "deploy_nocache")] + delta
        metrics = bench.build_metrics(finals, ["deploy_nocache", "deploy_cache"])
        self.assertIn("cache_approx/cand", metrics)
        self.assertIn("cache_approx/ref", metrics)
        self.assertLess(metrics["cache_approx/cand"]["cosine"], 0.999)
        gate = bench.evaluate_gate(metrics, ["deploy_nocache", "deploy_cache"],
                                   {("cand", "deploy_nocache"): True,
                                    ("cand", "deploy_cache"): True})
        # Cached candidate still matches the cached reference, so the
        # implementation gate passes even though the cache approximation is large.
        self.assertTrue(gate["passed"])
        for key in gate["checks"]:
            self.assertNotIn("cache_approx", key)


class GraphFlagTest(unittest.TestCase):
    def test_native_graph_flag_controls_runtime(self):
        import os
        from unittest import mock

        class StopBeforeModelLoad(Exception):
            pass

        for flag, initial, expected in (("on", "0", "1"), ("off", "1", "0")):
            with self.subTest(graph=flag):
                with mock.patch.dict(os.environ, {"APXINF_OPENWAM_GRAPH": initial}):
                    with mock.patch.object(sys, "argv", [
                        "bench_official_baseline.py", "--out", "/unused/graph-test",
                        "--graph", flag,
                    ]):
                        with mock.patch.object(
                            bench.Path, "mkdir", side_effect=StopBeforeModelLoad,
                        ) as mkdir:
                            with self.assertRaises(StopBeforeModelLoad):
                                with_config_main()
                        mkdir.assert_called_once_with(parents=True, exist_ok=True)
                    self.assertEqual(os.environ["APXINF_OPENWAM_GRAPH"], expected)


class WeightLayoutTest(unittest.TestCase):
    def test_linear_weight_storage_is_in_out(self):
        from tensor_layout import checkpoint_weight_to_native
        x=torch.arange(6,dtype=torch.float32).to(torch.bfloat16).reshape(2,3)
        y=checkpoint_weight_to_native(x)
        self.assertEqual(tuple(y.shape),(3,2))
        self.assertEqual(y.flatten().float().tolist(),[0,3,1,4,2,5])
        self.assertTrue(y.is_contiguous())
    def test_bias_and_modulation_are_not_transposed(self):
        from tensor_layout import checkpoint_weight_to_native
        for shape in [(3,),(1,6,3)]:
            x=torch.arange(math.prod(shape),dtype=torch.float32).reshape(shape)
            self.assertTrue(torch.equal(x,checkpoint_weight_to_native(x)))

class ByteRepeatTest(unittest.TestCase):
    def test_signed_zero_is_not_bitwise_equal(self):
        a=torch.tensor([0.0]);b=torch.tensor([-0.0])
        self.assertTrue(torch.equal(a,b))
        self.assertFalse(bench.bitwise_equal(a,b))
        self.assertTrue(bench.bitwise_equal(a,a.clone()))
    def test_shape_and_dtype_must_match(self):
        a=torch.ones(2)
        self.assertFalse(bench.bitwise_equal(a,a.double()))
        self.assertFalse(bench.bitwise_equal(a,a.reshape(1,2)))

if __name__ == "__main__":
    unittest.main(verbosity=2)


class RegressionBoundaryTest(unittest.TestCase):
    def test_zero_arrays_have_finite_metrics(self):
        import json
        e = bench.compare_arrays(torch.zeros(2), torch.zeros(2))
        self.assertEqual(e["cosine"], 1.0)
        self.assertEqual(e["relative_l2"], 0.0)
        json.dumps(e, allow_nan=False)

    def test_nonfinite_and_empty_metrics_are_json_safe_and_fail(self):
        import json
        for value in (torch.tensor([float("nan")]), torch.tensor([float("inf")]), torch.empty(0)):
            with self.subTest(value=value):
                e = bench.compare_arrays(value, value)
                json.dumps(e, allow_nan=False)
                self.assertFalse(bench.evaluate_gate({"matched/baseline": e}, ["baseline"], {})["passed"])

    def test_all_runs_must_be_finite_even_if_last_pair_matches(self):
        metrics = {"matched/baseline": bench.compare_arrays(torch.ones(2), torch.ones(2))}
        runs = [{"path": p, "mode": "baseline", "warmup": False, "finite": True} for p in ("ref", "cand")]
        runs.append({"path": "cand", "mode": "baseline", "warmup": True, "finite": False})
        self.assertFalse(bench.evaluate_gate(metrics, ["baseline"], {}, runs=runs)["passed"])

    def test_single_path_nonfinite_run_fails(self):
        runs = [{"path": "cand", "mode": "baseline", "warmup": False, "finite": False}]
        self.assertFalse(bench.evaluate_gate({}, ["baseline"], {}, paths=("cand",), runs=runs)["passed"])

    def test_missing_measured_run_fails(self):
        self.assertFalse(bench.evaluate_gate({}, ["baseline"], {}, paths=("cand",), runs=[])["passed"])
