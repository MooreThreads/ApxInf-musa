"""Fixed-condition hybrid benchmark. See doc/openwam-hybrid.md."""
import argparse
import ast
import hashlib
import inspect
import json
import math
import os
import statistics
import sys
import textwrap
import time
import types
from collections import OrderedDict
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as base  # noqa: E402
import runtime as hybrid  # noqa: E402
from resources import validate_benchmark_request


MODES = {
    "baseline": {"decode": True, "cache": False},
    "deploy_nocache": {"decode": False, "cache": False},
    "deploy_cache": {"decode": False, "cache": True},
}
CACHE_CFG = {"cosine_threshold": 0.99, "max_consecutive_skips": 3}
GATE_COSINE = 0.999
SCHEDULE_NAME = "schedule"
ENTER_NAME = "__openwam_bench_loop_enter__"
EXIT_NAME = "__openwam_bench_loop_exit__"


def bitwise_equal(a, b):
    """Byte equality, including signed zero; finiteness is checked separately."""
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        return False
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def sync():
    torch.musa.synchronize()


def pct(values, q):
    values = sorted(values)
    if not values:
        return None
    idx = min(len(values) - 1, max(0, int(round(q * (len(values) - 1)))))
    return values[idx]


def summarize(values):
    if not values:
        return None
    return {
        "n": len(values),
        "median": statistics.median(values),
        "mean": statistics.fmean(values),
        "min": min(values),
        "max": max(values),
        "p10": pct(values, 0.10),
        "p90": pct(values, 0.90),
    }


def cos(a, b):
    a = a.double().reshape(-1)
    b = b.double().reshape(-1)
    return float(torch.dot(a, b) / (torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)))


def rel_l2(a, b):
    a = a.double().reshape(-1)
    b = b.double().reshape(-1)
    return float(torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(b))


def finite(t):
    return bool(torch.isfinite(t).all())


def file_info(path):
    path = Path(path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    st = path.stat()
    return {"path": str(path), "sha256": h.hexdigest(), "bytes": st.st_size,
            "mtime": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(st.st_mtime))}


# ---------------------------------------------------------------------------
# Precise loop boundary (in-memory AST instrumentation of the reference
# generate; the on-disk reference repository stays read-only).
# ---------------------------------------------------------------------------

class LoopBoundary:
    """Records exactly one enter/exit pair around the denoising for-loop."""

    def __init__(self, sync_fn=None):
        self._sync = sync_fn
        self.reset()

    def reset(self):
        self.enters = 0
        self.exits = 0
        self.t_enter = None
        self.t_exit = None
        self.order = []

    def enter(self):
        if self._sync is not None:
            self._sync()
        self.enters += 1
        self.t_enter = time.perf_counter()
        self.order.append("enter")

    def exit(self):
        if self._sync is not None:
            self._sync()
        self.exits += 1
        self.t_exit = time.perf_counter()
        self.order.append("exit")

    def loop_s(self):
        if self.enters != 1 or self.exits != 1:
            raise RuntimeError(
                f"loop boundary expected exactly one enter/exit, got {self.enters}/{self.exits}")
        return self.t_exit - self.t_enter


def _is_schedule_range(call):
    """Match ``range(len(schedule) - 1)`` exactly.

    ``range(len(schedule))`` (a decoy) does not match, and neither does any
    other loop, so an ambiguous function is rejected rather than timed.
    """
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
            and call.func.id == "range" and call.args):
        return False
    arg = call.args[0]
    return (isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Sub)
            and isinstance(arg.left, ast.Call)
            and isinstance(arg.left.func, ast.Name) and arg.left.func.id == "len"
            and len(arg.left.args) == 1
            and isinstance(arg.left.args[0], ast.Name) and arg.left.args[0].id == SCHEDULE_NAME
            and isinstance(arg.right, ast.Constant) and arg.right.value == 1)


def find_target_loops(tree):
    """Every ``for`` whose iterator contains ``range(len(schedule) - 1)``."""
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.For) and any(
                isinstance(sub, ast.Call) and _is_schedule_range(sub)
                for sub in ast.walk(node.iter)):
            found.append(node)
    return found


def _insert_around(tree, target, before, after):
    for node in ast.walk(tree):
        for _, value in ast.iter_fields(node):
            if isinstance(value, list) and target in value:
                i = value.index(target)
                value[i:i + 1] = [before, target, after]
                return True
    return False


_INSTRUMENTED = {}


def instrument_generate_loop(fn, boundary):
    """Return a copy of ``fn`` with synced timestamps around its denoising loop.

    ``fn`` must be the *resolved* generate function (the one the instance will
    actually call). Exactly one matching loop is required; zero or several is a
    hard error, because timing an ambiguous region would not be the official
    boundary.
    """
    fn = inspect.unwrap(fn)
    if fn.__closure__ is not None:
        raise RuntimeError("generate has a closure; refusing to instrument it")
    src = textwrap.dedent(inspect.getsource(fn))
    tree = ast.parse(src)
    loops = find_target_loops(tree)
    if len(loops) != 1:
        raise RuntimeError(
            f"expected exactly one range(len(schedule) - 1) loop in {fn.__qualname__}, found {len(loops)}")
    call_enter = ast.Expr(value=ast.Call(func=ast.Name(id=ENTER_NAME, ctx=ast.Load()),
                                         args=[], keywords=[]))
    call_exit = ast.Expr(value=ast.Call(func=ast.Name(id=EXIT_NAME, ctx=ast.Load()),
                                        args=[], keywords=[]))
    if not _insert_around(tree, loops[0], call_enter, call_exit):
        raise RuntimeError("could not locate the statement list containing the denoising loop")
    ast.fix_missing_locations(tree)
    ns = dict(fn.__globals__)
    ns[ENTER_NAME] = boundary.enter
    ns[EXIT_NAME] = boundary.exit
    exec(compile(tree, fn.__code__.co_filename, "exec"), ns)
    new_fn = ns[fn.__name__]
    # ``@torch.no_grad()`` wraps the function, so compare the user-visible
    # signature (which follows __wrapped__), not the wrapper's code object.
    if inspect.signature(new_fn) != inspect.signature(fn):
        raise RuntimeError("instrumented generate changed its signature")
    return new_fn


def resolve_generate_function(arch):
    """The generate that will actually run, plus the class that defines it.

    Resolution refuses a function whose denoising loop is not unique, so an
    ambiguous architecture fails here instead of producing a meaningless
    boundary later.
    """
    for cls in type(arch).__mro__:
        if "generate" in cls.__dict__:
            fn = inspect.unwrap(cls.__dict__["generate"])
            try:
                src = textwrap.dedent(inspect.getsource(fn))
            except (OSError, TypeError) as exc:
                raise RuntimeError(f"cannot read source of {cls.__name__}.generate") from exc
            loops = find_target_loops(ast.parse(src))
            if len(loops) != 1:
                raise RuntimeError(
                    f"{cls.__name__}.generate has {len(loops)} range(len(schedule) - 1) "
                    "loops; refusing to time an ambiguous boundary")
            return fn, cls
    raise RuntimeError("architecture has no generate")


class InstrumentedGenerate:
    """Binds the instrumented reference generate onto one instance."""

    def __init__(self, arch, boundary):
        self.arch = arch
        self.boundary = boundary
        fn, cls = resolve_generate_function(arch)
        key = (id(fn), id(boundary))
        if key not in _INSTRUMENTED:
            _INSTRUMENTED[key] = instrument_generate_loop(fn, boundary)
        self.fn = _INSTRUMENTED[key]
        self.defining_class = cls.__name__
        self._old = None
        self._had_attr = False

    def install(self):
        self._had_attr = "generate" in self.arch.__dict__
        self._old = self.arch.__dict__.get("generate")
        self.arch.generate = types.MethodType(self.fn, self.arch)

    def restore(self):
        if self._had_attr:
            self.arch.generate = self._old
        else:
            del self.arch.generate


# ---------------------------------------------------------------------------
# Diagnostic per-step probe (profile mode only)
# ---------------------------------------------------------------------------

class StepProbe:
    """Per-forward/per-step device timings. Each boundary synchronizes."""

    def __init__(self, arch):
        self.arch = arch
        self.reset()

    def reset(self):
        self.forward_s = []
        self.step_end = []
        self.prepare_s = None
        self.decode_s = None

    def install(self):
        self.orig_forward = self.arch.forward
        self.arch.forward = self._forward
        self.orig_flow = self.arch.action_scheduler.flow_step
        self.arch.action_scheduler.flow_step = self._flow

    def restore(self):
        self.arch.forward = self.orig_forward
        self.arch.action_scheduler.flow_step = self.orig_flow

    def _forward(self, action_latents, action_timestep, **kw):
        sync()
        t0 = time.perf_counter()
        out = self.orig_forward(action_latents, action_timestep, **kw)
        sync()
        self.forward_s.append(time.perf_counter() - t0)
        return out

    def _flow(self, action_noise, sigma, sigma_next, latents):
        out = self.orig_flow(action_noise, sigma, sigma_next, latents)
        sync()
        self.step_end.append(time.perf_counter())
        return out

    def snapshot(self):
        return {
            "forward_s": list(self.forward_s),
            "forward_count": len(self.forward_s),
            "step_s": [b - a for a, b in zip(self.step_end, self.step_end[1:])],
            "step_count": len(self.step_end),
        }


class LightRec:
    """Recorder shape required by run_hybrid_optimized.make_resident_forward."""

    def __init__(self):
        self.forward_times = []
        self.export_times = []
        self.chain_times = []
        self.finalize_times = []
        self.profile_steps = []
        self.transfer_in = []
        self.transfer_out = []
        self.transfer_mod = []
        self.transfer_tokens = []

    def record_forward(self, t_v, t_a, latents, action_latents, noise, action_noise):
        pass


class LoggedPromptCache(OrderedDict):
    """Server-lifetime prompt embedding cache with hit/miss accounting."""

    def __init__(self, maxsize=32):
        super().__init__()
        self.maxsize = max(1, int(maxsize))
        self.hits = 0
        self.misses = 0

    def reset_counters(self):
        self.hits = 0
        self.misses = 0

    def __getitem__(self, key):
        self.hits += 1
        value = super().__getitem__(key)
        self.move_to_end(key)
        return value

    def __setitem__(self, key, value):
        self.misses += 1
        super().__setitem__(key, value)
        while len(self) > self.maxsize:
            super().__delitem__(next(iter(self)))


# ---------------------------------------------------------------------------
# Accuracy aggregation (pure functions, CPU-testable)
# ---------------------------------------------------------------------------

def compare_arrays(a, b):
    a = torch.as_tensor(a)
    b = torch.as_tensor(b)
    entry = {
        "shape_a": list(a.shape), "shape_b": list(b.shape),
        "shape_match": list(a.shape) == list(b.shape),
        "finite_a": finite(a), "finite_b": finite(b),
    }
    entry.update({"cosine": None, "relative_l2": None, "max_abs": None})
    if entry["shape_match"] and entry["finite_a"] and entry["finite_b"] and a.numel():
        x, y = a.double().reshape(-1), b.double().reshape(-1)
        nx, ny = float(torch.linalg.vector_norm(x)), float(torch.linalg.vector_norm(y))
        error = float(torch.linalg.vector_norm(x - y))
        cosine = cos(x, y) if nx and ny else (1.0 if nx == ny == 0 else 0.0)
        relative = error / ny if ny else (0.0 if error == 0 else None)
        entry.update({"cosine": cosine, "relative_l2": relative,
                      "max_abs": float((x - y).abs().max())})
        for key in ("cosine", "relative_l2", "max_abs"):
            if entry[key] is not None and not math.isfinite(entry[key]):
                entry[key] = None
    return entry


def build_metrics(finals, modes, mask=None):
    """Per-mode matched error plus the separate cached-vs-uncached approximation."""
    metrics = {}
    for mode in modes:
        if ("ref", mode) in finals and ("cand", mode) in finals:
            ref, cand = finals[("ref", mode)], finals[("cand", mode)]
            metrics[f"matched/{mode}"] = compare_arrays(cand, ref)
            if mask is not None:
                metrics[f"matched/{mode}/active_dims"] = compare_arrays(
                    cand[:, mask], ref[:, mask])
    if ("ref", "baseline") in finals:
        for mode in modes:
            if mode != "baseline" and ("cand", mode) in finals:
                metrics[f"cand/{mode}_vs_ref_baseline"] = compare_arrays(
                    finals[("cand", mode)], finals[("ref", "baseline")])
    # The official cache approximates the uncached trajectory. This is a
    # strategy error, reported separately and never part of the accuracy gate.
    for path in ("ref", "cand"):
        if (path, "deploy_nocache") in finals and (path, "deploy_cache") in finals:
            metrics[f"cache_approx/{path}"] = compare_arrays(
                finals[(path, "deploy_cache")], finals[(path, "deploy_nocache")])
            if mask is not None:
                metrics[f"cache_approx/{path}/active_dims"] = compare_arrays(
                    finals[(path, "deploy_cache")][:, mask],
                    finals[(path, "deploy_nocache")][:, mask])
    return metrics


def evaluate_gate(metrics, modes, repeats, paths=("ref", "cand"), require_matched=None, runs=None):
    """All requested matched modes must pass; repeat consistency must hold.

    ``paths`` is the set of paths actually requested. With both paths this is
    an acceptance run: every requested mode must have a matched reference/
    candidate result, and a missing one fails. With a single path it is a
    diagnostic: missing accuracy is ``not_applicable`` rather than a failure,
    but a mismatch between repeated requests still fails.

    ``require_matched`` overrides that inference (the CLI exposes ``auto``).
    """
    if require_matched is None:
        require_matched = {"ref", "cand"}.issubset(set(paths))
    checks = {}
    evaluated = [m for m in modes if f"matched/{m}" in metrics]
    missing = [m for m in modes if f"matched/{m}" not in metrics]
    for mode in evaluated:
        e = metrics[f"matched/{mode}"]
        checks[f"accuracy/{mode}"] = bool(
            e["shape_match"] and e["finite_a"] and e["finite_b"]
            and e.get("cosine") is not None
            and math.isfinite(e["cosine"]) and e["cosine"] >= GATE_COSINE)
    for (path, mode), ok in repeats.items():
        if ok is not None:
            checks[f"repeat/{path}/{mode}"] = bool(ok)
    if require_matched:
        # An acceptance run cannot silently skip a requested mode because its
        # matched result is missing.
        for mode in missing:
            checks[f"accuracy/{mode}"] = False
    if runs is not None:
        for path in paths:
            for mode in modes:
                selected = [r for r in runs if r["path"] == path and r["mode"] == mode]
                checks[f"samples/{path}/{mode}"] = any(not r["warmup"] for r in selected)
                checks[f"finite/{path}/{mode}"] = bool(selected) and all(r["finite"] for r in selected)
    passed = bool(modes) and all(checks.values())
    accuracy_not_applicable = not evaluated and not require_matched
    if not passed:
        status = "failed"
    elif accuracy_not_applicable:
        status = "not_applicable"
    else:
        status = "passed"
    return {
        "status": status,
        "passed": passed,
        "threshold": GATE_COSINE,
        "checks": checks,
        "paths": list(paths),
        "require_matched": bool(require_matched),
        "missing_matched": missing,
        "accuracy_not_applicable": accuracy_not_applicable,
    }


def build_summary(runs, paths, modes):
    """Per path x mode statistics over measured runs only (warmup is separate)."""
    summary = {}
    for path in paths:
        for mode in modes:
            sel = [r for r in runs if r["path"] == path and r["mode"] == mode and not r["warmup"]]
            key = f"{path}/{mode}"
            summary[key] = {
                "total_s": summarize([r["total_s"] for r in sel]),
                "loop_s": summarize([r["loop_s"] for r in sel]),
                "preprocess_s": summarize([r["preprocess_s"] for r in sel
                                           if r["preprocess_s"] is not None]),
                "decode_s": summarize([r["decode_s"] for r in sel if r["decode_s"] is not None]),
                "forward_s": summarize([sum(r["forward_s"]) for r in sel if r["forward_s"]]),
                "forward_count": [r["forward_count"] for r in sel],
                "cache_skips": ([r["cache_stats"]["total_skips"] for r in sel]
                                if sel and sel[0]["cache_stats"] else None),
                "components_median_s": {
                    k: summarize([r["components"][k] for r in sel if r["components"]])
                    for k in ("prepare_s", "pack_s", "native_call_s", "finalize_s")
                } if sel and sel[0]["components"] else None,
                "native_per_forward_median_s": summarize(
                    [statistics.median(r["components"]["native_per_forward_s"])
                     for r in sel if r["components"]]) if sel and sel[0]["components"] else None,
                "warmup_total_s": [r["total_s"] for r in runs
                                   if r["path"] == path and r["mode"] == mode and r["warmup"]],
            }
    return summary


# ---------------------------------------------------------------------------
# Request execution
# ---------------------------------------------------------------------------

# Run-scoped native handle. In-process mode owns the chain; standalone test
# scripts install their own handle here instead of relying on main()'s local.
_RUNTIME = {"inprocess": None}


def set_inprocess(handle):
    _RUNTIME["inprocess"] = handle


def run_generate(arch, engine, inputs, boundary, path, mode, cache_obj, decode,
                 captured, profile_steps=False):
    engine._dit_cache = cache_obj
    engine._decode_video = decode
    captured.pop("raw_actions", None)

    prompt = getattr(engine, "_prompt_embed_cache", None)
    if prompt is not None:
        prompt.reset_counters()

    orig_arch_forward = arch.forward
    shm_base = None
    rec = None
    if path == "cand":
        shm_base = hybrid.SHM_ROOT / f"bench_{os.getpid()}_{mode}_{int(time.time() * 1000) % 100000}"
        shm_base.mkdir(parents=True, exist_ok=True)
        rec = LightRec()
        arch.forward = hybrid.make_resident_forward(
            arch, None, shm_base, rec, {}, "broadcast", inprocess=_RUNTIME["inprocess"])

    boundary.reset()
    instrumented = InstrumentedGenerate(arch, boundary)
    probe = StepProbe(arch) if profile_steps else None
    # Count-only wrapper: a real forward increments one integer and performs
    # no device synchronization, so the formal cadence is unchanged.
    counted = {"n": 0}
    counted_impl = arch.forward

    def counting_forward(*fargs, **fkwargs):
        counted["n"] += 1
        return counted_impl(*fargs, **fkwargs)

    arch.forward = counting_forward
    instrumented.install()
    if probe:
        probe.install()
    try:
        sync()
        t0 = time.perf_counter()
        result = engine.generate(dict(inputs))
        sync()
        total_s = time.perf_counter() - t0
    finally:
        if probe:
            probe.restore()
        instrumented.restore()
        arch.forward = orig_arch_forward
        if shm_base is not None:
            import shutil
            shutil.rmtree(shm_base, ignore_errors=True)

    snap = probe.snapshot() if probe else None
    components = None
    if rec is not None:
        components = {
            "prepare_s": sum(rec.forward_times) - sum(rec.export_times)
                         - sum(rec.chain_times) - sum(rec.finalize_times),
            "pack_s": sum(rec.export_times),
            "native_call_s": sum(rec.chain_times),
            "finalize_s": sum(rec.finalize_times),
            "native_per_forward_s": list(rec.chain_times),
        }
    out = {
        "path": path, "mode": mode, "decode_video": decode,
        "cache": bool(cache_obj is not None),
        "total_s": total_s,
        "loop_s": boundary.loop_s(),
        "loop_boundary": {"enters": boundary.enters, "exits": boundary.exits,
                          "defining_class": instrumented.defining_class,
                          "order": boundary.order},
        "preprocess_s": None,
        "decode_s": None,
        "forward_s": snap["forward_s"] if snap else [],
        "forward_count": counted["n"],
        "step_s": snap["step_s"] if snap else [],
        "step_count": snap["step_count"] if snap else None,
        "cache_stats": cache_obj.stats if cache_obj is not None else None,
        "prompt_cache": ({"hits": prompt.hits, "misses": prompt.misses}
                         if prompt is not None else None),
        "components": components,
        "actions": torch.as_tensor(result["actions"]).clone(),
    }
    return out


def collect_schedule_evidence(arch, engine, inputs):
    """Resolve the exact scheduler series the engine will build.

    The shift is not a benchmark knob we set here: the engine reads
    ``action_backbone.shift_action`` / ``video_backbone.shift_video`` (or a
    per-request override) and composes the schedule. This records the values
    that were actually used, so the report cannot claim a schedule that the
    loaded checkpoint never ran.
    """
    from openwam.deploy.denoise_schedule import make_schedule

    inf_cfg = engine.cfg.inference
    denoise_mode = inputs.get("denoise_mode", getattr(inf_cfg, "denoise_mode", "sync"))
    denoise_steps = inputs.get("denoise_steps", inf_cfg.denoise_steps)
    lead = inputs.get("lead_modality", getattr(inf_cfg, "lead_modality", "video"))
    alpha = inputs.get("variance_shift_alpha", getattr(inf_cfg, "variance_shift_alpha", 1.0))
    offset = inputs.get("linear_offset", getattr(inf_cfg, "linear_offset", 0.0))
    ab = getattr(arch, "action_backbone", None)
    vb = getattr(arch, "video_backbone", None)
    shift = inputs.get("shift", getattr(ab, "shift_action", None) if ab is not None else None)
    if shift is None:
        shift = 5.0
    shift_video = inputs.get("shift_video",
                             getattr(vb, "shift_video", None) if vb is not None else None)
    schedule = make_schedule(
        denoise_mode,
        video_scheduler=arch.video_scheduler,
        action_scheduler=arch.action_scheduler,
        num_steps=denoise_steps, shift=shift, shift_video=shift_video,
        lead=lead, alpha=alpha, offset=offset)
    nts_v = float(arch.video_scheduler.num_train_timesteps)
    nts_a = float(arch.action_scheduler.num_train_timesteps)
    return {
        "resolved_shift": float(shift),
        "resolved_shift_video": None if shift_video is None else float(shift_video),
        "source": {
            "action_backbone.shift_action": getattr(ab, "shift_action", None) if ab is not None else None,
            "video_backbone.shift_video": getattr(vb, "shift_video", None) if vb is not None else None,
            "request_override": {"shift": inputs.get("shift"),
                                 "shift_video": inputs.get("shift_video")},
        },
        "denoise_mode": denoise_mode,
        "denoise_steps": int(denoise_steps),
        "num_train_timesteps": {"video": nts_v, "action": nts_a},
        "schedule": [[float(a), float(b)] for a, b in schedule],
        "sigmas": [[float(a) / nts_v, float(b) / nts_a] for a, b in schedule],
        "paper_rho5": {"expected": [5.0, 5.0],
                       "matches": bool(abs(float(shift) - 5.0) < 1e-9
                                       and shift_video is not None
                                       and abs(float(shift_video) - 5.0) < 1e-9)},
        "note": "values resolved from the loaded backbones; not relabelled",
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--checkpoint-name", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--path", choices=("ref", "cand", "both"), default="both")
    ap.add_argument("--modes", default="baseline,deploy_nocache",
                    help="comma list; deploy_cache is the official cache policy and is opt-in")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--profile-steps", action="store_true",
                    help="extra instrumented request with per-forward/step sync (diagnostic)")
    ap.add_argument("--trace-cache", action="store_true",
                    help="extra diagnostic request recording per-step cache cosines")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--shift", type=float, default=None)
    ap.add_argument("--shift-video", type=float, default=None)
    ap.add_argument("--graph", choices=("off", "on"), default="off")
    ap.add_argument("--alloc-cache", choices=("on", "off"), default="on")
    ap.add_argument("--require-matched", choices=("auto", "on", "off"), default="auto",
                    help="auto: both paths require every requested mode to have a matched "
                         "result; on/off overrides (off = single-path diagnostic)")
    args = ap.parse_args()
    try:
        modes = validate_benchmark_request(args.modes, args.warmup, args.repeats)
    except ValueError as exc:
        ap.error(str(exc))

    os.environ["APXINF_OPENWAM_GRAPH"] = "1" if args.graph == "on" else "0"

    if args.alloc_cache == "on":
        os.environ["APXINF_MUSA_ALLOC_CACHE"] = "1"
    else:
        os.environ.pop("APXINF_MUSA_ALLOC_CACHE", None)

    run_dir = Path(args.out)
    run_dir.mkdir(parents=True, exist_ok=True)

    from omegaconf import OmegaConf
    from PIL import Image
    from openwam.deploy.model_loader import load_from_checkpoint_dir
    from openwam.deploy.engine import JointInferenceEngine
    from openwam.deploy.optimizations.dit_cache import DiTVelocityCache

    global inprocess
    t_load0 = time.perf_counter()
    _, model = load_from_checkpoint_dir(base.CKPT, device=base.DEVICE, ckpt_name=args.checkpoint_name)
    model.eval()
    t_load = time.perf_counter() - t_load0

    cond = json.loads((base.SRC / "conditions.json").read_text())
    cond["seed"] = args.seed
    image = Image.open(base.SRC / "first_frame.png").convert("RGB")
    cfg = OmegaConf.load(args.config)
    if "optimization" not in cfg or cfg.optimization is None:
        cfg.optimization = OmegaConf.create({})
    cfg.optimization.enable_compile = False
    engine = JointInferenceEngine(cfg=cfg, architecture=model)
    cache_cfg = getattr(cfg.optimization, "prompt_embed_cache", None) if cfg.get("optimization") else None
    maxsize = int(getattr(cache_cfg, "maxsize", 32)) if cache_cfg is not None else 32
    engine._prompt_embed_cache = LoggedPromptCache(maxsize=maxsize)

    inputs = dict(
        first_frame_image=[image], prompt=cond["prompt"], proprio=torch.tensor(cond["proprio"],dtype=torch.float32),
        seed=cond["seed"], height=image.height, width=image.width)
    if args.steps is not None:
        inputs["denoise_steps"] = args.steps
    if args.shift is not None:
        inputs["shift"] = args.shift
    if args.shift_video is not None:
        inputs["shift_video"] = args.shift_video

    arch = model
    captured = {}
    normalizer = getattr(arch, "normalizer", None)
    if normalizer is not None:
        orig_unnorm = normalizer.unnormalize

        def unnorm_hook(actions):
            captured["raw_actions"] = torch.as_tensor(actions).clone()
            return orig_unnorm(actions)

        normalizer.unnormalize = unnorm_hook

    inprocess = hybrid.InProcess(run_dir) if args.path != "ref" else None
    set_inprocess(inprocess)
    if inprocess is not None:
        print("INPROCESS_READY", inprocess.startup_s, flush=True)

    inactive = arch._resolve_inactive_action_dims(None, torch.device(base.DEVICE))
    active_mask = None if inactive is None else ~inactive.detach().cpu()

    schedule_evidence = collect_schedule_evidence(arch, engine, inputs)
    (run_dir / "schedule_evidence.json").write_text(json.dumps(schedule_evidence, indent=2))

    manifest = {
        "checkpoint": base.CKPT,
        "checkpoint_name": args.checkpoint_name,
        "python_sources": {str(p.relative_to(Path(__file__).parent)): base.sha256_file(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "resource_manifest": file_info(base.RESOURCE_MANIFEST_PATH),
        "checkpoint_sha256": base.RESOURCE_MANIFEST["checkpoint_sha256"],
        "normalizer": base.RESOURCE_MANIFEST["normalizer"],
        "config": file_info(args.config),
        "resolved_optimization": OmegaConf.to_container(cfg.optimization, resolve=True),
        "source_run": str(base.SRC),
        "conditions_sha256": base.sha256_file(base.SRC / "conditions.json"),
        "first_frame_sha256": base.sha256_file(base.SRC / "first_frame.png"),
        "prompt": cond["prompt"],
        "seed": int(cond["seed"]),
        "steps": int(inputs.get("denoise_steps", 10)),
        "device": base.DEVICE,
        "dtype": "bfloat16",
        "shifts_resolved": {"video": schedule_evidence["resolved_shift_video"],
                            "action": schedule_evidence["resolved_shift"]},
        "shift_override": {"shift": args.shift, "shift_video": args.shift_video},
        "action_dim": int(arch.action_dim),
        "action_active_dims": int(active_mask.sum()) if active_mask is not None else None,
        "action_inactive_dims": int(inactive.sum()) if inactive is not None else None,
        "graph": {"requested": args.graph, "status": "off" if args.graph == "off" else "requested_native_capture"},
        "alloc_cache": args.alloc_cache,
        "inprocess": inprocess is not None,
        "joint_fa": os.environ.get("APXINF_OPENWAM_JOINT_FA", "0"),
        "ctxslice": os.environ.get("APXINF_OPENWAM_CTX_SLICE", "1"),
        "chain_weights": str(base.CHAIN_WEIGHTS),
        "weights_load_s": t_load,
        "inprocess_startup_s": inprocess.startup_s if inprocess is not None else 0.0,
        "torch": torch.__version__,
        "native_library": file_info(hybrid.INPROC_LIB) if args.path != "ref" else None,
        "modes": MODES,
        "timing_boundary": {
            "loop": "synced timestamp immediately before/after the single "
                    "range(len(schedule)-1) loop of the resolved generate",
            "instrumentation": "in-memory AST rewrite; reference repo untouched",
            "formal": "device sync only at loop boundaries and around the whole call",
            "profile": "extra request with sync per forward/step; diagnostic only",
            "decode_s": "not separately timed; decode is inside total for baseline mode "
                        "and outside the loop for every mode",
        },
        "build_note": "B0/B1 matrix in runs/openwam-official-baseline-20261202-b0b1 "
                      "was measured with the pre-b766fd5 binary under the old probe "
                      "boundary; see doc/openwam-hybrid.md for scope.",
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    boundary = LoopBoundary(sync_fn=sync)
    paths = ["ref", "cand"] if args.path == "both" else [args.path]

    runs = []
    finals = {}
    measured_actions = {}
    for path in paths:
        for mode in modes:
            spec = MODES[mode]
            cache_obj = (DiTVelocityCache(**CACHE_CFG) if spec["cache"] else None)
            measured_actions[(path, mode)] = []
            for k in range(args.warmup + args.repeats):
                warm = k < args.warmup
                out = run_generate(arch, engine, inputs, boundary, path, mode, cache_obj,
                                   spec["decode"], captured)
                raw = captured.get("raw_actions")
                raw = out["actions"].clone() if raw is None else raw.clone()
                rec = {
                    "path": path, "mode": mode, "index": k, "warmup": warm,
                    "total_s": out["total_s"], "loop_s": out["loop_s"],
                    "preprocess_s": out["preprocess_s"],
                    "forward_count": out["forward_count"],
                    "step_count": out["step_count"],
                    "forward_s": out["forward_s"], "step_s": out["step_s"],
                    "components": out["components"],
                    "cache_stats": out["cache_stats"],
                    "prompt_cache": out["prompt_cache"],
                    "decode_s": out["decode_s"],
                    "loop_boundary": out["loop_boundary"],
                    "finite": finite(raw),
                }
                runs.append(rec)
                tag = "warmup" if warm else "measured"
                print(f"{path:4s} {mode:14s} {tag:8s} #{k} total={out['total_s']:.3f}s "
                      f"loop={out['loop_s']:.3f}s fwd={out['forward_count']}", flush=True)
                if not warm:
                    measured_actions[(path, mode)].append(raw)
                    finals[(path, mode)] = raw

    repeats = {}
    for key, raws in measured_actions.items():
        if len(raws) >= 2:
            repeats[key] = all(bitwise_equal(raws[0], r) for r in raws[1:])
        else:
            repeats[key] = None

    (run_dir / "timings.json").write_text(json.dumps({"runs": runs}, indent=2))
    summary = build_summary(runs, paths, modes)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    metrics = build_metrics(finals, modes, mask=active_mask)
    require_matched = None if args.require_matched == "auto" else args.require_matched == "on"
    gate = evaluate_gate(metrics, modes, repeats, paths=paths,
                         require_matched=require_matched, runs=runs)
    metrics["gate"] = gate
    metrics["repeat_bitwise"] = {f"{p}/{m}": v for (p, m), v in repeats.items()}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))

    # Diagnostic profile request: per-forward/step sync, compared against the
    # formal timing of the same path/mode so the timer overhead is explicit.
    profile_extra = {}
    if args.profile_steps:
        for path in paths:
            for mode in modes:
                spec = MODES[mode]
                cache_obj = (DiTVelocityCache(**CACHE_CFG) if spec["cache"] else None)
                out = run_generate(arch, engine, inputs, boundary, path, mode, cache_obj,
                                   spec["decode"], captured, profile_steps=True)
                raw = captured.get("raw_actions")
                raw = out["actions"].clone() if raw is None else raw.clone()
                formal = [r["loop_s"] for r in runs
                          if r["path"] == path and r["mode"] == mode and not r["warmup"]]
                profile_extra[f"{path}/{mode}"] = {
                    "loop_s": out["loop_s"],
                    "forward_s": out["forward_s"],
                    "forward_count": out["forward_count"],
                    "step_s": out["step_s"],
                    "components": out["components"],
                    "formal_loop_median_s": (statistics.median(formal) if formal else None),
                    "timer_overhead_s": (out["loop_s"] - statistics.median(formal)
                                         if formal else None),
                    "prompt_cache": out["prompt_cache"],
                    "matches_formal": bool((path, mode) in finals
                                           and bitwise_equal(raw, finals[(path, mode)])),
                }
        (run_dir / "profile_extra.json").write_text(json.dumps(profile_extra, indent=2))

    traces = {}
    if args.trace_cache:
        for path in paths:
            if (path, "deploy_cache") not in finals:
                continue
            cache_obj = DiTVelocityCache(**CACHE_CFG)
            # A dedicated trace request: record the official decision cosines.
            probe_cache = cache_obj
            orig_should = probe_cache.should_recompute
            trace = []

            def traced_should(sigma, *, require_action=False, _cache=probe_cache,
                              _orig=orig_should, _trace=trace):
                rec = {"sigma": float(sigma), "step": len(_trace)}
                if getattr(_cache, "_prev_velocity", None) is not None \
                        and _cache._cached_velocity is not None:
                    rec["video_cos"] = float(torch.nn.functional.cosine_similarity(
                        _cache._prev_velocity.flatten().float().unsqueeze(0),
                        _cache._cached_velocity.flatten().float().unsqueeze(0)))
                else:
                    rec["video_cos"] = None
                if require_action and getattr(_cache, "_prev_action_velocity", None) is not None \
                        and _cache._cached_action_velocity is not None:
                    rec["action_cos"] = float(torch.nn.functional.cosine_similarity(
                        _cache._prev_action_velocity.flatten().float().unsqueeze(0),
                        _cache._cached_action_velocity.flatten().float().unsqueeze(0)))
                else:
                    rec["action_cos"] = None
                rec["consecutive_before"] = int(_cache._consecutive_skips)
                decision = _orig(sigma, require_action=require_action)
                rec["recompute"] = bool(decision)
                rec["consecutive_after"] = int(_cache._consecutive_skips)
                rec["total_skips"] = int(_cache._total_skips)
                _trace.append(rec)
                return decision

            probe_cache.should_recompute = traced_should
            out = run_generate(arch, engine, inputs, boundary, path, "deploy_cache",
                               probe_cache, False, captured)
            raw = captured.get("raw_actions")
            raw = out["actions"].clone() if raw is None else raw.clone()
            traces[path] = {
                "trace": trace,
                "forward_count": out["forward_count"],
                "cache_stats": out["cache_stats"],
                "matches_measured_cached": bool(bitwise_equal(raw, finals[(path, "deploy_cache")])),
            }
            print(f"TRACE {path} forwards={out['forward_count']} "
                  f"skips={out['cache_stats']['total_skips']}", flush=True)
        (run_dir / "cache_trace.json").write_text(json.dumps(traces, indent=2))

    outdir = run_dir / "outputs"
    outdir.mkdir(exist_ok=True)
    for (path, mode), raw in finals.items():
        torch.save({"raw_actions": raw}, outdir / f"{path}_{mode}.pt")

    if inprocess is not None:
        inprocess.close()
    print("SUMMARY", json.dumps({k: {
        "loop_median": v["loop_s"]["median"], "total_median": v["total_s"]["median"],
        "forward_count": v["forward_count"]} for k, v in summary.items()}), flush=True)
    print("GATE", json.dumps(gate), flush=True)
    return 0 if gate["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
