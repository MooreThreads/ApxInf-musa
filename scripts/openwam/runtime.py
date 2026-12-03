"""Hybrid optimized runtime: resident native 30-layer worker + memory step protocol.

The reference model (PyTorch/MUSA) still owns condition encoding, prepare,
output heads, schedulers, normalizer and VAE decode (allowed for this phase).
The native worker loads all 30 layers' weights once and serves each denoising
step through a tmpfs input directory + Unix socket; no per-step process, no
per-step weight reads, no per-layer dumps.
"""
import argparse
import ctypes
import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as base  # noqa: E402  (reuse SRC/CKPT/CHAIN_WEIGHTS + helpers)

INPROC_LIB = None
SHM_ROOT = Path(os.environ.get("TMPDIR", "/tmp")) / "openwam_hybrid"


def write_bf16_raw(path, t):
    t = t.detach().to(torch.bfloat16).cpu().contiguous()
    path.write_bytes(t.view(torch.uint8).numpy().tobytes())


def read_bf16_raw(path, shape):
    t = torch.frombuffer(bytearray(Path(path).read_bytes()), dtype=torch.bfloat16)
    return t.reshape(*shape)


def chain_weight_bytes():
    """Bytes in the shared + per-layer weight files loaded at initialisation."""
    total = 0
    shared = base.CHAIN_WEIGHTS / "shared"
    if shared.exists():
        total += sum(p.stat().st_size for p in shared.iterdir() if p.is_file())
    for i in range(30):
        w = base.CHAIN_WEIGHTS / f"layer_{i:02d}" / "weights"
        if w.exists():
            total += sum(p.stat().st_size for p in w.iterdir() if p.is_file())
    return total




class InProcess:
    """ctypes handle for the in-process C ABI (H4.2 fallback).

    The cdylib loads the 30 layers into this Python process. Inputs and
    outputs are torch MUSA tensors; only their `data_ptr()` values cross the
    ABI, and the native side copies device-to-device. No tmpfs or socket.

    The native surface is a raw-pointer contract, so every call is checked
    here first: dtype, shape, device, contiguity, handle state and serialized
    use. These checks raise real exceptions; they are not `assert`s that
    `python -O` would remove.
    """

    def __init__(self, run_dir):
        if not INPROC_LIB.exists():
            raise RuntimeError(f"in-process library missing: {INPROC_LIB}")
        self.lib = ctypes.CDLL(str(INPROC_LIB))
        self.lib.openwam_load.restype = ctypes.c_void_p
        self.lib.openwam_load.argtypes = [ctypes.c_char_p, ctypes.c_int,
                                          ctypes.c_char_p, ctypes.c_size_t]
        self.lib.openwam_step.restype = ctypes.c_int
        self.lib.openwam_step.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
        ]
        self.lib.openwam_weight_bytes.restype = ctypes.c_uint64
        self.lib.openwam_weight_bytes.argtypes = [ctypes.c_void_p]
        self.lib.openwam_close.argtypes = [ctypes.c_void_p]
        self._lock = threading.Lock()
        self.err = ctypes.create_string_buffer(2048)
        t0 = time.perf_counter()
        self.handle = self.lib.openwam_load(
            str(base.CHAIN_WEIGHTS).encode(), 0, self.err, len(self.err))
        self.startup_s = time.perf_counter() - t0
        if not self.handle:
            raise RuntimeError(
                f"in-process load failed: {self.err.value.decode(errors='replace')}")
        (run_dir / "inprocess.log").write_text(
            f"loaded {base.CHAIN_WEIGHTS} in {self.startup_s:.3f}s, "
            f"weight bytes {self.weight_bytes()}\n")

    @staticmethod
    def _ptrs(tensors):
        return (ctypes.c_void_p * len(tensors))(
            *[ctypes.c_void_p(t.data_ptr()) for t in tensors])

    def weight_bytes(self):
        if self.handle is None:
            raise RuntimeError("openwam runner is closed")
        return int(self.lib.openwam_weight_bytes(self.handle))

    def step(self, v_x, a_x, v_t, a_t, out_v, out_a):
        if self.handle is None:
            raise RuntimeError("openwam runner is closed")
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("concurrent openwam_step is not supported")
        try:
            _check_bf16_matrix(v_x, (1080, 3072), "v_x")
            _check_bf16_matrix(a_x, (32, 1024), "a_x")
            if len(v_t) != 6 or len(a_t) != 6:
                raise ValueError("expected six video and six action time_mod tensors")
            for j, t in enumerate(v_t):
                _check_bf16_matrix(t, (1080, 3072), f"v_t[{j}]")
            for j, t in enumerate(a_t):
                _check_bf16_matrix(t, (32, 1024), f"a_t[{j}]")
            _check_bf16_matrix(out_v, (1080, 3072), "out_v")
            _check_bf16_matrix(out_a, (32, 1024), "out_a")
            torch.musa.synchronize()
            rc = self.lib.openwam_step(
                self.handle,
                ctypes.c_void_p(v_x.data_ptr()), ctypes.c_void_p(a_x.data_ptr()),
                self._ptrs(v_t), self._ptrs(a_t),
                ctypes.c_void_p(out_v.data_ptr()), ctypes.c_void_p(out_a.data_ptr()),
                self.err, len(self.err))
            if rc != 0:
                raise RuntimeError(
                    f"in-process step failed: {self.err.value.decode(errors='replace')}")
            torch.musa.synchronize()
        finally:
            self._lock.release()

    def close(self):
        with self._lock:
            if self.handle:
                self.lib.openwam_close(self.handle)
                self.handle = None


def _check_bf16_matrix(t, shape, name):
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name}: expected torch.Tensor, got {type(t).__name__}")
    if tuple(t.shape) != tuple(shape):
        raise ValueError(f"{name}: expected shape {tuple(shape)}, got {tuple(t.shape)}")
    if t.dtype != torch.bfloat16:
        raise ValueError(f"{name}: expected torch.bfloat16, got {t.dtype}")
    if t.device.type != "musa" or t.device.index not in (0, None):
        raise ValueError(f"{name}: expected musa:0, got {t.device}")
    if not t.is_contiguous():
        raise ValueError(f"{name}: expected a contiguous tensor")


def verify_shared(vstate, astate):
    """Static resources must match the worker's cached shared tensors."""
    s = base.CHAIN_WEIGHTS / "shared"
    v_ctx = torch.frombuffer(bytearray((s / "v_context.bin").read_bytes()), dtype=torch.bfloat16).reshape(513, 3072)
    got = vstate.context[0].detach().to(torch.bfloat16).cpu().reshape(513, 3072)
    if not torch.equal(got, v_ctx):
        raise RuntimeError("video context changed vs worker-cached shared tensors")
    freqs = vstate.rope_freqs
    cos = torch.frombuffer(bytearray((s / "v_rope_cos.bin").read_bytes()), dtype=torch.float32).reshape(1080, 64)
    if not torch.equal(freqs[:, 0, :].real.float().cpu(), cos):
        raise RuntimeError("video RoPE frequencies changed vs worker cache")
    a_ctx = torch.frombuffer(bytearray((s / "a_context.bin").read_bytes()), dtype=torch.bfloat16).reshape(513, 1024)
    if not torch.equal(astate.payload.context[0].detach().to(torch.bfloat16).cpu().reshape(513, 1024), a_ctx):
        raise RuntimeError("action context changed vs worker-cached shared tensors")


def make_resident_forward(architecture, worker, shm_base, rec, joint_cache, mod_layout="expanded",
                          inprocess=None):
    vb = architecture.video_backbone
    ab = architecture.action_backbone
    driver = getattr(architecture, "_mot_driver", None) or architecture.build_mot_driver()
    step_counter = {"i": 0}

    def forward(action_latents, action_timestep, *, proprio=None, **pipeline_inputs):
        idx = step_counter["i"]
        step_counter["i"] += 1
        t0 = time.perf_counter()

        pipeline_inputs = architecture._append_proprio_context_token(dict(pipeline_inputs), proprio)
        action_context = pipeline_inputs.get("context")
        action_context_mask = pipeline_inputs.get("context_mask")
        if action_context is not None and action_context_mask is None and pipeline_inputs.get("seq_lens") is not None:
            seq_lens = pipeline_inputs["seq_lens"].to(device=action_context.device)
            positions = torch.arange(action_context.shape[1], device=action_context.device)
            action_context_mask = positions.unsqueeze(0) < seq_lens.unsqueeze(1)
        pipeline_inputs.setdefault("force_per_token_t_mod", True)
        pipeline_inputs.setdefault("zero_clean_prefix_t_mod", True)

        vstate = vb.prepare(use_gradient_checkpointing=False, use_gradient_checkpointing_offload=False, **pipeline_inputs)
        astate = ab.prepare_state(action_latents, action_timestep, context=action_context,
                                  context_mask=action_context_mask)
        if idx == 0:
            verify_shared(vstate, astate)
            # Validate immutable visibility per request before using the native plan.
            got_mask = base.build_joint_mask(driver, vstate, astate, {}).to(torch.uint8)
            expected = torch.frombuffer(bytearray((base.CHAIN_WEIGHTS / "shared/joint_mask.bin").read_bytes()), dtype=torch.uint8).reshape(1112, 1112)
            if not torch.equal(got_mask.reshape(1112, 1112), expected):
                raise RuntimeError("joint visibility changed vs native prepared mask")
        t_prep = time.perf_counter()

        v_x = vstate.hidden_states[0].reshape(1080, 3072).contiguous()
        a_x = astate.payload.x_action[0].reshape(32, 1024).contiguous()
        v_t = vstate.time_mod
        if v_t.dim() == 2:
            v_t = v_t.unsqueeze(0)
        v_chunks = [c[0].reshape(1080, 3072).contiguous() for c in v_t.chunk(6, dim=2)]
        a_t = astate.payload.t_mod
        a_t3 = a_t if a_t.dim() == 3 else a_t.unsqueeze(0)
        a_chunks = [c.squeeze(1)[0].expand(32, 1024).contiguous()
                    for c in a_t3.chunk(6, dim=1)]
        out_v = torch.empty((1080, 3072), dtype=torch.bfloat16, device=base.DEVICE)
        out_a = torch.empty((32, 1024), dtype=torch.bfloat16, device=base.DEVICE)
        t_write = time.perf_counter()
        inprocess.step(v_x, a_x, v_chunks, a_chunks, out_v, out_a)
        t_wait = time.perf_counter()
        v_final = out_v.reshape(1, 1080, 3072)
        a_final = out_a.reshape(1, 32, 1024)
        token_bytes = (1080 * 3072 + 32 * 1024) * 2
        mod_bytes = 6 * (1080 * 3072 + 32 * 1024) * 2
        bytes_in = mod_bytes + token_bytes
        bytes_out = token_bytes
        t_read = t_wait

        vstate.hidden_states = v_final
        astate.payload.x_action = a_final
        noise = vb.finalize(vstate)
        action_noise = ab.extract_prediction(astate)
        t_head = time.perf_counter()

        rec.forward_times.append(t_wait - t0)
        rec.export_times.append(t_write - t_prep)
        rec.chain_times.append(t_wait - t_write)
        rec.finalize_times.append(t_head - t_read)
        rec.profile_steps.append({
            "step": idx,
            "prepare_s": t_prep - t0,
            "mod_write_s": t_write - t_prep,
            "worker_roundtrip_s": t_wait - t_write,
            "read_out_s": t_read - t_wait,
            "finalize_s": t_head - t_read,
        })
        rec.record_forward(pipeline_inputs["timestep"][0].item(), action_timestep[0].item(),
                           pipeline_inputs["latents"], action_latents, noise, action_noise)
        rec.transfer_in.append(bytes_in)
        rec.transfer_out.append(bytes_out)
        rec.transfer_mod.append(mod_bytes)
        rec.transfer_tokens.append(token_bytes)
        return noise, action_noise

    return forward


class Rec( base.Recorder ):
    def __init__(self):
        super().__init__()
        self.transfer_in = []
        self.transfer_out = []
        self.transfer_mod = []
        self.transfer_tokens = []
        self.profile_steps = []


def build_profile_summary(py_steps, worker_steps, extra):
    """Merge Python-side and worker-side per-step timings into one summary."""
    py_keys = ["prepare_s", "mod_write_s", "worker_roundtrip_s", "read_out_s", "finalize_s"]
    wk_keys = ["read_input_s", "mod_upload_s", "layers_s", "save_s"]
    wk_steps = worker_steps[-len(py_steps):]
    if len(wk_steps) != len(py_steps):
        raise RuntimeError(
            f"profile step mismatch: python {len(py_steps)} worker {len(worker_steps)}")
    per_step = []
    for p, w in zip(py_steps, wk_steps):
        row = {k: p[k] for k in py_keys}
        row.update({k: w[k] for k in wk_keys})
        row["worker_total_s"] = w["total_s"]
        row["socket_s"] = p["worker_roundtrip_s"] - w["total_s"]
        row["forward_total_s"] = sum(p[k] for k in py_keys)
        row["bytes_read"] = w["bytes_read"]
        row["bytes_written"] = w["bytes_written"]
        row["layer_s"] = w["layer_s"]
        row["layer_upload_s"] = w["upload_s"]
        per_step.append(row)

    def total(key):
        return sum(r[key] for r in per_step)

    def median(key):
        values = sorted(r[key] for r in per_step)
        return values[len(values) // 2]

    keys = py_keys + wk_keys + ["socket_s", "forward_total_s"]
    totals = {k: total(k) for k in keys}
    medians = {k: median(k) for k in keys}
    grand = totals["forward_total_s"]
    shares = {k: totals[k] / grand for k in
              ["prepare_s", "mod_write_s", "socket_s", "read_input_s",
               "mod_upload_s", "layers_s", "save_s", "read_out_s", "finalize_s"]}
    layer_steps = [sum(r["layer_s"]) for r in per_step]
    upload_steps = [sum(r["layer_upload_s"]) for r in per_step]
    return {
        "per_step": per_step,
        "totals_s": totals,
        "medians_s": medians,
        "shares_of_forward_total": shares,
        "layers_total_s": sum(layer_steps),
        "layers_median_s": sorted(layer_steps)[len(layer_steps) // 2],
        "mod_upload_total_s": sum(upload_steps),
        "mod_upload_median_s": sorted(upload_steps)[len(upload_steps) // 2],
        "steps": len(per_step),
        **extra,
    }


def run_engine(arch, engine, inputs, patch, rec=None):
    old = arch.forward
    if patch is not None:
        arch.forward = patch
    try:
        t0 = time.perf_counter()
        result = engine.generate(dict(inputs))
        total = time.perf_counter() - t0
    finally:
        arch.forward = old
    return result, total

