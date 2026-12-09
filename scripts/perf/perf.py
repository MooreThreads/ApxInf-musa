#!/usr/bin/env python3
"""MUSA performance runner metadata, report, index and CI checks.

One entry point for both models:

    perf.py preflight --device musa:N
    perf.py meta init|cell|finalize ...
    perf.py brief <bench.json>
    perf.py report --results-dir DIR [--baseline auto|DIR|none]
    perf.py index --model pi05|gr00t|all
    perf.py check --model pi05|gr00t|all [--since YYYY-MM-DD]
    perf.py regress --model pi05|gr00t|all [--mode warn|fail]

The report is a pure function of results/<dir>/meta.json plus bench_*.json:
no hand-written sections, no notes file. `check` re-renders every report,
recomputes every gate and diffs RESULTS_INDEX.md, so CI can rely on exit codes.

Exit codes: 0 OK, 1 check/gate failure, 2 usage or missing prerequisite,
3 target device busy.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import re
import shutil
import statistics
import subprocess
import sys
import tempfile

META_SCHEMA = "apxinf.perf.meta.v1"
TARGET_MS = 1000.0 / 60.0
IDLE_MEM_MAX_MIB = 1024

MODELS = {
    "pi05": {
        "dir": "pi05-perf",
        "title": "PI0.5",
        "schema": "apxinf.pi05.latency.v2",
    },
    "gr00t": {
        "dir": "gr00t-perf",
        "title": "GR00T N1.7",
        "schema": "apxinf.gr00t-n1.7.benchmark.v2",
    },
}
MACHINE_ARCH = {"E300_64": "mp_22", "S5000_80": "mp_31"}
TACTICS_DIR = {
    "E300_64": "configs/tuning/musa/m1000-mp22",
    "S5000_80": "configs/tuning/musa/mtt-s5000-mp31",
}

DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:-(.+))?$")
PI05_LAYERS = [("l0", "L0_model"), ("l1", "L1_rust"), ("l2", "L2_python_api")]
PI05_LAYER_NAMES = dict(PI05_LAYERS)
PI05_PREFERRED = [
    "bf16_eager",
    "bf16_graph",
    "bf16_graph_tactics",
    "fp8_static_eager",
    "fp8_static_graph",
    "fp8_static_graph_tactics",
    "int8_dynamic_graph",
    "int8_dynamic_graph_tactics",
]
PI05_VARIANTS = ("int8_dynamic_no_encode", "int8_dynamic", "fp8_static", "bf16")
PI05_NAME_RE = re.compile(
    r"^bench_(l[0-9])_(bf16|fp8_static|int8_dynamic(?:_no_encode)?)_(eager|graph)(_tactics)?\.json$"
)
PI05_PAIRS = [
    ("bf16_eager", "bf16_graph", "bf16 graph vs bf16 eager"),
    ("bf16_graph", "bf16_graph_tactics", "bf16 graph+tactics vs bf16 graph"),
    ("bf16_eager", "fp8_static_eager", "fp8_static eager vs bf16 eager"),
    ("bf16_graph", "fp8_static_graph", "fp8_static graph vs bf16 graph"),
    ("fp8_static_eager", "fp8_static_graph", "fp8_static graph vs fp8_static eager"),
    ("fp8_static_graph", "fp8_static_graph_tactics", "fp8_static graph+tactics vs fp8_static graph"),
    ("bf16_graph", "int8_dynamic_graph", "int8_dynamic graph vs bf16 graph"),
    ("bf16_eager", "int8_dynamic_graph", "int8_dynamic graph vs bf16 eager"),
    ("int8_dynamic_graph", "int8_dynamic_graph_tactics", "int8_dynamic graph+tactics vs int8_dynamic graph"),
]

GR00T_CONFIG_MAP = {
    "bf16_eager": ("bf16", "eager"),
    "bf16_graph": ("bf16", "require-graph"),
    "fp8_eager": ("fp8", "eager"),
    "fp8_graph": ("fp8", "require-graph"),
}
GR00T_PRECISION_ORDER = {"bf16": 0, "fp8": 1, "int8": 2}
GR00T_EXECUTION_ORDER = {"eager": 0, "prefer-graph": 1, "require-graph": 2}
GR00T_NAME_RE = re.compile(r"^bench_(bf16|fp8|int8)_(eager|prefer-graph|require-graph)_r(\d+)\.json$")
GR00T_PAIRS = [
    ("bf16", "eager", "bf16", "require-graph", "bf16 graph vs bf16 eager"),
    ("bf16", "eager", "fp8", "eager", "fp8 eager vs bf16 eager"),
    ("bf16", "require-graph", "fp8", "require-graph", "fp8 graph vs bf16 graph"),
    ("fp8", "eager", "fp8", "require-graph", "fp8 graph vs fp8 eager"),
]
# M1000/MP22 has no FP8 route, so its GR00T latency reference is bf16.
GR00T_ARCH_TARGET = {
    "mp_22": ("bf16", "require-graph"),
    "mp_31": ("fp8", "require-graph"),
}

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
REPO_ROOT = _REPO_ROOT
PERF_ROOT = pathlib.Path(
    os.environ.get("APXINF_PERF_ROOT") or (_REPO_ROOT / "devlocal/performance")
)
PERF_SCRIPT = "scripts/perf/perf.py"


# --------------------------------------------------------------------------- #
# generic helpers
# --------------------------------------------------------------------------- #


def configure(args) -> None:
    global PERF_ROOT, REPO_ROOT
    if getattr(args, "perf_root", None):
        PERF_ROOT = pathlib.Path(args.perf_root).resolve()
    if getattr(args, "repo_root", None):
        REPO_ROOT = pathlib.Path(args.repo_root).resolve()


def now_iso() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def iso_from_mtime(path: pathlib.Path) -> str | None:
    try:
        return datetime.datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat(timespec="seconds")
    except OSError:
        return None


def sha256_file(path: pathlib.Path) -> str | None:
    if not path.is_file():
        return None
    digest = __import__("hashlib").sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: pathlib.Path):
    return json.loads(path.read_text())


def write_json_atomic(path: pathlib.Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False, sort_keys=True)
            handle.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def run(argv: list[str], cwd: pathlib.Path | None = None):
    try:
        return subprocess.run(
            argv,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return None


def resolve_repo_path(value: str | pathlib.Path) -> pathlib.Path:
    p = pathlib.Path(value)
    return p if p.is_absolute() else (REPO_ROOT / p)


def rel_store(path: pathlib.Path | str) -> str:
    """Store repo-relative when possible; keep absolute otherwise."""
    p = pathlib.Path(path)
    try:
        return str(p.resolve().relative_to(REPO_ROOT.resolve()))
    except (ValueError, OSError):
        return str(p)


def display_path(path: pathlib.Path | str) -> str:
    """Render a path in reports without exposing an absolute /workspace path."""
    p = pathlib.Path(path)
    try:
        return str(p.resolve().relative_to(REPO_ROOT.resolve()))
    except (ValueError, OSError):
        pass
    try:
        return "~/" + str(p.resolve().relative_to(pathlib.Path.home().resolve()))
    except (ValueError, OSError):
        pass
    text = str(p.resolve())
    return text.replace("/workspace/", "…/")


def fmt(value, digits: int = 2) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def version_text(value) -> str:
    """Format MUSA library encodings (50200 -> 5.2.0, 101300 -> 1.13.0)."""
    if value is None:
        return "—"
    if isinstance(value, int):
        return f"{value // 10000}.{(value // 100) % 100}.{value % 100}"
    return str(value)


def pct_delta(current: float, base: float) -> float:
    return (current - base) / base * 100.0


def median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def rel_model_dir(model: str) -> pathlib.Path:
    return PERF_ROOT / MODELS[model]["dir"]


def machine_arch(machine: str) -> str:
    return MACHINE_ARCH.get(machine, "unknown")


def models_in(model: str) -> list[str]:
    return sorted(MODELS) if model == "all" else [model]


def model_for_path(path: pathlib.Path) -> str | None:
    parts = path.resolve().parts
    for model, cfg in MODELS.items():
        if cfg["dir"] in parts:
            return model
    return None


def parse_results_dir(path: pathlib.Path | str) -> dict:
    """Return model/machine/date/label/stem from a results directory path."""
    p = pathlib.Path(path).resolve()
    parts = p.parts
    for model, cfg in MODELS.items():
        if cfg["dir"] not in parts:
            continue
        index = parts.index(cfg["dir"])
        if index + 1 >= len(parts):
            raise SystemExit(f"ERROR: cannot derive machine from {p}")
        machine = parts[index + 1]
        try:
            results_index = parts.index("results", index + 2)
        except ValueError:
            raise SystemExit(f"ERROR: path is not under <model>/<machine>/results: {p}")
        rel = parts[results_index + 1 :]
        if not rel:
            raise SystemExit(f"ERROR: missing results subdirectory: {p}")
        match = DATE_RE.match(rel[0])
        if not match:
            raise SystemExit(f"ERROR: results directory must start with YYYY-MM-DD: {p}")
        date = match.group(1)
        label_parts = list(rel[1:])
        if match.group(2):
            label_parts.insert(0, match.group(2))
        label = "-".join(label_parts)
        stem = date if not label else f"{date}-{label}"
        return {
            "model": model,
            "machine": machine,
            "date": date,
            "label": label,
            "stem": stem,
            "results_dir": p,
            "model_dir": rel_model_dir(model),
        }
    raise SystemExit(f"ERROR: cannot identify model from path: {p}")


def report_path_for(info: dict) -> pathlib.Path:
    if info["label"]:
        raise SystemExit("ERROR: label 轮只进索引，不生成报告")
    return info["model_dir"] / info["machine"] / f"{info['date']}.md"


def meta_path(results_dir: pathlib.Path) -> pathlib.Path:
    return results_dir / "meta.json"


def load_meta(results_dir: pathlib.Path) -> dict:
    path = meta_path(results_dir)
    if not path.exists():
        raise SystemExit(f"ERROR: no meta.json under {results_dir}")
    return read_json(path)


def save_meta(results_dir: pathlib.Path, meta: dict) -> None:
    write_json_atomic(meta_path(results_dir), meta)


def bench_files(results_dir: pathlib.Path) -> list[pathlib.Path]:
    if not results_dir.is_dir():
        return []
    return sorted(p for p in results_dir.glob("bench_*.json") if p.name != "meta.json")


def result_dirs(model_dir: pathlib.Path) -> list[pathlib.Path]:
    """Any directory under <machine>/results that holds bench JSON or meta."""
    root = model_dir
    found: set[pathlib.Path] = set()
    if not root.is_dir():
        return []
    for machine in sorted(p for p in root.iterdir() if p.is_dir()):
        results = machine / "results"
        if not results.is_dir():
            continue
        for candidate in [results, *[p for p in results.rglob("*") if p.is_dir()]]:
            if bench_files(candidate) or meta_path(candidate).exists():
                found.add(candidate)
    return sorted(found)


def expected_cell_stems(meta: dict) -> list[str]:
    model = meta["model"]
    configs = meta.get("sampling", {}).get("configs") or []
    if model == "pi05":
        layers = meta.get("sampling", {}).get("layers") or []
        return [f"bench_{layer}_{config}" for config in configs for layer in layers]
    replicates = meta.get("sampling", {}).get("replicates") or 1
    stems: list[str] = []
    for config in configs:
        mapped = GR00T_CONFIG_MAP.get(config)
        if mapped is None:
            continue
        precision, execution = mapped
        for replicate in range(1, int(replicates) + 1):
            stems.append(f"bench_{precision}_{execution}_r{replicate}")
    return stems


# --------------------------------------------------------------------------- #
# environment capture
# --------------------------------------------------------------------------- #


def capture_git() -> dict:
    head = run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"])
    branch = run(["git", "-C", str(REPO_ROOT), "branch", "--show-current"])
    porcelain = run(["git", "-C", str(REPO_ROOT), "status", "--porcelain=v1"])
    if head is None or head.returncode != 0:
        return {"status": "unknown", "reason": "git 不可用"}
    lines = [line for line in (porcelain.stdout if porcelain else "").splitlines() if line]
    truncated = len(lines) > 200
    return {
        "head": head.stdout.strip(),
        "head_short": head.stdout.strip()[:7],
        "branch": branch.stdout.strip() if branch and branch.returncode == 0 else None,
        "dirty": bool(lines),
        "porcelain": lines[:200],
        "porcelain_truncated": truncated,
        "status": "recorded",
    }


def parse_gmi(output: str) -> tuple[dict, list[dict]]:
    header: dict = {"status": "unknown", "reason": "mthreads-gmi 输出无法解析"}
    devices: list[dict] = []
    match = re.search(r"mthreads-gmi:(\S+)\s+Driver Version:(\S+)", output)
    if match:
        header = {"version": match.group(1), "driver": match.group(2), "status": "recorded"}
    for line in output.splitlines():
        match = re.match(
            r"^\s*(\d+)\s+([^|]+?)\s*\|.*\|\s*(\d+(?:\.\d+)?)%?\s+(\d+)MiB\((\d+)MiB\)",
            line,
        )
        if match:
            util = float(match.group(3))
            devices.append(
                {
                    "index": int(match.group(1)),
                    "name": match.group(2).strip(),
                    "util_percent": int(util) if util.is_integer() else util,
                    "mem_used_mib": int(match.group(4)),
                    "mem_total_mib": int(match.group(5)),
                }
            )
    return header, devices


def capture_gmi() -> tuple[dict, list[dict]]:
    proc = run(["mthreads-gmi"])
    if proc is None or proc.returncode != 0:
        return {"status": "unknown", "reason": "mthreads-gmi 不可用"}, []
    return parse_gmi(proc.stdout)


_LOCAL_MACHINE_CACHE: dict[str, str | None] = {}


def machine_from_devices(devices: list[dict]) -> str | None:
    """Machine contract name for a parsed mthreads-gmi device list."""
    names = " ".join(str(device.get("name", "")) for device in devices)
    if "MTT S5000" in names:
        return "S5000_80"
    if "M1000" in names:
        return "E300_64"
    return None


def local_machine() -> str | None:
    """Machine name of the current host, or None when it cannot be detected."""
    if "value" in _LOCAL_MACHINE_CACHE:
        return _LOCAL_MACHINE_CACHE["value"]
    _, devices = capture_gmi()
    value = machine_from_devices(devices)
    _LOCAL_MACHINE_CACHE["value"] = value
    return value


# The M1000 reserves about 6.9 GiB at idle (driver/display), so the old
# 1024 MiB ceiling marked every scheduled run busy and the nightly gate never
# measured. Keep 1024 MiB as the generic default and raise it per machine.
IDLE_MEM_MAX_BY_MACHINE = {"E300_64": 8192}


def idle_mem_max_mib(machine: str | None = None) -> int:
    """Per-machine idle memory ceiling (MiB); env override for one-off hosts."""
    override = os.environ.get("APXINF_IDLE_MEM_MAX_MIB")
    if override:
        return int(override)
    return IDLE_MEM_MAX_BY_MACHINE.get(machine or local_machine() or "", IDLE_MEM_MAX_MIB)


def capture_mcc() -> dict:
    proc = run(["mcc", "--version"])
    if proc is None:
        return {"status": "unknown", "reason": "mcc 不可用"}
    match = re.search(r"mcc version (\S+)", proc.stdout)
    if match:
        return {"version": match.group(1), "status": "recorded"}
    return {"status": "unknown", "reason": "mcc 版本无法解析"}


def parse_device_index(device: str | int | None) -> int | None:
    if device is None:
        return None
    text = str(device)
    match = re.search(r"(?:musa:)?(\d+)$", text)
    return int(match.group(1)) if match else None


def capture_artifacts(model: str, binary: str | None = None) -> list[dict]:
    candidates: list[tuple[str, pathlib.Path]] = []
    if model == "pi05":
        wheels = sorted(
            REPO_ROOT.glob("target/wheel/wheels/apxinf_py-*.whl"),
            key=lambda p: p.stat().st_mtime if p.exists() else 0,
            reverse=True,
        )
        if wheels:
            candidates.append(("wheel", wheels[0]))
        sos = sorted(
            REPO_ROOT.glob(".venv/lib/python*/site-packages/apxinf_py/*.so"),
            key=lambda p: p.stat().st_mtime if p.exists() else 0,
            reverse=True,
        )
        if sos:
            candidates.append(("so", sos[0]))
    else:
        path = pathlib.Path(binary) if binary else REPO_ROOT / "target/release/examples/gr00t_bench_musa"
        if path.exists():
            candidates.append(("binary", path))
    artifacts = []
    for role, path in candidates:
        artifacts.append(
            {
                "role": role,
                "path": rel_store(path),
                "sha256": sha256_file(path),
                "size": path.stat().st_size,
                "mtime": iso_from_mtime(path),
                "status": "recorded",
            }
        )
    return artifacts


def capture_tactics(path: str | None, machine: str, model: str) -> dict:
    if not path:
        path = TACTICS_DIR.get(machine)
    if not path:
        return {"status": "unknown", "reason": "未提供 tactics 路径且机器无默认值"}
    target = resolve_repo_path(path)
    if target.is_dir():
        target = target / "tactics.json"
    if not target.exists():
        return {"path": rel_store(target), "status": "missing", "reason": "tactics.json 不存在"}
    data = read_json(target)
    return {
        "path": rel_store(target),
        "sha256": sha256_file(target),
        "records": len(data.get("records") or []),
        "build_id": data.get("kernel_build_id"),
        "device_name": data.get("device_name"),
        "mp": data.get("mp"),
        "library_versions": data.get("library_versions"),
        "used": bool(model == "pi05"),
        "status": "recorded",
    }


def capture_calibration(path: str | None, used: bool) -> dict:
    if not used:
        return {"status": "not_applicable", "reason": "矩阵无 fp8 配置"}
    if not path:
        return {"status": "unknown", "reason": "矩阵含 fp8 配置但未提供 calibration 路径"}
    target = resolve_repo_path(path)
    if not target.exists():
        return {"path": rel_store(target), "status": "missing", "reason": "calibration 不存在"}
    return {
        "path": rel_store(target),
        "sha256": sha256_file(target),
        "used": True,
        "status": "recorded",
    }


def asset_entry(role: str, path: str) -> dict:
    target = resolve_repo_path(path)
    return {
        "role": role,
        "path": rel_store(target),
        "sha256": sha256_file(target) if target.is_file() else None,
        "exists_at_run": target.exists(),
        "required": True,
        "status": "recorded" if target.exists() else "missing",
    }


def upsert_asset(meta: dict, role: str, path: str, sha256: str | None = None) -> None:
    assets = meta.setdefault("assets", [])
    for entry in assets:
        if entry.get("role") == role:
            entry["path"] = rel_store(path)
            if sha256:
                entry["sha256"] = sha256
            entry["exists_at_run"] = pathlib.Path(path).exists()
            if entry["exists_at_run"]:
                entry["status"] = "recorded"
            return
    entry = asset_entry(role, path)
    if sha256:
        entry["sha256"] = sha256
    assets.append(entry)


def capture_software(machine: str, tactics: dict | None) -> tuple[dict, dict, list[dict]]:
    gmi_header, devices = capture_gmi()
    mcc = capture_mcc()
    software: dict = {"gmi": gmi_header, "mcc": mcc}
    versions = (tactics or {}).get("library_versions") or {}
    software["musa"] = {
        "version": versions.get("musa"),
        "source": "tactics.library_versions",
        "status": "recorded" if versions.get("musa") is not None else "unknown",
        "reason": None if versions.get("musa") is not None else "tactics.library_versions 缺失",
    }
    software["mublas_lt"] = {
        "version": versions.get("mublas_lt"),
        "source": "tactics.library_versions",
        "status": "recorded" if versions.get("mublas_lt") is not None else "unknown",
        "reason": None if versions.get("mublas_lt") is not None else "tactics.library_versions 缺失",
    }
    return software, {"header": gmi_header, "devices": devices}, devices


# --------------------------------------------------------------------------- #
# model-specific discovery and gates
# --------------------------------------------------------------------------- #


def split_pi05_config(config: str) -> tuple[str, str, bool] | None:
    for variant in PI05_VARIANTS:
        prefix = variant + "_"
        if not config.startswith(prefix):
            continue
        rest = config[len(prefix) :]
        if rest.endswith("_tactics"):
            return variant, rest[: -len("_tactics")], True
        return variant, rest, False
    return None


def pi05_config_label(config: str) -> str:
    parts = split_pi05_config(config)
    if parts is None:
        return config
    variant, execution, tactics = parts
    return f"{variant} / {execution}" + ("+tactics" if tactics else "")


def pi05_order(configs) -> list[str]:
    preferred = [config for config in PI05_PREFERRED if config in configs]
    extra = sorted(config for config in configs if config not in PI05_PREFERRED)
    return preferred + extra


def pi05_discover(results_dir: pathlib.Path):
    cells: dict[tuple[str, str], dict] = {}
    ignored: list[str] = []
    for path in bench_files(results_dir):
        match = PI05_NAME_RE.match(path.name)
        if match is None:
            ignored.append(path.name)
            continue
        layer, variant, execution, tactics = match.groups()
        config = f"{variant}_{execution}" + ("_tactics" if tactics else "")
        try:
            report = read_json(path)
        except (OSError, json.JSONDecodeError) as exc:
            ignored.append(f"{path.name}（{exc}）")
            continue
        cells[(layer, config)] = report
    return cells, ignored


def pi05_cell_gate(layer: str, report: dict) -> list[str]:
    failures: list[str] = []
    execution = report.get("execution") or {}
    if execution.get("fallback"):
        failures.append("execution fallback")
    requested = execution.get("requested")
    actual = (execution.get("layers") or {}).get(layer)
    if requested in ("require-graph", "prefer-graph") and actual != "graph":
        failures.append(f"requested {requested} 实际 {actual}")
    if PI05_LAYER_NAMES[layer] not in (report.get("layers_ms") or {}):
        failures.append("缺少 layers_ms")
    if layer == "l0":
        accuracy = report.get("accuracy") or {}
        if not accuracy.get("scored"):
            failures.append("accuracy 未计分")
        else:
            if not accuracy.get("passed"):
                failures.append("accuracy gate 未通过")
            gate = accuracy.get("gate")
            cosine = accuracy.get("cosine")
            if gate is not None and cosine is not None and cosine < gate:
                failures.append(f"cosine {cosine:.8f} < {gate}")
    return failures


def pi05_key_metric(cells: dict[tuple[str, str], dict]) -> tuple[str, float] | None:
    configs = pi05_order({config for _, config in cells})
    for config in configs:
        row = cells.get(("l0", config))
        if row is not None:
            value = (row.get("layers_ms") or {}).get("L0_model", {}).get("p50")
            if value is not None:
                return config, value
    return None


def gr00t_discover(results_dir: pathlib.Path):
    groups: dict[tuple[str, str], dict[int, dict]] = {}
    ignored: list[str] = []
    for path in bench_files(results_dir):
        match = GR00T_NAME_RE.match(path.name)
        if match is None:
            ignored.append(path.name)
            continue
        replicate = int(match.group(3))
        try:
            report = read_json(path)
        except (OSError, json.JSONDecodeError) as exc:
            ignored.append(f"{path.name}（{exc}）")
            continue
        precision = report.get("precision") or match.group(1)
        requested = report.get("requested_execution") or match.group(2)
        groups.setdefault((precision, requested), {})[replicate] = report
    return groups, ignored


def gr00t_key(precision: str, execution: str) -> tuple[int, int, str, str]:
    return (
        GR00T_PRECISION_ORDER.get(precision, 99),
        GR00T_EXECUTION_ORDER.get(execution, 99),
        precision,
        execution,
    )


def gr00t_target(arch: str | None) -> tuple[str, str]:
    return GR00T_ARCH_TARGET.get(arch or "", ("fp8", "require-graph"))


def gr00t_target_label(arch: str | None) -> str:
    precision, execution = gr00t_target(arch)
    return f"{precision}/{execution}（中位）"


def gr00t_cell_gate(report: dict) -> list[str]:
    failures: list[str] = []
    parity = report.get("parity") or {}
    if not parity.get("passed"):
        failures.append("parity 未通过")
    if not parity.get("noise_exact_match"):
        failures.append("noise 不一致")
    if report.get("repeat_normalized_max_abs") not in (0, 0.0):
        failures.append(f"repeat_normalized_max_abs={report.get('repeat_normalized_max_abs')}")
    requested = report.get("requested_execution")
    actual = report.get("execution")
    if requested == "require-graph" and actual != "musa-graph":
        failures.append(f"requested require-graph 实际 {actual}")
    return failures


def gr00t_aggregate(groups: dict[tuple[str, str], dict[int, dict]]) -> list[dict]:
    rows: list[dict] = []
    for precision, execution in sorted(groups, key=lambda key: gr00t_key(*key)):
        runs = groups[(precision, execution)]
        p50s = [
            (report.get("latency_ms") or {}).get("p50")
            for report in runs.values()
            if (report.get("latency_ms") or {}).get("p50") is not None
        ]
        rows.append(
            {
                "precision": precision,
                "execution": execution,
                "runs": len(runs),
                "median": median(p50s),
                "min": min(p50s) if p50s else None,
                "max": max(p50s) if p50s else None,
                "within": (median(p50s) is not None and median(p50s) <= TARGET_MS),
            }
        )
    return rows


def gr00t_latency_gate(rows: list[dict], arch: str | None = None) -> dict:
    if arch == "mp_22":
        return {
            "status": "not_applicable",
            "reason": "M1000/MP22 无 FP8 通路，60 Hz 门不适用",
        }
    target = next(
        (row for row in rows if row["precision"] == "fp8" and row["execution"] == "require-graph"),
        None,
    )
    if target is None or target["median"] is None:
        return {"status": "unknown", "reason": "缺少 fp8/require-graph 配置"}
    passed = target["median"] <= TARGET_MS
    return {
        "status": "recorded",
        "name": "60Hz",
        "threshold_ms": TARGET_MS,
        "value_ms": target["median"],
        "margin_ms": TARGET_MS - target["median"],
        "passed": passed,
    }


def overall_gate(meta: dict, cells: dict, groups: dict | None = None) -> dict:
    model = meta["model"]
    runs = meta.get("cells", {}).get("runs") or []
    failures: list[str] = []
    passed_units = 0
    failed_units = 0
    for run in runs:
        cell = run.get("cell")
        status = run.get("status")
        if status == "failed":
            failed_units += 1
            failures.append(f"{cell}: 运行失败")
            continue
        if not run.get("json"):
            failed_units += 1
            failures.append(f"{cell}: 无结果 JSON")
            continue
        if run.get("gate") == "PASS":
            passed_units += 1
        else:
            failed_units += 1
            for failure in run.get("gate_failures") or ["gate 未通过"]:
                failures.append(f"{cell}: {failure}")
    latency = {"status": "not_applicable", "reason": "PI0.5 无帧率预算"}
    if model == "gr00t":
        rows = gr00t_aggregate(groups or {})
        arch = (meta.get("arch") or {}).get("value")
        latency = gr00t_latency_gate(rows, arch)
        if latency.get("status") == "recorded" and not latency.get("passed"):
            failures.append(
                f"60 Hz: fp8/require-graph 中位 {latency['value_ms']:.4f} ms > {TARGET_MS:.4f} ms"
            )
        elif latency.get("status") == "unknown":
            failures.append(f"60 Hz: {latency.get('reason')}")
    expected = meta.get("cells", {}).get("expected")
    if expected is not None and len(runs) != expected:
        failures.append(f"单元数 {len(runs)} != expected {expected}")
    return {
        "passed": not failures,
        "failures": failures,
        "cells_passed": passed_units,
        "cells_failed": failed_units,
        "latency_gate": latency,
    }


# --------------------------------------------------------------------------- #
# meta commands
# --------------------------------------------------------------------------- #


def cmd_preflight(args) -> int:
    index = parse_device_index(args.device)
    if index is None:
        print(f"ERROR: invalid device {args.device!r}", file=sys.stderr)
        return 2
    _, devices = capture_gmi()
    device = next((row for row in devices if row["index"] == index), None)
    if device is None:
        print(f"ERROR: device {index} not found in mthreads-gmi", file=sys.stderr)
        return 2
    threshold = (
        args.mem_max_mib
        if args.mem_max_mib is not None
        else idle_mem_max_mib(machine_from_devices(devices))
    )
    busy = device["util_percent"] != 0 or device["mem_used_mib"] > threshold
    allow = args.allow_busy or os.environ.get("ALLOW_BUSY") == "1"
    if busy and not allow:
        print(
            f"ERROR: device {index} busy: util={device['util_percent']}% "
            f"mem={device['mem_used_mib']}MiB (threshold {threshold}MiB); "
            "pick an idle card or pass ALLOW_BUSY=1",
            file=sys.stderr,
        )
        return 3
    print(
        f"device {index} idle: util={device['util_percent']}% "
        f"mem={device['mem_used_mib']}/{device['mem_total_mib']}MiB"
        + (" (allowed busy)" if busy else "")
    )
    return 0


def explicit_artifact_entries(items: list[str]) -> list[dict]:
    artifacts = []
    for item in items:
        if "=" not in item:
            raise SystemExit(f"ERROR: --artifact expects ROLE=PATH, got {item!r}")
        role, value = item.split("=", 1)
        target = resolve_repo_path(value)
        exists = target.exists()
        artifacts.append(
            {
                "role": role,
                "path": rel_store(target),
                "sha256": sha256_file(target) if target.is_file() else None,
                "size": target.stat().st_size if exists else None,
                "mtime": iso_from_mtime(target),
                "status": "recorded" if exists else "missing",
            }
        )
    return artifacts


def build_real_meta(args, directory: pathlib.Path) -> dict:
    info = parse_results_dir(directory)
    model = args.model or info["model"]
    machine = args.machine or info["machine"]
    configs = [token for item in args.configs for token in item.split()]
    layers = [token for item in args.layers for token in item.split()]
    needs_tactics = any(config.endswith("_tactics") for config in configs)
    needs_calibration = any("fp8" in config for config in configs)
    tactics = capture_tactics(args.tactics, machine, model)
    calibration = capture_calibration(args.calibration, needs_calibration)
    software, _devices_block, devices = capture_software(machine, tactics)
    index = parse_device_index(args.device)
    state_before = [row for row in devices if index is None or row["index"] == index]
    allowed_busy = os.environ.get("ALLOW_BUSY") == "1"
    threshold = idle_mem_max_mib(machine)
    preflight = {
        "target": index,
        "idle": None,
        "status": "not_checked",
        "threshold_mib": threshold,
        "allowed_busy": allowed_busy,
        "reason": "runner 未执行 preflight",
    }
    if state_before:
        row = state_before[0]
        idle = row["util_percent"] == 0 and row["mem_used_mib"] <= threshold
        preflight = {
            "target": row["index"],
            "idle": idle,
            "util_percent": row["util_percent"],
            "mem_used_mib": row["mem_used_mib"],
            "mem_total_mib": row["mem_total_mib"],
            "threshold_mib": threshold,
            "allowed_busy": allowed_busy,
            "status": "passed" if idle else "busy",
            "reason": None,
        }
    assets = [asset_entry(item.split("=", 1)[0], item.split("=", 1)[1]) for item in args.asset]
    meta = {
        "schema": META_SCHEMA,
        "synthetic": False,
        "model": model,
        "machine": machine,
        "arch": {"value": machine_arch(machine), "status": "recorded"},
        "date": info["date"],
        "label": info["label"],
        "results_dir": rel_store(info["results_dir"]),
        "report_path": None if info["label"] else rel_store(report_path_for(info)),
        "command": args.command or "",
        "started_at": now_iso(),
        "ended_at": None,
        "duration_s": None,
        "status": "running",
        "git": capture_git(),
        "build": {
            "artifacts": explicit_artifact_entries(args.artifact)
            if getattr(args, "artifact", None)
            else capture_artifacts(model, args.binary)
        },
        "kernel_build_id": {
            "value": tactics.get("build_id"),
            "source": "tactics.kernel_build_id",
            "status": "recorded" if tactics.get("build_id") else "unknown",
            "reason": None if tactics.get("build_id") else "tactics 缺少 kernel_build_id",
        },
        "tactics": tactics,
        "calibration": calibration,
        "assets": assets,
        "software": software,
        "device": {
            "requested": args.device or "musa:0",
            "json_devices": [],
            "status": "recorded",
        },
        "device_state": {"before": state_before, "after": [], "preflight": preflight},
        "sampling": {
            "warmup": args.warmup,
            "samples": args.samples,
            "iterations": args.iterations,
            "replicates": args.replicates,
            "layers": layers,
            "configs": configs,
            "serial": True,
        },
        "matrix": {"expected_cells": []},
        "cells": {"expected": 0, "runs": [], "ok": [], "failed": [], "skipped": []},
        "gate": {},
        "baseline": {"status": "none", "reason": "报告生成时选择基线"},
        "workload": None,
        "accuracy_reference": None,
    }
    if not needs_tactics:
        tactics["explicit"] = False
    stems = expected_cell_stems(meta)
    meta["matrix"]["expected_cells"] = stems
    meta["cells"]["expected"] = len(stems)
    return meta


def build_synthetic_meta(args, directory: pathlib.Path) -> dict:
    info = parse_results_dir(directory)
    model = info["model"]
    machine = info["machine"]
    directory = info["results_dir"]
    cells, ignored = pi05_discover(directory) if model == "pi05" else (None, [])
    groups, gr00t_ignored = gr00t_discover(directory) if model == "gr00t" else (None, [])
    files = bench_files(directory)
    first = read_json(files[0]) if files else {}
    if model == "pi05":
        configs = pi05_order({config for _, config in cells})
        layers = [layer for layer, _ in PI05_LAYERS if any(key[0] == layer for key in cells)]
        expected = [f"bench_{layer}_{config}" for config in configs for layer in layers]
        replicates = None
        samples = None
        for report in cells.values():
            for row in (report.get("layers_ms") or {}).values():
                if row.get("samples") is not None:
                    samples = row["samples"]
                    break
            if samples is not None:
                break
        warmup = first.get("warmup")
        iterations = None
        device = first.get("device")
    else:
        configs = []
        for precision, execution in sorted((groups or {}), key=lambda key: gr00t_key(*key)):
            config_name = f"{precision}_{'graph' if execution == 'require-graph' else execution}"
            configs.append(config_name)
        layers = []
        replicates = max((len(value) for value in (groups or {}).values()), default=None)
        samples = None
        warmup = first.get("warmup")
        iterations = first.get("iterations")
        device = f"musa:{first['device']}" if first.get("device") is not None else None
        expected = []
        for config in configs:
            mapped = GR00T_CONFIG_MAP.get(config)
            if mapped is None:
                continue
            precision, execution = mapped
            for replicate in range(1, int(replicates or 1) + 1):
                expected.append(f"bench_{precision}_{execution}_r{replicate}")
    git: dict
    if first.get("git_commit"):
        commit = str(first["git_commit"])
        dirty = commit.endswith("-dirty")
        git = {
            "head": commit[: -len("-dirty")] if dirty else commit,
            "head_short": (commit[: -len("-dirty")] if dirty else commit)[:7],
            "branch": None,
            "dirty": dirty,
            "porcelain": [],
            "porcelain_truncated": False,
            "status": "synthetic",
            "reason": "来自 bench JSON 的 git_commit",
        }
    else:
        git = {"status": "unknown", "reason": "bench JSON 无 git 字段"}
    tactics = capture_tactics(args.tactics, machine, model)
    calibration = capture_calibration(args.calibration, any("fp8" in config for config in configs))
    if model == "pi05":
        calibration_json = first.get("calibration")
        if calibration_json and calibration.get("status") != "recorded":
            calibration = {
                "path": calibration_json.get("path"),
                "sha256": calibration_json.get("sha256"),
                "used": True,
                "status": "recorded",
                "source": "bench_json",
            }
    meta = {
        "schema": META_SCHEMA,
        "synthetic": True,
        "model": model,
        "machine": machine,
        "arch": {"value": machine_arch(machine), "status": "recorded"},
        "date": info["date"],
        "label": info["label"],
        "results_dir": rel_store(directory),
        "report_path": None if info["label"] else rel_store(report_path_for(info)),
        "command": args.command or "",
        "started_at": iso_from_mtime(files[0]) if files else None,
        "ended_at": iso_from_mtime(files[-1]) if files else None,
        "duration_s": None,
        "status": "complete",
        "git": git,
        "build": {"artifacts": [], "status": "unknown", "reason": "synthetic meta 不重算构建产物"},
        "kernel_build_id": {
            "value": tactics.get("build_id"),
            "source": "tactics.kernel_build_id",
            "status": "recorded" if tactics.get("build_id") else "unknown",
            "reason": None if tactics.get("build_id") else "tactics 缺少 kernel_build_id",
        },
        "tactics": tactics,
        "calibration": calibration,
        "assets": [],
        "software": {
            "gmi": {"status": "unknown", "reason": "synthetic meta 未采集"},
            "mcc": {"status": "unknown", "reason": "synthetic meta 未采集"},
            "musa": {"status": "unknown", "reason": "synthetic meta 未采集"},
            "mublas_lt": {"status": "unknown", "reason": "synthetic meta 未采集"},
        },
        "device": {"requested": device, "json_devices": [device] if device else [], "status": "recorded"},
        "device_state": {
            "before": [],
            "after": [],
            "preflight": {"status": "unknown", "reason": "synthetic meta 未执行 preflight"},
        },
        "sampling": {
            "warmup": warmup,
            "samples": samples,
            "iterations": iterations,
            "replicates": replicates,
            "layers": layers,
            "configs": configs,
            "serial": True,
        },
        "matrix": {"expected_cells": expected},
        "cells": {"expected": len(expected), "runs": [], "ok": [], "failed": [], "skipped": []},
        "gate": {},
        "baseline": {"status": "none", "reason": "报告生成时选择基线"},
        "workload": None,
        "accuracy_reference": None,
    }
    fill_from_json(meta)
    for stem in expected:
        path = directory / f"{stem}.json"
        if not path.exists():
            continue
        report = read_json(path)
        failures = pi05_cell_gate(stem.split("_")[1], report) if model == "pi05" else gr00t_cell_gate(report)
        meta["cells"]["runs"].append(
            {
                "cell": stem,
                "status": "ok",
                "rc": 0,
                "elapsed_s": None,
                "json": path.name,
                "json_sha256": sha256_file(path),
                "gate": "PASS" if not failures else "FAIL",
                "gate_failures": failures,
            }
        )
    finalize_meta(meta, directory, already_finalized=True)
    meta["synthetic"] = True
    return meta


def cmd_meta_init(args) -> int:
    directory = pathlib.Path(args.results_dir).resolve()
    if args.synthetic:
        meta = build_synthetic_meta(args, directory)
        save_meta(directory, meta)
        print(f"wrote {meta_path(directory)} (synthetic)", file=sys.stderr)
        return 0
    meta = build_real_meta(args, directory)
    existing = meta_path(directory)
    if existing.exists():
        old = read_json(existing)
        if args.restart:
            pass
        else:
            meta["started_at"] = old.get("started_at") or meta["started_at"]
            meta["cells"] = old.get("cells", meta["cells"])
            meta["baseline"] = old.get("baseline", meta["baseline"])
            meta["ended_at"] = None
            meta["duration_s"] = None
            meta["status"] = "running"
    save_meta(directory, meta)
    print(f"wrote {meta_path(directory)}", file=sys.stderr)
    return 0


def cell_gate(model: str, stem: str, report: dict) -> list[str]:
    if model == "pi05":
        match = PI05_NAME_RE.match(stem + ".json")
        layer = match.group(1) if match else "l0"
        return pi05_cell_gate(layer, report)
    return gr00t_cell_gate(report)


def cmd_meta_cell(args) -> int:
    directory = pathlib.Path(args.results_dir).resolve()
    meta = load_meta(directory)
    cell = pathlib.Path(args.json).stem
    entry = {
        "cell": cell,
        "status": args.status,
        "rc": args.rc,
        "elapsed_s": args.elapsed,
        "json": args.json,
        "json_sha256": None,
        "gate": "—",
        "gate_failures": [],
        "error": args.error,
    }
    target = directory / args.json
    if target.exists():
        try:
            report = read_json(target)
            entry["json_sha256"] = sha256_file(target)
            failures = cell_gate(meta["model"], cell, report)
            entry["gate"] = "PASS" if not failures else "FAIL"
            entry["gate_failures"] = failures
        except (OSError, json.JSONDecodeError) as exc:
            entry["error"] = entry["error"] or f"JSON 无法读取: {exc}"
    runs = [run for run in meta["cells"]["runs"] if run.get("cell") != cell]
    runs.append(entry)
    runs.sort(key=lambda run: run["cell"])
    meta["cells"]["runs"] = runs
    meta["cells"]["ok"] = [run["cell"] for run in runs if run["status"] == "ok"]
    meta["cells"]["failed"] = [run["cell"] for run in runs if run["status"] == "failed"]
    meta["cells"]["skipped"] = [run["cell"] for run in runs if run["status"] == "skipped"]
    save_meta(directory, meta)
    return 0


def fill_from_json(meta: dict) -> None:
    directory = pathlib.Path(meta["results_dir"])
    if not directory.is_absolute():
        directory = REPO_ROOT / directory
    files = bench_files(directory)
    model = meta["model"]
    for path in files:
        try:
            report = read_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        if model == "pi05":
            checkpoint = report.get("checkpoint") or {}
            if checkpoint.get("path"):
                upsert_asset(meta, "checkpoint", str(checkpoint["path"]), checkpoint.get("model_sha256"))
            reference = (report.get("accuracy") or {}).get("reference") or {}
            if reference.get("path"):
                upsert_asset(meta, "gold", str(reference["path"]))
            calibration = report.get("calibration")
            if calibration and calibration.get("sha256"):
                meta["calibration"] = {
                    "path": calibration.get("path"),
                    "sha256": calibration.get("sha256"),
                    "used": True,
                    "status": "recorded",
                    "source": "bench_json",
                }
            if meta.get("workload") is None and report.get("workload"):
                meta["workload"] = report.get("workload")
            device = report.get("device")
            if device:
                meta["device"]["json_devices"] = sorted(
                    set(meta["device"].get("json_devices") or []) | {device}
                )
            if meta.get("accuracy_reference") is None and reference.get("schema"):
                meta["accuracy_reference"] = {
                    "schema": reference.get("schema"),
                    "inputs_sha256": reference.get("inputs_sha256"),
                }
        else:
            if report.get("checkpoint"):
                upsert_asset(meta, "checkpoint", str(report["checkpoint"]))
            if report.get("backbone"):
                upsert_asset(meta, "backbone", str(report["backbone"]))
            if report.get("fixture"):
                fixture = str(report["fixture"])
                if "/" not in fixture:
                    fixture = f"devlocal/gr00t/fixtures/{fixture}"
                upsert_asset(meta, "fixture", fixture)
            parity = report.get("parity") or {}
            if parity.get("reference"):
                upsert_asset(meta, "reference", str(parity["reference"]))
            if meta.get("workload") is None:
                meta["workload"] = {
                    "fixture": report.get("fixture"),
                    "token_count": (report.get("input") or {}).get("token_count"),
                }
            if report.get("device") is not None:
                device = f"musa:{report['device']}"
                meta["device"]["json_devices"] = sorted(
                    set(meta["device"].get("json_devices") or []) | {device}
                )


def finalize_meta(meta: dict, directory: pathlib.Path, already_finalized: bool) -> None:
    fill_from_json(meta)
    expected = expected_cell_stems(meta) or meta.get("matrix", {}).get("expected_cells") or []
    runs = {run.get("cell"): run for run in meta["cells"].get("runs") or []}
    for stem in expected:
        path = directory / f"{stem}.json"
        if stem not in runs:
            if path.exists():
                try:
                    report = read_json(path)
                    failures = cell_gate(meta["model"], stem, report)
                    runs[stem] = {
                        "cell": stem,
                        "status": "ok",
                        "rc": 0,
                        "elapsed_s": None,
                        "json": path.name,
                        "json_sha256": sha256_file(path),
                        "gate": "PASS" if not failures else "FAIL",
                        "gate_failures": failures,
                        "error": None,
                    }
                except (OSError, json.JSONDecodeError) as exc:
                    runs[stem] = {
                        "cell": stem,
                        "status": "failed",
                        "rc": None,
                        "elapsed_s": None,
                        "json": path.name,
                        "json_sha256": None,
                        "gate": "—",
                        "gate_failures": [],
                        "error": f"JSON 无法读取: {exc}",
                    }
            else:
                runs[stem] = {
                    "cell": stem,
                    "status": "failed",
                    "rc": None,
                    "elapsed_s": None,
                    "json": None,
                    "json_sha256": None,
                    "gate": "—",
                    "gate_failures": [],
                    "error": "缺少结果 JSON",
                }
    meta["cells"]["runs"] = sorted(runs.values(), key=lambda run: run["cell"])
    meta["cells"]["ok"] = [run["cell"] for run in meta["cells"]["runs"] if run["status"] == "ok"]
    meta["cells"]["failed"] = [run["cell"] for run in meta["cells"]["runs"] if run["status"] == "failed"]
    meta["cells"]["skipped"] = [run["cell"] for run in meta["cells"]["runs"] if run["status"] == "skipped"]
    meta["cells"]["expected"] = len(expected)
    meta["matrix"]["expected_cells"] = expected
    meta["ended_at"] = meta.get("ended_at") or now_iso()
    if meta.get("started_at") and meta.get("ended_at"):
        try:
            start = datetime.datetime.fromisoformat(meta["started_at"])
            end = datetime.datetime.fromisoformat(meta["ended_at"])
            meta["duration_s"] = max(0, int((end - start).total_seconds()))
        except ValueError:
            meta["duration_s"] = None
    if not already_finalized:
        _, devices = capture_gmi()
        index = parse_device_index(meta["device"].get("requested"))
        meta["device_state"]["after"] = [
            row for row in devices if index is None or row["index"] == index
        ]
    ok = len(meta["cells"]["ok"])
    failed = len(meta["cells"]["failed"])
    skipped = len(meta["cells"]["skipped"])
    if ok == len(expected) and expected:
        meta["status"] = "complete"
    elif ok > 0:
        meta["status"] = "partial"
    else:
        meta["status"] = "failed"
    cells, _ = pi05_discover(directory) if meta["model"] == "pi05" else gr00t_discover(directory)
    groups = cells if meta["model"] == "gr00t" else None
    meta["gate"] = overall_gate(meta, cells, groups)
    if not meta["gate"]["passed"] and meta["status"] == "complete":
        meta["status"] = "partial"
    if failed or skipped:
        meta["status"] = "partial" if ok else meta["status"]


def cmd_meta_finalize(args) -> int:
    directory = pathlib.Path(args.results_dir).resolve()
    meta = load_meta(directory)
    finalize_meta(meta, directory, already_finalized=False)
    meta["ended_at"] = meta.get("ended_at") or now_iso()
    save_meta(directory, meta)
    print(
        f"finalized {directory}: status={meta['status']} gate={'PASS' if meta['gate']['passed'] else 'FAIL'}",
        file=sys.stderr,
    )
    return 0


def cmd_brief(args) -> int:
    path = pathlib.Path(args.json)
    model = model_for_path(path)
    if model is None:
        print(f"ERROR: cannot identify model from {path}", file=sys.stderr)
        return 2
    try:
        report = read_json(path)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: cannot read {path}: {exc}", file=sys.stderr)
        return 2
    if model == "pi05":
        layers = report.get("layers_ms") or {}
        if not layers:
            print(f"ERROR: no layers_ms in {path}", file=sys.stderr)
            return 2
        layer_name, row = next(iter(layers.items()))
        layer_key = next((key for key, name in PI05_LAYERS if name == layer_name), "l0")
        failures = pi05_cell_gate(layer_key, report)
        accuracy = report.get("accuracy") or {}
        cosine = f"{accuracy['cosine']:.8f}" if accuracy.get("scored") else "—"
        execution = report.get("execution") or {}
        actual = next(iter((execution.get("layers") or {}).values()), "?")
        requested = execution.get("requested", "?")
        fallback = " fallback" if execution.get("fallback") else ""
        samples = row.get("samples", "?")
        print(
            f"{path.stem} | {layer_name} | p50 {row['p50']:.2f} | p95 {row['p95']:.2f} | "
            f"mean {row['mean']:.2f} | std {row['std']:.2f} | cos {cosine} | "
            f"{requested}->{actual}{fallback} {'PASS' if not failures else 'FAIL'} | n={samples}"
        )
        return 0 if not failures else 1
    failures = gr00t_cell_gate(report)
    latency = report.get("latency_ms") or {}
    parity = report.get("parity") or {}
    cosine = f"{parity['cosine']:.8f}" if parity.get("cosine") is not None else "—"
    relative = f"{parity['relative_l2']:.6f}" if parity.get("relative_l2") is not None else "—"

    def num(value):
        return float("nan") if value is None else value

    print(
        f"{path.stem} | p50 {num(latency.get('p50')):.4f} | "
        f"p95 {num(latency.get('p95')):.4f} | min {num(latency.get('min')):.4f} | "
        f"cos {cosine} | relL2 {relative} | "
        f"{report.get('requested_execution')}->{report.get('execution')} "
        f"{'PASS' if not failures else 'FAIL'} | n={report.get('iterations', '?')}"
    )
    return 0 if not failures else 1


# --------------------------------------------------------------------------- #
# baseline
# --------------------------------------------------------------------------- #


def baseline_metrics(model: str, directory: pathlib.Path) -> dict:
    if model == "pi05":
        cells, _ = pi05_discover(directory)
        metrics = {}
        for (layer, config), report in cells.items():
            if layer != "l0":
                continue
            value = (report.get("layers_ms") or {}).get("L0_model", {}).get("p50")
            if value is not None:
                metrics[config] = value
        return metrics
    groups, _ = gr00t_discover(directory)
    metrics = {}
    for (precision, execution), runs in groups.items():
        p50s = [
            (report.get("latency_ms") or {}).get("p50")
            for report in runs.values()
            if (report.get("latency_ms") or {}).get("p50") is not None
        ]
        value = median(p50s)
        if value is not None:
            metrics[(precision, execution)] = value
    return metrics


def select_baseline(info: dict, meta: dict, explicit: str | None) -> dict:
    if explicit == "none":
        return {"status": "none", "reason": "显式禁用基线"}
    if explicit and explicit != "auto":
        directory = pathlib.Path(explicit)
        if not directory.is_absolute():
            directory = REPO_ROOT / directory
        directory = directory.resolve()
        if not meta_path(directory).exists():
            raise SystemExit(f"ERROR: baseline has no meta.json: {directory}")
        return baseline_entry(info, meta, directory, "explicit")
    current = info["results_dir"]
    machine_dir = info["model_dir"] / info["machine"] / "results"
    candidates: list[pathlib.Path] = []
    if machine_dir.is_dir():
        for directory in sorted(p for p in machine_dir.iterdir() if p.is_dir()):
            if directory.resolve() == current.resolve():
                continue
            match = DATE_RE.match(directory.name)
            if not match or match.group(2):
                continue
            if directory.name >= info["stem"]:
                continue
            if not meta_path(directory).exists():
                continue
            candidate = read_json(meta_path(directory))
            if candidate.get("status") == "running":
                continue
            if not bench_files(directory):
                continue
            candidates.append(directory)
    if not candidates:
        return {"status": "none", "reason": "首轮，无基线"}
    candidates.sort(key=lambda p: (p.name, read_json(meta_path(p)).get("started_at") or ""))
    return baseline_entry(info, meta, candidates[-1], "auto:previous-main")


def baseline_entry(info: dict, meta: dict, directory: pathlib.Path, selected_by: str) -> dict:
    candidate = read_json(meta_path(directory))
    current_device = parse_device_index(meta["device"].get("requested"))
    base_device = parse_device_index(candidate["device"].get("requested"))
    same_device = current_device is not None and current_device == base_device
    sampling = meta.get("sampling", {})
    base_sampling = candidate.get("sampling", {})
    same_sampling = all(
        sampling.get(key) == base_sampling.get(key)
        for key in ("warmup", "samples", "iterations", "replicates")
    )
    current_build = (meta.get("kernel_build_id") or {}).get("value")
    base_build = (candidate.get("kernel_build_id") or {}).get("value")
    same_build = current_build is not None and current_build == base_build
    return {
        "status": "selected",
        "dir": rel_store(directory),
        "date": candidate.get("date"),
        "git_head": (candidate.get("git") or {}).get("head_short"),
        "kernel_build_id": base_build,
        "sampling": {key: base_sampling.get(key) for key in ("warmup", "samples", "iterations", "replicates")},
        "same_device": same_device,
        "same_sampling": same_sampling,
        "same_build": same_build,
        "same_condition": same_device and same_sampling and same_build,
        "selected_by": selected_by,
    }


def compare_rows(model: str, meta: dict) -> list[dict]:
    baseline = meta.get("baseline") or {}
    if baseline.get("status") != "selected":
        return []
    directory = pathlib.Path(baseline["dir"])
    if not directory.is_absolute():
        directory = REPO_ROOT / directory
    if not directory.is_dir():
        return []
    base_metrics = baseline_metrics(model, directory)
    rows: list[dict] = []
    current_dir = pathlib.Path(meta["results_dir"])
    if not current_dir.is_absolute():
        current_dir = REPO_ROOT / current_dir
    if model == "pi05":
        cells, _ = pi05_discover(current_dir)
        configs = pi05_order({config for _, config in cells})
        for config in configs:
            current = (cells.get(("l0", config)) or {}).get("layers_ms", {}).get("L0_model", {}).get("p50")
            base = base_metrics.get(config)
            if current is None or base is None:
                continue
            rows.append(
                {
                    "label": f"{pi05_config_label(config)}（L0 p50）",
                    "base": base,
                    "current": current,
                    "delta": pct_delta(current, base),
                    "digits": 2,
                }
            )
        return rows
    groups, _ = gr00t_discover(current_dir)
    for (precision, execution) in sorted(groups, key=lambda key: gr00t_key(*key)):
        p50s = [
            (report.get("latency_ms") or {}).get("p50")
            for report in groups[(precision, execution)].values()
            if (report.get("latency_ms") or {}).get("p50") is not None
        ]
        current = median(p50s)
        base = base_metrics.get((precision, execution))
        if current is None or base is None:
            continue
        rows.append(
            {
                "label": f"{precision}/{execution}（中位）",
                "base": base,
                "current": current,
                "delta": pct_delta(current, base),
                "digits": 4,
            }
        )
    return rows


def baseline_flags(baseline: dict) -> str:
    if baseline.get("status") != "selected":
        return baseline.get("reason") or "无基线"
    if baseline.get("same_condition"):
        return "是"
    parts = []
    if not baseline.get("same_device"):
        parts.append("设备不同")
    if not baseline.get("same_sampling"):
        parts.append("采样不同")
    if not baseline.get("same_build"):
        parts.append("build id 不同")
    return "否（" + "，".join(parts) + "）" if parts else "否"


# --------------------------------------------------------------------------- #
# report rendering
# --------------------------------------------------------------------------- #


def status_of(meta: dict) -> str:
    if not (meta.get("gate") or {}).get("passed", False):
        return "FAIL"
    if meta.get("status") == "partial":
        return "PARTIAL"
    if meta.get("status") in ("complete", "partial"):
        return "PASS"
    return "FAIL"


def dirty_text(git: dict) -> str:
    if not git or git.get("status") != "recorded":
        return "未记录（git 不可用）" if git else "未记录（无 git 信息）"
    if not git.get("dirty"):
        return "clean"
    files = git.get("porcelain") or []
    names = []
    for line in files[:5]:
        names.append(line[3:] if len(line) > 3 else line)
    suffix = "…" if (git.get("porcelain_truncated") or len(files) > 5) else ""
    return f"dirty（{len(files)}{'+' if git.get('porcelain_truncated') else ''} 个文件：{'、'.join(names)}{suffix}）"


def software_text(meta: dict) -> str:
    software = meta.get("software") or {}
    parts = []
    gmi = software.get("gmi") or {}
    if gmi.get("status") == "recorded":
        parts.append(f"driver {gmi.get('driver')} / gmi {gmi.get('version')}")
    else:
        parts.append("driver/gmi 未记录")
    mcc = software.get("mcc") or {}
    parts.append(f"mcc {mcc.get('version')}" if mcc.get("status") == "recorded" else "mcc 未记录")
    for key in ("musa", "mublas_lt"):
        entry = software.get(key) or {}
        if entry.get("status") == "recorded":
            parts.append(f"{key} {version_text(entry.get('version'))}")
    return "；".join(parts)


def sampling_text(meta: dict) -> str:
    sampling = meta.get("sampling") or {}
    if meta.get("model") == "pi05":
        return f"warmup {sampling.get('warmup')} / samples {sampling.get('samples')}"
    return (
        f"warmup {sampling.get('warmup')} / iterations {sampling.get('iterations')}"
        f" × {sampling.get('replicates')} 轮"
    )


def p50_definition(meta: dict) -> str:
    if meta.get("model") == "pi05":
        return "每层对稳态 iteration 延迟取第 50 百分位；L0 计分，L1/L2 只计时"
    return "每轮对 latency_ms.samples 取第 50 百分位；fp8/require-graph 取各轮中位"


def device_text(meta: dict) -> str:
    device = meta.get("device") or {}
    requested = device.get("requested") or "—"
    preflight = (meta.get("device_state") or {}).get("preflight") or {}
    if preflight.get("status") == "passed":
        return f"`{requested}`；preflight {preflight.get('util_percent')}% / {preflight.get('mem_used_mib')} MiB"
    if preflight.get("status") == "busy":
        return f"`{requested}`；preflight 忙卡（ALLOW_BUSY）"
    return f"`{requested}`；preflight 未记录"


def workload_text(meta: dict) -> str:
    workload = meta.get("workload") or {}
    if meta.get("model") == "pi05":
        if not workload:
            return "未记录（结果 JSON 无 workload）"
        return (
            f"{workload.get('num_views')} views × {workload.get('image_size')}；"
            f"T={workload.get('token_count')}；horizon {workload.get('action_horizon')}；"
            f"dim {workload.get('action_dim')}；flow {workload.get('num_flow_steps')}"
        )
    if not workload:
        return "未记录（结果 JSON 无 workload）"
    return f"fixture `{workload.get('fixture')}`；{workload.get('token_count')} token"


def window_text(meta: dict) -> str:
    started = meta.get("started_at") or "未记录"
    ended = meta.get("ended_at") or "未记录"
    duration = meta.get("duration_s")
    suffix = f"（{duration} s）" if duration is not None else ""
    return f"{started} → {ended}{suffix}"


def build_text(meta: dict) -> str:
    artifacts = (meta.get("build") or {}).get("artifacts") or []
    if not artifacts:
        status = (meta.get("build") or {}).get("status")
        reason = (meta.get("build") or {}).get("reason")
        return f"未记录（{reason}）" if status == "unknown" else "未记录（无构建产物）"
    parts = []
    for artifact in artifacts:
        sha = artifact.get("sha256")
        parts.append(f"{artifact.get('role')} `{display_path(artifact.get('path', ''))}` sha256 {sha[:12] if sha else '—'}")
    return "；".join(parts)


def tactics_text(meta: dict) -> str:
    tactics = meta.get("tactics") or {}
    if tactics.get("status") == "recorded":
        path = display_path(tactics.get("path", ""))
        sha = tactics.get("sha256") or ""
        if meta.get("model") == "gr00t":
            return f"不适用（GR00T 无 tactics 轴）；共用 `{path}`，{tactics.get('records')} 条，sha256 {sha[:12]}"
        return f"`{path}`，{tactics.get('records')} 条，sha256 {sha[:12]}"
    if tactics.get("status") == "not_applicable":
        return f"不适用（{tactics.get('reason')}）"
    return f"未记录（{tactics.get('reason') or tactics.get('status')}）"


def calibration_text(meta: dict) -> str:
    calibration = meta.get("calibration") or {}
    if calibration.get("status") == "recorded":
        sha = calibration.get("sha256") or ""
        return f"`{display_path(calibration.get('path', ''))}`，sha256 {sha[:12]}"
    if calibration.get("status") == "not_applicable":
        return f"不适用（{calibration.get('reason')}）"
    return f"未记录（{calibration.get('reason') or calibration.get('status')}）"


def kernel_build_text(meta: dict) -> str:
    entry = meta.get("kernel_build_id") or {}
    if entry.get("value"):
        return f"`{entry['value']}`（{entry.get('source')}）"
    return f"未记录（{entry.get('reason') or entry.get('status')}）"


def metadata_table(meta: dict) -> list[str]:
    matrix = meta.get("matrix") or {}
    cells = meta.get("cells") or {}
    rows = [
        ("模型 / 机器 / 架构", f"{MODELS[meta['model']]['title']} / {meta['machine']} / {meta.get('arch', {}).get('value')}"),
        ("代码 / 工作树", f"`{(meta.get('git') or {}).get('head_short') or '—'}`（{(meta.get('git') or {}).get('branch') or '—'}；{dirty_text(meta.get('git') or {})}）"),
        ("构建产物", build_text(meta)),
        ("kernel build id", kernel_build_text(meta)),
        ("tactics", tactics_text(meta)),
        ("calibration", calibration_text(meta)),
        ("软件栈", software_text(meta)),
        ("设备", device_text(meta)),
        ("工作负载", workload_text(meta)),
        ("采样 / p50 定义", f"{sampling_text(meta)}；{p50_definition(meta)}"),
        ("运行窗口", window_text(meta)),
        ("矩阵 / 单元状态", f"{len(matrix.get('expected_cells') or [])} 格；ok {len(cells.get('ok') or [])} / failed {len(cells.get('failed') or [])} / skipped {len(cells.get('skipped') or [])}；{status_of(meta)}"),
        ("结果目录", f"`{display_path(meta.get('results_dir', ''))}`"),
    ]
    lines = ["| 项目 | 值 |", "|---|---|"]
    lines.extend(f"| {name} | {value} |" for name, value in rows)
    return lines


def markdown_table(header: list[str], aligns: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(str(cell) for cell in header) + " |"]
    lines.append("|" + "|".join(aligns) + "|")
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return lines


def pi05_section_results(cells: dict[tuple[str, str], dict]) -> list[str]:
    configs = pi05_order({config for _, config in cells})
    lines: list[str] = []
    lines.append("### 2.2 p50 延迟矩阵（ms）")
    lines.append("")
    header = ["层"] + [pi05_config_label(config) for config in configs]
    aligns = ["---"] + ["---:"] * len(configs)
    rows = []
    for layer, layer_name in PI05_LAYERS:
        values = []
        for config in configs:
            report = cells.get((layer, config))
            value = None if report is None else (report.get("layers_ms") or {}).get(layer_name, {}).get("p50")
            values.append(fmt(value))
        rows.append([layer_name] + values)
    lines.extend(markdown_table(header, aligns, rows))
    lines.append("")
    lines.append("### 2.3 详细统计（ms）")
    lines.append("")
    header = ["层", "配置", "p50", "p95", "mean", "std", "min", "max", "cosine", "mode"]
    aligns = ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---"]
    rows = []
    for config in configs:
        for layer, layer_name in PI05_LAYERS:
            report = cells.get((layer, config))
            if report is None or layer_name not in (report.get("layers_ms") or {}):
                rows.append([layer_name, pi05_config_label(config)] + ["—"] * 7 + ["missing"])
                continue
            stat = report["layers_ms"][layer_name]
            accuracy = report.get("accuracy") or {}
            cosine = fmt(accuracy.get("cosine"), 8) if accuracy.get("scored") else "—"
            mode = (report.get("execution") or {}).get("layers", {}).get(layer, "?")
            rows.append(
                [
                    layer_name,
                    pi05_config_label(config),
                    fmt(stat.get("p50")),
                    fmt(stat.get("p95")),
                    fmt(stat.get("mean")),
                    fmt(stat.get("std")),
                    fmt(stat.get("min")),
                    fmt(stat.get("max")),
                    cosine,
                    mode,
                ]
            )
    lines.extend(markdown_table(header, aligns, rows))
    lines.append("")
    lines.append("### 2.4 壳层开销（p50，ms）")
    lines.append("")
    header = ["配置", "L0", "L1", "L2", "L1−L0", "L2−L1"]
    aligns = ["---", "---:", "---:", "---:", "---:", "---:"]
    rows = []
    for config in configs:
        values = {}
        for layer, layer_name in PI05_LAYERS:
            report = cells.get((layer, config))
            values[layer] = None if report is None else (report.get("layers_ms") or {}).get(layer_name, {}).get("p50")
        l0, l1, l2 = values["l0"], values["l1"], values["l2"]
        rows.append(
            [
                pi05_config_label(config),
                fmt(l0),
                fmt(l1),
                fmt(l2),
                fmt(None if l0 is None or l1 is None else l1 - l0),
                fmt(None if l1 is None or l2 is None else l2 - l1),
            ]
        )
    lines.extend(markdown_table(header, aligns, rows))
    lines.append("")
    lines.append("### 2.5 收益与门限")
    lines.append("")
    header = ["对比", "加速比", "降幅"]
    aligns = ["---", "---:", "---:"]
    rows = []
    for base_config, other_config, label in PI05_PAIRS:
        base = (cells.get(("l0", base_config)) or {}).get("layers_ms", {}).get("L0_model", {}).get("p50")
        other = (cells.get(("l0", other_config)) or {}).get("layers_ms", {}).get("L0_model", {}).get("p50")
        if base is None or other is None:
            continue
        rows.append([label, f"{base / other:.2f}×", f"{pct_delta(other, base):+.1f}%"])
    lines.extend(markdown_table(header, aligns, rows))
    return lines


def gr00t_section_results(groups: dict[tuple[str, str], dict[int, dict]], meta: dict) -> list[str]:
    lines: list[str] = []
    lines.append("### 2.2 逐格明细（ms）")
    lines.append("")
    header = ["配置", "轮", "p50", "p95", "min", "cosine", "relL2", "max_abs", "执行", "gate"]
    aligns = ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---", "---"]
    rows = []
    for precision, execution in sorted(groups, key=lambda key: gr00t_key(*key)):
        for replicate in sorted(groups[(precision, execution)]):
            report = groups[(precision, execution)][replicate]
            latency = report.get("latency_ms") or {}
            parity = report.get("parity") or {}
            failures = gr00t_cell_gate(report)
            rows.append(
                [
                    f"{precision}/{execution}",
                    f"r{replicate}",
                    fmt(latency.get("p50"), 4),
                    fmt(latency.get("p95"), 4),
                    fmt(latency.get("min"), 4),
                    fmt(parity.get("cosine"), 8),
                    fmt(parity.get("relative_l2"), 6),
                    fmt(parity.get("max_abs"), 4),
                    str(report.get("execution", "?")),
                    "PASS" if not failures else "FAIL",
                ]
            )
    lines.extend(markdown_table(header, aligns, rows))
    lines.append("")
    lines.append("### 2.3 按配置聚合（ms）")
    lines.append("")
    latency_applicable = (meta.get("arch") or {}).get("value") != "mp_22"
    within_header = f"≤ {TARGET_MS:.4f}" if latency_applicable else f"≤ {TARGET_MS:.4f}（不适用）"
    header = ["配置", "轮数", "p50 中位", "p50 最小", "p50 最大", within_header]
    aligns = ["---", "---:", "---:", "---:", "---:", "---"]
    rows = []
    for row in gr00t_aggregate(groups):
        within = ("yes" if row["within"] else "no") if latency_applicable else "—（不适用）"
        rows.append(
            [
                f"{row['precision']}/{row['execution']}",
                str(row["runs"]),
                fmt(row["median"], 4),
                fmt(row["min"], 4),
                fmt(row["max"], 4),
                within,
            ]
        )
    lines.extend(markdown_table(header, aligns, rows))
    lines.append("")
    lines.append("### 2.4 收益")
    lines.append("")
    header = ["对比", "加速比", "降幅"]
    aligns = ["---", "---:", "---:"]
    rows = []
    metrics = {}
    for row in gr00t_aggregate(groups):
        metrics[(row["precision"], row["execution"])] = row["median"]
    for base_p, base_e, other_p, other_e, label in GR00T_PAIRS:
        base = metrics.get((base_p, base_e))
        other = metrics.get((other_p, other_e))
        if base is None or other is None:
            continue
        rows.append([label, f"{base / other:.2f}×", f"{pct_delta(other, base):+.1f}%"])
    lines.extend(markdown_table(header, aligns, rows))
    lines.append("")
    lines.append("### 2.5 门限")
    lines.append("")
    lines.extend(gate_bullets(meta, {}, groups))
    lines.append("")
    return lines


def gate_bullets(meta: dict, cells, groups) -> list[str]:
    runs = (meta.get("cells") or {}).get("runs") or []
    total = len(runs)
    passed = sum(1 for run in runs if run.get("gate") == "PASS")
    lines = []
    if meta["model"] == "pi05":
        cosines = []
        fallback = 0
        graph_ok = 0
        graph_total = 0
        for (layer, _config), report in cells.items():
            accuracy = report.get("accuracy") or {}
            if layer == "l0" and accuracy.get("scored") and accuracy.get("cosine") is not None:
                cosines.append(accuracy["cosine"])
            execution = report.get("execution") or {}
            if execution.get("fallback"):
                fallback += 1
            requested = execution.get("requested")
            actual = (execution.get("layers") or {}).get(layer)
            if requested in ("require-graph", "prefer-graph"):
                graph_total += 1
                if actual == "graph":
                    graph_ok += 1
        cosine_text = f"{min(cosines):.8f}–{max(cosines):.8f}" if cosines else "—"
        lines.append(
            f"- 门限判定：{passed}/{total} PASS；cosine {cosine_text}；"
            f"fallback {fallback}；require-graph→graph {graph_ok}/{graph_total}。"
        )
    else:
        cosines = []
        noise_ok = 0
        repeat = []
        for runs_by_rep in groups.values():
            for report in runs_by_rep.values():
                parity = report.get("parity") or {}
                if parity.get("cosine") is not None:
                    cosines.append(parity["cosine"])
                if parity.get("noise_exact_match"):
                    noise_ok += 1
                repeat.append(report.get("repeat_normalized_max_abs"))
        cosine_text = f"{min(cosines):.8f}–{max(cosines):.8f}" if cosines else "—"
        repeat_text = f"{max(repeat):.1f}" if repeat and all(v is not None for v in repeat) else "—"
        lines.append(
            f"- 门限判定：{passed}/{total} PASS；cosine {cosine_text}；"
            f"noise exact {noise_ok}/{total}；repeat_normalized_max_abs max {repeat_text}。"
        )
        latency = (meta.get("gate") or {}).get("latency_gate") or {}
        if latency.get("status") == "recorded":
            verdict = "PASS" if latency.get("passed") else "FAIL"
            lines.append(
                f"- 60 Hz 时延门：fp8/require-graph 中位 {latency['value_ms']:.4f} ms "
                f"≤ {TARGET_MS:.4f} ms {verdict}；余量 {latency.get('margin_ms', 0):+.4f} ms。"
                if latency.get("passed")
                else f"- 60 Hz 时延门：fp8/require-graph 中位 {latency['value_ms']:.4f} ms "
                f"> {TARGET_MS:.4f} ms FAIL；超出 {-latency.get('margin_ms', 0):.4f} ms。"
            )
        elif latency.get("status") == "not_applicable":
            lines.append(f"- 60 Hz 时延门：不适用（{latency.get('reason')}）。")
        else:
            lines.append(f"- 60 Hz 时延门：未记录（{latency.get('reason')}）。")
    return lines


def key_compare_row(model: str, rows: list[dict], arch: str | None = None) -> dict:
    if model == "pi05":
        wanted = ["fp8_static / graph（L0 p50）", "bf16 / graph（L0 p50）"]
    else:
        wanted = [gr00t_target_label(arch)]
    for needle in wanted:
        for row in rows:
            if row["label"] == needle:
                return row
    return rows[0]


def section_conclusion(meta: dict, cells, groups) -> list[str]:
    lines = ["## 1. 结论", ""]
    model = meta["model"]
    status = status_of(meta)
    if model == "pi05":
        configs = pi05_order({config for _, config in cells})
        entries = []
        for config in configs:
            report = cells.get(("l0", config))
            value = None if report is None else (report.get("layers_ms") or {}).get("L0_model", {}).get("p50")
            if value is not None:
                entries.append((config, value))
        if entries:
            text = "、".join(f"{pi05_config_label(config)} {value:.2f}" for config, value in entries)
            best = min(entries, key=lambda item: item[1])
            lines.append(f"- 主指标：L0 p50（ms）：{text}；最低 {pi05_config_label(best[0])} {best[1]:.2f}。")
        else:
            lines.append("- 主指标：无可用 L0 单元。")
        overhead = []
        for config in configs:
            report = cells.get(("l0", config))
            if report is None:
                continue
            l0 = (report.get("layers_ms") or {}).get("L0_model", {}).get("p50")
            l1_report = cells.get(("l1", config))
            l2_report = cells.get(("l2", config))
            l1 = None if l1_report is None else (l1_report.get("layers_ms") or {}).get("L1_rust", {}).get("p50")
            l2 = None if l2_report is None else (l2_report.get("layers_ms") or {}).get("L2_python_api", {}).get("p50")
            if l0 is not None and l1 is not None and l2 is not None:
                overhead.append((config, l1 - l0, l2 - l1, l0))
        if overhead:
            config, shell1, shell2, _l0 = min(overhead, key=lambda item: item[3])
            lines.append(
                f"- 壳层开销：{pi05_config_label(config)} 的 L1−L0 {shell1:+.2f} ms、L2−L1 {shell2:+.2f} ms。"
            )
        else:
            lines.append("- 壳层开销：未记录（缺少 l0/l1/l2 完整结果）。")
    else:
        aggregate = gr00t_aggregate(groups)
        entries = []
        for row in aggregate:
            if row["median"] is not None:
                entries.append((row, row["median"]))
        if entries:
            text = "、".join(f"{row['precision']}/{row['execution']} {value:.4f}" for row, value in entries)
            lines.append(f"- 主指标：各配置 p50 中位（ms）：{text}。")
        else:
            lines.append("- 主指标：无可用单元。")
    lines.extend(gate_bullets(meta, cells, groups))
    baseline = meta.get("baseline") or {}
    rows = compare_rows(meta["model"], meta)
    if baseline.get("status") == "selected" and rows:
        key = key_compare_row(meta["model"], rows, (meta.get("arch") or {}).get("value"))
        digits = key["digits"]
        lines.append(
            f"- 相对基线：`{display_path(baseline['dir'])}`；{key['label']} "
            f"{key['base']:.{digits}f} → {key['current']:.{digits}f}（{key['delta']:+.1f}%）；"
            f"同口径：{baseline_flags(baseline)}。"
        )
    else:
        lines.append(f"- 相对基线：{baseline.get('reason') or '首轮，无基线'}。")
    failed = (meta.get("cells") or {}).get("failed") or []
    skipped = (meta.get("cells") or {}).get("skipped") or []
    anomalies = []
    if failed:
        anomalies.append(f"failed {len(failed)}（{', '.join(failed[:3])}）")
    if skipped:
        anomalies.append(f"skipped {len(skipped)}")
    if not failed and not skipped:
        anomalies.append("无失败/跳过")
    git = meta.get("git") or {}
    if git.get("dirty"):
        anomalies.append(dirty_text(git))
    if baseline.get("status") == "selected" and not baseline.get("same_condition"):
        anomalies.append(f"基线口径：{baseline_flags(baseline)}")
    lines.append(f"- 异常与限制：{'；'.join(anomalies) if anomalies else '无失败/跳过；工作树 clean'}。")
    lines.append(
        f"- 适用范围：commit `{(meta.get('git') or {}).get('head_short') or '—'}`；"
        f"kernel build id `{(meta.get('kernel_build_id') or {}).get('value') or '—'}`；"
        f"`{(meta.get('device') or {}).get('requested')}`；{sampling_text(meta)}。"
    )
    lines.append("")
    return lines


def section_repro(meta: dict) -> list[str]:
    lines = ["## 3. 复现", ""]
    lines.append("### 3.1 结果与命令")
    lines.append("")
    lines.append(f"- 结果目录：`{display_path(meta.get('results_dir', ''))}`")
    if meta.get("report_path"):
        lines.append(f"- 报告文件：`{display_path(meta['report_path'])}`")
    command = (meta.get("command") or "").replace(str(REPO_ROOT) + "/", "").replace("/workspace/", "…/")
    lines.append("")
    lines.append("```bash")
    lines.append(command or "未记录（meta.json 无 command）")
    lines.append("```")
    lines.append("")
    lines.append("### 3.2 生成与校验")
    lines.append("")
    lines.append("```bash")
    lines.append(
        f"python3 {PERF_SCRIPT} report "
        f"--results-dir {display_path(meta.get('results_dir', ''))} --baseline auto"
    )
    lines.append(f"python3 {PERF_SCRIPT} index --model {meta['model']}")
    lines.append(f"python3 {PERF_SCRIPT} check --model {meta['model']}")
    lines.append("```")
    lines.append("")
    lines.append("### 3.3 资产与软件栈")
    lines.append("")
    header = ["资产", "路径", "sha256 / 校验"]
    aligns = ["---", "---", "---"]
    rows = []
    for artifact in (meta.get("build") or {}).get("artifacts") or []:
        rows.append(
            [
                f"build {artifact.get('role')}",
                f"`{display_path(artifact.get('path', ''))}`",
                artifact.get("sha256") or "—",
            ]
        )
    for asset in meta.get("assets") or []:
        rows.append(
            [
                asset.get("role", "asset"),
                f"`{display_path(asset.get('path', ''))}`",
                asset.get("sha256") or ("目录" if asset.get("exists_at_run") else "缺失"),
            ]
        )
    tactics = meta.get("tactics") or {}
    if tactics.get("status") == "recorded":
        rows.append(
            [
                "tactics",
                f"`{display_path(tactics.get('path', ''))}`",
                f"{tactics.get('records')} 条；{tactics.get('sha256') or '—'}",
            ]
        )
    calibration = meta.get("calibration") or {}
    if calibration.get("status") == "recorded":
        rows.append(
            [
                "calibration",
                f"`{display_path(calibration.get('path', ''))}`",
                calibration.get("sha256") or "—",
            ]
        )
    lines.extend(markdown_table(header, aligns, rows))
    lines.append("")
    header = ["软件", "值"]
    aligns = ["---", "---"]
    rows = [
        ["driver / gmi", f"{(meta.get('software') or {}).get('gmi', {}).get('driver') or '—'} / "
                         f"{(meta.get('software') or {}).get('gmi', {}).get('version') or '—'}"],
        ["mcc", (meta.get("software") or {}).get("mcc", {}).get("version") or "—"],
        ["MUSA", version_text((meta.get("software") or {}).get("musa", {}).get("version"))],
        ["muBLAS(Lt)", version_text((meta.get("software") or {}).get("mublas_lt", {}).get("version"))],
    ]
    lines.extend(markdown_table(header, aligns, rows))
    return lines


def render_report(meta: dict) -> str:
    model = meta["model"]
    directory = pathlib.Path(meta["results_dir"])
    if not directory.is_absolute():
        directory = REPO_ROOT / directory
    if model == "pi05":
        cells, _ = pi05_discover(directory)
        groups = {}
    else:
        cells = {}
        groups, _ = gr00t_discover(directory)
    title = MODELS[model]["title"]
    label_suffix = f" / {meta['label']}" if meta.get("label") else ""
    lines: list[str] = []
    lines.append(f"# {title} MUSA 性能报告：{meta['machine']} / {meta['date']}{label_suffix}")
    lines.append("")
    lines.append(
        f"> 结果目录：`{display_path(meta.get('results_dir', ''))}` ｜ 状态：{status_of(meta)} ｜ "
        f"代码：`{(meta.get('git') or {}).get('head_short') or '—'}` ｜ "
        f"设备：`{(meta.get('device') or {}).get('requested') or '—'}` ｜ 采样：{sampling_text(meta)}"
    )
    lines.append("")
    lines.extend(section_conclusion(meta, cells, groups))
    lines.append("## 2. 结果")
    lines.append("")
    lines.append("### 2.1 运行元数据")
    lines.append("")
    lines.extend(metadata_table(meta))
    lines.append("")
    if model == "pi05":
        lines.extend(pi05_section_results(cells))
    else:
        lines.extend(gr00t_section_results(groups, meta))
    lines.append("")
    lines.append("### 2.6 基线对比")
    lines.append("")
    baseline = meta.get("baseline") or {}
    rows = compare_rows(model, meta)
    if baseline.get("status") == "selected" and rows:
        header = ["指标", "基线", "本次", "变化", "同口径"]
        aligns = ["---", "---:", "---:", "---:", "---"]
        table_rows = []
        for row in rows:
            digits = row["digits"]
            table_rows.append(
                [
                    row["label"],
                    f"{row['base']:.{digits}f}",
                    f"{row['current']:.{digits}f}",
                    f"{row['delta']:+.1f}%",
                    baseline_flags(baseline),
                ]
            )
        lines.extend(markdown_table(header, aligns, table_rows))
        lines.append("")
        lines.append(
            f"口径：同设备={'是' if baseline.get('same_device') else '否'}；"
            f"同采样={'是' if baseline.get('same_sampling') else '否'}；"
            f"同 build={'是' if baseline.get('same_build') else '否'}。"
        )
    else:
        lines.append(baseline.get("reason") or "首轮，无基线。")
    lines.append("")
    lines.extend(section_repro(meta))
    return "\n".join(lines).rstrip("\n") + "\n"


# --------------------------------------------------------------------------- #
# index and report commands
# --------------------------------------------------------------------------- #


def index_rows(model: str) -> list[list[str]]:
    model_dir = rel_model_dir(model)
    rows: list[list[str]] = []
    for directory in result_dirs(model_dir):
        try:
            rel = directory.resolve().relative_to(model_dir.resolve())
        except ValueError:
            continue
        bench = bench_files(directory)
        count = len(bench)
        meta_file = meta_path(directory)
        report = "—"
        description = "无 meta"
        if meta_file.exists():
            try:
                meta = read_json(meta_file)
            except (OSError, json.JSONDecodeError):
                meta = None
            if meta:
                stem = directory.name
                match = DATE_RE.match(stem)
                label = match.group(2) if match and match.group(2) else ""
                status = status_of(meta)
                head = (meta.get("git") or {}).get("head_short") or "—"
                key = ""
                if meta.get("model") == "pi05":
                    cells, _ = pi05_discover(directory)
                    metric = pi05_key_metric(cells)
                    if metric:
                        key = f"；L0 {pi05_config_label(metric[0])} {metric[1]:.2f} ms"
                else:
                    groups, _ = gr00t_discover(directory)
                    aggregate = gr00t_aggregate(groups)
                    precision, execution = gr00t_target((meta.get("arch") or {}).get("value"))
                    target = next(
                        (row for row in aggregate if row["precision"] == precision and row["execution"] == execution),
                        None,
                    )
                    if target and target["median"] is not None:
                        key = f"；{precision}/{execution} 中位 {target['median']:.4f} ms"
                description = f"{status}；{head}{key}"
                if label:
                    description = f"label：{label}；{description}"
                    report = "—（label 轮只留档）"
                else:
                    report_file = model_dir / meta["machine"] / f"{meta['date']}.md"
                    if report_file.exists():
                        report = f"[{report_file.name}]({meta['machine']}/{report_file.name})"
                    else:
                        report = "缺失"
        rows.append(
            [
                f"`{rel.as_posix().rstrip('/')}/`",
                str(count),
                report,
                description,
            ]
        )
    rows.sort(key=lambda row: row[0])
    return rows


def render_index(model: str) -> str:
    lines = [
        f"# {MODELS[model]['title']} 结果数据索引",
        "",
        f"> 由 `{PERF_SCRIPT} index` 生成，勿手改。每个含 `bench_*.json` 或 `meta.json` 的 results 目录一行。",
        "",
        "| 结果目录 | bench JSON | 报告 | 说明 |",
        "|---|---:|---|---|",
    ]
    for row in index_rows(model):
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines).rstrip("\n") + "\n"


def cmd_index(args) -> int:
    for model in models_in(args.model):
        model_dir = rel_model_dir(model)
        path = model_dir / "RESULTS_INDEX.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_index(model))
        print(f"wrote {path}", file=sys.stderr)
    return 0


def render_one_report(directory: pathlib.Path, baseline: str) -> int:
    info = parse_results_dir(directory)
    if info["label"]:
        print(
            "ERROR: label 轮只进索引，不生成报告（主轮报告由 run_matrix.sh 自动生成）",
            file=sys.stderr,
        )
        return 2
    meta = load_meta(directory)
    if meta.get("status") == "running":
        print("ERROR: 运行未完成（meta.status=running），先执行 meta finalize", file=sys.stderr)
        return 2
    if baseline == "keep":
        pass
    elif baseline == "auto" and (meta.get("baseline") or {}).get("status") == "selected":
        pass
    else:
        meta["baseline"] = select_baseline(info, meta, baseline)
    report_path = report_path_for(info)
    meta["report_path"] = rel_store(report_path)
    text = render_report(meta)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text)
    save_meta(directory, meta)
    print(f"wrote {report_path} (status {status_of(meta)})", file=sys.stderr)
    return 0


def cmd_report(args) -> int:
    if args.results_dir:
        return render_one_report(pathlib.Path(args.results_dir).resolve(), args.baseline)
    rc = 0
    for model in models_in(args.model):
        for directory in result_dirs(rel_model_dir(model)):
            info = parse_results_dir(directory)
            if info["label"] or not meta_path(directory).exists():
                continue
            if read_json(meta_path(directory)).get("status") == "running":
                continue
            rc = max(rc, render_one_report(directory, args.baseline))
    return rc


# --------------------------------------------------------------------------- #
# check
# --------------------------------------------------------------------------- #


def check_report_file(model: str, directory: pathlib.Path, meta: dict) -> list[str]:
    errors: list[str] = []
    info = parse_results_dir(directory)
    if info["label"]:
        stray = info["model_dir"] / info["machine"] / f"{info['stem']}.md"
        if stray.exists():
            errors.append(f"{directory}: label 轮不应生成报告（{stray}）")
        return errors
    path = report_path_for(info)
    if not path.exists():
        return [f"{path}: 主轮缺少报告"]
    text = path.read_text()
    headings = [line for line in text.splitlines() if line.startswith("## ")]
    expected = ["## 1. 结论", "## 2. 结果", "## 3. 复现"]
    if headings != expected:
        errors.append(f"{path}: H2 必须恰好是 {expected}，实际 {headings}")
    if "/workspace/" in text:
        errors.append(f"{path}: 出现绝对 /workspace/ 路径")
    if re.search(r"\{\{|TODO|TBD|待填写", text):
        errors.append(f"{path}: 出现占位符")
    header_status = re.search(r"状态：([^｜\s]+)", text)
    if header_status and header_status.group(1) != status_of(meta):
        errors.append(
            f"{path}: 头部状态 {header_status.group(1)} != meta {status_of(meta)}"
        )
    rendered = render_report(meta)
    if text != rendered:
        left = rendered.splitlines()
        right = text.splitlines()
        for index in range(max(len(left), len(right))):
            want = left[index] if index < len(left) else "<缺行>"
            got = right[index] if index < len(right) else "<缺行>"
            if want != got:
                errors.append(f"{path}: 与重渲染不一致（第 {index + 1} 行）期望 {want!r}，实际 {got!r}")
                break
    return errors


def check_meta(model: str, directory: pathlib.Path, strict_artifacts: bool = False) -> list[str]:
    errors: list[str] = []
    meta_file = meta_path(directory)
    if not meta_file.exists():
        return [f"{directory}: 有 bench JSON 但缺少 meta.json"]
    try:
        meta = read_json(meta_file)
    except (OSError, json.JSONDecodeError) as exc:
        return [f"{meta_file}: 无法读取: {exc}"]
    if meta.get("schema") != META_SCHEMA:
        errors.append(f"{meta_file}: schema 必须是 {META_SCHEMA}")
    for key in ("model", "machine", "date", "results_dir", "sampling", "cells", "gate", "baseline"):
        if key not in meta:
            errors.append(f"{meta_file}: 缺少字段 {key}")
    if meta.get("status") == "running":
        errors.append(f"{meta_file}: status=running（运行未完成）")
    if not meta.get("synthetic"):
        if (meta.get("git") or {}).get("status") != "recorded":
            errors.append(f"{meta_file}: git 未记录")
        if not (meta.get("build") or {}).get("artifacts"):
            errors.append(f"{meta_file}: build.artifacts 为空")
    expected = expected_cell_stems(meta)
    stored = (meta.get("matrix") or {}).get("expected_cells") or []
    if expected != stored:
        errors.append(f"{meta_file}: expected_cells 与 sampling 不一致")
    runs = {run.get("cell"): run for run in (meta.get("cells") or {}).get("runs") or []}
    if set(runs) != set(expected):
        missing = sorted(set(expected) - set(runs))
        extra = sorted(set(runs) - set(expected))
        if missing:
            errors.append(f"{meta_file}: 缺少单元记录 {missing}")
        if extra:
            errors.append(f"{meta_file}: 多余单元记录 {extra}")
    actual = {path.stem for path in bench_files(directory)}
    if actual - set(expected):
        errors.append(f"{meta_file}: 存在 expected 之外的 bench JSON {sorted(actual - set(expected))}")
    for stem, run in sorted(runs.items()):
        path = directory / f"{stem}.json"
        if run.get("status") == "failed":
            continue
        if not path.exists():
            errors.append(f"{meta_file}: {stem} 标记 {run.get('status')} 但 JSON 缺失")
            continue
        if run.get("json_sha256") and sha256_file(path) != run["json_sha256"]:
            errors.append(f"{meta_file}: {stem} json_sha256 不匹配")
        try:
            report = read_json(path)
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"{path}: 无法读取: {exc}")
            continue
        failures = cell_gate(model, stem, report)
        gate = "PASS" if not failures else "FAIL"
        if run.get("gate") != gate:
            errors.append(f"{meta_file}: {stem} gate {run.get('gate')} != 重算 {gate}")
    groups = None
    if model == "pi05":
        cells, _ = pi05_discover(directory)
    else:
        groups, _ = gr00t_discover(directory)
    recomputed = overall_gate(meta, {}, groups)
    stored_gate = meta.get("gate") or {}
    if stored_gate.get("passed") != recomputed.get("passed"):
        errors.append(
            f"{meta_file}: gate.passed {stored_gate.get('passed')} != 重算 {recomputed.get('passed')}"
        )
    if stored_gate.get("failures") != recomputed.get("failures"):
        errors.append(f"{meta_file}: gate.failures 与重算不一致")
    if not recomputed.get("passed") and not meta.get("label"):
        errors.append(f"{meta_file}: gate FAIL: {'; '.join(recomputed.get('failures') or [])}")
    local = local_machine()
    foreign_results = bool(meta.get("machine")) and local is not None and meta.get("machine") != local
    for artifact in (meta.get("build") or {}).get("artifacts") or []:
        path = pathlib.Path(artifact.get("path", ""))
        if not path.is_absolute():
            path = REPO_ROOT / path
        if not path.exists():
            message = f"{meta_file}: 构建产物不存在 {artifact.get('path')}"
            if foreign_results:
                print(f"WARNING: {message}（{meta.get('machine')} 结果，本机为 {local}，未校验）")
            else:
                errors.append(message)
        elif artifact.get("sha256") and sha256_file(path) != artifact["sha256"]:
            message = f"{meta_file}: 构建产物 sha256 变化 {artifact.get('path')}"
            if strict_artifacts:
                errors.append(message)
            else:
                print(f"WARNING: {message}")
    return errors


def cmd_check(args) -> int:
    errors: list[str] = []
    for model in models_in(args.model):
        model_dir = rel_model_dir(model)
        reports = 0
        for directory in result_dirs(model_dir):
            if args.since:
                try:
                    if parse_results_dir(directory)["date"] < args.since:
                        continue
                except SystemExit:
                    continue
            meta_errors = check_meta(model, directory, args.strict_artifacts)
            errors.extend(meta_errors)
            if meta_path(directory).exists() and not any("无法读取" in error for error in meta_errors):
                meta = read_json(meta_path(directory))
                errors.extend(check_report_file(model, directory, meta))
                reports += 1
        index_path = model_dir / "RESULTS_INDEX.md"
        if not index_path.exists():
            errors.append(f"{index_path}: 索引文件不存在（运行 perf.py index --model {model}）")
        else:
            expected_index = render_index(model)
            if index_path.read_text() != expected_index:
                errors.append(f"{index_path}: 与 perf.py index 重渲染不一致")
    for error in errors:
        print(f"ERROR: {error}")
    if errors:
        print(f"\n{len(errors)} error(s)")
        return 1
    print("OK")
    return 0


def regress_rows(
    model: str,
    directory: pathlib.Path,
    base_dir: pathlib.Path,
    warn_pct: float,
    fail_pct: float,
) -> list[dict]:
    current = baseline_metrics(model, directory)
    base = baseline_metrics(model, base_dir)
    if model == "pi05":
        keys = pi05_order(set(current) & set(base))
        label = pi05_config_label
    else:
        keys = sorted(set(current) & set(base), key=lambda key: gr00t_key(*key))
        label = lambda key: f"{key[0]}/{key[1]}（中位）"
    rows = []
    for key in keys:
        base_value = base[key]
        current_value = current[key]
        if not base_value:
            continue
        delta = pct_delta(current_value, base_value)
        if delta >= fail_pct:
            verdict = "FAIL"
        elif delta >= warn_pct:
            verdict = "WARN"
        else:
            verdict = "OK"
        rows.append(
            {
                "metric": label(key),
                "base_ms": base_value,
                "current_ms": current_value,
                "delta_pct": delta,
                "verdict": verdict,
            }
        )
    return rows


def cmd_regress(args) -> int:
    payload = {
        "mode": args.mode,
        "warn_pct": args.warn_pct,
        "fail_pct": args.fail_pct,
        "models": [],
    }
    failures = 0
    for model in models_in(args.model):
        if args.results_dir:
            directory = pathlib.Path(args.results_dir).resolve()
            info = parse_results_dir(directory)
            if info["model"] != model:
                continue
        else:
            machine = args.machine or local_machine()
            if not machine:
                print("ERROR: cannot detect machine; pass --machine", file=sys.stderr)
                return 2
            date = args.date or datetime.date.today().isoformat()
            directory = rel_model_dir(model) / machine / "results" / date
            if not directory.is_dir():
                print(f"WARNING: {model}: no results directory {directory}", file=sys.stderr)
                payload["models"].append(
                    {"model": model, "status": "missing", "dir": rel_store(directory)}
                )
                continue
        info = parse_results_dir(directory)
        if info["label"]:
            print(f"WARNING: {model}: label run {directory}; regress skipped", file=sys.stderr)
            payload["models"].append(
                {"model": model, "status": "label", "dir": rel_store(directory)}
            )
            continue
        if not meta_path(directory).exists():
            print(f"WARNING: {model}: no meta.json under {directory}", file=sys.stderr)
            payload["models"].append(
                {"model": model, "status": "missing", "dir": rel_store(directory)}
            )
            continue
        meta = load_meta(directory)
        baseline = meta.get("baseline") or {}
        if args.baseline == "none":
            baseline = {"status": "none", "reason": "显式禁用基线"}
        elif args.baseline not in ("auto", None):
            baseline = select_baseline(info, meta, args.baseline)
        elif baseline.get("status") != "selected":
            baseline = select_baseline(info, meta, "auto")
        if baseline.get("status") != "selected":
            print(f"{model}: 无基线，无法判定（{baseline.get('reason', '')}）", file=sys.stderr)
            payload["models"].append(
                {
                    "model": model,
                    "status": "no-baseline",
                    "dir": rel_store(directory),
                    "reason": baseline.get("reason"),
                }
            )
            continue
        base_dir = pathlib.Path(baseline["dir"])
        if not base_dir.is_absolute():
            base_dir = REPO_ROOT / base_dir
        if not base_dir.is_dir():
            print(f"WARNING: {model}: baseline directory missing {base_dir}", file=sys.stderr)
            payload["models"].append(
                {"model": model, "status": "baseline-missing", "dir": rel_store(directory)}
            )
            continue
        same_condition = bool(baseline.get("same_condition"))
        if not same_condition:
            print(
                f"{model}: baseline condition differs ({baseline_flags(baseline)}); "
                "deltas are shown but not judged",
                file=sys.stderr,
            )
        rows = (
            []
            if args.mode == "off"
            else regress_rows(model, directory, base_dir, args.warn_pct, args.fail_pct)
        )
        payload["models"].append(
            {
                "model": model,
                "status": "compared",
                "dir": rel_store(directory),
                "baseline": baseline.get("dir"),
                "same_condition": same_condition,
                "baseline_flags": baseline_flags(baseline),
                "rows": rows,
            }
        )
        if args.mode == "fail" and same_condition:
            failures += sum(1 for row in rows if row["verdict"] == "FAIL")
    print("| 模型 | 指标 | 基线 p50 (ms) | 当前 p50 (ms) | Δ% | 判定 |")
    print("|---|---|---:|---:|---:|---|")
    for model_payload in payload["models"]:
        for row in model_payload.get("rows") or []:
            print(
                f"| {model_payload['model']} | {row['metric']} | "
                f"{row['base_ms']:.4f} | {row['current_ms']:.4f} | "
                f"{row['delta_pct']:+.2f}% | {row['verdict']} |"
            )
    if args.json:
        path = pathlib.Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    if args.mode == "fail" and failures:
        print(f"{failures} regression(s) over {args.fail_pct:.1f}%", file=sys.stderr)
        return 1
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def add_roots(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--perf-root", default=None, help="override devlocal/performance root (testing)")
    parser.add_argument("--repo-root", default=None, help="override repository root (testing)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    preflight = sub.add_parser("preflight", help="fail if the target card is busy")
    preflight.add_argument("--device", required=True, help="musa:N or N")
    preflight.add_argument(
        "--mem-max-mib",
        type=int,
        default=None,
        help="override the per-machine idle memory threshold (MiB)",
    )
    preflight.add_argument("--allow-busy", action="store_true")
    add_roots(preflight)
    preflight.set_defaults(func=cmd_preflight)

    meta = sub.add_parser("meta", help="create/update results meta.json")
    meta_sub = meta.add_subparsers(dest="meta_command", required=True)

    init = meta_sub.add_parser("init", help="capture run environment at start")
    init.add_argument("--model", choices=sorted(MODELS), default=None)
    init.add_argument("--machine", default=None)
    init.add_argument("--results-dir", required=True)
    init.add_argument("--device", default=None)
    init.add_argument("--command", default="")
    init.add_argument("--configs", nargs="+", default=[])
    init.add_argument("--layers", nargs="+", default=[])
    init.add_argument("--warmup", type=int, default=None)
    init.add_argument("--samples", type=int, default=None)
    init.add_argument("--iterations", type=int, default=None)
    init.add_argument("--replicates", type=int, default=None)
    init.add_argument("--tactics", default=None)
    init.add_argument("--calibration", default=None)
    init.add_argument("--binary", default=None)
    init.add_argument("--artifact", action="append", default=[], help="ROLE=PATH; overrides automatic artifact capture")
    init.add_argument("--asset", action="append", default=[], help="ROLE=PATH")
    init.add_argument("--resume", action="store_true")
    init.add_argument("--restart", action="store_true")
    init.add_argument("--synthetic", action="store_true", help="derive meta from existing bench JSON")
    add_roots(init)
    init.set_defaults(func=cmd_meta_init)

    cell = meta_sub.add_parser("cell", help="record one finished cell")
    cell.add_argument("--results-dir", required=True)
    cell.add_argument("--json", required=True)
    cell.add_argument("--status", choices=["ok", "failed", "skipped"], required=True)
    cell.add_argument("--rc", type=int, default=0)
    cell.add_argument("--elapsed", type=int, default=None)
    cell.add_argument("--error", default=None)
    add_roots(cell)
    cell.set_defaults(func=cmd_meta_cell)

    finalize = meta_sub.add_parser("finalize", help="close the run and recompute gates")
    finalize.add_argument("--results-dir", required=True)
    add_roots(finalize)
    finalize.set_defaults(func=cmd_meta_finalize)

    brief = sub.add_parser("brief", help="one-line summary of a bench JSON")
    brief.add_argument("json")
    add_roots(brief)
    brief.set_defaults(func=cmd_brief)

    report = sub.add_parser("report", help="render reports; --model all rerenders every main run")
    report.add_argument("--results-dir", default=None)
    report.add_argument("--model", choices=["pi05", "gr00t", "all"], default="all")
    report.add_argument(
        "--baseline",
        default="auto",
        help="auto (default), none, keep, or an explicit results directory",
    )
    add_roots(report)
    report.set_defaults(func=cmd_report)

    index = sub.add_parser("index", help="regenerate RESULTS_INDEX.md")
    index.add_argument("--model", choices=["pi05", "gr00t", "all"], default="all")
    add_roots(index)
    index.set_defaults(func=cmd_index)

    check = sub.add_parser("check", help="CI validation: meta, gates, reports, index")
    check.add_argument("--model", choices=["pi05", "gr00t", "all"], default="all")
    check.add_argument("--strict-artifacts", action="store_true")
    check.add_argument("--since", default=None, help="only validate results dated on or after YYYY-MM-DD")
    add_roots(check)
    check.set_defaults(func=cmd_check)

    regress = sub.add_parser("regress", help="compare a main run against its baseline")
    regress.add_argument("--model", choices=["pi05", "gr00t", "all"], default="all")
    regress.add_argument("--results-dir", default=None)
    regress.add_argument("--date", default=None)
    regress.add_argument("--machine", default=None)
    regress.add_argument("--baseline", default="auto", help="auto, none, or an explicit results directory")
    regress.add_argument("--warn-pct", type=float, default=3.0)
    regress.add_argument("--fail-pct", type=float, default=5.0)
    regress.add_argument("--mode", choices=["off", "warn", "fail"], default="warn")
    regress.add_argument("--json", default=None)
    add_roots(regress)
    regress.set_defaults(func=cmd_regress)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    configure(args)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
