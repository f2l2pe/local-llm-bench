"""Shared constants, formatting helpers, and environment fingerprinting."""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from llm_bench import backends
from llm_bench._compat import bench_attr

ROOT_DIR = Path(__file__).resolve().parents[1]
PROBE_PROMPT = (
    "Write a Python 3 function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
    "that sorts and merges overlapping or adjacent closed intervals, plus 4 concise assertions."
)
QUALITY_REASONING_PROMPT = (
    "A service has 3 replicas behind a load balancer. Each replica handles up to 40 req/s "
    "and takes 25 ms per request. Explain in 4 concise bullet points what happens at 100 req/s "
    "and at 150 req/s, and give one concrete mitigation."
)


def get_root_dir() -> Path:
    return bench_attr("ROOT_DIR", ROOT_DIR)


def _fmt_num(val, suffix: str = "") -> str:
    if val is None:
        return "-"
    return f"{val}{suffix}"


def _atomic_write_json(path: Path, data: dict) -> None:
    """Write JSON to a sibling temp file, then atomically replace the target."""
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _capture_version(cmd: list[str], timeout: float = 5.0) -> str | None:
    try:
        out = subprocess.check_output(
            cmd, text=True, timeout=timeout, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None
    if not out:
        return None
    return out.splitlines()[0].strip()[:200] or None


def _rocm_gpu_fingerprint() -> tuple[str | None, str | None]:
    """Best-effort GPU name + driver/ROCm version from rocm-smi."""
    gpu_name = None
    driver_version = None
    try:
        out = subprocess.check_output(
            ["rocm-smi", "--showproductname", "--json"],
            text=True, timeout=5, stderr=subprocess.DEVNULL,
        ).strip()
        data = json.loads(out)
        if isinstance(data, dict):
            for card in data.values():
                if not isinstance(card, dict):
                    continue
                for key in ("Card series", "Card name", "Card model", "GPU Name"):
                    value = card.get(key)
                    if value:
                        gpu_name = str(value).strip()
                        break
                if gpu_name:
                    break
    except Exception:
        pass
    if not gpu_name:
        for args in (["rocm-smi", "--showproductname"], ["rocminfo"]):
            try:
                out = subprocess.check_output(
                    args, text=True, timeout=5, stderr=subprocess.DEVNULL,
                )
            except Exception:
                continue
            for line in out.splitlines():
                if "Card series" in line or "Card model" in line:
                    gpu_name = line.split(":", 1)[-1].strip()
                    break
                m = re.search(r"gfx[0-9a-zA-Z:_-]+", line)
                if m and "Name:" in line:
                    gpu_name = line.split(":", 1)[-1].strip()
                    break
            if gpu_name:
                break
    for args in (["rocm-smi", "--showdriverversion"], ["rocm-smi", "--version"]):
        try:
            out = subprocess.check_output(
                args, text=True, timeout=5, stderr=subprocess.DEVNULL,
            ).strip()
        except Exception:
            continue
        if not out:
            continue
        m = re.search(
            r"(?:driver\s+version|amdgpu\s+version|rocm\s+version|version)\s*[:=]\s*([^\s,]+)",
            out, re.IGNORECASE,
        )
        driver_version = m.group(1) if m else out.splitlines()[0].strip()[:200]
        if driver_version:
            break
    return gpu_name, driver_version


def _backend_version(cfg: dict, meta: dict | None = None) -> str | None:
    if meta and meta.get("backend_version"):
        return str(meta["backend_version"])
    backend = cfg.get("backend")
    if not backend:
        try:
            backend = backends.resolve_backend_name(cfg)
        except Exception:
            backend = "unsloth"
    backend = str(backend).lower()
    backend = {"llama.cpp": "llamacpp", "llama-server": "llamacpp", "llama": "llamacpp"}.get(backend, backend)
    if backend == "llamacpp":
        section = cfg.get("llamacpp") or {}
        exe = os.environ.get("LLAMA_SERVER_BIN") or section.get("bin") or "llama-server"
        return _capture_version([str(exe), "--version"])
    if backend == "strata":
        section = cfg.get("strata") or {}
        exe = os.environ.get("STRATA_BIN") or section.get("bin")
        if not exe:
            try:
                exe = backends.resolve_strata_cmd(None)
            except Exception:
                exe = "strata"
        return _capture_version([str(exe), "--version"]) or _capture_version([str(exe), "version"])
    return None


def _collect_env_fingerprint(cfg: dict, meta: dict | None = None) -> dict:
    """Snapshot the machine/backend so tune results are comparable across setups."""
    gpu_name = None
    driver_version = None
    candidates = ["nvidia-smi"]
    if sys.platform == "win32":
        candidates.extend([
            r"C:\Windows\System32\nvidia-smi.exe",
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
        ])
    for exe in candidates:
        if Path(exe).is_absolute() and not Path(exe).exists():
            continue
        try:
            out = subprocess.check_output(
                [exe, "--query-gpu=name,driver_version", "--format=csv,noheader"],
                text=True,
                timeout=5,
                stderr=subprocess.DEVNULL,
            ).strip().splitlines()
        except Exception:
            continue
        if out:
            parts = [p.strip() for p in out[0].split(",")]
            if len(parts) >= 2 and parts[0] and parts[1]:
                gpu_name, driver_version = parts[0], parts[1]
                break
    if gpu_name is None or driver_version is None:
        rocm_name, rocm_driver = _rocm_gpu_fingerprint()
        gpu_name = gpu_name or rocm_name
        driver_version = driver_version or rocm_driver
    return {
        "cpu_count": os.cpu_count(),
        "backend": cfg.get("backend"),
        "gpu_name": gpu_name,
        "driver_version": driver_version,
        "backend_version": _backend_version(cfg, meta),
    }

