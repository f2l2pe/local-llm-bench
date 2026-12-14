"""Shared constants, formatting helpers, and environment fingerprinting."""

from __future__ import annotations

import datetime as dt
import json
import os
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
    return {
        "cpu_count": os.cpu_count(),
        "backend": cfg.get("backend"),
        "gpu_name": gpu_name,
        "driver_version": driver_version,
        "backend_version": (meta or {}).get("backend_version"),
    }

