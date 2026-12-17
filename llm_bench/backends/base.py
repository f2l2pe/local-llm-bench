"""Shared backend helpers, flag translation, and GPU VRAM telemetry."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

BACKENDS = ("unsloth", "llamacpp", "openai", "strata")
DEFAULT_OPENAI_BASE_URL = "http://127.0.0.1:8080/v1"
ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = ROOT / "logs"


def resolve_backend_name(cfg: dict | None = None, override: str | None = None) -> str:
    """Precedence: explicit override > $BENCH_BACKEND > config.json `backend` > unsloth."""
    name = (override or os.environ.get("BENCH_BACKEND") or (cfg or {}).get("backend") or "unsloth").lower()
    name = {"llama.cpp": "llamacpp", "llama-server": "llamacpp", "llama": "llamacpp",
            "strata-engine": "strata"}.get(name, name)
    if name not in BACKENDS:
        raise ValueError(f"unknown backend {name!r}; expected one of {BACKENDS}")
    return name


# ----------------------------------------------------------------------------- flag translation
def translate_payload(payload: dict, caps: set[str] | None = None) -> tuple[list[str], list[str]]:
    """Translate an Unsloth-style load payload into `llama-server` CLI flags.

    `caps` is the set of long flags the binary supports (None = assume all). Returns
    (flags, warnings). `model_path` may be a local .gguf file or a Hugging Face repo id; with a
    repo id, `gguf_variant` selects the quant (`-hf repo:quant`).
    """
    caps = caps if caps is not None else None

    def has(flag: str) -> bool:
        return caps is None or flag in caps

    flags: list[str] = []
    warns: list[str] = []
    model = str(payload.get("model_path") or payload.get("model") or "")
    quant = payload.get("gguf_variant")
    if model and Path(model).is_file():
        flags += ["-m", model]
    elif model:
        flags += ["-hf", f"{model}:{quant}" if quant else model]
    else:
        warns.append("payload has no model_path")

    if payload.get("max_seq_length"):
        flags += ["-c", str(int(payload["max_seq_length"]))]
    if payload.get("gpu_layers") is not None:
        flags += ["-ngl", str(int(payload["gpu_layers"]))]
    if int(payload.get("n_cpu_moe") or 0) > 0:
        if has("--n-cpu-moe"):
            flags += ["--n-cpu-moe", str(int(payload["n_cpu_moe"]))]
        else:
            warns.append("this llama-server has no --n-cpu-moe; ignoring")
    kv = payload.get("cache_type_kv")
    if kv:
        flags += ["-ctk", str(kv), "-ctv", str(kv)]
    if payload.get("n_parallel"):
        flags += ["-np", str(int(payload["n_parallel"]))]
    if payload.get("load_mode") in ("nommap", "no-mmap", "direct"):
        flags.append("--no-mmap")
    if payload.get("disable_vision") and has("--no-mmproj"):
        flags.append("--no-mmproj")

    spec = str(payload.get("speculative_type") or "none")
    parts = [s for s in re.split(r"[+,]", spec) if s and s != "none"]
    if "mtp" in parts:
        warns.append("MTP speculative decoding is Unsloth-only; ignored on llama.cpp")
        parts = [s for s in parts if s != "mtp"]
    if "ngram" in parts:
        if has("--spec-type"):
            flags += ["--spec-type", "ngram-mod"]
        else:
            warns.append("this llama-server has no --spec-type; ngram speculation skipped")

    extra = payload.get("llama_extra_args") or []
    if caps is not None and "--moe-cache-mib" in extra and not has("--moe-cache-mib"):
        warns.append("this llama-server has no --moe-cache-mib; ignoring")
    flags += [str(x) for x in extra]
    return flags, warns


def parse_caps(help_text: str) -> set[str]:
    """Collect every `--long-flag` mentioned in `llama-server --help`."""
    return set(re.findall(r"(?<![\w-])(--[a-z0-9][a-z0-9-]*)", help_text))


# ----------------------------------------------------------------------------- VRAM probes
def _run_text(cmd: list[str], timeout: int = 15) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout if out.returncode == 0 else None


def parse_nvidia_smi(text: str) -> int | None:
    """Sum of memory.used (MiB) across GPUs from `--query-gpu=memory.used --format=csv,noheader,nounits`."""
    vals = [int(x) for x in re.findall(r"^\s*(\d+)\s*$", text or "", flags=re.M)]
    return sum(vals) if vals else None


def parse_rocm_smi(text: str) -> int | None:
    """Total VRAM used (MiB) from `rocm-smi --showmeminfo vram --json`."""
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    total = 0
    found = False
    for card in data.values() if isinstance(data, dict) else []:
        used = card.get("VRAM Total Used Memory (B)") if isinstance(card, dict) else None
        if used is not None:
            total += int(used)
            found = True
    return total // (1024 * 1024) if found else None


def _gpu_total_used_mib() -> int | None:
    rt = getattr(sys.modules.get(__package__ or ""), "_run_text", _run_text)
    if shutil.which("nvidia-smi"):
        out = rt(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        v = parse_nvidia_smi(out or "")
        if v is not None:
            return v
    if shutil.which("rocm-smi"):
        out = rt(["rocm-smi", "--showmeminfo", "vram", "--json"])
        v = parse_rocm_smi(out or "")
        if v is not None:
            return v
    return None


_WIN_COUNTER_UNAVAILABLE = False


def _windows_process_vram_mib(pid: int) -> int | None:
    """Dedicated GPU memory of one process via Windows performance counters (any GPU vendor)."""
    global _WIN_COUNTER_UNAVAILABLE
    pkg = sys.modules.get(__package__ or "")
    unavail = getattr(pkg, "_WIN_COUNTER_UNAVAILABLE", _WIN_COUNTER_UNAVAILABLE) if pkg else _WIN_COUNTER_UNAVAILABLE
    if os.name != "nt" or unavail:
        return None
    ps = (
        f"(Get-Counter '\\GPU Process Memory(pid_{pid}*)\\Dedicated Usage' -ErrorAction Stop)"
        ".CounterSamples | Measure-Object CookedValue -Sum | ForEach-Object { [int64]$_.Sum }"
    )
    rt = getattr(pkg, "_run_text", _run_text) if pkg else _run_text
    out = rt(["powershell", "-NoProfile", "-Command", ps], timeout=30)
    try:
        if out and out.strip():
            return int(out.strip()) // (1024 * 1024)
    except ValueError:
        pass
    _WIN_COUNTER_UNAVAILABLE = True
    if pkg is not None:
        pkg._WIN_COUNTER_UNAVAILABLE = True
    return None

