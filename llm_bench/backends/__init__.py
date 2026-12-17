"""Inference backends: Unsloth Studio (default), llama.cpp, or OpenAI-compatible."""

from __future__ import annotations

import os

from llm_bench.backends import unsloth as uc
from llm_bench.backends.base import (
    BACKENDS,
    DEFAULT_OPENAI_BASE_URL,
    LOG_DIR,
    ROOT,
    _WIN_COUNTER_UNAVAILABLE,
    _gpu_total_used_mib,
    _run_text,
    _windows_process_vram_mib,
    parse_caps,
    parse_nvidia_smi,
    parse_rocm_smi,
    resolve_backend_name,
    translate_payload,
)
from llm_bench.backends.llamacpp import LlamaCppBackend
from llm_bench.backends.openai import OpenAIBackend
from llm_bench.backends.strata import (
    StrataBackend,
    discover_strata_profile,
    resolve_strata_cmd,
    translate_strata_payload,
)

__all__ = [
    "BACKENDS",
    "DEFAULT_OPENAI_BASE_URL",
    "LOG_DIR",
    "ROOT",
    "_WIN_COUNTER_UNAVAILABLE",
    "_gpu_total_used_mib",
    "_run_text",
    "_windows_process_vram_mib",
    "parse_caps",
    "parse_nvidia_smi",
    "parse_rocm_smi",
    "resolve_backend_name",
    "translate_payload",
    "LlamaCppBackend",
    "OpenAIBackend",
    "StrataBackend",
    "discover_strata_profile",
    "resolve_strata_cmd",
    "translate_strata_payload",
    "active",
    "configure",
]

_ACTIVE: LlamaCppBackend | StrataBackend | None = None


def configure(cfg: dict, override: str | None = None) -> str:
    """Select the backend. Mutates `cfg` (base_url/api_key) for llama.cpp. Returns the backend name."""
    global _ACTIVE
    name = resolve_backend_name(cfg, override)
    cfg["backend"] = name
    if name == "unsloth":
        uc.set_backend(None)
        _ACTIVE = None
        return name
    if name == "openai":
        oc = cfg.get("openai") or {}
        base = os.environ.get("OPENAI_BASE_URL") or oc.get("base_url") or DEFAULT_OPENAI_BASE_URL
        key = os.environ.get("OPENAI_API_KEY") or oc.get("api_key") or "none"
        model = os.environ.get("OPENAI_MODEL") or oc.get("model") or None
        be = OpenAIBackend(base, key, model, extra_sampling=bool(oc.get("send_llamacpp_params")))
        _ACTIVE = None
        uc.set_backend(be)
        cfg["base_url"] = be.base_url
        cfg["api_key"] = be.api_key
        cfg["openai_model"] = be.model
        # Resolved section (read by scripts/run_local.py); unsloth/llamacpp settings stay untouched.
        cfg["openai"] = {"base_url": be.base_url, "api_key": be.api_key, "model": be.model,
                         "send_llamacpp_params": be.extra_sampling}
        os.environ["BENCH_BACKEND"] = "openai"
        os.environ["UNSLOTH_BASE_URL"] = be.base_url
        os.environ["UNSLOTH_API_URL"] = be.base_url  # read by scripts/run_local.py
        os.environ["UNSLOTH_API_KEY"] = be.api_key
        return name
    if name == "strata":
        be = StrataBackend(cfg.get("strata"))
        _ACTIVE = be
        uc.set_backend(be)
        cfg["base_url"] = be.base_url
        cfg["api_key"] = (cfg.get("strata") or {}).get("api_key") or "strata"  # strata ignores it unless configured
        # Child processes (scripts/run_local.py) inherit these.
        os.environ["BENCH_BACKEND"] = "strata"
        os.environ["UNSLOTH_BASE_URL"] = be.base_url
        os.environ["UNSLOTH_API_URL"] = be.base_url  # read by scripts/run_local.py
        os.environ["UNSLOTH_API_KEY"] = cfg["api_key"]
        return name
    be = LlamaCppBackend(cfg.get("llamacpp"))
    _ACTIVE = be
    uc.set_backend(be)
    cfg["base_url"] = be.base_url
    cfg["api_key"] = (cfg.get("llamacpp") or {}).get("api_key") or "llama.cpp"  # llama-server ignores it unless --api-key is set
    # Child processes (scripts/run_local.py) inherit these.
    os.environ["BENCH_BACKEND"] = "llamacpp"
    os.environ["UNSLOTH_BASE_URL"] = be.base_url
    os.environ["UNSLOTH_API_URL"] = be.base_url  # read by scripts/run_local.py
    os.environ["UNSLOTH_API_KEY"] = cfg["api_key"]
    return name


def active() -> LlamaCppBackend | StrataBackend | None:
    return _ACTIVE
