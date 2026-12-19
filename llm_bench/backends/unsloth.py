"""Stdlib-only Unsloth Studio HTTP client and config loader."""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(os.environ.get("UNSLOTH_BENCH_CONFIG") or REPO_ROOT / "config.json")
DEFAULT_RUN_LOCAL = Path(os.environ.get("RUN_LOCAL_PATH") or REPO_ROOT / "scripts" / "run_local.py")
DEFAULT_BASE_URL = "http://127.0.0.1:8888/v1"

# Alternative backend (see backends.py). None = talk to Unsloth Studio directly.
_BACKEND = None


def set_backend(backend) -> None:
    global _BACKEND
    _BACKEND = backend


def load_config(config_path: Path | None = None, backend: str | None = None) -> dict:
    """Load Unsloth Studio base_url, api_key, and presets from config.json with env overrides.

    Precedence: UNSLOTH_BASE_URL / UNSLOTH_API_KEY env vars > config.json > defaults.
    There is no default API key; copy config.example.json to config.json and fill it in.
    """
    path = config_path or DEFAULT_CONFIG
    cfg: dict = {}
    if path.exists():
        try:
            cfg = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cfg = {}

    base_url = os.environ.get("UNSLOTH_BASE_URL") or cfg.get("base_url") or DEFAULT_BASE_URL
    api_key = os.environ.get("UNSLOTH_API_KEY") or cfg.get("api_key") or ""
    chosen = (backend or os.environ.get("BENCH_BACKEND") or cfg.get("backend") or "unsloth").lower()
    if chosen == "unsloth" and api_key.startswith("YOUR_"):
        print(
            "[warn] No Unsloth API key set. Put it in config.json (see config.example.json) "
            "or export UNSLOTH_API_KEY.",
            file=sys.stderr,
        )
    return {
        "base_url": base_url.rstrip("/"),
        "api_key": api_key,
        "presets": cfg.get("presets") or {},
        "backend": cfg.get("backend"),
        "llamacpp": cfg.get("llamacpp") or {},
        "openai": cfg.get("openai") or {},
        "strata": cfg.get("strata") or {},
        "judge": cfg.get("judge") or {},
        "config_path": str(path),
    }


def _api_root(base_url: str) -> str:
    """Strip trailing '/v1' or '/' from an OpenAI base URL to get the Unsloth root URL."""
    root = base_url.strip().rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    return root.rstrip("/")


def _request_json(
    url: str,
    api_key: str,
    payload: dict | None = None,
    timeout: int = 30,
) -> dict:
    headers: dict[str, str] = {}
    if api_key and api_key.lower() != "none":
        headers["Authorization"] = f"Bearer {api_key}"
    data = None
    method = "GET"
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
        method = "POST"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body[:400]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Connection error for {url}: {exc.reason}") from exc


def get_status(base_url: str, api_key: str, timeout: int = 15) -> dict:
    """Fetch `/api/inference/status` from Unsloth Studio (or the active alternative backend)."""
    if _BACKEND is not None:
        return _BACKEND.status()
    url = f"{_api_root(base_url)}/api/inference/status"
    return _request_json(url, api_key, timeout=timeout)


def _pick(dicts: list[dict], *keys: str):
    for d in dicts:
        if not isinstance(d, dict):
            continue
        for k in keys:
            if k in d and d[k] is not None:
                return d[k]
    return None


def _extract_resident_mib(sources: list[dict]):
    """Return total resident VRAM in MiB, preferring resident_vulkan_mib when larger."""
    base = _pick(sources, "resident_mib", "vram_resident_mib", "used_mib")
    vk = _pick(sources, "resident_vulkan_mib")
    vk_total = None
    if isinstance(vk, dict):
        vals = [v for v in vk.values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if vals:
            vk_total = sum(vals)
    elif isinstance(vk, (int, float)) and not isinstance(vk, bool):
        vk_total = vk

    if isinstance(base, (int, float)) and not isinstance(base, bool) and vk_total is not None:
        return max(base, vk_total)
    return vk_total if vk_total is not None else base


def extract_status_meta(status: dict) -> dict:
    """Normalize model, VRAM, offload, and speculative decoding fields from status JSON."""
    if not isinstance(status, dict):
        return {}
    sources = [
        status,
        status.get("memory") or {},
        status.get("vram") or {},
        status.get("config") or {},
        status.get("loaded_config") or {},
        status.get("model_config") or {},
        status.get("params") or {},
    ]
    return {
        "model_id": _pick(sources, "model_identifier", "active_model", "model_id", "model_path"),
        "gguf_variant": _pick(sources, "gguf_variant", "quantization", "quant"),
        "resident_mib": _extract_resident_mib(sources),
        "gpu_weights_mib": _pick(sources, "gpu_weights_mib", "gpu_mib"),
        "host_weights_mib": _pick(sources, "host_weights_mib", "cpu_mib", "host_mib"),
        "n_cpu_moe": _pick(sources, "n_cpu_moe"),
        "gpu_layers": _pick(sources, "gpu_layers", "n_gpu_layers"),
        "speculative_type": _pick(sources, "speculative_type"),
        "max_seq_length": _pick(sources, "max_seq_length", "ctx_size"),
        "cache_type_kv": _pick(sources, "cache_type_kv"),
    }


def load_model(
    base_url: str,
    api_key: str,
    payload: dict,
    timeout: int = 900,
) -> dict:
    """Load a model via `/api/inference/load` and poll `/api/inference/status` until ready."""
    if _BACKEND is not None:
        return _BACKEND.load(payload)
    url = f"{_api_root(base_url)}/api/inference/load"
    try:
        resp = _request_json(url, api_key, payload=payload, timeout=timeout)
    except RuntimeError as exc:
        if "active_generations" not in str(exc):
            raise
        # A leftover/phantom generation blocks loads (409). The server's own
        # remedy is to retry with force_cancel_active; bench owns the server
        # during a load, so retry once with it set.
        resp = _request_json(
            url, api_key,
            payload={**payload, "force_cancel_active": True},
            timeout=timeout,
        )
    if isinstance(resp, dict) and resp.get("error"):
        raise RuntimeError(f"Load failed: {resp['error']}")

    deadline = time.time() + timeout
    target_model = payload.get("model_path") or payload.get("model")
    last_status: dict = {}
    while time.time() < deadline:
        try:
            last_status = get_status(base_url, api_key, timeout=15)
        except RuntimeError:
            time.sleep(1.5)
            continue

        state = str(last_status.get("status") or last_status.get("state") or "").lower()
        candidates = [
            last_status.get("active_model"),
            last_status.get("model_identifier"),
            *(last_status.get("loaded") or []),
            *(last_status.get("serving") or []),
        ]
        names = [str(c) for c in candidates if c]
        if state in ("error", "failed"):
            raise RuntimeError(f"Model load entered error state: {last_status}")
        if names and state not in ("loading", "unloading", "starting"):
            def _norm(x: object) -> str:
                return str(x).replace("\\", "/").replace("--", "/").lower()

            target_n = _norm(target_model or "")
            if not target_model or any(
                target_n == _norm(n) or target_n in _norm(n) or _norm(n) in target_n
                for n in names
            ):
                return last_status
        time.sleep(1.5)

    raise TimeoutError(f"Timed out waiting for model load ({target_model}). Last status: {last_status}")


def extract_python(text: str) -> str:
    """Return the last fenced python/code block, or stripped text if none."""
    blocks = re.findall(
        r"```(?:python)?\s*\n(.*?)```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def _request_chat_stream(
    url: str,
    api_key: str,
    payload: dict,
    timeout: int = 300,
) -> dict:
    """POST an SSE chat completion request and assemble content, reasoning, usage, and timings."""
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    if api_key and api_key.lower() != "none":
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason: str | None = None
    usage: dict = {}
    timings: dict = {}

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    chunk = json.loads(body)
                except json.JSONDecodeError:
                    continue
                choices = chunk.get("choices") or []
                if choices:
                    c0 = choices[0]
                    delta = c0.get("delta") or {}
                    if delta.get("content"):
                        content_parts.append(delta["content"])
                    rc = delta.get("reasoning_content") or delta.get("reasoning")
                    if rc:
                        reasoning_parts.append(rc)
                    if c0.get("finish_reason") is not None:
                        finish_reason = c0["finish_reason"]
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                if isinstance(chunk.get("timings"), dict):
                    timings = chunk["timings"]
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body[:400]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Connection error for {url}: {exc.reason}") from exc

    return {
        "choices": [
            {
                "message": {
                    "content": "".join(content_parts),
                    "reasoning_content": "".join(reasoning_parts),
                },
                "finish_reason": finish_reason,
            }
        ],
        "usage": usage,
        "timings": timings,
    }


def chat_complete(
    base_url: str,
    api_key: str,
    model_id: str,
    prompt: str,
    system: str = "You are an expert Python engineer. Output only valid Python code inside a single ```python ... ``` block.",
    max_tokens: int = 8192,
    temp: float = 0.2,
    reasoning_effort: str | None = None,
    timeout: int = 300,
    seed: int | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    min_p: float | None = None,
    presence_penalty: float | None = None,
) -> dict:
    """Run a chat completion against `{base_url}/chat/completions` and measure tok/s."""
    payload: dict = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "temperature": temp,
        "top_p": 0.95 if top_p is None else top_p,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    # Strict OpenAI-compatible servers reject unknown keys (HTTP 400), so llama.cpp-only keys are
    # sent to the openai backend only when the config opts in (openai.send_llamacpp_params).
    llamacpp_keys_ok = _BACKEND is None or getattr(_BACKEND, "name", None) != "openai" or bool(getattr(_BACKEND, "extra_sampling", False))
    if top_k is not None and llamacpp_keys_ok:
        payload["top_k"] = top_k
    if min_p is not None and llamacpp_keys_ok:
        payload["min_p"] = min_p
    if presence_penalty is not None:
        payload["presence_penalty"] = presence_penalty
    if reasoning_effort is not None and llamacpp_keys_ok:
        payload["reasoning_effort"] = reasoning_effort
    if seed is not None:
        payload["seed"] = seed

    t0 = time.time()
    url = f"{base_url.rstrip('/')}/chat/completions"
    try:
        data = _request_chat_stream(url, api_key, payload=payload, timeout=timeout)
    except RuntimeError as exc:
        # Retry once on transport errors only (never on wrong answers).
        if "Connection error" not in str(exc) and "HTTP 5" not in str(exc):
            raise
        time.sleep(2)
        t0 = time.time()
        data = _request_chat_stream(url, api_key, payload=payload, timeout=timeout)
    dt = time.time() - t0
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    usage = data.get("usage") or {}
    comp_toks = int(usage.get("completion_tokens") or 0)
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    timings = data.get("timings") or {}
    finish = data["choices"][0].get("finish_reason")
    wall_tps = round(comp_toks / dt, 1) if dt > 0 else 0.0
    dec = timings.get("predicted_per_second")
    pp = timings.get("prompt_per_second")
    return {
        "content": content,
        "reasoning_chars": len(reasoning),
        "code": extract_python(content),
        "tokens": comp_toks,
        "prompt_tokens": prompt_toks,
        "wall_s": round(dt, 2),
        "tps": round(float(dec), 1) if dec else wall_tps,
        "prompt_tps": round(float(pp), 1) if pp is not None and float(pp) > 0 else None,
        "finish_reason": finish,
        "truncated": finish == "length",
    }
