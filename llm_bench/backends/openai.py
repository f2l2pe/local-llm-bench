"""Unmanaged OpenAI-compatible HTTP backend."""

from __future__ import annotations

import json
import urllib.request

from llm_bench.backends.base import DEFAULT_OPENAI_BASE_URL

class OpenAIBackend:
    """Unmanaged OpenAI-compatible server (Ollama, vLLM, LM Studio, ...).

    Never launches, stops, or loads models. It only reads `/models` for status; chat goes through
    `unsloth_client.chat_complete`.
    """

    name = "openai"

    def __init__(self, base_url: str, api_key: str = "none", model: str | None = None, extra_sampling: bool = False):
        # Normalize so `/v1/models` is hit exactly once, whatever the config looks like.
        base = (base_url or DEFAULT_OPENAI_BASE_URL).strip().rstrip("/")
        if not base.endswith("/v1"):
            base += "/v1"
        self.base_url = base
        self.api_key = api_key or "none"
        self.model = model or None
        # llama.cpp-only sampling keys (top_k, min_p, reasoning_effort) are sent only when opted in.
        self.extra_sampling = bool(extra_sampling)

    # -- lifecycle: this backend is unmanaged; nothing is ever started, stopped, or restarted.
    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None

    def restart(self) -> None:
        return None

    def _headers(self) -> dict:
        if not self.api_key or self.api_key.lower() == "none":
            return {}
        return {"Authorization": f"Bearer {self.api_key}"}

    def list_models(self, timeout: int = 5) -> list[str]:
        req = urllib.request.Request(f"{self.base_url}/models", headers=self._headers())
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8") or "{}")
        return [m["id"] for m in (data.get("data") or []) if isinstance(m, dict) and m.get("id")]

    def status(self) -> dict:
        """Status in the shape `unsloth_client.extract_status_meta` understands."""
        try:
            ids = self.list_models()
        except (urllib.error.URLError, OSError, ValueError):
            return {"status": "unreachable", "backend": "openai"}
        model = self.model or (ids[0] if ids else None)
        return {
            "status": "ready" if model else "no_models",
            "model_identifier": model,
            "gguf_variant": None,
            "resident_mib": None,
            "gpu_weights_mib": None,
            "host_weights_mib": None,
            "backend": "openai",
        }

    def load(self, payload: dict, timeout: int | None = None) -> dict:
        raise RuntimeError(
            "The openai backend is unmanaged: bench.py cannot load models. "
            "Load the model in the external server, set openai.model (or OPENAI_MODEL) if needed, and rerun."
        )

