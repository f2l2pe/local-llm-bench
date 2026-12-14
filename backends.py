"""Inference backends: Unsloth Studio (default) or a plain llama.cpp `llama-server`.

`configure(cfg, backend)` picks one. For Unsloth nothing changes. For llama.cpp it installs a hook
into `unsloth_client` so `get_status` / `load_model` start, restart and query a local
`llama-server` process instead of calling Unsloth's `/api/inference/*` endpoints. Chat already
uses the OpenAI-compatible `/v1/chat/completions`, which both servers share.

Stdlib only.
"""

from __future__ import annotations

import atexit
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import unsloth_client as uc

BACKENDS = ("unsloth", "llamacpp", "openai")
DEFAULT_OPENAI_BASE_URL = "http://127.0.0.1:8080/v1"
ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"


def resolve_backend_name(cfg: dict | None = None, override: str | None = None) -> str:
    """Precedence: explicit override > $BENCH_BACKEND > config.json `backend` > unsloth."""
    name = (override or os.environ.get("BENCH_BACKEND") or (cfg or {}).get("backend") or "unsloth").lower()
    name = {"llama.cpp": "llamacpp", "llama-server": "llamacpp", "llama": "llamacpp"}.get(name, name)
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
    if shutil.which("nvidia-smi"):
        out = _run_text(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        v = parse_nvidia_smi(out or "")
        if v is not None:
            return v
    if shutil.which("rocm-smi"):
        out = _run_text(["rocm-smi", "--showmeminfo", "vram", "--json"])
        v = parse_rocm_smi(out or "")
        if v is not None:
            return v
    return None


_WIN_COUNTER_UNAVAILABLE = False


def _windows_process_vram_mib(pid: int) -> int | None:
    """Dedicated GPU memory of one process via Windows performance counters (any GPU vendor)."""
    global _WIN_COUNTER_UNAVAILABLE
    if os.name != "nt" or _WIN_COUNTER_UNAVAILABLE:
        return None
    ps = (
        f"(Get-Counter '\\GPU Process Memory(pid_{pid}*)\\Dedicated Usage' -ErrorAction Stop)"
        ".CounterSamples | Measure-Object CookedValue -Sum | ForEach-Object { [int64]$_.Sum }"
    )
    out = _run_text(["powershell", "-NoProfile", "-Command", ps], timeout=30)
    try:
        if out and out.strip():
            return int(out.strip()) // (1024 * 1024)
    except ValueError:
        pass
    _WIN_COUNTER_UNAVAILABLE = True
    return None


# ----------------------------------------------------------------------------- llama.cpp backend
class LlamaCppBackend:
    name = "llamacpp"

    def __init__(self, section: dict | None = None):
        s = section or {}
        self.bin = os.environ.get("LLAMA_SERVER_BIN") or s.get("bin") or "llama-server"
        self.port = int(s.get("port") or 8080)
        self.host = s.get("host") or "127.0.0.1"
        self.manage = bool(s.get("manage", True))
        self.extra_args = [str(a) for a in (s.get("extra_args") or [])]
        self.load_timeout = int(s.get("load_timeout") or 900)
        self.base_url_override = s.get("base_url")
        self.proc: subprocess.Popen | None = None
        self.loaded: dict = {}
        self._caps: set[str] | None = None
        self._baseline_mib: int | None = None
        self._log_path: Path | None = None
        atexit.register(self.stop)

    @property
    def base_url(self) -> str:
        return self.base_url_override or f"http://{self.host}:{self.port}/v1"

    @property
    def _root(self) -> str:
        return self.base_url.rstrip("/").removesuffix("/v1")

    # -- binary capabilities
    def caps(self) -> set[str] | None:
        if self._caps is None:
            exe = shutil.which(self.bin) or self.bin
            out = _run_text([exe, "--help"], timeout=60)
            if out is None:  # some builds print help on stderr
                try:
                    p = subprocess.run([exe, "--help"], capture_output=True, text=True, timeout=60)
                    out = (p.stdout or "") + (p.stderr or "")
                except (OSError, subprocess.TimeoutExpired):
                    out = ""
            self._caps = parse_caps(out) or None  # None = unknown, assume everything works
        return self._caps

    # -- http helpers
    def _get(self, path: str, timeout: int = 5) -> dict:
        req = urllib.request.Request(f"{self._root}{path}")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8") or "{}")

    def _healthy(self) -> bool:
        try:
            self._get("/health", timeout=3)
            return True
        except (urllib.error.URLError, OSError, ValueError):
            return False

    # -- lifecycle
    def _running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None or proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=15)

    def _tail_log(self, n: int = 15) -> str:
        try:
            lines = self._log_path.read_text(encoding="utf-8", errors="replace").splitlines()  # type: ignore[union-attr]
            return "\n".join(lines[-n:])
        except (OSError, AttributeError):
            return ""

    def load(self, payload: dict, timeout: int | None = None) -> dict:
        """(Re)start llama-server with flags derived from `payload`; block until /health is OK."""
        if not self.manage:
            if not self._healthy():
                raise RuntimeError(f"llama-server (attach mode) not reachable at {self.base_url}")
            print("[llamacpp] attach mode: using the running server; load payload not applied", file=sys.stderr)
            self.loaded = {}
            return self.status()

        self.stop()
        flags, warns = translate_payload(payload, self.caps())
        for w in warns:
            print(f"[llamacpp] warning: {w}", file=sys.stderr)
        cmd = [shutil.which(self.bin) or self.bin, "--host", self.host, "--port", str(self.port), *flags, *self.extra_args]
        LOG_DIR.mkdir(exist_ok=True)
        self._log_path = LOG_DIR / "llama-server.log"
        self._baseline_mib = _gpu_total_used_mib()
        log = open(self._log_path, "w", encoding="utf-8", errors="replace")
        creation = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        try:
            self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, creationflags=creation)
        except OSError as exc:
            raise RuntimeError(f"could not start llama-server ({self.bin}): {exc}. Set llamacpp.bin or LLAMA_SERVER_BIN.") from exc
        finally:
            log.close()

        deadline = time.time() + (timeout or self.load_timeout)
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with code {self.proc.returncode}:\n{self._tail_log()}")
            if self._healthy():
                self.loaded = dict(payload)
                return self.status()
            time.sleep(1.0)
        self.stop()
        raise TimeoutError(f"Timed out waiting for llama-server to load ({payload.get('model_path')}).\n{self._tail_log()}")

    def vram_used_mib(self) -> int | None:
        """Resident VRAM of the server: per-process on Windows, else GPU total minus pre-launch baseline."""
        if self._running():
            v = _windows_process_vram_mib(self.proc.pid)  # type: ignore[union-attr]
            if v is not None:
                return v
        now = _gpu_total_used_mib()
        if now is None:
            return None
        return max(0, now - (self._baseline_mib or 0))

    def status(self) -> dict:
        """Status in the shape `unsloth_client.extract_status_meta` understands."""
        if self.manage and not self._running():
            return {"status": "stopped"}
        try:
            health = self._get("/health")
        except (urllib.error.URLError, OSError, ValueError):
            return {"status": "unreachable"}
        try:
            props = self._get("/props")
        except (urllib.error.URLError, OSError, ValueError):
            props = {}
        p = self.loaded
        model = p.get("model_path") or props.get("model_path") or "llama.cpp"
        if Path(str(model)).is_file():  # keep local filesystem paths out of result files
            model = Path(str(model)).name
        n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx")
        return {
            "status": "ready" if (health.get("status") in (None, "ok")) else health.get("status"),
            "model_identifier": model,
            "gguf_variant": p.get("gguf_variant"),
            "resident_mib": self.vram_used_mib(),
            "n_cpu_moe": p.get("n_cpu_moe"),
            "gpu_layers": p.get("gpu_layers"),
            "speculative_type": p.get("speculative_type"),
            "max_seq_length": p.get("max_seq_length") or n_ctx,
            "cache_type_kv": p.get("cache_type_kv"),
            "backend": "llamacpp",
        }


# ----------------------------------------------------------------------------- openai backend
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
        return {} if self.api_key == "none" else {"Authorization": f"Bearer {self.api_key}"}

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


# ----------------------------------------------------------------------------- selection
_ACTIVE: LlamaCppBackend | None = None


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


def active() -> LlamaCppBackend | None:
    return _ACTIVE
