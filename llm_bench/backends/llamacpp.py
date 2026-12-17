"""Plain llama.cpp (`llama-server`) managed backend."""

from __future__ import annotations

import atexit
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from llm_bench.backends.base import (
    LOG_DIR,
    _gpu_total_used_mib,
    _run_text,
    _wait_port_closed,
    _windows_process_vram_mib,
    parse_caps,
    terminate_process_tree,
    translate_payload,
)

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
        if proc is None:
            return
        try:
            already_exited = proc.poll() is not None
        except Exception:
            already_exited = False
        terminate_process_tree(proc)
        if not already_exited:
            _wait_port_closed(self.host, self.port, timeout=10.0)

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
        popen_kwargs: dict = {"stdout": log, "stderr": subprocess.STDOUT}
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            popen_kwargs["start_new_session"] = True
        try:
            self.proc = subprocess.Popen(cmd, **popen_kwargs)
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
        if not self.manage and not self._running():
            # Attach mode has no launch baseline, so total GPU usage would include other processes.
            return None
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

