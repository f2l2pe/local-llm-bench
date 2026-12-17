"""Managed Strata inference backend (`strata serve --profile ...`).

Mirrors `llamacpp.py`: stdlib only, spawns the server as a child process, and
patches a saved Strata expert profile JSON instead of passing raw CLI flags.
"""

from __future__ import annotations

import atexit
import copy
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

from llm_bench.backends.base import (
    LOG_DIR,
    _gpu_total_used_mib,
    _windows_process_vram_mib,
)

DEFAULT_STRATA_ACTIVE_JSON = Path(r"C:\Unsloth\studio\engines\strata\active.json")
DEFAULT_STRATA_INSTALL_DIR = Path.home() / "AppData" / "Local" / "Strata" / "install"

KV_TO_STRATA = {"q8_0": "int8", "f16": "fp16", "k8v4": "k8v4", "q4_0": "q4_0",
                "int8": "int8", "fp16": "fp16"}
KV_TO_INKLING = {"q8_0": "fp8", "int8": "fp8", "fp8": "fp8", "f16": "fp16",
                 "fp16": "fp16", "k8v4": "k8v4", "k8v8": "k8v8", "auto": "auto"}


def resolve_strata_cmd(configured: str | None = None, active_json: Path | None = None) -> str:
    """Locate the `strata` executable. Precedence: $STRATA_BIN > configured > active.json > PATH."""
    env_bin = os.environ.get("STRATA_BIN")
    if env_bin:
        return env_bin
    if configured:
        return str(configured)
    active = active_json or DEFAULT_STRATA_ACTIVE_JSON
    try:
        if active.is_file():
            directory = str(json.loads(active.read_text(encoding="utf-8")).get("directory") or "")
            if directory:
                bin_dir = active.parent / directory / "share" / "strata" / "terminal" / "current" / "bin"
                cmd_path = bin_dir / "strata.cmd"
                if cmd_path.is_file():
                    return str(cmd_path)
                posix_path = bin_dir / "strata"  # POSIX fallback
                if posix_path != cmd_path and posix_path.is_file():
                    return str(posix_path)
    except (OSError, ValueError):
        pass
    which = shutil.which("strata")
    return which or "strata"


def discover_strata_profile(model_path: str, quant: str | None = None,
                            search_dirs: list[Path] | None = None) -> Path | None:
    """Find a saved Strata expert profile JSON matching the model (and optionally quant)."""
    if model_path and model_path.endswith(".json") and Path(model_path).is_file():
        return Path(model_path)
    needles = [n.lower() for n in (quant or "", Path(model_path).stem if model_path else "") if n]
    quant_needle = str(quant or "").lower()
    dirs = search_dirs or [DEFAULT_STRATA_INSTALL_DIR, LOG_DIR / "strata-profiles"]
    fallback: Path | None = None
    for d in dirs:
        try:
            candidates = sorted(d.glob("*.json")) if d.is_dir() else []
        except OSError:
            continue
        for path in candidates:
            try:
                prof = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(prof, dict) or not isinstance(prof.get("args"), list):
                continue
            haystack = f"{prof.get('model_name') or ''} {' '.join(map(str, prof['args']))}".lower()
            if needles and all(n in haystack for n in needles):
                return path
            if fallback is None and quant_needle and quant_needle in haystack:
                fallback = path  # quant-only match; keep looking for a full match
    return fallback


def translate_strata_payload(base_profile: dict, payload: dict) -> tuple[dict, list[str]]:
    """Deep-copy a saved Strata profile and patch it from the Unsloth-style load `payload`."""
    prof = copy.deepcopy(base_profile)
    args = [str(x) for x in (prof.get("args") or [])]
    warns: list[str] = []

    def _set_flag(flag: str, value: str) -> None:
        i = 0
        while i < len(args):
            if args[i] == flag and i + 1 < len(args):
                args[i + 1] = value
                return
            if args[i].startswith(flag + "="):
                args[i] = f"{flag}={value}"
                return
            i += 1
        args.extend([flag, value])

    def _drop_flag(flag: str, has_value: bool = True) -> None:
        out: list[str] = []
        i = 0
        while i < len(args):
            if args[i] == flag or args[i].startswith(flag + "="):
                # Drop the paired value too, unless it looks like another flag.
                if has_value and i + 1 < len(args) and not str(args[i + 1]).startswith("-"):
                    i += 2
                else:
                    i += 1
                continue
            out.append(args[i])
            i += 1
        del args[:]
        args.extend(out)

    # Short probes must never overwrite the saved expert profile.
    _drop_flag("--expert-profile-save", True)

    exe = str(prof.get("exe") or "").lower()
    arch = str(prof.get("arch") or "").lower()
    is_inkling = "inkling" in exe or "inkling" in arch
    has_max_context = any(a == "--max-context" or a.startswith("--max-context=") for a in args)
    has_max_ctx = any(a == "--max-ctx" or a.startswith("--max-ctx=") for a in args)
    is_native_pack = "--pack" in args or "--native" in args
    is_q4_lite = "strata-q4-lite" in exe or "q4_lite" in arch or has_max_ctx

    if payload.get("max_seq_length"):
        if has_max_context:
            ctx_flag = "--max-context"
        elif has_max_ctx:
            ctx_flag = "--max-ctx"
        else:
            ctx_flag = "--max-ctx" if (is_q4_lite and not is_native_pack) else "--max-context"
        _set_flag(ctx_flag, str(int(payload["max_seq_length"])))

    kv = payload.get("cache_type_kv")
    if kv:
        kv_table = KV_TO_INKLING if is_inkling else KV_TO_STRATA
        mapped = kv_table.get(str(kv).lower())
        if mapped is None:
            warns.append(f"unknown cache type {kv!r} for Strata; passing value through")
            mapped = str(kv)
        _set_flag("--kv", mapped)

    if payload.get("vram_reserve_mib") is not None:
        if is_inkling:
            warns.append("vram_reserve_mib is not supported by strata-inkling --serve; ignored")
        else:
            _set_flag("--vram-reserve-mib", str(int(payload["vram_reserve_mib"])))

    if payload.get("disable_vision"):
        prof.pop("vision", None)
        _drop_flag("--mmproj", True)

    spec = str(payload.get("speculative_type") or "none").lower()
    parts = [s for s in re.split(r"[+,]", spec) if s and s != "none"]
    if "ngram" in parts:
        warns.append("ngram speculative decoding is llama.cpp-only; ignored on Strata")
    if is_inkling:
        _drop_flag("--mtp", True)
        _drop_flag("--spec", True)
        draft_mode = "auto" if "mtp" in parts else "off"
        _set_flag("--draft", draft_mode)
        prof["drafting"] = draft_mode
    elif "mtp" not in parts:
        _drop_flag("--mtp", True)
        if is_native_pack:
            _set_flag("--spec", "2")
        else:
            _drop_flag("--spec", True)
        if "qwen4_mtp" in prof or "qwen4_mtp_mode" in prof:
            prof["qwen4_mtp_mode"] = "off"
        prof["drafting"] = "off"
    else:
        if "qwen4_mtp" in prof:
            prof["qwen4_mtp_mode"] = "on"
        if payload.get("spec_draft_n_max") is not None:
            spec_k = int(payload["spec_draft_n_max"])
            _set_flag("--spec", str(spec_k))
            if "qwen4_mtp" in prof or "qwen4_mtp_spec" in prof:
                prof["qwen4_mtp_spec"] = spec_k

    if payload.get("spec_cost") is not None:
        env = dict(prof.get("env") or {})
        env["STRATA_SPEC_COST"] = "1" if payload["spec_cost"] else "0"
        prof["env"] = env

    prof["args"] = args
    prof.pop("args_written", None)
    prof.pop("args_derived", None)
    return prof, warns


class StrataBackend:
    name = "strata"

    def __init__(self, section: dict | None = None):
        s = section or {}
        self.bin = resolve_strata_cmd(s.get("bin"))
        self.port = int(s.get("port") or 8089)
        self.host = s.get("host") or "127.0.0.1"
        self.manage = bool(s.get("manage", True))
        self.extra_args = [str(a) for a in (s.get("extra_args") or [])]
        self.load_timeout = int(s.get("load_timeout") or 900)
        self.base_url_override = s.get("base_url")
        self.profile = s.get("profile")
        self.proc: subprocess.Popen | None = None
        self.loaded: dict = {}
        self._baseline_mib: int | None = None
        self._log_path: Path | None = None
        self._trial_profile_path: Path | None = None
        atexit.register(self.stop)

    @property
    def base_url(self) -> str:
        return self.base_url_override or f"http://{self.host}:{self.port}/v1"

    @property
    def _root(self) -> str:
        return self.base_url.rstrip("/").removesuffix("/v1")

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
        if os.name == "nt":
            # Kill the whole child tree BEFORE terminating the parent cmd.exe wrapper,
            # otherwise terminating cmd.exe orphans python.exe/strata.exe on the port.
            try:
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                               capture_output=True, timeout=15)
            except (OSError, subprocess.TimeoutExpired):
                pass
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
        except OSError:
            pass
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=10)
        except Exception:
            pass
        # Wait briefly for the listening socket to release before the next trial binds.
        deadline = time.time() + 10.0
        while time.time() < deadline and self._healthy():
            time.sleep(0.25)

    def _tail_log(self, n: int = 15) -> str:
        try:
            lines = self._log_path.read_text(encoding="utf-8", errors="replace").splitlines()  # type: ignore[union-attr]
            return "\n".join(lines[-n:])
        except (OSError, AttributeError):
            return ""

    def load(self, payload: dict, timeout: int | None = None) -> dict:
        """(Re)start `strata serve` with a patched expert profile; block until /health is OK."""
        if not self.manage:
            if not self._healthy():
                raise RuntimeError(f"strata (attach mode) not reachable at {self.base_url}")
            print("[strata] attach mode: using the running server; load payload not applied", file=sys.stderr)
            self.loaded = {}
            return self.status()

        self.stop()
        if self._healthy():
            raise RuntimeError(f"strata port {self.port} is still occupied before starting a new trial")

        profile_arg = payload.get("strata_profile") or self.profile
        base_path: Path | None = (Path(profile_arg) if profile_arg else discover_strata_profile(
            str(payload.get("model_path") or ""), payload.get("gguf_variant")))
        if not base_path or not base_path.is_file():
            raise RuntimeError(
                f"No Strata profile JSON found for model={payload.get('model_path')!r} "
                f"quant={payload.get('gguf_variant')!r}. Pass --strata-profile or prepare the model with strata first."
            )
        try:
            base_prof = json.loads(base_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"could not parse Strata profile {base_path}: {exc}") from exc
        if not isinstance(base_prof, dict):
            base_prof = {}
        patched, warns = translate_strata_payload(base_prof, payload)
        for w in warns:
            print(f"[strata] warning: {w}", file=sys.stderr)

        LOG_DIR.mkdir(exist_ok=True)
        self._trial_profile_path = LOG_DIR / f"strata-trial-{self.port}.json"
        self._trial_profile_path.write_text(json.dumps(patched, indent=2), encoding="utf-8")

        cmd = [self.bin, "serve", "--profile", str(self._trial_profile_path), "--host", self.host,
               "--port", str(self.port), "--offline", "--shutdown-timeout", "10", *self.extra_args]
        self._log_path = LOG_DIR / "strata-server.log"
        self._baseline_mib = _gpu_total_used_mib()
        log = open(self._log_path, "w", encoding="utf-8", errors="replace")
        creation = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        try:
            self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, creationflags=creation)
        except OSError as exc:
            raise RuntimeError(f"could not start strata ({self.bin}): {exc}. Set STRATA_BIN or strata.bin.") from exc
        finally:
            log.close()

        deadline = time.time() + (timeout or self.load_timeout)
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"strata serve exited with code {self.proc.returncode}:\n{self._tail_log()}")
            if self._healthy():
                ready = True
                try:
                    v1 = self._get("/v1/status", timeout=3)
                    if isinstance(v1, dict) and v1.get("loaded") is False:
                        ready = False  # server up but model still loading; keep waiting
                except (urllib.error.URLError, OSError, ValueError):
                    pass  # /v1/status optional; health alone counts as ready
                if ready:
                    self.loaded = dict(payload)
                    return self.status()
            time.sleep(1.0)
        self.stop()
        raise TimeoutError(f"Timed out waiting for strata to load ({payload.get('model_path')}).\n{self._tail_log()}")

    def vram_used_mib(self, v1_status: dict | None = None) -> int | None:
        """Resident VRAM: reported by /v1/status when available, else per-process/total GPU probes."""
        gpu = ((v1_status or {}).get("machine") or {}).get("gpu")
        if isinstance(gpu, dict):
            val = gpu.get("used_mib")
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return int(round(val))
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
            v1 = self._get("/v1/status")
        except (urllib.error.URLError, OSError, ValueError):
            v1 = {}
        p = self.loaded
        model = v1.get("model") or p.get("model_path") or "strata"
        if Path(str(model)).is_file():  # keep local filesystem paths out of result files
            model = Path(str(model)).name
        return {
            "status": "ready" if health.get("status") in (None, "ok") else health.get("status"),
            "model_identifier": model,
            "gguf_variant": p.get("gguf_variant"),
            "resident_mib": self.vram_used_mib(v1),
            "n_cpu_moe": p.get("n_cpu_moe"),
            "gpu_layers": p.get("gpu_layers"),
            "speculative_type": p.get("speculative_type"),
            "max_seq_length": p.get("max_seq_length") or v1.get("cache_max_tokens"),
            "cache_type_kv": p.get("cache_type_kv"),
            "vram_reserve_mib": p.get("vram_reserve_mib"),
            "backend": "strata",
        }