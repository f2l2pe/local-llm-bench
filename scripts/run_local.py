"""Zero-dependency OpenAI-compatible tool-calling runner for local LLM plan execution."""

from __future__ import annotations

import argparse
import ast
import ctypes
import difflib
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = Path(os.environ.get("UNSLOTH_BENCH_CONFIG") or SCRIPT_DIR.parent / "config.json")
REPO_MAP_LANGS_PATH = SCRIPT_DIR.parent / "repo_map_languages.json"
DEFAULT_UNSLOTH_BIN = os.environ.get("UNSLOTH_BIN", "")
HEADLESS_LOG_PATH = SCRIPT_DIR.parent / "unsloth-headless.log"
ACTIVITY_PATH = SCRIPT_DIR.parent / "last-activity.txt"
WATCHDOG_PID_PATH = SCRIPT_DIR.parent / "watchdog.pid"
RUN_EVENTS_PATH = SCRIPT_DIR.parent / "run-events.jsonl"
LESSONS_PATH = SCRIPT_DIR.parent / "lessons.md"
MAX_LESSONS_LINES = 25
# Optional token-usage log; disabled unless LOCAL_USAGE_LOG is set.
# BENCH_BACKEND=llamacpp: talk to a plain llama-server (no /api/inference/* management endpoints).
LLAMACPP = (os.environ.get("BENCH_BACKEND") or "").lower() == "llamacpp"
# BENCH_BACKEND=openai: any OpenAI-compatible server the user runs; unmanaged (never started or loaded here).
OPENAI_COMPAT = (os.environ.get("BENCH_BACKEND") or "").lower() == "openai"
# BENCH_BACKEND=strata: managed `strata serve` backend (started by the benchmark, not by this script).
STRATA = (os.environ.get("BENCH_BACKEND") or "").lower() == "strata"
LOCAL_USAGE_LOG_PATH = Path(os.environ["LOCAL_USAGE_LOG"]) if os.environ.get("LOCAL_USAGE_LOG") else None

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", ".mypy_cache", ".pytest_cache"}
MAX_LIST_ENTRIES = 100
MAX_GREP_MATCHES = 50
MAX_GREP_FILE_BYTES = 2 * 1024 * 1024
MAX_READ_LINES = 300
MAX_READ_CHARS = 24000
MAX_CMD_OUTPUT_CHARS = 8000
MAX_REPO_MAP_CHARS = 12000
MAX_REPO_MAP_FILES = 80
MAX_REPO_MAP_FILE_BYTES = 512 * 1024
CMD_TIMEOUT_SEC = 60

LOAD_REQUEST_IGNORE_KEYS = {
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "repetition_penalty",
    "reasoning_effort",
    "default_reasoning_effort",
}

SYSTEM_PROMPT = (
    "You are a precise local coding executor. "
    "Follow the provided plan strictly in order. "
    "Use repo_map for a fast symbol outline, grep_search or ast_grep to locate symbols before reading files, and read only the line ranges needed for the current step. "
    "Always use edit_file or write_file (never run_command with cat, sed, or python) to create or modify files. "
    "Verify each step with run_command before moving to the next. "
    "If a verification command fails twice in a row, or a listed file/symbol does not match, "
    "stop and call done(status='blocked', summary='...') with the exact error."
)

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and directories inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path inside workspace (default '.').",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "repo_map",
            "description": "Return a compact symbol and line-number outline (classes, functions, methods) for files in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative directory or file inside workspace (default '.').",
                    },
                    "max_files": {
                        "type": "integer",
                        "description": "Max source files to scan (default 80, max 200).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ast_grep",
            "description": "Structural AST code search (and optional rewrite) using ast-grep. Use metavariables like $NAME or $$$ARGS.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "AST pattern to match (e.g. 'def $NAME($$$ARGS):')."},
                    "lang": {"type": "string", "description": "Optional language (e.g. 'python', 'ts', 'js', 'go', 'rust')."},
                    "path": {"type": "string", "description": "Relative directory or file to search (default '.')."},
                    "rewrite": {"type": "string", "description": "Optional replacement AST pattern."},
                    "apply": {"type": "boolean", "description": "Set true to apply rewrite in-place (default false previews matches)."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search text or regex across workspace files and return matching file:line snippets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Substring or regex pattern to search for."},
                    "path": {"type": "string", "description": "Relative subdirectory or file to search (default '.')."},
                    "glob": {"type": "string", "description": "Optional filename glob filter (e.g. '*.py')."},
                    "regex": {"type": "boolean", "description": "Interpret pattern as regex (default false)."},
                    "case_sensitive": {"type": "boolean", "description": "Case-sensitive search (default true)."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read numbered lines from a file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path."},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                    "end_line": {"type": "integer", "description": "1-based inclusive end line (default 200)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path."},
                    "content": {"type": "string", "description": "Full file contents."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact unique substring in a file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path."},
                    "target": {"type": "string", "description": "Exact existing text to replace."},
                    "replacement": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command in the workspace root.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "done",
            "description": "Finish execution and report final status.",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["completed", "blocked"],
                        "description": "Use 'completed' when all steps & verifications pass, else 'blocked'.",
                    },
                    "summary": {"type": "string", "description": "Concise summary of results or blocker."},
                },
                "required": ["status", "summary"],
            },
        },
    },
]


def _parse_lesson_bullets(path: Path) -> list[str]:
    """Read '- ...' lesson bullets from a markdown file."""
    if not path.is_file():
        return []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    return [ln.strip() for ln in lines if ln.strip().startswith("- ")]


def load_lessons(
    cwd: Path,
    global_path: Path = LESSONS_PATH,
    max_lines: int = MAX_LESSONS_LINES,
) -> list[str]:
    """Merge global and optional workspace lessons.md bullets, deduplicated and capped."""
    seen: set[str] = set()
    merged: list[str] = []
    for src in (global_path, cwd.resolve() / "lessons.md"):
        for bullet in _parse_lesson_bullets(src):
            key = bullet.lower()
            if key not in seen:
                seen.add(key)
                merged.append(bullet)
    if len(merged) > max_lines:
        merged = merged[-max_lines:]
    return merged


def build_system_prompt(
    cwd: Path,
    use_lessons: bool = True,
    global_path: Path = LESSONS_PATH,
) -> str:
    """Return SYSTEM_PROMPT with optional persistent lessons appended."""
    if not use_lessons:
        return SYSTEM_PROMPT
    bullets = load_lessons(cwd, global_path=global_path)
    if not bullets:
        return SYSTEM_PROMPT
    return f"{SYSTEM_PROMPT}\n\nLessons from prior runs:\n" + "\n".join(bullets)


def append_lesson(
    rule: str,
    path: Path = LESSONS_PATH,
    max_lines: int = MAX_LESSONS_LINES,
) -> bool:
    """Append a single-line lesson bullet to lessons.md (deduplicated, capped at max_lines)."""
    clean = " ".join((rule or "").strip().splitlines()).strip()
    if clean.startswith("- "):
        clean = clean[2:].strip()
    if not clean:
        return False
    bullet = f"- {clean}"
    existing = _parse_lesson_bullets(path)
    if any(b.lower() == bullet.lower() for b in existing):
        return False
    updated = (existing + [bullet])[-max_lines:]
    path.parent.mkdir(parents=True, exist_ok=True)
    header = f"# Lessons (<= {max_lines} bullets, auto-injected into run_local.py)\n"
    path.write_text(header + "\n".join(updated) + "\n", encoding="utf-8")
    return True


def load_config(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Load default config from ../config.json if present."""
    if config_path.is_file():
        return json.loads(config_path.read_text(encoding="utf-8"))
    return {}


def api_request(
    base_url: str,
    api_key: str,
    endpoint: str,
    payload: dict[str, Any] | None = None,
    timeout: int = 300,
) -> dict[str, Any]:
    """Send a GET or POST JSON request to the OpenAI-compatible API."""
    url = f"{base_url.rstrip('/')}/{endpoint.lstrip('/')}"
    headers = {
        "Content-Type": "application/json",
    }
    if api_key and api_key.lower() != "none":
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not connect to {url}: {exc.reason}") from exc


def server_root(base_url: str) -> str:
    """Strip trailing /v1 from base_url to reach Unsloth management endpoints."""
    clean = base_url.rstrip("/")
    if clean.endswith("/v1"):
        return clean[:-3]
    return clean


def is_server_reachable(base_url: str, api_key: str, timeout: int = 3) -> bool:
    """Probe server reachability without spawning anything."""
    if LLAMACPP or OPENAI_COMPAT or STRATA:
        try:
            api_request(base_url, api_key, "/models", payload=None, timeout=timeout)
            return True
        except RuntimeError as exc:
            return str(exc).startswith("HTTP ")
        except (TimeoutError, OSError):
            return False
    try:
        api_request(server_root(base_url), api_key, "/api/inference/status", payload=None, timeout=timeout)
        return True
    except RuntimeError as exc:
        return str(exc).startswith("HTTP ")
    except (TimeoutError, OSError):
        return False


def find_unsloth_bin(cfg: dict[str, Any]) -> str | None:
    """Locate the unsloth CLI executable from config.json, PATH, or default install."""
    configured = cfg.get("unsloth_bin")
    if configured and Path(configured).is_file():
        return str(configured)
    which_bin = shutil.which("unsloth")
    if which_bin:
        return which_bin
    if Path(DEFAULT_UNSLOTH_BIN).is_file():
        return DEFAULT_UNSLOTH_BIN
    return None


def _read_log_tail(path: Path, max_chars: int = 1000) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        return text[-max_chars:].strip()
    except Exception:
        return ""


def _spawn_detached(cmd: list[str], log_path: Path) -> subprocess.Popen:
    """Spawn a detached background process, using CREATE_BREAKAWAY_FROM_JOB on Windows when permitted."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    base_flags = 0
    breakaway_flag = 0
    if os.name == "nt":
        base_flags = (
            getattr(subprocess, "DETACHED_PROCESS", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        )
        breakaway_flag = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000)

    log_fh = log_path.open("ab")
    try:
        if os.name == "nt" and breakaway_flag:
            try:
                return subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=log_fh,
                    stderr=log_fh,
                    close_fds=True,
                    creationflags=base_flags | breakaway_flag,
                )
            except PermissionError:
                pass
        popen_kwargs: dict[str, Any] = {"creationflags": base_flags} if os.name == "nt" else {}
        return subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=log_fh,
            close_fds=True,
            **popen_kwargs,
        )
    finally:
        log_fh.close()


def ensure_server_running(
    base_url: str,
    api_key: str,
    cfg: dict[str, Any],
    auto_start: bool = True,
) -> bool:
    """Ensure Unsloth API is reachable, starting headless `unsloth studio --api-only` if needed."""
    if is_server_reachable(base_url, api_key):
        return False
    if OPENAI_COMPAT:
        raise RuntimeError(f"OpenAI-compatible server is not reachable at {base_url} (the openai backend is unmanaged; start it yourself).")
    if LLAMACPP:
        raise RuntimeError(f"llama-server is not reachable at {base_url} (the benchmark starts it; check logs/).")
    if STRATA:
        raise RuntimeError(f"Strata server is not reachable at {base_url} (the benchmark starts it; check logs/).")
    if not auto_start:
        raise RuntimeError(f"Unsloth API is not reachable at {base_url} (auto-start disabled).")

    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or ""
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise RuntimeError(f"Refusing to auto-start local server for non-local URL: {base_url}")

    unsloth_bin = find_unsloth_bin(cfg)
    if not unsloth_bin:
        raise RuntimeError("Could not find unsloth CLI executable. Set 'unsloth_bin' in config.json.")

    port = parsed.port or (443 if parsed.scheme == "https" else 8888)
    cmd = [unsloth_bin, "studio", "--api-only", "-H", host, "-p", str(port)]
    proc = _spawn_detached(cmd, HEADLESS_LOG_PATH)

    print(f"[server] starting headless Unsloth API ({host}:{port}, pid={proc.pid})...")
    startup_timeout = int(cfg.get("startup_timeout", 45))
    deadline = time.monotonic() + startup_timeout
    while time.monotonic() < deadline:
        time.sleep(1.0)
        if is_server_reachable(base_url, api_key, timeout=3):
            print(f"[server] headless Unsloth API ready on http://{host}:{port}")
            return True
        if proc.poll() is not None:
            tail = _read_log_tail(HEADLESS_LOG_PATH)
            detail = f"\nLog:\n{tail}" if tail else ""
            raise RuntimeError(f"Headless Unsloth API exited early (code {proc.returncode}).{detail}")

    raise RuntimeError(
        f"Timed out waiting for headless Unsloth API on http://{host}:{port} (log: {HEADLESS_LOG_PATH})"
    )


def stop_headless_server(cfg: dict[str, Any]) -> int:
    """Stop running Unsloth Studio server via `unsloth studio stop`."""
    unsloth_bin = find_unsloth_bin(cfg)
    if not unsloth_bin:
        print("Error: could not find unsloth CLI executable.", file=sys.stderr)
        return 1
    proc = subprocess.run([unsloth_bin, "studio", "stop"], capture_output=True, text=True, timeout=30)
    if proc.stdout.strip():
        print(proc.stdout.strip())
    if proc.stderr.strip():
        print(proc.stderr.strip(), file=sys.stderr)
    return proc.returncode


def touch_activity(path: Path = ACTIVITY_PATH) -> None:
    """Record current timestamp so the idle watchdog knows the server is active."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{time.time():.3f}\n", encoding="utf-8")
    except Exception:
        pass


def read_last_activity(path: Path = ACTIVITY_PATH) -> float:
    """Return last recorded Unix timestamp, or 0.0 if missing/invalid."""
    try:
        return float(path.read_text(encoding="utf-8").strip())
    except Exception:
        return 0.0


def is_pid_alive(pid: int) -> bool:
    """Return True if a process with the given PID is currently running."""
    if pid <= 0:
        return False
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def set_prevent_sleep(enabled: bool) -> bool:
    """Toggle Windows system sleep prevention without blocking display sleep."""
    if os.name != "nt":
        return False
    try:
        flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enabled else ES_CONTINUOUS
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(flags))
    except Exception:
        return False


def ensure_watchdog_running(base_url: str, api_key: str, cfg: dict[str, Any]) -> bool:
    """Spawn a detached idle watchdog if idle_timeout_sec > 0 or prevent_sleep is enabled."""
    idle_timeout = int(cfg.get("idle_timeout_sec", 300))
    prevent_sleep = bool(cfg.get("prevent_sleep", True))
    if idle_timeout <= 0 and not prevent_sleep:
        return False
    if WATCHDOG_PID_PATH.is_file():
        try:
            existing_pid = int(WATCHDOG_PID_PATH.read_text(encoding="utf-8").strip())
            if is_pid_alive(existing_pid):
                return False
        except Exception:
            pass

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--watchdog",
        "--base-url",
        base_url,
        "--api-key",
        api_key,
    ]
    proc = _spawn_detached(cmd, HEADLESS_LOG_PATH)

    try:
        WATCHDOG_PID_PATH.write_text(f"{proc.pid}\n", encoding="utf-8")
    except Exception:
        pass
    idle_action = str(cfg.get("idle_action", "stop")).lower()
    extras = [f"{idle_timeout}s idle -> {idle_action}"] if idle_timeout > 0 else []
    if prevent_sleep:
        extras.append("keep-awake")
    extras.append(f"pid={proc.pid}")
    print(f"[watchdog] armed ({', '.join(extras)})")
    return True


def run_watchdog(
    base_url: str,
    api_key: str,
    cfg: dict[str, Any],
    poll_interval: float = 30.0,
) -> int:
    """Poll activity timestamp, prevent sleep while server is up, and stop/unload after idle."""
    idle_timeout = int(cfg.get("idle_timeout_sec", 300))
    idle_action = str(cfg.get("idle_action", "stop")).lower()
    prevent_sleep = bool(cfg.get("prevent_sleep", True))
    if idle_timeout <= 0 and not prevent_sleep:
        return 0

    my_pid = str(os.getpid())
    try:
        WATCHDOG_PID_PATH.parent.mkdir(parents=True, exist_ok=True)
        WATCHDOG_PID_PATH.write_text(f"{my_pid}\n", encoding="utf-8")
    except Exception:
        pass

    if prevent_sleep:
        set_prevent_sleep(True)

    try:
        while True:
            time.sleep(poll_interval)
            if not is_server_reachable(base_url, api_key, timeout=3):
                break
            if prevent_sleep:
                set_prevent_sleep(True)
            if idle_timeout <= 0:
                continue
            idle_for = time.time() - read_last_activity()
            if idle_for < idle_timeout:
                continue
            try:
                status = fetch_inference_status(base_url, api_key, timeout=5)
                if status.get("load_in_flight"):
                    continue
            except Exception:
                pass
            if idle_action == "unload":
                try:
                    api_request(server_root(base_url), api_key, "/api/inference/unload", payload={}, timeout=30)
                    print(f"[watchdog] idle {int(idle_for)}s; unloaded model")
                except Exception as exc:
                    print(f"[watchdog] unload failed: {exc}", file=sys.stderr)
            else:
                stop_headless_server(cfg)
                print(f"[watchdog] idle {int(idle_for)}s; stopped headless Unsloth API")
            break
    finally:
        if prevent_sleep:
            set_prevent_sleep(False)
        try:
            if WATCHDOG_PID_PATH.is_file() and WATCHDOG_PID_PATH.read_text(encoding="utf-8").strip() == my_pid:
                WATCHDOG_PID_PATH.unlink()
        except Exception:
            pass
    return 0


def fetch_models(base_url: str, api_key: str, timeout: int) -> list[dict[str, Any]]:
    """Return model records from GET /models."""
    resp = api_request(base_url, api_key, "/models", payload=None, timeout=timeout)
    return resp.get("data") or []


def fetch_inference_status(base_url: str, api_key: str, timeout: int) -> dict[str, Any]:
    """Return active model status from Unsloth GET /api/inference/status (llama.cpp: /props; openai: /models)."""
    if OPENAI_COMPAT:
        try:
            ids = [m.get("id") for m in fetch_models(base_url, api_key, timeout) if isinstance(m, dict) and m.get("id")]
        except (RuntimeError, OSError):
            return {}
        model = os.environ.get("OPENAI_MODEL") or (ids[0] if ids else None)
        return {"active_model": model} if model else {}
    if LLAMACPP:
        try:
            props = api_request(server_root(base_url), api_key, "/props", payload=None, timeout=timeout)
        except RuntimeError:
            return {}
        n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx")
        return {"active_model": props.get("model_alias") or "llama.cpp", "context_length": n_ctx}
    return api_request(server_root(base_url), api_key, "/api/inference/status", payload=None, timeout=timeout)


def format_status_line(status: dict[str, Any]) -> str:
    """Format a compact one-line summary of /api/inference/status."""
    kv = status.get("effective_cache_type_kv") or status.get("cache_type_kv")
    return (
        f"{status.get('active_model')} ({status.get('gguf_variant')}) | "
        f"ctx={status.get('context_length')} | kv={kv} | "
        f"gpu_layers={status.get('gpu_layers')} | n_cpu_moe={status.get('n_cpu_moe')} | "
        f"spec={status.get('speculative_type')} | vram={status.get('resident_mib')} MiB"
    )


def preset_matches_status(preset_cfg: dict[str, Any], status: dict[str, Any]) -> bool:
    """Return True only when the active Unsloth runtime matches model, quant, and key tuning params."""
    if not status or status.get("load_in_flight"):
        return False
    if status.get("active_model") != preset_cfg["model_path"]:
        return False
    target_variant = preset_cfg.get("gguf_variant")
    if target_variant and status.get("gguf_variant") != target_variant:
        return False

    checks = [
        ("max_seq_length", status.get("context_length")),
        ("cache_type_kv", status.get("effective_cache_type_kv") or status.get("cache_type_kv")),
        ("n_cpu_moe", status.get("n_cpu_moe")),
        ("speculative_type", status.get("speculative_type")),
        ("spec_draft_n_max", status.get("spec_draft_n_max")),
    ]
    for key, live_val in checks:
        wanted = preset_cfg.get(key)
        if wanted is not None and live_val != wanted:
            return False

    wanted_ngl = preset_cfg.get("gpu_layers")
    live_ngl = status.get("gpu_layers")
    if wanted_ngl is not None and wanted_ngl >= 0 and live_ngl is not None:
        total_layers = status.get("total_layers")
        if total_layers is not None and wanted_ngl >= total_layers and live_ngl >= total_layers:
            pass
        elif live_ngl != wanted_ngl:
            return False

    return True


def load_preset(
    base_url: str,
    api_key: str,
    preset_name: str,
    preset_cfg: dict[str, Any],
    force_reload: bool,
    timeout: int,
) -> tuple[str, dict[str, Any]]:
    """Load a named preset via POST /api/inference/load and wait until ready."""
    if OPENAI_COMPAT:
        raise RuntimeError("openai backend is unmanaged: presets cannot load models. Load the model in the external server.")
    target_model = preset_cfg["model_path"]
    target_variant = preset_cfg.get("gguf_variant")
    try:
        status = fetch_inference_status(base_url, api_key, timeout)
    except Exception:
        status = {}

    if not force_reload and preset_matches_status(preset_cfg, status):
        print(f"Already loaded ({preset_name}): {format_status_line(status)}")
        return target_model, status

    payload = {k: v for k, v in preset_cfg.items() if k not in LOAD_REQUEST_IGNORE_KEYS}
    if force_reload or (status.get("active_model") == target_model and status.get("gguf_variant") == target_variant):
        payload["force_reload"] = True

    reason = "force-reload" if force_reload else ("re-applying drifted params" if status.get("active_model") == target_model else "loading")
    print(f"Loading preset '{preset_name}' ({target_model} · {target_variant}, {reason})...")
    api_request(server_root(base_url), api_key, "/api/inference/load", payload=payload, timeout=timeout)

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = fetch_inference_status(base_url, api_key, timeout)
        if not status.get("load_in_flight") and status.get("active_model") == target_model:
            print(f"Loaded preset '{preset_name}': {format_status_line(status)}")
            return target_model, status
        time.sleep(2)

    raise RuntimeError(f"Timed out after {timeout}s waiting for preset '{preset_name}' to load.")


def validate_reasoning_effort(requested: str | None, status: dict[str, Any]) -> str | None:
    """Validate requested reasoning_effort against active model's supported levels."""
    if not requested:
        return None
    levels = status.get("reasoning_effort_levels")
    if not isinstance(levels, list) or not levels:
        return requested
    if requested in levels:
        return requested
    fallback = "low" if (requested in ("minimal", "medium") and "low" in levels) else (
        "high" if (requested in ("max", "xhigh") and "high" in levels) else None
    )
    print(
        f"Warning: reasoning_effort='{requested}' not in supported levels {levels}; "
        f"{f'using {fallback!r}' if fallback else 'omitting reasoning_effort'}.",
        file=sys.stderr,
    )
    return fallback


def is_loaded(model_info: dict[str, Any]) -> bool:
    """Return True if the model metadata indicates it is currently loaded."""
    if model_info.get("loaded") is True:
        return True
    status = model_info.get("status")
    return isinstance(status, dict) and status.get("value") == "loaded"


def select_model(base_url: str, api_key: str, requested: str | None, timeout: int) -> str:
    """Return requested model or auto-select the first loaded model."""
    if requested:
        return requested
    models = fetch_models(base_url, api_key, timeout)
    if not models:
        raise RuntimeError(f"No models returned by {base_url}/models.")
    for item in models:
        if is_loaded(item):
            return item["id"]
    return models[0]["id"]


def resolve_inside_cwd(cwd: Path, rel_path: str) -> Path:
    """Resolve a path strictly inside cwd, raising ValueError on escape."""
    candidate = (cwd / rel_path).resolve()
    cwd_resolved = cwd.resolve()
    if candidate != cwd_resolved and cwd_resolved not in candidate.parents:
        raise ValueError(f"Path escapes workspace: {rel_path}")
    return candidate


def read_text_with_eol(path: Path) -> tuple[str, str]:
    """Read file preserving raw EOL style, returning (lf_normalized_text, detected_eol)."""
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        raw = fh.read()
    eol = "\r\n" if "\r\n" in raw else "\n"
    return raw.replace("\r\n", "\n"), eol


def write_text_with_eol(path: Path, lf_text: str, eol: str = "\n") -> None:
    """Write text using the exact requested line ending without OS newline translation."""
    out = lf_text.replace("\r\n", "\n")
    if eol == "\r\n":
        out = out.replace("\n", "\r\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        fh.write(out)


def _find_ruff() -> str | None:
    """Locate ruff binary on PATH or standard Scoop shims."""
    found = shutil.which("ruff")
    if found:
        return found
    scoop_ruff = Path(r"C:\scoop\shims\ruff.exe")
    return str(scoop_ruff) if scoop_ruff.is_file() else None


def _find_ast_grep() -> str | None:
    """Locate ast-grep binary on PATH or standard Scoop shims."""
    for name in ("ast-grep", "sg"):
        found = shutil.which(name)
        if not found:
            continue
        if name == "sg":
            # On Linux, /usr/bin/sg is shadow's set-group utility, not ast-grep.
            try:
                ver = subprocess.run([found, "--version"], capture_output=True, text=True, timeout=5)
                if "ast-grep" not in (ver.stdout or "").lower():
                    continue
            except (OSError, subprocess.TimeoutExpired):
                continue
        return found
    scoop_sg = Path(r"C:\scoop\shims\ast-grep.exe")
    return str(scoop_sg) if scoop_sg.is_file() else None


def check_syntax(path: Path, text: str) -> str | None:
    """Run instant stdlib syntax check (plus ruff lint for Python when available)."""
    suffix = path.suffix.lower()
    if suffix == ".py":
        try:
            ast.parse(text, filename=path.name)
        except SyntaxError as exc:
            return f"SYNTAX ERROR line {exc.lineno}: {exc.msg}"
        ruff_bin = _find_ruff()
        if ruff_bin:
            try:
                proc = subprocess.run(
                    [
                        ruff_bin,
                        "check",
                        "--no-fix",
                        "--no-cache",
                        "--output-format",
                        "concise",
                        "--select",
                        "E9,F63,F7,F82,F401",
                        "--stdin-filename",
                        path.name,
                        "-",
                    ],
                    input=text,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=5,
                )
                if proc.returncode != 0:
                    lines = [
                        ln
                        for ln in (proc.stdout or "").splitlines()
                        if ln.strip() and not ln.startswith("Found ") and not ln.startswith("[*]")
                    ]
                    if lines:
                        return "RUFF LINT WARNING:\n" + "\n".join(lines[:10])
            except (subprocess.TimeoutExpired, OSError):
                pass
    elif suffix == ".json":
        try:
            json.loads(text)
        except json.JSONDecodeError as exc:
            return f"JSON SYNTAX ERROR line {exc.lineno} col {exc.colno}: {exc.msg}"
    return None


def truncate_head_tail(text: str, max_chars: int = MAX_CMD_OUTPUT_CHARS) -> str:
    """Preserve both head and tail of long command output so tracebacks stay visible."""
    if len(text) <= max_chars:
        return text
    head_len = max(200, int(max_chars * 0.30))
    marker_budget = 64
    tail_len = max(200, max_chars - head_len - marker_budget)
    omitted = len(text) - head_len - tail_len
    return f"{text[:head_len]}\n... [omitted {omitted} chars] ...\n{text[-tail_len:]}"


def execute_shell(cwd: Path, cmd: str, timeout: int = CMD_TIMEOUT_SEC) -> tuple[int, str]:
    """Run a shell command in cwd via Git Bash on Windows (when available) or default shell."""
    bash_exe = Path(r"C:\scoop\shims\bash.exe")
    if os.name == "nt" and bash_exe.is_file():
        proc = subprocess.Popen(
            [str(bash_exe), "-lc", cmd],
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    else:
        proc = subprocess.Popen(
            cmd,
            shell=True,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    try:
        stdout, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                )
            except Exception:
                pass
        if proc.poll() is None:
            proc.kill()
        try:
            proc.communicate(timeout=5)
        except Exception:
            pass
        return 124, f"Error: command timed out after {timeout}s"
    return proc.returncode, (stdout or "").strip()


def tool_list_dir(cwd: Path, args: dict[str, Any]) -> str:
    target = resolve_inside_cwd(cwd, args.get("path") or ".")
    if not target.is_dir():
        return f"Error: not a directory: {args.get('path', '.')}"
    entries: list[str] = []
    for entry in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
        if entry.name in SKIP_DIRS:
            continue
        suffix = "/" if entry.is_dir() else ""
        entries.append(f"{entry.name}{suffix}")
        if len(entries) >= MAX_LIST_ENTRIES:
            entries.append("... (truncated)")
            break
    return "\n".join(entries) if entries else "(empty directory)"


def load_repo_map_languages(cwd: Path | None = None) -> tuple[set[str], dict[str, list[re.Pattern[str]]]]:
    """Load non-Python repo_map extensions and regexes from global and optional workspace JSON."""
    exts: set[str] = {".py"}
    ext_patterns: dict[str, list[re.Pattern[str]]] = {}
    paths = [REPO_MAP_LANGS_PATH]
    if cwd is not None:
        paths.append(cwd / ".repo_map_languages.json")

    for path in paths:
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        for entry in data.values():
            if not isinstance(entry, dict):
                continue
            raw_exts = entry.get("extensions")
            raw_pats = entry.get("patterns")
            if not isinstance(raw_exts, list) or not isinstance(raw_pats, list):
                continue
            compiled: list[re.Pattern[str]] = []
            for pat in raw_pats:
                if isinstance(pat, str):
                    try:
                        compiled.append(re.compile(pat))
                    except re.error:
                        continue
            for ext in raw_exts:
                if isinstance(ext, str) and ext.strip():
                    norm_ext = ext.strip().lower()
                    ext_patterns[norm_ext] = compiled
                    exts.add(norm_ext)
    return exts, ext_patterns


def _extract_python_symbols(text: str) -> list[str]:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    out: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            bases = [ast.unparse(b) if hasattr(ast, "unparse") else getattr(b, "id", "...") for b in node.bases]
            base_str = f"({', '.join(bases)})" if bases else ""
            out.append(f"  L{node.lineno}: class {node.name}{base_str}")
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    args = [a.arg for a in item.args.args]
                    prefix = "async def" if isinstance(item, ast.AsyncFunctionDef) else "def"
                    out.append(f"    L{item.lineno}: {prefix} {item.name}({', '.join(args)})")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = [a.arg for a in node.args.args]
            prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            out.append(f"  L{node.lineno}: {prefix} {node.name}({', '.join(args)})")
    return out


def _extract_regex_symbols(
    text: str,
    ext: str,
    ext_patterns: dict[str, list[re.Pattern[str]]] | None = None,
) -> list[str]:
    if ext_patterns is None:
        _, ext_patterns = load_repo_map_languages()
    patterns = ext_patterns.get(ext.lower()) or []
    if not patterns:
        return []

    out: list[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for pat in patterns:
            m = pat.match(line)
            if m:
                sig = " ".join(m.group(0).strip().split())
                out.append(f"  L{lineno}: {sig[:100]}")
                break
    return out


def tool_repo_map(cwd: Path, args: dict[str, Any]) -> str:
    repo_exts, ext_patterns = load_repo_map_languages(cwd)
    base = resolve_inside_cwd(cwd, args.get("path") or ".")
    if not base.exists():
        return f"Error: path not found: {args.get('path', '.')}"
    max_files = max(1, min(int(args.get("max_files") or MAX_REPO_MAP_FILES), 200))

    candidates: list[Path] = []
    if base.is_file():
        candidates = [base]
    else:
        for root, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
            for fname in sorted(files):
                fpath = Path(root) / fname
                if fpath.suffix.lower() in repo_exts:
                    candidates.append(fpath)

    cwd_resolved = cwd.resolve()
    candidates.sort(key=lambda p: p.resolve().relative_to(cwd_resolved).as_posix())
    candidates = candidates[:max_files]

    chunks: list[str] = []
    total_chars = 0
    for fpath in candidates:
        try:
            if fpath.stat().st_size > MAX_REPO_MAP_FILE_BYTES or _is_binary_file(fpath):
                continue
            text = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        syms = (
            _extract_python_symbols(text)
            if fpath.suffix.lower() == ".py"
            else _extract_regex_symbols(text, fpath.suffix.lower(), ext_patterns)
        )
        if not syms:
            continue
        rel = fpath.resolve().relative_to(cwd_resolved).as_posix()
        block = f"{rel}\n" + "\n".join(syms)
        if total_chars + len(block) + 2 > MAX_REPO_MAP_CHARS:
            chunks.append("... (truncated)")
            break
        chunks.append(block)
        total_chars += len(block) + 2

    return "\n\n".join(chunks) if chunks else "(no source symbols found)"


def tool_ast_grep(cwd: Path, args: dict[str, Any]) -> str:
    sg_bin = _find_ast_grep()
    if not sg_bin:
        return "Error: ast-grep is not installed."
    pattern = args.get("pattern")
    if not pattern:
        return "Error: pattern is required."

    cwd_resolved = cwd.resolve()
    base = resolve_inside_cwd(cwd_resolved, args.get("path") or ".")
    if not base.exists():
        return f"Error: path not found: {args.get('path', '.')}"
    rel_base = base.resolve().relative_to(cwd_resolved).as_posix() or "."

    cmd = [sg_bin, "run", "--pattern", str(pattern)]
    if args.get("lang"):
        cmd.extend(["--lang", str(args["lang"])])
    rewrite = args.get("rewrite")
    applied = False
    if rewrite is not None:
        cmd.extend(["--rewrite", str(rewrite)])
        if bool(args.get("apply", False)):
            cmd.append("--update-all")
            applied = True
    cmd.extend(["--color=never", rel_base])

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd_resolved),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return "Error: ast_grep timed out after 30s"

    if proc.returncode not in (0, 1):
        err = (proc.stderr or proc.stdout or "").strip()
        return f"Error: ast-grep failed (exit {proc.returncode}): {err}"

    out = (proc.stdout or "").strip()
    if not out:
        if applied:
            return f"Applied ast-grep rewrite for '{pattern}'."
        return f"(no AST matches for '{pattern}')"
    prefix = "Applied ast-grep rewrite:\n" if applied else ""
    return prefix + truncate_head_tail(out, MAX_CMD_OUTPUT_CHARS)


def _is_binary_file(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            chunk = fh.read(4096)
        return b"\x00" in chunk
    except OSError:
        return True


def _find_ripgrep() -> str | None:
    """Locate ripgrep binary on PATH or standard Scoop shims."""
    found = shutil.which("rg")
    if found:
        return found
    scoop_rg = Path(r"C:\scoop\shims\rg.exe")
    return str(scoop_rg) if scoop_rg.is_file() else None


def _grep_search_rg(
    rg_bin: str,
    cwd: Path,
    base: Path,
    pattern: str,
    glob_pat: str | None,
    use_regex: bool,
    case_sensitive: bool,
) -> str:
    cwd_resolved = cwd.resolve()
    rel_base = base.resolve().relative_to(cwd_resolved).as_posix() or "."
    cmd = [
        rg_bin,
        "--line-number",
        "--no-heading",
        "--with-filename",
        "--color=never",
        "--max-filesize",
        "2M",
        "--sort=path",
    ]
    if not use_regex:
        cmd.append("--fixed-strings")
    if not case_sensitive:
        cmd.append("--ignore-case")
    for skip in sorted(SKIP_DIRS):
        cmd.extend(["--glob", f"!{skip}/**"])
    if glob_pat:
        cmd.extend(["--glob", glob_pat])
    cmd.extend(["--", pattern, rel_base])

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd_resolved),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return "Error: grep_search timed out after 30s"

    if proc.returncode == 1:
        return f"(no matches for '{pattern}')"
    if proc.returncode not in (0, 1):
        err = (proc.stderr or proc.stdout or "").strip()
        return f"Error: rg failed (exit {proc.returncode}): {err}"

    matches: list[str] = []
    truncated = False
    for raw_line in (proc.stdout or "").splitlines():
        parts = raw_line.split(":", 2)
        if len(parts) == 3:
            fpath, lineno, content = parts
            fpath = fpath.replace("\\", "/")
            if fpath.startswith("./"):
                fpath = fpath[2:]
            snippet = content if len(content) <= 240 else content[:237] + "..."
            matches.append(f"{fpath}:{lineno}: {snippet}")
        else:
            matches.append(raw_line[:240])
        if len(matches) >= MAX_GREP_MATCHES:
            truncated = True
            break

    if not matches:
        return f"(no matches for '{pattern}')"
    if truncated:
        matches.append(f"... (truncated at {MAX_GREP_MATCHES} matches)")
    return "\n".join(matches)


def tool_grep_search(cwd: Path, args: dict[str, Any]) -> str:
    pattern = args.get("pattern")
    if not pattern:
        return "Error: pattern is required."
    base = resolve_inside_cwd(cwd, args.get("path") or ".")
    if not base.exists():
        return f"Error: path not found: {args.get('path', '.')}"

    glob_pat = args.get("glob")
    use_regex = bool(args.get("regex", False))
    case_sensitive = bool(args.get("case_sensitive", True))

    rg_bin = _find_ripgrep()
    if rg_bin:
        return _grep_search_rg(rg_bin, cwd, base, pattern, glob_pat, use_regex, case_sensitive)

    flags = 0 if case_sensitive else re.IGNORECASE

    try:
        rx = re.compile(pattern if use_regex else re.escape(pattern), flags)
    except re.error as exc:
        return f"Error: invalid regex '{pattern}': {exc}"

    files: list[Path] = []
    if base.is_file():
        files = [base]
    else:
        for root_str, dirs, filenames in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
            root_path = Path(root_str)
            for fname in sorted(filenames):
                if glob_pat and not fnmatch.fnmatch(fname, glob_pat):
                    continue
                files.append(root_path / fname)

    cwd_resolved = cwd.resolve()
    matches: list[str] = []
    truncated = False
    for fpath in files:
        try:
            if fpath.stat().st_size > MAX_GREP_FILE_BYTES or _is_binary_file(fpath):
                continue
            text = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        rel = fpath.resolve().relative_to(cwd_resolved).as_posix()
        for lineno, line in enumerate(text.splitlines(), start=1):
            if rx.search(line):
                snippet = line if len(line) <= 240 else line[:237] + "..."
                matches.append(f"{rel}:{lineno}: {snippet}")
                if len(matches) >= MAX_GREP_MATCHES:
                    truncated = True
                    break
        if truncated:
            break

    if not matches:
        return f"(no matches for '{pattern}')"
    if truncated:
        matches.append(f"... (truncated at {MAX_GREP_MATCHES} matches)")
    return "\n".join(matches)


def tool_read_file(cwd: Path, args: dict[str, Any]) -> str:
    rel = args["path"]
    target = resolve_inside_cwd(cwd, rel)
    if not target.is_file():
        return f"Error: file not found: {rel}"
    start = max(1, int(args.get("start_line", 1)))
    end = int(args.get("end_line", start + 199))
    if end - start + 1 > MAX_READ_LINES:
        end = start + MAX_READ_LINES - 1
    text_lf, _ = read_text_with_eol(target)
    lines = text_lf.splitlines()
    slice_lines = lines[start - 1 : end]
    out_lines = [f"{idx}: {line}" for idx, line in enumerate(slice_lines, start=start)]
    text = "\n".join(out_lines)
    if len(text) > MAX_READ_CHARS:
        text = text[:MAX_READ_CHARS] + "\n... (truncated by char limit)"
    return text or "(empty)"


def tool_write_file(cwd: Path, args: dict[str, Any]) -> str:
    rel = args["path"]
    target = resolve_inside_cwd(cwd, rel)
    eol = "\n"
    if target.is_file():
        _, eol = read_text_with_eol(target)
    content = args["content"].replace("\r\n", "\n")
    write_text_with_eol(target, content, eol)
    msg = f"Wrote {len(content)} chars to {rel}"
    syn_err = check_syntax(target, content)
    if syn_err:
        msg += f" [WARNING: {syn_err} — fix before proceeding]"
    return msg


def _find_closest_lines_hint(file_lines: list[str], target_lines: list[str]) -> str:
    """Return a concise closest-region snippet when edit_file target misses."""
    if not file_lines or not target_lines or len(file_lines) > 2500:
        return ""
    win = max(1, min(len(target_lines), len(file_lines)))
    target_joined = "\n".join(ln.rstrip() for ln in target_lines)
    best_ratio = 0.0
    best_idx = 0
    for idx in range(0, len(file_lines) - win + 1):
        cand = "\n".join(ln.rstrip() for ln in file_lines[idx : idx + win])
        ratio = difflib.SequenceMatcher(None, target_joined, cand).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_idx = idx
    if best_ratio < 0.55:
        return ""
    lo = max(0, best_idx - 1)
    hi = min(len(file_lines), best_idx + min(win, 10) + 1)
    snippet = "\n".join(f"{i + 1}: {file_lines[i]}" for i in range(lo, hi))
    return f"\nClosest match around lines {lo + 1}-{hi} (similarity {best_ratio:.2f}):\n{snippet}"


def tool_edit_file(cwd: Path, args: dict[str, Any]) -> str:
    rel = args["path"]
    target_path = resolve_inside_cwd(cwd, rel)
    if not target_path.is_file():
        return f"Error: file not found: {rel}"

    text, eol = read_text_with_eol(target_path)
    needle = args["target"].replace("\r\n", "\n")
    replacement = args["replacement"].replace("\r\n", "\n")

    # Tier 1: Exact unique substring match
    count = text.count(needle)
    if count == 1:
        updated = text.replace(needle, replacement, 1)
        write_text_with_eol(target_path, updated, eol)
        msg = f"Edited {rel}"
        syn_err = check_syntax(target_path, updated)
        if syn_err:
            msg += f" [WARNING: {syn_err} — fix before proceeding]"
        return msg
    if count > 1:
        return f"Error: target text matched {count} times in {rel}; provide more surrounding context."

    # Tier 2: Trailing-whitespace-normalized line-block match (unique only)
    file_lines = text.split("\n")
    target_lines = needle.split("\n")
    repl_lines = replacement.split("\n")
    norm_target = [ln.rstrip() for ln in target_lines]
    win = len(target_lines)
    matches = [
        idx
        for idx in range(0, len(file_lines) - win + 1)
        if [ln.rstrip() for ln in file_lines[idx : idx + win]] == norm_target
    ]
    if len(matches) == 1:
        idx = matches[0]
        updated_lines = file_lines[:idx] + repl_lines + file_lines[idx + win :]
        updated = "\n".join(updated_lines)
        write_text_with_eol(target_path, updated, eol)
        msg = f"Edited {rel} (matched with trailing-whitespace normalization)"
        syn_err = check_syntax(target_path, updated)
        if syn_err:
            msg += f" [WARNING: {syn_err} — fix before proceeding]"
        return msg
    if len(matches) > 1:
        return f"Error: whitespace-normalized target matched {len(matches)} times in {rel}; provide more context."

    # Tier 3: Helpful closest-match hint without silent guessing
    hint = _find_closest_lines_hint(file_lines, target_lines)
    return f"Error: target text not found in {rel}.{hint}"


def tool_run_command(cwd: Path, args: dict[str, Any], timeout: int = CMD_TIMEOUT_SEC) -> str:
    rc, output = execute_shell(cwd, args["command"], timeout=timeout)
    output = truncate_head_tail(output, MAX_CMD_OUTPUT_CHARS)
    return f"Exit code: {rc}\n{output}"


def is_tool_error(name: str, result: str) -> bool:
    """Detect whether a tool result represents an error or non-zero command exit."""
    if result.startswith("Error"):
        return True
    if name == "run_command" and not result.startswith("Exit code: 0\n") and result.strip() != "Exit code: 0":
        return True
    return False


class LoopGuard:
    """Circuit breaker that catches duplicate tool calls and consecutive failing commands."""

    def __init__(self, window: int = 6) -> None:
        self.window = window
        self.recent_calls: list[tuple[str, str, bool]] = []
        self.last_cmd_fail: tuple[str, str] | None = None
        self.consecutive_cmd_fails = 0

    @staticmethod
    def _canonical_args(raw_args: str) -> str:
        try:
            return json.dumps(json.loads(raw_args or "{}"), sort_keys=True)
        except json.JSONDecodeError:
            return raw_args or ""

    def check_before(self, name: str, raw_args: str) -> str | None:
        if name == "done":
            return None
        key = self._canonical_args(raw_args)
        same_failed = sum(1 for n, a, err in self.recent_calls if n == name and a == key and err)
        if same_failed >= 1:
            return (
                f"Error (loop breaker): You already called {name} with identical arguments and it failed. "
                "Inspect the relevant lines or try a different approach instead of repeating the same call."
            )
        same_any = sum(1 for n, a, _ in self.recent_calls if n == name and a == key)
        if same_any >= 2:
            return (
                f"Error (loop breaker): You already ran this exact {name} call {same_any} times recently. "
                "Move to the next step or call done(status='blocked', ...) if stuck."
            )
        return None

    def record_after(self, name: str, raw_args: str, result: str) -> str:
        key = self._canonical_args(raw_args)
        err = is_tool_error(name, result)
        self.recent_calls.append((name, key, err))
        if len(self.recent_calls) > self.window:
            self.recent_calls.pop(0)

        if name == "run_command":
            if err:
                nonempty = [ln.strip() for ln in result.splitlines() if ln.strip()]
                tail_sig = "\n".join(nonempty[-3:])
                sig = (key, tail_sig)
                if sig == self.last_cmd_fail:
                    self.consecutive_cmd_fails += 1
                else:
                    self.last_cmd_fail = sig
                    self.consecutive_cmd_fails = 1
                if self.consecutive_cmd_fails >= 2:
                    result += (
                        "\n[Loop warning: this command failed twice in a row with the same error. "
                        "Fix the root cause differently or call done(status='blocked', summary='...') with this error.]"
                    )
            else:
                self.last_cmd_fail = None
                self.consecutive_cmd_fails = 0
        return result


def compact_messages_observation_masking(
    messages: list[dict[str, Any]],
    keep_recent: int = 6,
    min_tool_chars: int = 400,
) -> tuple[list[dict[str, Any]], int]:
    """Mask bulky older tool observations and old reasoning_content while keeping prefix + recent turns intact."""
    if len(messages) <= keep_recent + 2:
        return messages, 0

    split_idx = len(messages) - keep_recent
    # Never split an assistant tool_calls turn from its immediately following tool messages.
    while split_idx > 2 and messages[split_idx].get("role") == "tool":
        split_idx -= 1
    if split_idx <= 2:
        return messages, 0

    call_meta: dict[str, tuple[str, str]] = {}
    for msg in messages:
        if msg.get("role") == "assistant":
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                call_meta[tc.get("id", "")] = (
                    fn.get("name", "tool"),
                    format_arg_preview(fn.get("arguments", "{}")),
                )

    masked_count = 0
    out: list[dict[str, Any]] = list(messages[:2])
    for msg in messages[2:split_idx]:
        role = msg.get("role")
        if role == "tool":
            content = msg.get("content") or ""
            if len(content) > min_tool_chars and not content.startswith("[masked earlier output"):
                tname, preview = call_meta.get(msg.get("tool_call_id", ""), ("tool", ""))
                new_msg = dict(msg)
                new_msg["content"] = (
                    f"[masked earlier output from {tname}({preview}), {len(content)} chars; re-read if needed]"
                )
                out.append(new_msg)
                masked_count += 1
                continue
        elif role == "assistant" and ("reasoning_content" in msg or "reasoning" in msg):
            new_msg = {k: v for k, v in msg.items() if k not in ("reasoning_content", "reasoning")}
            out.append(new_msg)
            continue
        out.append(msg)

    out.extend(messages[split_idx:])
    return out, masked_count


def create_git_checkpoint(cwd: Path) -> tuple[str, str] | None:
    """Create a non-invasive git checkpoint ref via `git stash create` without altering stash list or HEAD."""
    try:
        chk = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=10,
        )
        if chk.returncode != 0 or chk.stdout.strip() != "true":
            return None
        stash = subprocess.run(
            ["git", "stash", "create", "run_local pre-run checkpoint"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=10,
        )
        sha = stash.stdout.strip()
        if sha:
            return sha, "stash-tree"
        head = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=10,
        )
        if head.returncode == 0 and head.stdout.strip():
            return head.stdout.strip(), "HEAD"
    except Exception:
        pass
    return None


def dispatch_tool(
    cwd: Path,
    name: str,
    raw_args: str,
    edited_files: list[str] | None = None,
    cmd_timeout: int = CMD_TIMEOUT_SEC,
) -> tuple[str, dict[str, Any] | None]:
    """Execute a tool call and return (tool_output, done_payload_or_none)."""
    try:
        args = json.loads(raw_args) if raw_args else {}
    except json.JSONDecodeError as exc:
        return f"Error: invalid JSON arguments: {exc}", None

    try:
        if name == "list_dir":
            return tool_list_dir(cwd, args), None
        if name == "repo_map":
            return tool_repo_map(cwd, args), None
        if name == "ast_grep":
            return tool_ast_grep(cwd, args), None
        if name == "grep_search":
            return tool_grep_search(cwd, args), None
        if name == "read_file":
            return tool_read_file(cwd, args), None
        if name == "write_file":
            res = tool_write_file(cwd, args)
            if edited_files is not None and not res.startswith("Error") and args["path"] not in edited_files:
                edited_files.append(args["path"])
            return res, None
        if name == "edit_file":
            res = tool_edit_file(cwd, args)
            if edited_files is not None and not res.startswith("Error") and args["path"] not in edited_files:
                edited_files.append(args["path"])
            return res, None
        if name == "run_command":
            return tool_run_command(cwd, args, timeout=cmd_timeout), None
        if name == "done":
            return "Recorded.", args
        return f"Error: unknown tool '{name}'", None
    except Exception as exc:
        return f"Error: {exc}", None


def format_arg_preview(raw_args: str) -> str:
    """Compact preview for per-turn progress logging."""
    try:
        parsed = json.loads(raw_args) if raw_args else {}
        if "pattern" in parsed:
            pat = str(parsed["pattern"])
            pat = pat if len(pat) <= 40 else pat[:37] + "..."
            sub = f", path={parsed['path']}" if parsed.get("path") else ""
            return f"'{pat}'{sub}"
        if "path" in parsed:
            return str(parsed["path"])
        if "command" in parsed:
            cmd = str(parsed["command"])
            return cmd if len(cmd) <= 60 else cmd[:57] + "..."
        if "status" in parsed:
            return str(parsed["status"])
    except json.JSONDecodeError:
        pass
    return ""


def append_trace(trace_path: Path | None, record: dict[str, Any]) -> None:
    if trace_path is None:
        return
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def emit_run_event(event: dict[str, Any], path: Path | None = None) -> None:
    """Append a structured run/tool event to run-events.jsonl (bounded to ~256 KB)."""
    target = path or RUN_EVENTS_PATH
    try:
        payload = dict(event)
        payload.setdefault("ts", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload) + "\n")
        if target.stat().st_size > 256 * 1024:
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            target.write_text("\n".join(lines[-400:]) + "\n", encoding="utf-8")
    except Exception:
        pass


def record_local_usage(
    model: str,
    usage: dict[str, Any],
    source: str = "run_local",
    log_path: Path | None = None,
) -> None:
    """Append a local LLM token usage entry to the optional LOCAL_USAGE_LOG file."""
    target = log_path or LOCAL_USAGE_LOG_PATH
    if target is None:
        return
    try:
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        comp_tokens = int(usage.get("completion_tokens") or 0)
        cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        inp = max(0, prompt_tokens - cached)
        if inp == 0 and cached == 0 and comp_tokens == 0:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model": model or "unknown",
            "input_tokens": inp,
            "cache_read_tokens": cached,
            "output_tokens": comp_tokens,
            "source": source,
        }
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
    except Exception:
        pass


def collect_git_changed_files(cwd: Path) -> list[str]:
    """Return modified/untracked relative paths via `git status --porcelain` if inside a git repo."""
    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode != 0:
            return []
        files: list[str] = []
        for line in proc.stdout.splitlines():
            if len(line) >= 4:
                path = line[3:].strip().split(" -> ")[-1]
                if path and path not in files:
                    files.append(path)
        return files
    except Exception:
        return []


def print_summary(
    status: str,
    start_ts: float,
    turns: int,
    prompt_toks: int,
    comp_toks: int,
    edited_files: list[str],
    checkpoint: tuple[str, str] | None = None,
    cwd: Path | None = None,
    run_id: str | None = None,
    prompt_tps: float | None = None,
    finish_reason: str | None = None,
) -> None:
    elapsed = time.monotonic() - start_ts
    tps = (comp_toks / elapsed) if elapsed > 0 and comp_toks > 0 else 0.0
    all_edited = list(edited_files)
    if cwd is not None:
        for p in collect_git_changed_files(cwd):
            if p not in all_edited:
                all_edited.append(p)
    files_str = ", ".join(all_edited) if all_edited else "none"
    print(
        f"Summary: status={status} | {elapsed:.1f}s | {turns} turns | "
        f"prompt={prompt_toks} tok, comp={comp_toks} tok ({tps:.1f} tok/s) | "
        f"prompt_tps={prompt_tps if prompt_tps is not None else 'None'} | "
        f"finish_reason={finish_reason or 'None'} | truncated={finish_reason == 'length'} | "
        f"edited={files_str}"
    )
    if run_id:
        emit_run_event(
            {
                "run_id": run_id,
                "source": "run_local",
                "event": "run_end",
                "status": status,
                "elapsed_s": round(elapsed, 2),
                "turns": turns,
                "prompt_tokens": prompt_toks,
                "completion_tokens": comp_toks,
                "tok_s": round(tps, 1),
                "edited_files": all_edited,
            }
        )
    if status != "completed" and checkpoint:
        sha, kind = checkpoint
        print(f"Git checkpoint ({kind}): {sha} (inspect: git diff {sha} | rollback: git checkout {sha} -- .)")
    if status != "completed":
        print('Tip: record a 1-line fix with --add-lesson "<rule>"')


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, dict[str, Any]]:
    cfg = load_config()
    default_url = os.environ.get("UNSLOTH_API_URL") or os.environ.get("LOCAL_LLM_URL") or cfg.get("base_url", "http://127.0.0.1:8888/v1")
    default_key = os.environ.get("UNSLOTH_API_KEY") or os.environ.get("LOCAL_LLM_API_KEY") or cfg.get("api_key", "")
    if OPENAI_COMPAT and not (os.environ.get("UNSLOTH_API_URL") or os.environ.get("LOCAL_LLM_URL")):
        oc = cfg.get("openai") or {}
        default_url = os.environ.get("OPENAI_BASE_URL") or oc.get("base_url") or "http://127.0.0.1:8080/v1"
        default_key = os.environ.get("OPENAI_API_KEY") or oc.get("api_key") or "none"

    parser = argparse.ArgumentParser(description="Execute a local LLM plan via OpenAI-compatible tool calling.")
    parser.add_argument("--check", action="store_true", help="List server models, active status, presets, and task profiles, then exit.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--plan", help="Path to plan markdown file.")
    group.add_argument("--prompt", help="Direct task prompt.")
    parser.add_argument("--cwd", default=".", help="Workspace root directory for tool calls.")
    parser.add_argument("--model", default=cfg.get("model"), help="Model ID (auto-detects loaded model if omitted).")
    parser.add_argument("--task", help="Task profile from config.json (coding, hard, plan) that selects preset and reasoning_effort.")
    parser.add_argument("--preset", help="Preset name from config.json to load via Unsloth /api/inference/load.")
    parser.add_argument("--load-only", action="store_true", help="Load --preset and exit.")
    parser.add_argument("--force-reload", action="store_true", help="Force reload even if --preset matches active status.")
    parser.add_argument("--verify-cmd", action="append", default=[], help="Independent shell command run when the model calls done(completed). Repeatable.")
    parser.add_argument("--verify-retries", type=int, default=2, help="Max retries when --verify-cmd fails (default 2).")
    parser.add_argument("--no-git-checkpoint", action="store_true", help="Disable pre-run git checkpoint creation.")
    parser.add_argument("--no-auto-start", action="store_true", help="Do not auto-start headless Unsloth API when server is unreachable.")
    parser.add_argument("--stop-server", action="store_true", help="Stop running Unsloth Studio server via 'unsloth studio stop' and exit.")
    parser.add_argument("--watchdog", action="store_true", help="Internal: run idle shutdown watchdog for headless Unsloth API.")
    parser.add_argument("--add-lesson", help="Save a 1-line lesson to lessons.md (or <cwd>/lessons.md with --local-lesson) and exit.")
    parser.add_argument("--local-lesson", action="store_true", help="With --add-lesson, save to <cwd>/lessons.md instead of global lessons.md.")
    parser.add_argument("--no-lessons", action="store_true", help="Do not inject lessons.md into the system prompt.")
    parser.add_argument("--allow-text-exit", action="store_true", help="Allow exit 0 if the model stops with plain text instead of calling done().")
    parser.add_argument("--log-trace", help="Optional path to write per-turn JSONL telemetry.")
    parser.add_argument("--max-turns", type=int, default=int(cfg.get("max_turns", 25)))
    parser.add_argument("--temp", type=float, default=None, help="Sampling temperature (overrides task profile / config.json).")
    parser.add_argument("--top-p", type=float, default=float(cfg.get("top_p", 0.95)))
    parser.add_argument("--top-k", type=int, default=cfg.get("top_k"))
    parser.add_argument("--min-p", type=float, default=cfg.get("min_p"))
    parser.add_argument("--max-tokens", type=int, default=int(cfg.get("max_tokens", 8192)))
    parser.add_argument("--reasoning-effort", default=cfg.get("reasoning_effort"), help="Optional reasoning_effort (e.g. none, minimal, low, medium, high).")
    parser.add_argument("--seed", type=int, default=None, help="Optional sampling seed for every chat completion turn.")
    parser.add_argument("--timeout", type=int, default=int(cfg.get("timeout", 300)))
    parser.add_argument("--cmd-timeout", type=int, default=int(cfg.get("cmd_timeout", CMD_TIMEOUT_SEC)), help="Per-command timeout in seconds for run_command and --verify-cmd (default 60).")
    parser.add_argument("--base-url", default=default_url)
    parser.add_argument("--api-key", default=default_key)
    return parser.parse_args(argv), cfg


def run_verify_commands(
    cwd: Path,
    cmds: list[str],
    timeout: int,
    run_id: str,
    turn: int,
) -> tuple[bool, str, int, str]:
    """Run verification commands sequentially; return (all_passed, failed_cmd, rc, output)."""
    for cmd in cmds:
        rc, out = execute_shell(cwd, cmd, timeout=timeout)
        emit_run_event(
            {
                "run_id": run_id,
                "source": "run_local",
                "event": "verify",
                "turn": turn,
                "cmd": cmd,
                "passed": rc == 0,
                "exit_code": rc,
            }
        )
        if rc == 0:
            print(f"[verify] passed: {cmd}")
        else:
            return False, cmd, rc, out
    return True, "", 0, ""


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)
    args, cfg = parse_args(argv)
    presets: dict[str, Any] = cfg.get("presets") or {}
    task_profiles: dict[str, Any] = cfg.get("task_profiles") or {}
    unsloth_opts: dict[str, Any] = cfg.get("unsloth_chat_options") or {}
    compaction_ratio = float(cfg.get("context_compaction_ratio", 0.75))

    effective_temp = args.temp
    try:
        if args.watchdog:
            return run_watchdog(args.base_url, args.api_key, cfg)

        if args.stop_server:
            return stop_headless_server(cfg)

        if args.add_lesson:
            target = (Path(args.cwd).resolve() / "lessons.md") if args.local_lesson else LESSONS_PATH
            added = append_lesson(args.add_lesson, path=target)
            print(f"{'Saved' if added else 'Already present in'} {target}")
            return 0

        if args.task:
            if args.task not in task_profiles:
                available = ", ".join(task_profiles.keys()) or "(none)"
                print(f"Error: unknown --task '{args.task}'. Available: {available}", file=sys.stderr)
                return 1
            profile = task_profiles[args.task]
            if not args.preset and profile.get("preset"):
                args.preset = profile["preset"]
            if not args.reasoning_effort and profile.get("reasoning_effort"):
                args.reasoning_effort = profile["reasoning_effort"]
            if effective_temp is None and profile.get("temperature") is not None:
                effective_temp = float(profile["temperature"])

        if effective_temp is None:
            effective_temp = float(cfg.get("temperature", 0.2))

        if args.check:
            if not is_server_reachable(args.base_url, args.api_key):
                print(
                    f"Unsloth API is not running at {args.base_url}. "
                    "Run with --task/--preset/--load-only to auto-start headless."
                )
                return 1
            models = fetch_models(args.base_url, args.api_key, args.timeout)
            if not models:
                print("No models returned.")
                return 1
            for item in models:
                print(
                    f"{item.get('id')} | quant={item.get('quant', '?')} | "
                    f"ctx={item.get('context_length', '?')} | loaded={is_loaded(item)}"
                )
            try:
                status = fetch_inference_status(args.base_url, args.api_key, args.timeout)
                if status.get("active_model"):
                    print(f"Active: {format_status_line(status)}")
            except Exception:
                pass
            if presets:
                print(f"Presets: {', '.join(presets.keys())}")
            if task_profiles:
                desc = ", ".join(
                    f"{k}({v.get('preset')}/{v.get('reasoning_effort')})"
                    for k, v in task_profiles.items()
                )
                print(f"Task profiles: {desc}")
            return 0

        if args.load_only and not args.preset:
            print("Error: --load-only requires --preset or --task.", file=sys.stderr)
            return 1

        auto_start = bool(cfg.get("auto_start", True)) and not args.no_auto_start
        prevent_sleep = bool(cfg.get("prevent_sleep", True))
        if prevent_sleep:
            set_prevent_sleep(True)
        started_headless = ensure_server_running(args.base_url, args.api_key, cfg, auto_start=auto_start)
        touch_activity()
        if started_headless:
            ensure_watchdog_running(args.base_url, args.api_key, cfg)

        active_status: dict[str, Any] = {}
        if args.preset:
            if args.preset not in presets:
                available = ", ".join(presets.keys()) or "(none)"
                print(f"Error: unknown preset '{args.preset}'. Available: {available}", file=sys.stderr)
                return 1
            args.model, active_status = load_preset(
                args.base_url,
                args.api_key,
                args.preset,
                presets[args.preset],
                args.force_reload,
                args.timeout,
            )
            if args.load_only:
                return 0
        else:
            try:
                active_status = fetch_inference_status(args.base_url, args.api_key, args.timeout)
            except Exception:
                active_status = {}

        if not args.plan and not args.prompt:
            print("Error: provide --plan, --prompt, --load-only --preset, or --check.", file=sys.stderr)
            return 1

        cwd = Path(args.cwd).resolve()
        cwd.mkdir(parents=True, exist_ok=True)

        if args.plan:
            plan_path = Path(args.plan)
            if not plan_path.is_file():
                print(f"Error: plan file not found: {args.plan}", file=sys.stderr)
                return 1
            user_task = plan_path.read_text(encoding="utf-8")
        else:
            user_task = args.prompt

        model = select_model(args.base_url, args.api_key, args.model, args.timeout)
        effort = validate_reasoning_effort(args.reasoning_effort, active_status)
        context_length = int(active_status.get("context_length") or 32768)
        compaction_threshold = int(context_length * compaction_ratio)

        checkpoint = None if args.no_git_checkpoint else create_git_checkpoint(cwd)
        effort_str = f", effort={effort}" if effort else ""
        chk_str = f", git={checkpoint[0]}" if checkpoint else ""
        print(f"Using model: {model} (cwd={cwd}{effort_str}, temp={effective_temp}{chk_str})")

        run_id = f"run-{int(time.time())}-{os.getpid()}"
        emit_run_event(
            {
                "run_id": run_id,
                "source": "run_local",
                "event": "run_start",
                "model": model,
                "preset": args.preset,
                "task": args.task,
                "effort": effort,
                "cwd": str(cwd),
            }
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": build_system_prompt(cwd, use_lessons=not args.no_lessons)},
            {"role": "user", "content": user_task},
        ]

        guard = LoopGuard()
        edited_files: list[str] = []
        trace_path = Path(args.log_trace) if args.log_trace else None
        start_ts = time.monotonic()
        total_prompt_toks = 0
        total_comp_toks = 0
        last_prompt_toks = 0
        last_prompt_tps_val = None
        last_finish = None
        prose_nudges = 0
        verify_failures = 0

        for turn in range(1, args.max_turns + 1):
            if last_prompt_toks >= compaction_threshold:
                messages, masked = compact_messages_observation_masking(messages)
                if masked:
                    print(f"[compact] masked {masked} older tool outputs at prompt_tokens={last_prompt_toks}/{context_length}")
                    last_prompt_toks = 0
                else:
                    print(f"[warn] prompt_tokens={last_prompt_toks}/{context_length} (>= {int(compaction_ratio * 100)}%) with no older tool outputs left to mask; consider splitting the plan.")

            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "tools": TOOLS,
                "tool_choice": "auto",
                "temperature": effective_temp,
                "top_p": args.top_p,
                "max_tokens": args.max_tokens,
            }
            if args.top_k is not None:
                payload["top_k"] = args.top_k
            if args.min_p is not None:
                payload["min_p"] = args.min_p
            if cfg.get("presence_penalty") is not None:
                payload["presence_penalty"] = cfg["presence_penalty"]
            if cfg.get("repetition_penalty") is not None:
                payload["repetition_penalty"] = cfg["repetition_penalty"]
            if effort:
                payload["reasoning_effort"] = effort
            if args.seed is not None:
                payload["seed"] = args.seed
            for k, v in unsloth_opts.items():
                if v is not None:
                    payload[k] = v

            turn_t0 = time.monotonic()
            touch_activity()
            resp = api_request(args.base_url, args.api_key, "/chat/completions", payload=payload, timeout=args.timeout)
            touch_activity()
            turn_dt = round(time.monotonic() - turn_t0, 2)
            choices = resp.get("choices") or []
            if not choices:
                print(f"Error: empty choices on turn {turn}: {resp}", file=sys.stderr)
                print_summary("error", start_ts, turn, total_prompt_toks, total_comp_toks, edited_files, checkpoint, cwd, run_id, prompt_tps=last_prompt_tps_val, finish_reason=last_finish)
                return 1

            usage = resp.get("usage") or {}
            record_local_usage(model, usage, source="run_local")
            p_toks = int(usage.get("prompt_tokens") or 0)
            c_toks = int(usage.get("completion_tokens") or 0)
            timings = resp.get("timings") or {}
            turn_tps = (
                round(float(timings["predicted_per_second"]), 1)
                if timings.get("predicted_per_second")
                else (round(c_toks / turn_dt, 1) if turn_dt > 0 and c_toks > 0 else 0.0)
            )
            if timings.get("prompt_per_second"):
                last_prompt_tps_val = round(float(timings["prompt_per_second"]), 1)
            emit_run_event(
                {
                    "run_id": run_id,
                    "source": "run_local",
                    "event": "turn",
                    "turn": turn,
                    "prompt_tokens": p_toks,
                    "completion_tokens": c_toks,
                    "elapsed_s": turn_dt,
                    "tok_s": turn_tps,
                }
            )
            last_prompt_toks = p_toks
            total_prompt_toks += p_toks
            total_comp_toks += c_toks

            choice = choices[0]
            if choice.get("finish_reason"):
                last_finish = choice["finish_reason"]
            msg = choice["message"]
            tool_calls = msg.get("tool_calls") or []
            messages.append(msg)

            append_trace(
                trace_path,
                {
                    "turn": turn,
                    "elapsed_s": turn_dt,
                    "prompt_tokens": p_toks,
                    "completion_tokens": c_toks,
                    "finish_reason": choice.get("finish_reason"),
                    "tools": [tc["function"]["name"] for tc in tool_calls],
                },
            )

            if not tool_calls:
                content = (msg.get("content") or "").strip()
                if args.allow_text_exit:
                    print(f"[turn {turn}] final response:\n{content}")
                    print_summary("completed", start_ts, turn, total_prompt_toks, total_comp_toks, edited_files, checkpoint, cwd, run_id, prompt_tps=last_prompt_tps_val, finish_reason=last_finish)
                    return 0
                if prose_nudges == 0:
                    prose_nudges += 1
                    print(f"[turn {turn}] prose-only response ({c_toks} tok); nudging to call tools or done()")
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Continue executing the plan with tool calls, or call "
                                "done(status='completed'|'blocked', summary='...') if finished."
                            ),
                        }
                    )
                    continue
                print(f"[turn {turn}] stopped without calling done():\n{content}", file=sys.stderr)
                print_summary("incomplete", start_ts, turn, total_prompt_toks, total_comp_toks, edited_files, checkpoint, cwd, run_id, prompt_tps=last_prompt_tps_val, finish_reason=last_finish)
                return 1

            prose_nudges = 0
            for tc in tool_calls:
                fn = tc["function"]
                name = fn["name"]
                raw_args = fn.get("arguments", "{}")
                preview = format_arg_preview(raw_args)
                print(f"[turn {turn}] {name}({preview})")

                blocked_msg = guard.check_before(name, raw_args)
                if blocked_msg is not None:
                    result, done_payload = blocked_msg, None
                else:
                    result, done_payload = dispatch_tool(cwd, name, raw_args, edited_files, cmd_timeout=args.cmd_timeout)
                    result = guard.record_after(name, raw_args, result)

                emit_run_event(
                    {
                        "run_id": run_id,
                        "source": "run_local",
                        "event": "tool",
                        "turn": turn,
                        "name": name,
                        "preview": preview,
                        "is_error": is_tool_error(name, result),
                        "detail": (result.splitlines()[0][:180] if result else ""),
                    }
                )

                if done_payload is not None:
                    status = done_payload.get("status", "completed")
                    summary = done_payload.get("summary", "")
                    if status == "completed" and args.verify_cmd:
                        v_ok, v_cmd, v_rc, v_out = run_verify_commands(cwd, args.verify_cmd, args.cmd_timeout, run_id, turn)
                        if not v_ok:
                            verify_failures += 1
                            trunc = truncate_head_tail(v_out, MAX_CMD_OUTPUT_CHARS)
                            print(
                                f"[verify] failed (exit={v_rc}, attempt {verify_failures}/{args.verify_retries + 1}): {v_cmd}"
                            )
                            if verify_failures <= args.verify_retries:
                                result = (
                                    f"Verification gate FAILED for `{v_cmd}` (exit code {v_rc}). "
                                    f"Fix the issue and re-verify before calling done(status='completed').\n{trunc}"
                                )
                                messages.append(
                                    {
                                        "role": "tool",
                                        "tool_call_id": tc["id"],
                                        "content": result,
                                    }
                                )
                                continue
                            print(trunc, file=sys.stderr)
                            print_summary("verify_failed", start_ts, turn, total_prompt_toks, total_comp_toks, edited_files, checkpoint, cwd, run_id, prompt_tps=last_prompt_tps_val, finish_reason=last_finish)
                            return 1

                    messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result})
                    print(f"[{status}] {summary}")
                    print_summary(status, start_ts, turn, total_prompt_toks, total_comp_toks, edited_files, checkpoint, cwd, run_id, prompt_tps=last_prompt_tps_val, finish_reason=last_finish)
                    return 0 if status == "completed" else 1

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": result,
                    }
                )

        print(f"Error: reached max_turns ({args.max_turns}) without completion.", file=sys.stderr)
        if args.verify_cmd and (edited_files or collect_git_changed_files(cwd)):
            print("[max_turns] running final verification check...")
            v_ok, v_cmd, v_rc, _ = run_verify_commands(cwd, args.verify_cmd, args.cmd_timeout, run_id, args.max_turns)
            if v_ok:
                print("[max_turns] verification PASSED — edits may already be complete; inspect git diff.")
                print_summary("max_turns_verified", start_ts, args.max_turns, total_prompt_toks, total_comp_toks, edited_files, checkpoint, cwd, run_id, prompt_tps=last_prompt_tps_val, finish_reason=last_finish)
                return 1
            print(f"[max_turns] verification FAILED (exit={v_rc}): {v_cmd}")
        print_summary("max_turns", start_ts, args.max_turns, total_prompt_toks, total_comp_toks, edited_files, checkpoint, cwd, run_id, prompt_tps=last_prompt_tps_val, finish_reason=last_finish)
        return 1
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        if bool(cfg.get("prevent_sleep", True)):
            set_prevent_sleep(False)


if __name__ == "__main__":
    raise SystemExit(main())
