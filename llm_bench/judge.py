"""Stdlib-only LLM judge with an optional managed CPU-only llama-server.

Two modes:
- ``llamacpp``: spawn ``llama-server`` on 127.0.0.1 with ``-ngl 0`` (no GPU
  allocation) and talk to it over the OpenAI-compatible API.
- ``remote``: talk to any OpenAI-compatible ``/v1/chat/completions`` endpoint.

Used by ``bench.py review`` (plan scoring) and the ``tune --quality-gate``
degradation check. Never prints or logs API keys.
"""

from __future__ import annotations

import atexit
import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parents[1] / "logs"
DEFAULT_LLAMACPP_MODEL = "Qwen/Qwen2.5-7B-Instruct-GGUF:Q4_K_M"
DEFAULT_PORT = 8099
DEFAULT_CTX = 8192
_MODES = ("remote", "llamacpp")
_MODE_ALIASES = {"llama.cpp": "llamacpp", "llama-server": "llamacpp"}


# ----------------------------------------------------------------- config

def _first(*vals):
    for v in vals:
        if v is not None and v != "":
            return v
    return None


def resolve_judge_config(
    cfg: dict | None = None,
    *,
    mode: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    bin_path: str | None = None,
    port: int | None = None,
    ctx: int | None = None,
    threads: int | None = None,
    timeout: int | None = None,
    load_timeout: int | None = None,
    gpu_layers: int | None = None,
) -> dict | None:
    """Merge kwargs > JUDGE_* env vars > cfg["judge"]. Returns None if unconfigured."""
    block = (cfg or {}).get("judge") or {}
    env = os.environ

    mode = _first(mode, env.get("JUDGE_MODE"), block.get("mode")) or ""
    mode = str(mode).strip().lower()
    mode = _MODE_ALIASES.get(mode, mode)
    base_url = _first(base_url, env.get("JUDGE_BASE_URL"), block.get("base_url")) or ""
    api_key = _first(api_key, env.get("JUDGE_API_KEY"), block.get("api_key")) or ""
    model = _first(model, env.get("JUDGE_MODEL"), block.get("model"))

    if not mode:
        if not base_url:
            return None
        mode = "remote"
    if mode not in _MODES:
        raise ValueError(f"Unknown judge mode {mode!r}; expected one of {_MODES}")

    if mode == "remote":
        if not base_url or not model:
            return None
        return {
            "mode": "remote",
            "base_url": str(base_url).rstrip("/"),
            "api_key": str(api_key),
            "model": str(model),
            "bin": "",
            "port": 0,
            "ctx": 0,
            "threads": 0,
            "timeout": int(_first(timeout, env.get("JUDGE_TIMEOUT"), block.get("timeout")) or 60),
            "load_timeout": 0,
        }

    # llamacpp (managed CPU-only llama-server)
    model = str(model or DEFAULT_LLAMACPP_MODEL)
    bin_resolved = _first(
        bin_path, env.get("JUDGE_BIN"), block.get("bin"), env.get("LLAMA_SERVER_BIN"),
        ((cfg or {}).get("llamacpp") or {}).get("bin"),
    ) or "llama-server"
    port_v = int(_first(port, env.get("JUDGE_PORT"), block.get("port")) or DEFAULT_PORT)
    ctx_v = int(_first(ctx, env.get("JUDGE_CTX"), block.get("ctx")) or DEFAULT_CTX)
    threads_v = _first(threads, env.get("JUDGE_THREADS"), block.get("threads"))
    if threads_v is None:
        threads_v = max(2, min(8, (os.cpu_count() or 4) // 2))
    return {
        "mode": "llamacpp",
        "base_url": f"http://127.0.0.1:{port_v}/v1",
        "api_key": "",
        "model": model,
        "bin": str(bin_resolved),
        "port": port_v,
        "ctx": ctx_v,
        "threads": int(threads_v),
        "gpu_layers": int(_first(gpu_layers, block.get("gpu_layers")) or 0),
        "timeout": int(_first(timeout, env.get("JUDGE_TIMEOUT"), block.get("timeout")) or 120),
        "load_timeout": int(
            _first(load_timeout, env.get("JUDGE_LOAD_TIMEOUT"), block.get("load_timeout")) or 300
        ),
    }


# ------------------------------------------------- managed llama-server

_FLAG_CACHE: dict[str, frozenset[str]] = {}
_PROBED_FLAGS = ("--device", "--no-mmproj", "--reasoning")


def _supported_flags(exe: str) -> frozenset[str]:
    """Which of _PROBED_FLAGS this llama-server advertises in `--help`. Cached per exe."""
    if exe in _FLAG_CACHE:
        return _FLAG_CACHE[exe]
    try:
        out = subprocess.run(
            [exe, "--help"], capture_output=True, text=True, timeout=30
        )
        text = (out.stdout or "") + (out.stderr or "")
        # Boundary match so e.g. `--reasoning-format` does not falsely match `--reasoning`.
        found = frozenset(
            f for f in _PROBED_FLAGS
            if re.search(rf"(?:^|[\s,]){re.escape(f)}(?![A-Za-z0-9_-])", text)
        )
    except Exception:
        found = frozenset()
    _FLAG_CACHE[exe] = found
    return found


def _log_tail(path: Path, n: int = 15) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return "(no log)"
    return "\n".join(lines[-n:])


class CpuLlamaJudgeServer:
    """Managed llama-server process (CPU -ngl 0 by default; GPU -ngl > 0 when gpu_layers set)."""

    def __init__(self, judge_cfg: dict):
        self.cfg = judge_cfg
        self.proc: subprocess.Popen | None = None
        self.log_path = LOG_DIR / "judge-llama-server.log"

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
        return False

    def _build_args(self) -> list[str]:
        exe = shutil.which(self.cfg["bin"]) or self.cfg["bin"]
        model = self.cfg["model"]
        model_flag = ["-m", model] if Path(model).is_file() else ["-hf", model]
        threads = str(self.cfg["threads"])
        ngl = int(self.cfg.get("gpu_layers") or 0)
        args = [
            exe, "--host", "127.0.0.1", "--port", str(self.cfg["port"]),
            *model_flag, "-ngl", str(ngl), "-c", str(self.cfg["ctx"]),
            "-np", "1", "-t", threads, "-tb", threads,
        ]
        flags = _supported_flags(exe)
        if ngl <= 0 and "--device" in flags:
            args += ["--device", "none"]
        if "--no-mmproj" in flags:
            # Skip vision projectors on -hf multimodal specs (e.g. Gemma) for a CPU text judge.
            args.append("--no-mmproj")
        if "--reasoning" in flags:
            # Disable thinking tokens so judge JSON fits max_tokens and finishes quickly on CPU.
            args += ["--reasoning", "off"]
        return args

    def start(self) -> None:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        if int(self.cfg.get("gpu_layers") or 0) <= 0:
            for var in (
                "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES",
                "ROCR_VISIBLE_DEVICES", "GGML_VK_VISIBLE_DEVICES",
            ):
                env[var] = ""
        args = self._build_args()
        log = open(self.log_path, "w", encoding="utf-8", errors="replace")
        self._log_fh = log
        try:
            self.proc = subprocess.Popen(
                args, stdout=log, stderr=subprocess.STDOUT, env=env,
                creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            )
        except OSError:
            # Launch failed (e.g. binary not found): release the log handle, then re-raise.
            self._close_log()
            raise
        self._wait_ready()

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + self.cfg["load_timeout"]
        health = f"http://127.0.0.1:{self.cfg['port']}/health"
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                rc = self.proc.returncode
                tail = _log_tail(self.log_path)
                self.stop()  # closes _log_fh and resets self.proc
                raise RuntimeError(
                    f"judge llama-server exited with code {rc}:\n{tail}"
                )
            try:
                with urllib.request.urlopen(health, timeout=3) as resp:
                    if resp.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(1.0)
        self.stop()
        raise TimeoutError(
            f"judge llama-server not ready after {self.cfg['load_timeout']}s:\n"
            f"{_log_tail(self.log_path)}"
        )

    def stop(self) -> None:
        if self.proc is None:
            return
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        self._close_log()
        self.proc = None

    def _close_log(self) -> None:
        fh = getattr(self, "_log_fh", None)
        if fh is not None:
            fh.close()
            self._log_fh = None


_MANAGED_SERVER: CpuLlamaJudgeServer | None = None


def _same_server(srv: CpuLlamaJudgeServer | None, cfg: dict) -> bool:
    return (
        srv is not None and srv.proc is not None and srv.proc.poll() is None
        and srv.cfg["bin"] == cfg["bin"] and srv.cfg["port"] == cfg["port"]
        and srv.cfg["model"] == cfg["model"]
        and int(srv.cfg.get("gpu_layers") or 0) == int(cfg.get("gpu_layers") or 0)
    )


def ensure_judge_ready(judge_cfg: dict) -> None:
    """Start the managed CPU server if needed. No-op for remote mode."""
    global _MANAGED_SERVER
    if judge_cfg["mode"] != "llamacpp":
        return
    if _same_server(_MANAGED_SERVER, judge_cfg):
        return
    stop_managed_judge()
    _MANAGED_SERVER = CpuLlamaJudgeServer(judge_cfg)
    _MANAGED_SERVER.start()


def stop_managed_judge() -> None:
    global _MANAGED_SERVER
    if _MANAGED_SERVER is not None:
        _MANAGED_SERVER.stop()
        _MANAGED_SERVER = None


atexit.register(stop_managed_judge)


# ------------------------------------------------------- detection + JSON

_DEFAULT_REPEAT_RE = re.compile(r"(.{24,}?)\1{4,}", re.DOTALL)


def has_repetition_loop(text: str, *, min_len: int = 24, min_repeats: int = 5) -> bool:
    """True if a substring of >= min_len chars repeats back-to-back min_repeats+ times,
    or a >=20-char line repeats min_repeats+1 times in a row.

    Defaults (24, 5) reproduce the original behaviour (line threshold 6).
    """
    if not text:
        return False
    if (min_len, min_repeats) == (24, 5):
        pattern = _DEFAULT_REPEAT_RE
    else:
        # `min_repeats` total occurrences == 1 group + (min_repeats - 1) backreferences.
        pattern = re.compile(rf"(.{{{min_len},}}?)\1{{{max(1, min_repeats - 1)},}}", re.DOTALL)
    for m in pattern.finditer(text):
        if m.group(1).strip():
            return True
    line_threshold = min_repeats + 1
    run = 1
    prev = None
    for line in text.splitlines():
        s = line.strip()
        if len(s) >= 20 and s == prev:
            run += 1
            if run >= line_threshold:
                return True
        else:
            run = 1
        prev = s
    return False


def _extract_json_object(text: str) -> dict:
    text = (text or "").strip()
    candidates = [text]
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        candidates.append(fence.group(1).strip())
    if "{" in text and "}" in text:
        candidates.append(text[text.index("{"): text.rindex("}") + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except (ValueError, TypeError):
            continue
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"judge did not return a JSON object: {text[:200]!r}")


def _judge_json(judge_cfg: dict, system_prompt: str, user_prompt: str, *, max_tokens: int = 384) -> dict:
    ensure_judge_ready(judge_cfg)
    payload = {
        "model": judge_cfg["model"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    headers = {"Content-Type": "application/json"}
    key = judge_cfg.get("api_key") or ""
    if key and key.lower() != "none":
        headers["Authorization"] = f"Bearer {key}"
    url = f"{judge_cfg['base_url']}/chat/completions"

    def _post(body: dict) -> dict:
        req = urllib.request.Request(
            url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST"
        )
        with urllib.request.urlopen(req, timeout=judge_cfg["timeout"]) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        resp = _post(payload)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        if exc.code in (400, 422) and "response_format" in payload:
            payload.pop("response_format", None)
            try:
                resp = _post(payload)
            except urllib.error.HTTPError as exc2:
                body2 = exc2.read().decode("utf-8", errors="replace")[:300]
                raise RuntimeError(f"judge HTTP {exc2.code}: {body2}") from None
        else:
            raise RuntimeError(f"judge HTTP {exc.code}: {body[:300]}") from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"judge unreachable: {exc.reason}") from None

    content = resp["choices"][0]["message"]["content"]
    return _extract_json_object(content)


# ------------------------------------------------------------ public API

_CRITERIA = ("specificity", "completeness", "ordering", "verification", "formatting")


def _binary(raw: dict, key: str) -> int:
    val = raw.get(key)
    if isinstance(val, bool) or val not in (0, 1):
        raise ValueError(f"judge criterion {key!r} must be 0 or 1, got {val!r}")
    return int(val)


def _confidence(raw: dict) -> float:
    try:
        conf = float(raw.get("confidence"))
    except (TypeError, ValueError):
        raise ValueError(f"judge confidence missing or not a number: {raw.get('confidence')!r}")
    return min(1.0, max(0.0, conf))


_PLAN_SYSTEM = (
    "You grade an implementation plan. Reply with STRICT JSON ONLY, no prose. "
    "Keys: specificity (0|1: concrete files, functions, changes, not generic), "
    "completeness (0|1: covers all requirements, no missing steps), "
    "ordering (0|1: logical sequence, no circular dependencies), "
    "verification (0|1: includes concrete test or check commands), "
    "formatting (0|1: clean Markdown, no repetition loops or garbled text), "
    "confidence (float 0.0-1.0), reason (short string)."
)


def score_plan(plan_text: str, task_prompt: str = "", *, judge_cfg: dict) -> dict:
    plan = plan_text[:12000]
    task = (task_prompt or "")[:3000]
    user = f"TASK:\n{task}\n\nPLAN:\n{plan}"
    raw = _judge_json(judge_cfg, _PLAN_SYSTEM, user)
    criteria = {k: _binary(raw, k) for k in _CRITERIA}
    if has_repetition_loop(plan_text):
        criteria["formatting"] = 0
    confidence = _confidence(raw)
    score = sum(criteria.values())
    return {
        "score": score,
        "confidence": round(confidence, 3),
        "criteria": criteria,
        "reason": str(raw.get("reason", "")).strip(),
    }


_DEG_SYSTEM = (
    "You compare a CANDIDATE answer against a BASELINE answer to the same prompt, checking "
    "for quantization degradation. Reply with STRICT JSON ONLY, no prose. Keys: "
    "verdict (one of: equivalent, minor_drift, degraded), confidence (float 0.0-1.0), "
    "reason (short string)."
)
_VERDICTS = ("equivalent", "minor_drift", "degraded")


def check_degradation(prompt: str, baseline_text: str, candidate_text: str, *, judge_cfg: dict) -> dict:
    user = (
        f"PROMPT:\n{prompt[:1500]}\n\n"
        f"BASELINE:\n{baseline_text[:5000]}\n\n"
        f"CANDIDATE:\n{candidate_text[:5000]}"
    )
    raw = _judge_json(judge_cfg, _DEG_SYSTEM, user)
    verdict = raw.get("verdict")
    if verdict not in _VERDICTS:
        raise ValueError(f"judge verdict must be one of {_VERDICTS}, got {verdict!r}")
    confidence = _confidence(raw)
    return {
        "verdict": verdict,
        "confidence": round(confidence, 3),
        "reason": str(raw.get("reason", "")).strip(),
    }
