"""Latency/throughput probing, turn estimation, and quality-gate evaluation."""

from __future__ import annotations

import ast
import os
import statistics
import subprocess
import sys
import tempfile
import time

from llm_bench import tasks as bt
from llm_bench import judge
from llm_bench._compat import bench_attr
from llm_bench.backends import unsloth as uc
from llm_bench.config import PROBE_PROMPT, QUALITY_REASONING_PROMPT
from llm_bench.tuner.payload import MID_CONTEXT_PROMPT, build_mid_context_prompt

# Recheck near-threshold decode measurements with extra probes to reduce noise.
MIN_DECODE_TPS_RECHECK_FRACTION = 0.15

# Below this measured decode speed, a full-length probe costs minutes per
# candidate while adding little ranking signal: switch screening stages to a
# reduced generation cap (showdown always re-measures at full length).
# Kept low: at 20-50 tok/s a full tune is only a few minutes of generation,
# while 128-token screening measurably inflates speculative-mode throughput
# (acceptance decays over longer generations), which can mis-rank candidates.
SLOW_SCREEN_TPS = 20.0
SLOW_SHOWDOWN_PROBES = 3


def screened_max_tokens(stage: str, max_tokens: int, screen_max_tokens: int, screen_active: bool) -> int:
    """Generation cap for one candidate: reduced on screening stages once a
    slow measured row has marked the model as slow; full length otherwise."""
    if screen_active and screen_max_tokens > 0 and stage != "showdown":
        return max(1, min(int(max_tokens), int(screen_max_tokens)))
    return int(max_tokens)

_FORBIDDEN_PROBE_NAMES = frozenset({
    "__import__", "open", "exec", "eval", "compile", "input", "globals", "locals",
    "vars", "getattr", "setattr", "delattr", "breakpoint", "help", "exit", "quit",
    "dir", "type", "object", "super", "memoryview", "classmethod", "staticmethod",
    "property", "os", "sys", "subprocess", "socket", "urllib", "http", "ctypes",
    "shutil", "pathlib", "importlib", "builtins", "marshal", "pickle", "shelve",
    "code", "license", "credits", "copyright",
})
_SAFE_PROBE_MODULES = frozenset({
    "__future__", "bisect", "collections", "copy", "dataclasses", "datetime",
    "decimal", "enum", "fractions", "functools", "heapq", "itertools", "json",
    "math", "numbers", "operator", "random", "re", "statistics", "string",
    "textwrap", "typing",
})


def _safe_error(exc: BaseException) -> str:
    """First line of an exception message, falling back to its type name."""
    msg = str(exc).strip()
    if msg:
        return msg.splitlines()[0][:200]
    return type(exc).__name__


def _probe_code_is_safe(code: str) -> bool:
    """Reject AST constructs that could escape the quality-probe sandbox."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name.split(".", 1)[0] not in _SAFE_PROBE_MODULES for alias in node.names):
                return False
        elif isinstance(node, ast.ImportFrom):
            if node.level or not node.module or node.module.split(".", 1)[0] not in _SAFE_PROBE_MODULES:
                return False
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return False
        if isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id in _FORBIDDEN_PROBE_NAMES:
                return False
    return True


def _run_code_sandboxed(code: str, timeout: int = 10) -> bool:
    """Run model-generated probe code in a temp cwd with stripped env and limits."""
    if not _probe_code_is_safe(code):
        return False
    with tempfile.TemporaryDirectory(prefix="llm-quality-probe-") as tmp:
        env: dict[str, str] = {"PYTHONIOENCODING": "utf-8", "TEMP": tmp, "TMP": tmp}
        if os.name == "nt":
            for key in ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT"):
                if os.environ.get(key):
                    env[key] = os.environ[key]
        kwargs: dict = {
            "cwd": tmp,
            "env": env,
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "timeout": timeout,
        }
        if os.name != "nt":
            kwargs["start_new_session"] = True

            def _apply_limits() -> None:
                try:
                    import resource  # POSIX only
                    resource.setrlimit(resource.RLIMIT_CPU, (max(1, timeout - 5), timeout))
                    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
                    resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
                    resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
                except Exception:
                    pass

            kwargs["preexec_fn"] = _apply_limits
        else:
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.run([sys.executable, "-I", "-S", "-c", code], **kwargs)
            return proc.returncode == 0
        except Exception:
            return False

def _run_probe(
    cfg: dict,
    model_id: str,
    max_tokens: int,
    temp: float,
    reasoning_effort: str | None,
    seed: int | None = None,
    prompt: str = PROBE_PROMPT,
    top_p: float | None = None,
    top_k: int | None = None,
    min_p: float | None = None,
    presence_penalty: float | None = None,
) -> tuple[dict, dict]:
    res = uc.chat_complete(
        cfg["base_url"],
        cfg["api_key"],
        model_id,
        prompt,
        max_tokens=max_tokens,
        temp=temp,
        reasoning_effort=reasoning_effort,
        seed=seed,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        presence_penalty=presence_penalty,
    )
    meta = uc.extract_status_meta(uc.get_status(cfg["base_url"], cfg["api_key"]))
    return res, meta


def _run_quality_probe(cfg: dict, model_id: str, *, include_reasoning: bool = False) -> dict:
    """Gate 1 probe: generate code, run it, and check for repetition loops.

    Optionally also generates a reasoning answer (for the Gate 2 judge).
    """
    empty = {"code_ok": False, "code_text": "", "reasoning_text": "", "reasoning_loop": False}
    try:
        r1 = uc.chat_complete(
            cfg["base_url"], cfg["api_key"], model_id, PROBE_PROMPT,
            max_tokens=1024, temp=0.0, reasoning_effort=None, seed=42,
        )
    except Exception:
        return empty
    code = (r1.get("code") or "").strip()
    code_ok = bool(code) and not judge.has_repetition_loop(r1.get("content") or "")
    if code_ok:
        code_ok = _run_code_sandboxed(code, timeout=10)
    reasoning_text = ""
    reasoning_loop = False
    if include_reasoning:
        try:
            r2 = uc.chat_complete(
                cfg["base_url"], cfg["api_key"], model_id, QUALITY_REASONING_PROMPT,
                max_tokens=1024, temp=0.0, reasoning_effort=None, seed=42,
            )
            reasoning_text = (r2.get("content") or "").strip()
            reasoning_loop = judge.has_repetition_loop(reasoning_text)
        except Exception:
            reasoning_text = ""
    return {
        "code_ok": code_ok,
        "code_text": r1.get("content") or "",
        "reasoning_text": reasoning_text,
        "reasoning_loop": reasoning_loop,
    }


def estimated_turn_s(
    decode_tps: float | None,
    prompt_tps: float | None,
    *,
    prefill_tok: int = 2048,
    decode_tok: int = 768,
) -> float | None:
    """Estimated wall time for a realistic coding turn (prefill + decode tokens)."""
    if not decode_tps or decode_tps <= 0:
        return None
    decode_s = float(decode_tok) / decode_tps
    if prompt_tps and prompt_tps > 0:
        return float(prefill_tok) / prompt_tps + decode_s
    return decode_s



def _measure_probe(
    cfg: dict,
    model_id: str,
    probes: int,
    max_tokens: int,
    temp: float,
    reasoning_effort: str | None,
    seed: int,
    top_p: float | None = None,
    top_k: int | None = None,
    min_p: float | None = None,
    presence_penalty: float | None = None,
    prefill_tok: int = 2048,
    decode_tok: int = 768,
    long_prefill_probe: bool = False,
    ctx: int | None = None,
) -> dict:
    """Warm up once, then time standard decode probes plus one mid-context prefill probe."""
    run_probe = bench_attr("_run_probe", _run_probe)
    # 1 untimed warmup call: spins up kernels / KV cache without polluting the medians.
    try:
        run_probe(
            cfg, model_id, min(96, max_tokens), temp, reasoning_effort, seed=seed,
            top_p=top_p, top_k=top_k, min_p=min_p, presence_penalty=presence_penalty,
        )
    except Exception as exc:  # warmup failures are reported but do not abort the stage
        print(f"warmup failed: {_safe_error(exc)[:160]}", flush=True)

    tps_vals: list[float | None] = []
    ptps_vals: list[float] = []
    wall_vals: list[float] = []
    last_tokens = 0
    last_meta: dict = {}
    for i in range(max(1, probes)):
        res, last_meta = run_probe(
            cfg, model_id, max_tokens, temp, reasoning_effort, seed=seed + i,
            top_p=top_p, top_k=top_k, min_p=min_p, presence_penalty=presence_penalty,
        )
        tps_vals.append(res.get("tps"))
        if res.get("prompt_tps") is not None:
            ptps_vals.append(res["prompt_tps"])
        wall = res.get("wall_s")
        wall_vals.append(float(wall) if isinstance(wall, (int, float)) and not isinstance(wall, bool) else 0.0)
        last_tokens = res.get("tokens", 0)

    valid_tps = [
        float(v) for v in tps_vals
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0
    ]
    if not valid_tps:
        raise RuntimeError("probe returned no positive decode throughput")
    # Noisy probes (same config re-measured 8-15% apart in tune logs) make
    # stage margins coin flips. One extra probe, median-of-3, only when the
    # spread is large enough to matter.
    if len(valid_tps) >= 2:
        med = statistics.median(valid_tps)
        if med > 0 and (max(valid_tps) - min(valid_tps)) / med > 0.12:
            extra_res, extra_meta = run_probe(
                cfg, model_id, max_tokens, temp, reasoning_effort, seed=seed + 900,
                top_p=top_p, top_k=top_k, min_p=min_p, presence_penalty=presence_penalty,
            )
            last_meta = extra_meta
            tv = extra_res.get("tps")
            if isinstance(tv, (int, float)) and not isinstance(tv, bool) and tv > 0:
                tps_vals.append(tv)
                valid_tps.append(float(tv))
                if extra_res.get("prompt_tps") is not None:
                    ptps_vals.append(extra_res["prompt_tps"])
    decode_tps = round(statistics.median(valid_tps), 1)
    if decode_tps <= 0:
        raise RuntimeError("probe returned zero decode throughput")

    # Mid-context coding probe: exposes prefill limits that short prompts hide.
    # Clamp/skip it when --ctx is too small for a ~4k-token prompt plus output.
    mid_prompt = MID_CONTEXT_PROMPT
    mid_skipped = False
    if ctx is not None:
        budget = int(ctx) - 128 - 64
        if budget < 256:
            mid_skipped = True
        elif budget < 4096:
            mid_prompt = build_mid_context_prompt(max(256, budget))
    mid_prompt_tps = None
    mid_rechecked = False
    if not mid_skipped:
        mid_res, mid_meta = run_probe(
            cfg, model_id, 128, temp, reasoning_effort, seed=seed + 500,
            prompt=mid_prompt,
            top_p=top_p, top_k=top_k, min_p=min_p, presence_penalty=presence_penalty,
        )
        last_meta = mid_meta
        mid_prompt_tps = (
            round(mid_res["prompt_tps"], 1) if mid_res.get("prompt_tps") is not None else None
        )
        # The mid-context rate is a single shot and drove turn_s estimates in
        # tune logs (adjacent rows swinging 3-7x). Re-probe once, median-of-2,
        # only when it disagrees wildly with the short-prompt median rate.
        short_med = round(statistics.median(ptps_vals), 1) if ptps_vals else None
        if mid_prompt_tps and short_med and (mid_prompt_tps > 3.0 * short_med or mid_prompt_tps < short_med / 3.0):
            mid_res2, mid_meta2 = run_probe(
                cfg, model_id, 128, temp, reasoning_effort, seed=seed + 501,
                prompt=mid_prompt,
                top_p=top_p, top_k=top_k, min_p=min_p, presence_penalty=presence_penalty,
            )
            last_meta = mid_meta2
            if mid_res2.get("prompt_tps") is not None:
                mid_prompt_tps = round(
                    statistics.median([mid_prompt_tps, float(mid_res2["prompt_tps"])]), 1
                )
                mid_rechecked = True

    short_prompt_tps = round(statistics.median(ptps_vals), 1) if ptps_vals else None
    long_prompt_tps = None
    if long_prefill_probe:
        long_target: int | None = 8192
        if ctx is not None:
            budget = int(ctx) - 128 - 64
            if budget < 512:
                long_target = None
            else:
                long_target = min(8192, budget)
        if long_target is not None:
            long_res, long_meta = run_probe(
                cfg, model_id, 128, temp, reasoning_effort, seed=seed + 600,
                prompt=build_mid_context_prompt(long_target),
                top_p=top_p, top_k=top_k, min_p=min_p, presence_penalty=presence_penalty,
            )
            long_prompt_tps = (
                round(long_res["prompt_tps"], 1) if long_res.get("prompt_tps") is not None else None
            )
            last_meta = long_meta

    effective_prompt_tps = (
        long_prompt_tps if long_prompt_tps is not None
        else (mid_prompt_tps if mid_prompt_tps is not None else short_prompt_tps)
    )
    turn_s = estimated_turn_s(
        decode_tps, effective_prompt_tps,
        prefill_tok=prefill_tok, decode_tok=decode_tok,
    )
    if turn_s is None:
        raise RuntimeError("could not estimate turn time from probe result")
    out = {
        "decode_tps": decode_tps,
        "prompt_tps": effective_prompt_tps,
        "short_prompt_tps": short_prompt_tps,
        "mid_prompt_tps": mid_prompt_tps,
        "wall_s": round(statistics.median(wall_vals), 2),
        "turn_s": round(turn_s, 3),
        "tokens": last_tokens,
        "meta": last_meta,
        "mid_prompt_skipped": mid_skipped,
    }
    if long_prefill_probe:
        out["long_prompt_tps"] = long_prompt_tps
    if mid_rechecked:
        out["mid_prompt_rechecked"] = True
    return out



def _quality_gate_decide(
    row: dict, c: dict, q8_probe: dict | None, q4_probe: dict, judge_cfg: dict | None,
) -> None:
    """Apply Gate 1 (deterministic) then Gate 2 (LLM judge) to a q4_0 candidate row."""
    def _demote(warning: str) -> None:
        row["status"] = "quality_failed"
        row["warning"] = warning
        row["turn_s"] = None

    q4_probe = q4_probe or {}
    if q8_probe is None:
        _demote("quality_gate_missing_baseline")
        return
    if not q8_probe.get("code_ok"):
        _demote("quality_gate_baseline_failed")
        return
    if not q4_probe.get("code_ok") or q4_probe.get("reasoning_loop"):
        _demote("quality_gate_code_failed")
        return
    if judge_cfg is None:
        return
    try:
        c_deg = judge.check_degradation(
            PROBE_PROMPT, q8_probe["code_text"], q4_probe["code_text"], judge_cfg=judge_cfg,
        )
        quality = {"code": c_deg}
        r_deg = None
        if q8_probe.get("reasoning_text"):
            if not q4_probe.get("reasoning_text"):
                r_deg = {"verdict": "degraded", "confidence": 1.0, "reason": "empty reasoning output"}
            else:
                r_deg = judge.check_degradation(
                    QUALITY_REASONING_PROMPT, q8_probe["reasoning_text"],
                    q4_probe["reasoning_text"], judge_cfg=judge_cfg,
                )
            quality["reasoning"] = r_deg
        row["quality_judge"] = quality
        degraded = (c_deg["verdict"] == "degraded" and c_deg["confidence"] >= 0.75) or (
            r_deg is not None and r_deg["verdict"] == "degraded" and r_deg["confidence"] >= 0.75
        )
        if degraded:
            _demote("quality_gate_degraded")
    except Exception as exc:
        _demote(f"quality_judge_error:{type(exc).__name__}")

