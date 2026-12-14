"""Latency/throughput probing, turn estimation, and quality-gate evaluation."""

from __future__ import annotations

import statistics
import subprocess
import sys
import time

from llm_bench import tasks as bt
from llm_bench import judge
from llm_bench._compat import bench_attr
from llm_bench.backends import unsloth as uc
from llm_bench.config import PROBE_PROMPT, QUALITY_REASONING_PROMPT
from llm_bench.tuner.payload import MID_CONTEXT_PROMPT, build_mid_context_prompt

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
        try:
            proc = subprocess.run(
                [sys.executable, "-c", code], timeout=10, capture_output=True
            )
            code_ok = proc.returncode == 0
        except Exception:
            code_ok = False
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
        print(f"warmup failed: {str(exc).splitlines()[0][:160]}", flush=True)

    tps_vals: list[float] = []
    ptps_vals: list[float] = []
    wall_vals: list[float] = []
    last_tokens = 0
    last_meta: dict = {}
    for i in range(max(1, probes)):
        res, last_meta = run_probe(
            cfg, model_id, max_tokens, temp, reasoning_effort, seed=seed + i,
            top_p=top_p, top_k=top_k, min_p=min_p, presence_penalty=presence_penalty,
        )
        tps_vals.append(res["tps"])
        if res.get("prompt_tps") is not None:
            ptps_vals.append(res["prompt_tps"])
        wall_vals.append(res["wall_s"])
        last_tokens = res["tokens"]

    # Mid-context coding probe: exposes prefill limits that short prompts hide.
    mid_res, mid_meta = run_probe(
        cfg, model_id, 128, temp, reasoning_effort, seed=seed + 500,
        prompt=MID_CONTEXT_PROMPT,
        top_p=top_p, top_k=top_k, min_p=min_p, presence_penalty=presence_penalty,
    )
    last_meta = mid_meta

    decode_tps = round(statistics.median(tps_vals), 1)
    short_prompt_tps = round(statistics.median(ptps_vals), 1) if ptps_vals else None
    mid_prompt_tps = (
        round(mid_res["prompt_tps"], 1) if mid_res.get("prompt_tps") is not None else None
    )
    long_prompt_tps = None
    if long_prefill_probe:
        long_res, long_meta = run_probe(
            cfg, model_id, 128, temp, reasoning_effort, seed=seed + 600,
            prompt=build_mid_context_prompt(8192),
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
    out = {
        "decode_tps": decode_tps,
        "prompt_tps": effective_prompt_tps,
        "short_prompt_tps": short_prompt_tps,
        "mid_prompt_tps": mid_prompt_tps,
        "wall_s": round(statistics.median(wall_vals), 2),
        "turn_s": round(
            estimated_turn_s(
                decode_tps, effective_prompt_tps,
                prefill_tok=prefill_tok, decode_tok=decode_tok,
            ) or 0.0,
            3,
        ),
        "tokens": last_tokens,
        "meta": last_meta,
    }
    if long_prefill_probe:
        out["long_prompt_tps"] = long_prompt_tps
    return out



def _quality_gate_decide(
    row: dict, c: dict, q8_probe: dict | None, q4_probe: dict, judge_cfg: dict | None,
) -> None:
    """Apply Gate 1 (deterministic) then Gate 2 (LLM judge) to a q4_0 candidate row."""
    def _demote(warning: str) -> None:
        row["status"] = "quality_failed"
        row["warning"] = warning
        row["turn_s"] = None

    if (q8_probe and q8_probe["code_ok"] and not q4_probe["code_ok"]) or q4_probe["reasoning_loop"]:
        _demote("quality_gate_code_failed")
        return
    if judge_cfg is None or q8_probe is None:
        return
    try:
        c_deg = judge.check_degradation(
            PROBE_PROMPT, q8_probe["code_text"], q4_probe["code_text"], judge_cfg=judge_cfg,
        )
        quality = {"code": c_deg}
        r_deg = None
        if q8_probe["reasoning_text"]:
            if not q4_probe["reasoning_text"]:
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
        row["warning"] = f"quality_judge_error:{type(exc).__name__}"

