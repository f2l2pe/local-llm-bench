"""Offline and post-run plan quality review via judge model."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

from llm_bench import tasks as bt
from llm_bench.tasks import suite
from llm_bench import backends, judge
from llm_bench.backends import unsloth as uc
from llm_bench.config import _atomic_write_json, get_root_dir
from llm_bench.report import load_result
from llm_bench.tuner.payload import build_load_payload

def review_tag(tag: str, results_dir: Path, reviews_dir: Path, judge_cfg: dict) -> dict:
    """Score each PLAN.md from `results/<tag>.jsonl` with the judge -> `reviews/<tag>.json`."""
    _, samples = load_result(results_dir / f"{tag}.jsonl")
    plan_samples = [
        s for s in samples if s.get("plan_path") and Path(s["plan_path"]).is_file()
    ]
    if not plan_samples:
        raise RuntimeError(f"No plan_make samples with PLAN.md found for {tag}")
    items: list[dict] = []
    try:
        for s in plan_samples:
            plan_text = Path(s["plan_path"]).read_text(encoding="utf-8", errors="replace")
            task = suite.TASK_BY_NAME.get(s.get("task", ""))
            task_prompt = task.prompt if task else ""
            res = judge.score_plan(plan_text, task_prompt, judge_cfg=judge_cfg)
            items.append({
                "task": s.get("task"), "seed": s.get("seed"),
                "plan_path": s["plan_path"], **res,
            })
    finally:
        judge.stop_managed_judge()
    plan_quality = round(sum(r["score"] for r in items) / len(items), 2)
    min_confidence = round(min(r["confidence"] for r in items), 3)
    out = {
        "tag": tag,
        "plan_quality": plan_quality,
        "min_confidence": min_confidence,
        "needs_human_review": min_confidence < 0.70,
        "judge_mode": judge_cfg["mode"],
        "judge_model": judge_cfg["model"],
        "samples": items,
    }
    reviews_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(reviews_dir / f"{tag}.json", out)
    return out


def _print_review(out: dict, reviews_dir: Path) -> None:
    flag = " NEEDS_HUMAN_REVIEW" if out["needs_human_review"] else ""
    print(
        f"REVIEWED {out['tag']}: plan_quality={out['plan_quality']}/5 "
        f"(min_conf={out['min_confidence']}, n={len(out['samples'])}){flag} -> "
        f"{reviews_dir / (out['tag'] + '.json')}",
        flush=True,
    )


def _split_judge_model(model: str) -> tuple[str, str | None]:
    """Split `org/repo:QUANT` into `(org/repo, QUANT)` while leaving local paths intact."""
    if not Path(model).is_file() and "/" in model:
        tail = model.rsplit("/", 1)[-1]
        if ":" in tail:
            repo, quant = model.rsplit(":", 1)
            return repo, quant
    return model, None


def _norm_model_ref(ref: object) -> str:
    return str(ref or "").replace("\\", "/").replace("--", "/").lower()


def _resolve_review_judge_cfg(
    cfg: dict,
    judge_cfg: dict,
    *,
    backend_override: str | None = None,
    explicit_mode: str | None = None,
) -> dict:
    """Promote offline `review` / `--auto-review` to GPU when safe, falling back to CPU.

    Explicit `--judge-mode llamacpp` keeps CPU mode. When `backend == "unsloth"` is
    reachable, loads the judge model via Unsloth Studio (`mode="remote"`); otherwise
    boots managed `llama-server` with `-ngl 99` and falls back to CPU on startup error.
    """
    if judge_cfg["mode"] != "llamacpp" or explicit_mode == "llamacpp":
        return judge_cfg

    try:
        eff_backend = backends.resolve_backend_name(cfg, backend_override)
    except ValueError:
        eff_backend = None

    if eff_backend == "unsloth" and cfg.get("base_url"):
        try:
            st = uc.get_status(cfg["base_url"], cfg.get("api_key", ""), timeout=5)
            model_path, quant = _split_judge_model(judge_cfg["model"])
            active = st.get("model_id") or st.get("active_model") or st.get("model_identifier")
            gl = st.get("gpu_layers")
            target_n = _norm_model_ref(model_path)
            active_n = _norm_model_ref(active)
            already_gpu = bool(
                active_n
                and (target_n == active_n or target_n in active_n or active_n in target_n)
                and (gl is None or int(gl) != 0)
            )
            if not already_gpu:
                payload = build_load_payload(
                    model_path,
                    quant or "",
                    ctx=judge_cfg["ctx"],
                    kv="q8_0",
                    gpu_layers=99,
                    n_cpu_moe=0,
                    spec="none",
                    load_mode="mmap",
                )
                if not quant:
                    payload.pop("gguf_variant", None)
                extra = list(payload.get("llama_extra_args") or [])
                if "--reasoning" not in extra:
                    extra.extend(["--reasoning", "off"])
                payload["llama_extra_args"] = extra
                print(f"[review] loading judge on Unsloth GPU: {judge_cfg['model']}", flush=True)
                st = uc.load_model(
                    cfg["base_url"],
                    cfg.get("api_key", ""),
                    payload,
                    timeout=judge_cfg.get("load_timeout") or 300,
                )
            loaded_id = (
                st.get("model_id")
                or st.get("active_model")
                or st.get("model_identifier")
                or model_path
            )
            return {
                **judge_cfg,
                "mode": "remote",
                "base_url": cfg["base_url"],
                "api_key": cfg.get("api_key", ""),
                "model": str(loaded_id),
            }
        except Exception as exc:
            print(f"[review] Unsloth GPU judge unavailable ({exc}); trying GPU llama-server", flush=True)

    gpu_cfg = {**judge_cfg, "gpu_layers": 99}
    try:
        print(f"[review] starting GPU llama-server judge (-ngl 99): {judge_cfg['model']}", flush=True)
        judge.ensure_judge_ready(gpu_cfg)
        return gpu_cfg
    except Exception as exc:
        judge.stop_managed_judge()
        print(f"[review] GPU llama-server failed ({exc}); falling back to CPU (-ngl 0)", flush=True)
        return judge_cfg


def cmd_review(args: argparse.Namespace, cfg: dict) -> int:
    judge_cfg = judge.resolve_judge_config(
        cfg, mode=args.judge_mode, base_url=args.judge_url, model=args.judge_model,
    )
    if judge_cfg is None:
        print(
            "[error] judge not configured. Set judge.mode=\"llamacpp\" or judge.base_url+model "
            "in config.json, or use JUDGE_* env vars / --judge-mode / --judge-url / --judge-model.",
            file=sys.stderr,
        )
        return 2
    judge_cfg = _resolve_review_judge_cfg(
        cfg,
        judge_cfg,
        backend_override=getattr(args, "backend", None),
        explicit_mode=args.judge_mode,
    )
    reviews_dir = Path(args.reviews_dir)
    out = review_tag(args.tag, Path(args.results_dir), reviews_dir, judge_cfg)
    _print_review(out, reviews_dir)
    return 0

