"""Benchmark task execution loop and sample runners."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

from llm_bench import tasks as bt
from llm_bench.tasks import realworld as rw
from llm_bench.tasks import suite
from llm_bench import backends, judge, stats
from llm_bench._compat import bench_attr
from llm_bench.backends import unsloth as uc
from llm_bench.config import _atomic_write_json, _collect_env_fingerprint, _fmt_num, get_root_dir
from llm_bench.report import early_stop_check, filter_samples, load_result
from llm_bench.review import _print_review, _resolve_review_judge_cfg, review_tag

def _cap(task: suite.Task, args) -> int:
    """Per-sample token cap: `--max-tokens` override, else the task's own max_tokens."""
    return int(getattr(args, "max_tokens", None) or task.max_tokens)


def _run_code_sample(task: suite.Task, idx: int, seed: int, cfg: dict, model_id: str, ws: Path, args) -> dict:
    r = uc.chat_complete(
        cfg["base_url"],
        cfg["api_key"],
        model_id,
        task.prompt,
        max_tokens=_cap(task, args),
        temp=args.temp,
        reasoning_effort=args.reasoning_effort,
        seed=seed,
        top_p=getattr(args, "top_p", None),
        top_k=getattr(args, "top_k", None),
        min_p=getattr(args, "min_p", None),
        presence_penalty=getattr(args, "presence_penalty", None),
    )
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "response.txt").write_text(r["content"], encoding="utf-8")
    passed, total, errs = bt.run_unittest_code(r["code"], task.tests, ws, task.total)
    return {
        "passed": passed,
        "total": total,
        "decode_tps": r["tps"],
        "prompt_tps": r.get("prompt_tps"),
        "wall_s": r["wall_s"],
        "tokens": r["tokens"],
        "finish_reason": r.get("finish_reason"),
        "truncated": bool(r.get("truncated")),
        "reasoning_chars": r["reasoning_chars"],
        "outcome": "ok" if passed == total else ("truncated" if r.get("truncated") else "tests_failed"),
        "errors": errs[:6],
    }


def _run_agent_sample(task: suite.Task, ws: Path, model_id: str, run_local_path: Path, args) -> dict:
    res = bt.eval_task3(
        model_id,
        ws,
        run_local_path,
        max_tokens=_cap(task, args),
        reasoning_effort=args.reasoning_effort,
        seed=getattr(args, "seed", None),
        top_p=getattr(args, "top_p", None),
        top_k=getattr(args, "top_k", None),
        min_p=getattr(args, "min_p", None),
    )
    return {
        "passed": res["passed"],
        "total": res["total"],
        "decode_tps": res.get("tps"),
        "prompt_tps": res.get("prompt_tps"),
        "wall_s": res["wall_s"],
        "tokens": res.get("tokens"),
        "finish_reason": res.get("finish_reason"),
        "truncated": bool(res.get("truncated")),
        "outcome": res["outcome"],
        "turns": res["turns"],
        "tool_calls": res["tool_calls"],
        "errors": res["errors"][:6],
    }


def _run_exec_plan_sample(task: suite.Task, ws: Path, model_id: str, run_local_path: Path, args) -> dict:
    res = rw.eval_exec_plan(
        model_id, ws, run_local_path, task.variant,
        max_tokens=_cap(task, args), temp=args.temp, reasoning_effort=args.reasoning_effort,
        seed=getattr(args, "seed", None), top_p=getattr(args, "top_p", None),
        top_k=getattr(args, "top_k", None), min_p=getattr(args, "min_p", None),
    )
    return {
        "passed": res["passed"], "total": res["total"], "decode_tps": res.get("tps"),
        "prompt_tps": res.get("prompt_tps"), "wall_s": res["wall_s"], "tokens": res.get("tokens"),
        "finish_reason": res.get("finish_reason"), "truncated": bool(res.get("truncated")),
        "outcome": res["outcome"], "turns": res["turns"], "tool_calls": res["tool_calls"],
        "errors": res["errors"][:6],
    }


def _run_make_plan_sample(task: suite.Task, idx: int, seed: int, cfg: dict, model_id: str, ws: Path, args) -> dict:
    r = uc.chat_complete(
        cfg["base_url"], cfg["api_key"], model_id, task.prompt,
        max_tokens=_cap(task, args), temp=args.temp, reasoning_effort=args.reasoning_effort, seed=seed,
        top_p=getattr(args, "top_p", None), top_k=getattr(args, "top_k", None),
        min_p=getattr(args, "min_p", None), presence_penalty=getattr(args, "presence_penalty", None),
    )
    plan = rw.strip_fence(r["content"])
    rw.setup_repo(ws)  # the plan is saved next to the repo it was written for
    (ws / "PLAN.md").write_text(plan, encoding="utf-8")
    (ws / "response.txt").write_text(r["content"], encoding="utf-8")
    passed, errs = rw.check_plan(plan)
    return {
        "passed": passed, "total": task.total, "decode_tps": r["tps"], "prompt_tps": r.get("prompt_tps"),
        "wall_s": r["wall_s"], "tokens": r["tokens"], "finish_reason": r.get("finish_reason"),
        "truncated": bool(r.get("truncated")), "reasoning_chars": r["reasoning_chars"],
        "outcome": "ok" if passed == task.total else ("truncated" if r.get("truncated") else "tests_failed"),
        "errors": errs[:6], "plan_path": str(ws / "PLAN.md"),
    }


def _infra_error_sample(task: suite.Task, exc: Exception, wall_s: float) -> dict:
    return {
        "passed": 0,
        "total": task.total,
        "decode_tps": None,
        "prompt_tps": None,
        "wall_s": round(wall_s, 2),
        "tokens": None,
        "finish_reason": None,
        "truncated": False,
        "reasoning_chars": 0,
        "outcome": "infra_error",
        "error": str(exc).splitlines()[0][:300],
        "errors": [str(exc).splitlines()[0][:300]],
    }



def cmd_run(args: argparse.Namespace, cfg: dict) -> int:
    if cfg.get("backend") == "openai" and (getattr(args, "tune_file", None) or getattr(args, "preset", None)):
        print(
            "[error] openai backend is unmanaged: --tune-file and --preset cannot load models. "
            "Load the model in the external server and run without them.",
            file=sys.stderr,
        )
        return 2
    run_local_path = Path(args.run_local)
    tune_config = None
    if getattr(args, "tune_file", None):
        tune_path = Path(args.tune_file)
        tune_data = json.loads(tune_path.read_text(encoding="utf-8"))
        best_payload = tune_data.get("best_payload")
        if not best_payload:
            raise RuntimeError(f"Tune file {tune_path} has no best_payload.")
        uc.load_model(cfg["base_url"], cfg["api_key"], best_payload)
        tune_config = tune_data.get("best")
    elif args.preset:
        subprocess.run(
            [sys.executable, str(run_local_path), "--preset", args.preset, "--load-only", "--force-reload"],
            check=True,
        )

    meta = uc.extract_status_meta(uc.get_status(cfg["base_url"], cfg["api_key"]))
    model_id = meta.get("model_id")
    if not model_id:
        raise RuntimeError("No model loaded. Pass --tune-file, --preset, or load a model first.")

    role = int(getattr(args, "role", 1) or 1)
    names = (
        [x.strip() for x in args.tasks.split(",") if x.strip()]
        if args.tasks
        else [t.name for t in suite.tasks_for_role(role)]
    )
    unknown = [n for n in names if n not in suite.TASK_BY_NAME]
    if unknown:
        raise SystemExit(f"Unknown task(s): {unknown}. Available: {[t.name for t in suite.TASKS]}")
    selected = [suite.TASK_BY_NAME[n] for n in names]

    ws_root = get_root_dir() / "runs" / args.tag
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    out_file = results_dir / f"{args.tag}.jsonl"

    budget_s = args.budget_min * 60.0
    counts = {t.name: 0 for t in selected}
    durs: dict[str, list[float]] = {t.name: [] for t in selected}
    t_start = time.time()

    meta_rec = {
        "type": "meta",
        "tag": args.tag,
        "suite_version": suite.SUITE_VERSION,
        "backend": cfg.get("backend") or "unsloth",
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "model_id": model_id,
        "model_meta": meta,
        "tune_config": tune_config,
        "seed": args.seed,
        "temp": args.temp,
        "reasoning_effort": args.reasoning_effort,
        "max_tokens_override": getattr(args, "max_tokens", None),
        "budget_min": None if args.repeats else args.budget_min,
        "repeats": args.repeats,
        "role": role,
    }
    early_enabled = not getattr(args, "no_early_stop", False)
    all_samples: list[dict] = []
    early: dict | None = None
    with out_file.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(meta_rec) + "\n")
        fh.flush()
        n_done = 0
        while True:
            nxt = min(selected, key=lambda t: (counts[t.name], selected.index(t)))
            elapsed = time.time() - t_start
            if args.repeats:
                if counts[nxt.name] >= args.repeats:
                    break
            elif counts[nxt.name] >= 1:  # every task is covered at least once; now budget-limited
                known = durs[nxt.name]
                est = (sum(known) / len(known)) if known else 60.0
                if elapsed + est > budget_s:
                    break
                if args.max_samples and n_done >= args.max_samples:
                    break

            idx = counts[nxt.name]
            seed = args.seed + idx
            ws = ws_root / nxt.name / f"s{idx}"
            t0 = time.time()
            try:
                if nxt.kind == "agent":
                    res = _run_agent_sample(nxt, ws, model_id, run_local_path, args)
                elif nxt.kind == "plan_exec":
                    res = _run_exec_plan_sample(nxt, ws, model_id, run_local_path, args)
                elif nxt.kind == "plan_make":
                    res = _run_make_plan_sample(nxt, idx, seed, cfg, model_id, ws, args)
                else:
                    res = bench_attr("_run_code_sample", _run_code_sample)(nxt, idx, seed, cfg, model_id, ws, args)
            except Exception as exc:
                # A transient HTTP/server failure must not kill the whole benchmark run.
                res = _infra_error_sample(nxt, exc, time.time() - t0)
                print(f"[infra_error] {nxt.name} s{idx}: {res['error']}", flush=True)
            took = time.time() - t0
            durs[nxt.name].append(took)
            counts[nxt.name] += 1
            n_done += 1
            rec = {"type": "sample", "task": nxt.name, "idx": idx, "seed": seed, **res}
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            all_samples.append(rec)
            if early_enabled:
                early = early_stop_check(
                    all_samples, len(selected),
                    min_samples=getattr(args, "min_samples", 8), stop_below=getattr(args, "stop_below", 0.5),
                )
            left = max(0.0, budget_s - (time.time() - t_start))
            print(
                f"[{n_done} | {time.time() - t_start:5.0f}s used, {left:4.0f}s left] "
                f"{nxt.name} s{idx} seed={seed}: {res['passed']}/{res['total']} "
                f"{res['outcome']} ({_fmt_num(res['decode_tps'])} tok/s, {took:.0f}s)",
                flush=True,
            )
            if early:
                fh.write(json.dumps({"type": "early_stop", **early}) + "\n")
                fh.flush()
                print(f"[early_stop] {early['reason']} (n={early['n']}, score={early['score']:.2f})", flush=True)
                break

    _, samples = load_result(out_file)
    summ = stats.summarize(filter_samples(samples, args.exclude_truncated, args.exclude_infra))
    print(
        f"SAVED {out_file} | n={summ['n']} score={summ['score'] * 100:.1f}% "
        f"[{summ['ci_lo'] * 100:.1f}, {summ['ci_hi'] * 100:.1f}] "
        f"pass@1={summ.get('pass@1', summ['score']) * 100:.0f}% "
        f"solved={summ['solved'] * 100:.0f}% "
        f"trunc={summ['trunc'] * 100:.0f}% decode={_fmt_num(summ['decode_tps'])} tok/s "
        f"in {time.time() - t_start:.0f}s",
        flush=True,
    )
    if getattr(args, "auto_review", False) and any(
        s.get("plan_path") and Path(s["plan_path"]).is_file() for s in samples
    ):
        judge_cfg = judge.resolve_judge_config(
            cfg, mode=getattr(args, "judge_mode", None),
            base_url=getattr(args, "judge_url", None), model=getattr(args, "judge_model", None),
        )
        if judge_cfg is None:
            print("[auto-review] skipped: judge not configured", flush=True)
        else:
            reviews_dir = Path(args.results_dir).parent / "reviews"
            try:
                eff_judge_cfg = _resolve_review_judge_cfg(
                    cfg,
                    judge_cfg,
                    backend_override=getattr(args, "backend", None),
                    explicit_mode=getattr(args, "judge_mode", None),
                )
                out = review_tag(args.tag, Path(args.results_dir), reviews_dir, eff_judge_cfg)
                _print_review(out, reviews_dir)
            except Exception as exc:
                print(f"[auto-review] failed: {type(exc).__name__}: {exc}", flush=True)
    return 0

