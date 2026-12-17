"""CLI handlers for `probe`, `sweep`, and `tune`."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from llm_bench import backends, judge, roster
from llm_bench._compat import bench_attr
from llm_bench.backends import unsloth as uc
from llm_bench.config import _fmt_num
from llm_bench.tuner.engine import _cmd_tune_impl
from llm_bench.tuner.offload import _refuse_unmanaged
from llm_bench.tuner.payload import build_load_payload
from llm_bench.tuner.probe import _run_probe, _safe_error

def cmd_probe(args: argparse.Namespace, cfg: dict) -> int:
    if args.model:
        if (rc := _refuse_unmanaged(cfg, "probe")) is not None:
            return rc
        payload = build_load_payload(
            args.model,
            args.quant,
            ctx=args.ctx,
            kv=args.kv,
            gpu_layers=args.gpu_layers,
            n_cpu_moe=args.n_cpu_moe or 0,
            spec=args.spec,
            draft_n=getattr(args, "draft_n", 3),
            load_mode="mmap",
            threads=args.threads,
            threads_batch=args.threads_batch,
            yarn_orig_ctx=args.yarn_orig_ctx,
            moe_cache_mib=getattr(args, "moe_cache_mib", None),
            moe_cache_cpu_share=getattr(args, "moe_cache_cpu_share", None),
            strata_profile=getattr(args, "strata_profile", None),
        )
        uc.load_model(cfg["base_url"], cfg["api_key"], payload)

    meta = uc.extract_status_meta(uc.get_status(cfg["base_url"], cfg["api_key"]))
    model_id = meta.get("model_id")
    if not model_id:
        raise RuntimeError("No active model loaded.")

    res, meta = _run_probe(
        cfg, model_id, args.max_tokens, args.temp, args.reasoning_effort,
        top_p=args.top_p, top_k=args.top_k, min_p=args.min_p,
        presence_penalty=args.presence_penalty,
    )
    out = {
        "model_id": model_id,
        "gguf_variant": meta.get("gguf_variant"),
        "tps": res["tps"],
        "prompt_tps": res.get("prompt_tps"),
        "tokens": res["tokens"],
        "finish_reason": res.get("finish_reason"),
        "truncated": bool(res.get("truncated")),
        "wall_s": res["wall_s"],
        "resident_mib": meta.get("resident_mib"),
        "gpu_weights_mib": meta.get("gpu_weights_mib"),
        "host_weights_mib": meta.get("host_weights_mib"),
        "speculative_type": meta.get("speculative_type"),
    }
    print(json.dumps(out, indent=2))
    return 0


def cmd_sweep(args: argparse.Namespace, cfg: dict) -> int:
    if (rc := _refuse_unmanaged(cfg, "sweep")) is not None:
        return rc
    try:
        n_cpu_values = [int(x.strip()) for x in args.n_cpu_moe.split(",") if x.strip()]
    except ValueError:
        print("[error] --n-cpu-moe must be a comma-separated list of integers")
        return 2
    spec_values = [x.strip() for x in args.spec.split(",") if x.strip()]
    if not n_cpu_values:
        print("[error] --n-cpu-moe must contain at least one value")
        return 2
    if not spec_values:
        print("[error] --spec must contain at least one mode")
        return 2

    rows: list[dict] = []
    for spec in spec_values:
        for n_cpu in n_cpu_values:
            payload = build_load_payload(
                args.model,
                args.quant,
                ctx=args.ctx,
                kv=args.kv,
                gpu_layers=args.gpu_layers,
                n_cpu_moe=n_cpu,
                spec=spec,
                draft_n=getattr(args, "draft_n", 3),
                load_mode="mmap",
                threads=args.threads,
                threads_batch=args.threads_batch,
                yarn_orig_ctx=args.yarn_orig_ctx,
                moe_cache_mib=getattr(args, "moe_cache_mib", None),
                moe_cache_cpu_share=getattr(args, "moe_cache_cpu_share", None),
                strata_profile=getattr(args, "strata_profile", None),
            )
            base_row = {"n_cpu_moe": n_cpu, "spec": spec}
            try:
                status = uc.load_model(cfg["base_url"], cfg["api_key"], payload)
                meta = uc.extract_status_meta(status)
                model_id = meta.get("model_id") or args.model
                res, meta = _run_probe(
                    cfg, model_id, args.max_tokens, args.temp, args.reasoning_effort,
                    top_p=args.top_p, top_k=args.top_k, min_p=args.min_p,
                    presence_penalty=args.presence_penalty,
                )
            except Exception as exc:
                rows.append({
                    **base_row,
                    "resident_mib": None,
                    "gpu_weights_mib": None,
                    "host_weights_mib": None,
                    "tps": None,
                    "prompt_tps": None,
                    "tokens": None,
                    "wall_s": None,
                    "status": "error",
                    "error": _safe_error(exc),
                })
                continue
            rows.append(
                {
                    **base_row,
                    "resident_mib": meta.get("resident_mib"),
                    "gpu_weights_mib": meta.get("gpu_weights_mib"),
                    "host_weights_mib": meta.get("host_weights_mib"),
                    "tps": res["tps"],
                    "prompt_tps": res.get("prompt_tps"),
                    "tokens": res["tokens"],
                    "wall_s": res["wall_s"],
                    "status": "ok",
                }
            )

    print("| n_cpu_moe | spec | resident_mib | gpu_mib | host_mib | tok/s | wall_s | status |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        tps = f"{r['tps']:.1f}" if isinstance(r.get("tps"), (int, float)) else "-"
        wall = f"{r['wall_s']:.2f}" if isinstance(r.get("wall_s"), (int, float)) else "-"
        status = r.get("status") or "ok"
        if r.get("error"):
            status = f"{status}: {r['error']}"
        print(
            f"| {r['n_cpu_moe']} | {r['spec']} | {_fmt_num(r['resident_mib'])} | "
            f"{_fmt_num(r['gpu_weights_mib'])} | {_fmt_num(r['host_weights_mib'])} | "
            f"{tps} | {wall} | {status} |"
        )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


def cmd_tune(args: argparse.Namespace, cfg: dict) -> int:
    """Phase 1 tune. Guarantees any managed judge llama-server is stopped on return."""
    try:
        return bench_attr("_cmd_tune_impl", _cmd_tune_impl)(args, cfg)
    finally:
        judge.stop_managed_judge()

