"""CLI for local LLM benchmarks: time-budgeted, seeded, repeated runs with confidence intervals."""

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

import backends
import roster
import stats
import suite
import realworld as rw
import tasks as bt
import unsloth_client as uc

ROOT_DIR = Path(__file__).resolve().parent
PROBE_PROMPT = (
    "Write a Python 3 function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
    "that sorts and merges overlapping or adjacent closed intervals, plus 4 concise assertions."
)


def _fmt_num(val, suffix: str = "") -> str:
    if val is None:
        return "-"
    return f"{val}{suffix}"


def _atomic_write_json(path: Path, data: dict) -> None:
    """Write JSON to a sibling temp file, then atomically replace the target."""
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _collect_env_fingerprint(cfg: dict, meta: dict | None = None) -> dict:
    """Snapshot the machine/backend so tune results are comparable across setups."""
    gpu_name = None
    driver_version = None
    candidates = ["nvidia-smi"]
    if sys.platform == "win32":
        candidates.extend([
            r"C:\Windows\System32\nvidia-smi.exe",
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
        ])
    for exe in candidates:
        if Path(exe).is_absolute() and not Path(exe).exists():
            continue
        try:
            out = subprocess.check_output(
                [exe, "--query-gpu=name,driver_version", "--format=csv,noheader"],
                text=True,
                timeout=5,
                stderr=subprocess.DEVNULL,
            ).strip().splitlines()
        except Exception:
            continue
        if out:
            parts = [p.strip() for p in out[0].split(",")]
            if len(parts) >= 2 and parts[0] and parts[1]:
                gpu_name, driver_version = parts[0], parts[1]
                break
    return {
        "cpu_count": os.cpu_count(),
        "backend": cfg.get("backend"),
        "gpu_name": gpu_name,
        "driver_version": driver_version,
        "backend_version": (meta or {}).get("backend_version"),
    }


# ------------------------------------------------------------------ result files
def load_result(path: Path) -> tuple[dict, list[dict]]:
    """Read a `<tag>.jsonl` file -> (meta, samples)."""
    meta: dict = {}
    early: dict | None = None
    samples: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("type") == "meta":
            meta = rec
        elif rec.get("type") == "early_stop":
            early = rec
        elif rec.get("type") == "sample":
            samples.append(rec)
    if early:
        meta = {**meta, "early_stop": early}
    return meta, samples


def wilson_upper(p: float, n: int, z: float = 1.96) -> float:
    """Upper bound of the Wilson score interval for a proportion `p` over `n` trials."""
    if n <= 0:
        return 1.0
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return min(1.0, (centre + margin) / denom)


def early_stop_check(
    samples: list[dict], n_tasks: int, min_samples: int = 8, stop_below: float = 0.5
) -> dict | None:
    """Stop when the model is clearly failing: >= min_samples real samples, every task tried once,
    and the upper Wilson bound of the macro score is still below `stop_below`. Infra errors are ignored."""
    real = [s for s in samples if s.get("outcome") not in ("infra_timeout", "infra_error")]
    if len(real) < min_samples or len({s["task"] for s in real}) < n_tasks:
        return None
    score = stats.summarize(real)["score"]
    if wilson_upper(score, len(real)) < stop_below:
        return {"reason": f"upper bound < {stop_below:.2f}", "n": len(real), "score": round(score, 4)}
    return None


def load_reviews(reviews_dir: Path) -> dict[str, float]:
    """`reviews/<tag>.json` -> {tag: mean plan quality (0-5)}."""
    out: dict[str, float] = {}
    if reviews_dir.exists():
        for p in reviews_dir.glob("*.json"):
            try:
                q = json.loads(p.read_text(encoding="utf-8")).get("plan_quality")
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(q, (int, float)):
                out[p.stem] = float(q)
    return out


def filter_samples(samples: list[dict], exclude_truncated: bool = False, exclude_infra: bool = False) -> list[dict]:
    out = samples
    if exclude_truncated:
        out = [s for s in out if not s.get("truncated")]
    if exclude_infra:
        out = [s for s in out if s.get("outcome") not in ("infra_timeout", "infra_error")]
    return out


def format_leaderboard(
    results_dir: Path,
    sort_by: str = "score",
    exclude_truncated: bool = False,
    exclude_infra: bool = False,
    reviews_dir: Path | None = None,
) -> str:
    """Render one Markdown table per role from `results/*.jsonl` (current suite version only)."""
    if not results_dir.exists():
        return f"No results directory found at `{results_dir}`."
    reviews = load_reviews(reviews_dir if reviews_dir is not None else results_dir.parent / "reviews")

    rows: list[tuple[dict, dict, dict]] = []
    skipped: list[str] = []
    for path in sorted(results_dir.glob("*.jsonl")):
        meta, samples = load_result(path)
        if not samples:
            continue
        if meta.get("suite_version") != suite.SUITE_VERSION:
            skipped.append(path.stem)
            continue
        summ = stats.summarize(filter_samples(samples, exclude_truncated, exclude_infra))
        if summ.get("n"):
            rows.append((meta, summ, {"tag": path.stem}))

    if not rows:
        return f"No benchmark results (suite v{suite.SUITE_VERSION}) found in `{results_dir}`."

    def _key(r):
        _, s, _ = r
        if sort_by == "speed":
            return (-(s["decode_tps"] or 0.0), -s["score"])
        if sort_by == "wall":
            return (s["wall_s"], -s["score"])
        return (-s["score"], -(s["decode_tps"] or 0.0))

    header = (
        "| Tag | Model / Quant | Score (mean, 95% CI) | Pass@1 | Solved% | Trunc% | n | "
        "Decode tok/s (med) | Prompt tok/s (med) | Est turn (s) | Med Reasoning Chars | Wall (s) | "
        "VRAM (MiB) | Plan quality (0-5) |"
    )
    out: list[str] = []
    for role in (1, 2):
        role_rows = sorted((r for r in rows if int(r[0].get("role") or 1) == role), key=_key)
        if not role_rows:
            continue
        out += [
            f"### Role {role}: " + ("general / coding fallback" if role == 1 else "fast plan executor"),
            "",
            header,
            "| " + " | ".join(["---"] * 14) + " |",
        ]
        for meta, s, ident in role_rows:
            m = meta.get("model_meta") or {}
            model_id = str(meta.get("model_id") or m.get("model_id") or "-")
            quant = m.get("gguf_variant")
            label = f"{model_id} ({quant})" if quant else model_id
            tag = ident["tag"]
            es = meta.get("early_stop")
            turn = estimated_turn_s(s["decode_tps"], s["prompt_tps"])
            turn = round(turn, 1) if turn is not None else None
            pq = reviews.get(tag)
            out.append(
                f"| {tag}{' (stopped early)' if es else ''} | {label} | {s['score'] * 100:.1f}% "
                f"[{s['ci_lo'] * 100:.1f}, {s['ci_hi'] * 100:.1f}] | {s.get('pass@1', s['score']) * 100:.0f}% | "
                f"{s['solved'] * 100:.0f}% | {s['trunc'] * 100:.0f}% | {s['n']} | "
                f"{_fmt_num(s['decode_tps'])} | {_fmt_num(s['prompt_tps'])} | {_fmt_num(turn)} | "
                f"{_fmt_num(s.get('reasoning_chars'))} | {s['wall_s']:.0f} | {_fmt_num(m.get('resident_mib'))} | "
                f"{_fmt_num(round(pq, 1) if pq is not None else None)} |"
            )
        out.append("")
    if skipped:
        out.append(f"_Skipped (different suite version): {', '.join(skipped)}_")
    return "\n".join(out).rstrip()


def build_load_payload(
    model: str,
    quant: str,
    *,
    ctx: int = 32768,
    kv: str = "q4_0",
    gpu_layers: int = 99,
    n_cpu_moe: int = 0,
    spec: str | None = "none",
    draft_n: int | None = 3,
    load_mode: str = "mmap",
    threads: int | None = 12,
    threads_batch: int | None = None,
    yarn_orig_ctx: int | None = None,
) -> dict:
    """Build a normalized `/api/inference/load` payload.

    YaRN rope-scaling flags are only injected when the caller explicitly passes
    `yarn_orig_ctx` *and* the target context actually exceeds it.  Blindly forcing
    YaRN at every context size changes model behaviour and wastes prefill time.
    """
    spec_val = spec if spec is not None else "none"
    payload: dict = {
        "model_path": model,
        "gguf_variant": quant,
        "max_seq_length": ctx,
        "cache_type_kv": kv,
        "gpu_memory_mode": "manual",
        "gpu_layers": gpu_layers,
        "n_cpu_moe": n_cpu_moe,
        "disable_vision": True,
        "speculative_type": spec_val,
        "n_parallel": 1,
        "load_mode": load_mode,
    }
    if spec_val and "mtp" in spec_val and draft_n is not None:
        payload["spec_draft_n_max"] = draft_n

    extra: list[str] = []
    if yarn_orig_ctx is not None and ctx > yarn_orig_ctx:
        extra.extend(["--rope-scaling", "yarn", "--yarn-orig-ctx", str(yarn_orig_ctx)])
    if threads is not None:
        extra.extend(["-t", str(threads)])
    if threads_batch is not None:
        extra.extend(["-tb", str(threads_batch)])
    if extra:
        payload["llama_extra_args"] = extra
    return {k: v for k, v in payload.items() if v is not None}


def build_mid_context_prompt(target_tokens: int = 4096) -> str:
    """Deterministic synthetic Python context (~4k tokens) for mid-context prefill probes."""
    header = (
        "Below is a large existing Python module. Read it carefully, then write a short "
        "function `summarize_records(records)` that returns a dict of counts by key.\n\n"
    )
    body: list[str] = []
    i = 0
    # Roughly 4 characters per token; emit whole deterministic functions until the budget is met.
    target_chars = target_tokens * 4
    length = len(header)
    while length < target_chars:
        chunk = (
            f"def handler_{i:04d}(payload, *, strict=False):\n"
            f"    \"\"\"Validate payload batch {i:04d} and return normalized rows.\"\"\"\n"
            f"    rows = []\n"
            f"    for index, item in enumerate(payload):\n"
            f"        if strict and item.get('kind') not in ('add', 'remove', 'update'):\n"
            f"            raise ValueError(f'invalid kind at {{index}}')\n"
            f"        rows.append((index, item.get('id', {i}), item.get('kind', 'add')))\n"
            f"    return rows\n\n"
        )
        body.append(chunk)
        length += len(chunk)
        i += 1
    return header + "".join(body) + "\nWrite the requested solution only."


MID_CONTEXT_PROMPT = build_mid_context_prompt()


def row_over_vram(row: dict) -> bool:
    """True when a load failed (or OOMed) because the candidate did not fit."""
    if row.get("status") == "over_vram":
        return True
    err = str(row.get("error") or "").lower()
    return row.get("status") == "load_error" and any(
        token in err for token in ("out of memory", "oom", "vram", "allocation")
    )


def find_min_fitting_offload(
    eval_load_only, lo: int, hi: int, axis: str, *, check_full: bool = True
) -> int | None:
    """Find the exact offload boundary via load-only VRAM checks.

    `eval_load_only(value)` must return a row dict with `status` in {"ok", "over_vram",
    "load_error"}. For `axis == "moe"` the value is `n_cpu_moe` (higher fits sooner) and
    the minimum feasible value is returned. For `axis == "layers"` the value is
    `gpu_layers` (lower fits sooner) and the highest feasible value is returned.
    Full GPU is checked first and returned immediately when it fits (unless
    `check_full` is False, as when a full-GPU load succeeds but generation OOMs).
    Transient non-VRAM load errors are retried once with a cache bypass before the
    search gives up.
    """
    full = 0 if axis == "moe" else 99

    def _fits(val: int) -> bool:
        row = eval_load_only(val)
        if row.get("status") != "ok" and not row_over_vram(row):
            row = eval_load_only(val, bypass_cache=True)
            if row.get("status") != "ok" and not row_over_vram(row):
                raise RuntimeError(
                    f"Non-VRAM load_error at {axis}={val}: {row.get('error')}"
                )
        return row.get("status") == "ok"

    if check_full and _fits(full):
        return full

    best: int | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        if _fits(mid):
            best = mid
            if axis == "moe":
                hi = mid - 1
            else:
                lo = mid + 1
        elif axis == "moe":
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def eval_with_backoff(eval_candidate, stage: str, cfg: dict, axis: str, max_steps: int = 6) -> dict:
    """Step the offload one unit at a time while a candidate is over VRAM."""
    cur = dict(cfg)
    row = eval_candidate(stage, cur)
    steps = 0
    while row_over_vram(row) and steps < max_steps:
        steps += 1
        if axis == "moe":
            cur["offload"] = cur.get("offload", 0) + 1
            cur["n_cpu_moe"] = cur.get("n_cpu_moe", 0) + 1
        else:
            cur["offload"] = cur.get("offload", 99) - 1
            cur["gpu_layers"] = max(0, cur.get("gpu_layers", 99) - 1)
        row = eval_candidate(stage, cur)
    return row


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


def _run_quality_probe(cfg: dict, model_id: str) -> bool:
    """Generate a tiny program and run it; True only when it executes cleanly."""
    try:
        res = uc.chat_complete(
            cfg["base_url"], cfg["api_key"], model_id, PROBE_PROMPT,
            max_tokens=512, temp=0.0, reasoning_effort=None, seed=42,
        )
    except Exception:
        return False
    code = res.get("code") or ""
    if not code.strip():
        return False
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code], timeout=10, capture_output=True
        )
    except Exception:
        return False
    return proc.returncode == 0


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
    # 1 untimed warmup call: spins up kernels / KV cache without polluting the medians.
    try:
        _run_probe(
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
        res, last_meta = _run_probe(
            cfg, model_id, max_tokens, temp, reasoning_effort, seed=seed + i,
            top_p=top_p, top_k=top_k, min_p=min_p, presence_penalty=presence_penalty,
        )
        tps_vals.append(res["tps"])
        if res.get("prompt_tps") is not None:
            ptps_vals.append(res["prompt_tps"])
        wall_vals.append(res["wall_s"])
        last_tokens = res["tokens"]

    # Mid-context coding probe: exposes prefill limits that short prompts hide.
    mid_res, mid_meta = _run_probe(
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
        long_res, long_meta = _run_probe(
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


def cmd_status(args: argparse.Namespace, cfg: dict) -> int:
    status = uc.get_status(cfg["base_url"], cfg["api_key"])
    meta = uc.extract_status_meta(status)
    print(json.dumps(meta, indent=2))
    return 0


def cmd_probe(args: argparse.Namespace, cfg: dict) -> int:
    if args.model:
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


def _refuse_unmanaged(cfg: dict, cmd: str) -> int | None:
    """The openai backend cannot load models, so Phase 1 (tune/sweep) is refused up front."""
    if cfg.get("backend") == "openai":
        print("openai backend is unmanaged; skip Phase 1 and run bench.py --backend openai run --tag <tag> directly")
        return 2
    return None


def cmd_sweep(args: argparse.Namespace, cfg: dict) -> int:
    if (rc := _refuse_unmanaged(cfg, "sweep")) is not None:
        return rc
    n_cpu_values = [int(x.strip()) for x in args.n_cpu_moe.split(",") if x.strip()]
    spec_values = [x.strip() for x in args.spec.split(",") if x.strip()]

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
            )
            status = uc.load_model(cfg["base_url"], cfg["api_key"], payload)
            meta = uc.extract_status_meta(status)
            model_id = meta.get("model_id") or args.model
            res, meta = _run_probe(
                cfg, model_id, args.max_tokens, args.temp, args.reasoning_effort,
                top_p=args.top_p, top_k=args.top_k, min_p=args.min_p,
                presence_penalty=args.presence_penalty,
            )
            rows.append(
                {
                    "n_cpu_moe": n_cpu,
                    "spec": spec,
                    "resident_mib": meta.get("resident_mib"),
                    "gpu_weights_mib": meta.get("gpu_weights_mib"),
                    "host_weights_mib": meta.get("host_weights_mib"),
                    "tps": res["tps"],
                    "prompt_tps": res.get("prompt_tps"),
                    "tokens": res["tokens"],
                    "wall_s": res["wall_s"],
                }
            )

    print("| n_cpu_moe | spec | resident_mib | gpu_mib | host_mib | tok/s | wall_s |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        print(
            f"| {r['n_cpu_moe']} | {r['spec']} | {_fmt_num(r['resident_mib'])} | "
            f"{_fmt_num(r['gpu_weights_mib'])} | {_fmt_num(r['host_weights_mib'])} | "
            f"{r['tps']:.1f} | {r['wall_s']:.2f} |"
        )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


def cmd_tune(args: argparse.Namespace, cfg: dict) -> int:
    """Phase 1: granular coupled search for the fastest load config under the VRAM cap."""
    if (rc := _refuse_unmanaged(cfg, "tune")) is not None:
        return rc
    axis = args.offload_axis
    offload_grid = (
        [int(x.strip()) for x in args.offload_grid.split(",") if x.strip()]
        if args.offload_grid
        else None
    )
    max_offload_arg = getattr(args, "max_offload", None)
    max_layers = (
        max(offload_grid)
        if offload_grid
        else (max_offload_arg if max_offload_arg is not None else (64 if axis == "moe" else 99))
    )
    if max_offload_arg is not None and not offload_grid:
        max_layers = max(max_layers, max_offload_arg)
    kv_levels = [x.strip() for x in args.kv_levels.split(",") if x.strip()]
    if not getattr(args, "allow_q4_kv", False):
        kv_levels = [k for k in kv_levels if k != "q4_0"]
    if not kv_levels:
        kv_levels = ["q8_0"]
    spec_modes = [x.strip() for x in args.spec_modes.split(",") if x.strip()]
    if cfg.get("backend") == "llamacpp":
        kept = [m for m in spec_modes if "mtp" not in m]
        if len(kept) != len(spec_modes):
            print("[tune] llama.cpp backend: dropping MTP speculative modes (Unsloth-only)", flush=True)
        spec_modes = kept or ["none"]
    draft_n_list = [int(x.strip()) for x in args.draft_n.split(",") if x.strip()]
    load_modes = [x.strip() for x in args.load_modes.split(",") if x.strip()]
    threads_arg = getattr(args, "threads", None)
    threads_list = [int(x.strip()) for x in threads_arg.split(",") if x.strip()] if threads_arg else []
    threads_batch = getattr(args, "threads_batch", None)
    cpu_cnt = os.cpu_count() or 8
    max_t = max(2, min(16, cpu_cnt - 2))
    default_thread_sweep = sorted({max(2, int(round(max_t * f))) for f in (0.5, 0.75, 1.0)})

    rows: list[dict] = []
    seen: dict[tuple, dict] = {}
    q8_quality_ok: bool | None = None

    probe_sig = {
        "ctx": args.ctx,
        "probes": args.probes,
        "max_tokens": args.max_tokens,
        "temp": args.temp,
        "seed": args.seed,
        "objective_prefill_tok": args.objective_prefill_tok,
        "objective_decode_tok": args.objective_decode_tok,
        "long_prefill_probe": args.long_prefill_probe,
        "vram_cap_mib": args.vram_cap_mib,
    }

    def make_cfg(
        offload_val: int,
        kv: str,
        spec: str,
        draft_n: int | None,
        load_mode: str,
        threads: int,
    ) -> dict:
        n_cpu_moe = offload_val if axis == "moe" else 0
        gpu_layers = 99 if axis == "moe" else offload_val
        eff_draft = draft_n if (spec and "mtp" in spec) else None
        return {
            "offload": offload_val,
            "n_cpu_moe": n_cpu_moe,
            "gpu_layers": gpu_layers,
            "kv": kv,
            "spec": spec,
            "draft_n": eff_draft,
            "load_mode": load_mode,
            "threads": threads,
            "threads_batch": threads_batch,
        }

    def _payload_for(c: dict) -> dict:
        return build_load_payload(
            args.model,
            args.quant,
            ctx=args.ctx,
            kv=c["kv"],
            gpu_layers=c["gpu_layers"],
            n_cpu_moe=c["n_cpu_moe"],
            spec=c["spec"],
            draft_n=c["draft_n"],
            load_mode=c["load_mode"],
            threads=c["threads"],
            threads_batch=c.get("threads_batch"),
            yarn_orig_ctx=getattr(args, "yarn_orig_ctx", None),
        )

    def _key(c: dict) -> tuple:
        return (
            c["n_cpu_moe"], c["gpu_layers"], c["kv"], c["spec"], c["draft_n"],
            c["load_mode"], c["threads"], c.get("threads_batch"),
        )

    def _load_key(c: dict) -> tuple:
        # Load-only checks live in their own cache namespace: a cached load-only
        # row has no timings and must never be returned as a timed candidate.
        return ("load",) + _key(c)

    def _label(stage: str, c: dict) -> str:
        return (
            f"[{stage}] kv={c['kv']} spec={c['spec']} draft_n={c['draft_n']} "
            f"moe={c['n_cpu_moe']} gl={c['gpu_layers']} load={c['load_mode']} "
            f"t={c['threads']}/tb={c.get('threads_batch')}"
        )

    def eval_load_only(stage: str, c: dict, *, bypass_cache: bool = False) -> dict:
        """Load a candidate and inspect VRAM only (no generation). Always returns a row."""
        key = _load_key(c)
        if key in seen and not bypass_cache:
            return seen[key]
        base_row = {"stage": stage, **c}
        try:
            st = uc.load_model(cfg["base_url"], cfg["api_key"], _payload_for(c))
            meta = uc.extract_status_meta(st)
            if meta.get("resident_mib") is None:
                meta = uc.extract_status_meta(uc.get_status(cfg["base_url"], cfg["api_key"]))
        except Exception as exc:
            err = str(exc).splitlines()[0][:200]
            row = {
                **base_row, "resident_mib": None, "decode_tps": None, "prompt_tps": None,
                "wall_s": None, "turn_s": None, "status": "load_error", "error": err,
            }
            rows.append(row)
            seen[key] = row
            _save_checkpoint()
            print(f"{_label(stage, c)} | load_error: {err}", flush=True)
            return row

        res_mib = meta.get("resident_mib")
        effective_cap = args.vram_cap_mib
        if res_mib is not None and res_mib > effective_cap:
            row = {
                **base_row, "resident_mib": res_mib, "decode_tps": None, "prompt_tps": None,
                "wall_s": None, "turn_s": None, "status": "over_vram",
            }
            rows.append(row)
            seen[key] = row
            _save_checkpoint()
            print(
                f"{_label(stage, c)} | resident={res_mib} > {args.vram_cap_mib} MiB (over_vram)",
                flush=True,
            )
            return row

        row = {
            **base_row, "resident_mib": res_mib, "decode_tps": None, "prompt_tps": None,
            "wall_s": None, "turn_s": None, "status": "ok",
        }
        rows.append(row)
        seen[key] = row
        _save_checkpoint()
        print(f"{_label(stage, c)} | resident={_fmt_num(res_mib)} MiB (fits)", flush=True)
        return row

    def eval_candidate(stage: str, c: dict, *, probes_override: int | None = None,
                       bypass_cache: bool = False) -> dict:
        """Load + timed probes. Returns the cached row verbatim (never `None`)."""
        nonlocal q8_quality_ok
        key = _key(c)
        if key in seen and not bypass_cache:
            return seen[key]

        base_row = {"stage": stage, **c}
        try:
            st = uc.load_model(cfg["base_url"], cfg["api_key"], _payload_for(c))
            meta = uc.extract_status_meta(st)
            if meta.get("resident_mib") is None:
                meta = uc.extract_status_meta(uc.get_status(cfg["base_url"], cfg["api_key"]))
        except Exception as exc:
            err = str(exc).splitlines()[0][:200]
            row = {
                **base_row, "resident_mib": None, "decode_tps": None, "prompt_tps": None,
                "wall_s": None, "turn_s": None, "status": "load_error", "error": err,
            }
            rows.append(row)
            if not bypass_cache:
                seen[key] = row
            _save_checkpoint()
            print(f"{_label(stage, c)} | load_error: {err}", flush=True)
            return row

        load_resident_mib = meta.get("resident_mib")
        if load_resident_mib is not None and load_resident_mib > args.vram_cap_mib:
            row = {
                **base_row,
                "load_resident_mib": load_resident_mib,
                "post_probe_resident_mib": None,
                "resident_mib": load_resident_mib, "decode_tps": None, "prompt_tps": None,
                "wall_s": None, "turn_s": None, "status": "over_vram",
            }
            rows.append(row)
            if not bypass_cache:
                seen[key] = row
            _save_checkpoint()
            print(
                f"{_label(stage, c)} | resident={load_resident_mib} > {args.vram_cap_mib} MiB (over_vram)",
                flush=True,
            )
            return row

        model_id = meta.get("model_id") or args.model
        measured = _measure_probe(
            cfg, model_id,
            probes_override if probes_override is not None else args.probes,
            args.max_tokens, args.temp, args.reasoning_effort,
            args.seed, top_p=getattr(args, "top_p", None), top_k=getattr(args, "top_k", None),
            min_p=getattr(args, "min_p", None),
            presence_penalty=getattr(args, "presence_penalty", None),
            prefill_tok=args.objective_prefill_tok,
            decode_tok=args.objective_decode_tok,
            long_prefill_probe=args.long_prefill_probe,
        )
        post_probe_resident_mib = measured["meta"].get("resident_mib")
        vram_readings = [v for v in (load_resident_mib, post_probe_resident_mib) if v is not None]
        peak_resident_mib = max(vram_readings) if vram_readings else None
        row = {
            **base_row,
            "load_resident_mib": load_resident_mib,
            "post_probe_resident_mib": post_probe_resident_mib,
            "resident_mib": peak_resident_mib,
            "decode_tps": measured["decode_tps"],
            "prompt_tps": measured["prompt_tps"],
            "wall_s": measured["wall_s"],
            "turn_s": measured["turn_s"],
            "mid_prompt_tps": measured["mid_prompt_tps"],
            "status": "ok",
        }
        effective_cap = args.vram_cap_mib
        if peak_resident_mib is not None and peak_resident_mib > effective_cap:
            row["status"] = "over_vram"
            row["turn_s"] = None
            print(
                f"{_label(stage, c)} | peak resident={peak_resident_mib} > "
                f"{args.vram_cap_mib} MiB (over_vram at generation peak)",
                flush=True,
            )
        if args.quality_gate and row.get("status") == "ok":
            if c["kv"] == "q8_0" and q8_quality_ok is None:
                q8_quality_ok = _run_quality_probe(cfg, model_id)
            elif c["kv"] == "q4_0":
                q4_ok = _run_quality_probe(cfg, model_id)
                if q8_quality_ok is True and not q4_ok:
                    row["status"] = "quality_failed"
                    row["warning"] = "quality_gate_failed"
                    row["turn_s"] = None
        rows.append(row)
        if not bypass_cache:
            seen[key] = row
        _save_checkpoint()
        print(
            f"{_label(stage, c)} | resident={_fmt_num(peak_resident_mib)} MiB | "
            f"decode={row['decode_tps']} tok/s | prompt={_fmt_num(row['prompt_tps'])} tok/s | "
            f"turn={_fmt_num(row['turn_s'])} s",
            flush=True,
        )
        return row

    default_margin = 0.03 if getattr(args, "probes", 2) <= 2 else 0.02

    def _better(cand: dict, incumbent: dict | None, margin: float = default_margin) -> bool:
        if cand.get("status") != "ok" or cand.get("turn_s") is None:
            return False
        if incumbent is None or incumbent.get("turn_s") is None:
            return True
        eff_margin = margin
        if cand.get("kv") == "q4_0" and incumbent.get("kv") != "q4_0":
            eff_margin = 0.06
        elif cand.get("kv") == "f16" and incumbent.get("kv") != "f16":
            eff_margin = -0.01
        return cand["turn_s"] < incumbent["turn_s"] * (1.0 - eff_margin)

    base_kv = "q8_0"
    base_spec = "none" if "none" in spec_modes else spec_modes[0]
    base_draft = 3 if 3 in draft_n_list else draft_n_list[0]
    base_load = load_modes[0]
    base_threads = threads_list[0] if threads_list else 6

    tune_dir = Path(args.tune_dir)
    tune_dir.mkdir(parents=True, exist_ok=True)
    out_file = tune_dir / f"{args.tag}.json"
    partial_file = tune_dir / f"{args.tag}.partial.json"

    def _save_checkpoint() -> None:
        _atomic_write_json(partial_file, {
            "tag": args.tag,
            "model": args.model,
            "quant": args.quant,
            "probe_sig": probe_sig,
            "rows": rows,
        })

    if getattr(args, "resume", False):
        src = partial_file if partial_file.exists() else (out_file if out_file.exists() else None)
        if src is not None:
            try:
                data = json.loads(src.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                print(f"[resume] ignoring unreadable {src}: {exc}", flush=True)
            else:
                if data.get("probe_sig") == probe_sig:
                    restored = [r for r in data.get("rows", []) if isinstance(r, dict)]
                    rows.extend(restored)
                    for r in restored:
                        if r.get("stage") in ("offload_bs", "spec_baseline"):
                            seen[_load_key(r)] = r
                        elif r.get("stage") != "showdown":
                            seen[_key(r)] = r
                    print(f"[resume] restored {len(restored)} rows from {src}", flush=True)
                else:
                    print(f"[resume] ignoring {src}: probe signature mismatch", flush=True)

    # ---------------------------------------------------------- Stage 1: offload boundary
    def _load_at_offload(offload_val: int, bypass_cache: bool = False) -> dict:
        return eval_load_only(
            "offload_bs",
            make_cfg(offload_val, base_kv, base_spec, base_draft, base_load, base_threads),
            bypass_cache=bypass_cache,
        )

    full_offload = 0 if axis == "moe" else 99
    best: dict | None = None
    m_min: int | None = None

    def _probe_around(m_min_val: int) -> None:
        nonlocal best
        step_dir = 1 if axis == "moe" else -1
        probed: list[dict] = []
        # Always probe offsets 0, 1, 2 (or 0, -1, -2).
        # If the latest step recovered from a prefill cliff (>=1.5x prompt_tps jump),
        # extend up to 2 more steps (3, 4 / -3, -4) while prefill or turn_s keeps improving.
        for idx in range(5):
            val = m_min_val + idx * step_dir
            if val < 1:
                break
            if idx >= 3:
                if len(probed) < 2:
                    break
                prev, cur = probed[-2], probed[-1]
                p_prev, p_cur = prev.get("prompt_tps"), cur.get("prompt_tps")
                cliff = bool(p_prev and p_cur and p_cur >= p_prev * 1.5)
                improved = _better(cur, prev, margin=0.0)
                if not (cliff or (idx == 4 and improved)):
                    break
            row = eval_candidate(
                "offload", make_cfg(val, base_kv, base_spec, base_draft, base_load, base_threads)
            )
            if row.get("status") == "ok":
                if probed:
                    prev = probed[-1]
                    p_prev, p_cur = prev.get("prompt_tps"), row.get("prompt_tps")
                    r_prev, r_cur = prev.get("resident_mib"), row.get("resident_mib")
                    if (
                        p_prev and p_cur and p_cur >= p_prev * 1.5
                        and r_prev is not None and r_cur is not None and r_cur < r_prev
                    ):
                        print(
                            f"[warn] possible VRAM spill above {r_cur} MiB "
                            f"(prompt_tps jumped {p_prev} -> {p_cur}); "
                            f"consider lowering --vram-cap-mib",
                            flush=True,
                        )
                probed.append(row)
            if _better(row, best):
                best = row

    if offload_grid:
        # An explicit grid is authoritative: evaluate exactly these values, best first.
        grid_sorted = sorted(set(offload_grid), reverse=(axis == "layers"))
        for val in grid_sorted:
            row = eval_candidate(
                "offload", make_cfg(val, base_kv, base_spec, base_draft, base_load, base_threads)
            )
            if _better(row, best):
                best = row
    else:
        m_min = find_min_fitting_offload(_load_at_offload, 1, max(1, max_layers), axis)
        if m_min is not None and m_min == full_offload:
            # 100% GPU fits: skip the offload sweep entirely.
            best = eval_candidate(
                "offload",
                make_cfg(full_offload, base_kv, base_spec, base_draft, base_load, base_threads),
            )
            if best.get("status") != "ok":
                # Full-GPU load fit but generation/probe OOMed: search below full GPU.
                best = None
                m_min = find_min_fitting_offload(
                    _load_at_offload, 1, max(1, max_layers), axis, check_full=False
                )
        if best is None and m_min is not None:
            _probe_around(m_min)

    if best is None:
        out_data = {
            "tag": args.tag, "model": args.model, "quant": args.quant,
            "vram_cap_mib": args.vram_cap_mib, "best": None, "best_payload": None,
            "probe_sig": probe_sig,
            "env": _collect_env_fingerprint(cfg),
            "rows": rows,
        }
        _atomic_write_json(out_file, out_data)
        if partial_file.exists():
            partial_file.unlink()
        print(f"No fitting config found for {args.tag}; saved {out_file}", flush=True)
        return 1

    # ---------------------------------------------------------- Stage 1b: KV quantization
    for kv in kv_levels:
        if kv == best["kv"]:
            continue
        cand = make_cfg(best["offload"], kv, best["spec"], best["draft_n"] or base_draft,
                        best["load_mode"], best["threads"])
        row = eval_with_backoff(eval_candidate, "kv", cand, axis)
        if _better(row, best):
            best = row

    # ---------------------------------------------------------- Stage 1c: speculative decoding
    mtp_no_head = False

    def _eval_spec_and_draft(spec_stage: str, draft_stage: str) -> None:
        nonlocal best, mtp_no_head
        mtp_won = False
        for spec in spec_modes:
            if spec == best["spec"]:
                continue
            if mtp_no_head and "mtp" in spec:
                continue
            cand = make_cfg(
                best["offload"], best["kv"], spec, best["draft_n"] or base_draft,
                best["load_mode"], best["threads"],
            )
            cand["threads_batch"] = best.get("threads_batch")
            row = eval_with_backoff(eval_candidate, spec_stage, cand, axis)
            if row.get("status") != "ok":
                continue

            candidate_active = True
            if "mtp" in spec:
                base_cfg = make_cfg(
                    row["offload"], best["kv"], "none", None,
                    row["load_mode"], row["threads"],
                )
                base_cfg["threads_batch"] = row.get("threads_batch")
                base_row = eval_load_only("spec_baseline", base_cfg)
                delta = None
                if isinstance(row.get("resident_mib"), (int, float)) and isinstance(
                    base_row.get("resident_mib"), (int, float)
                ):
                    delta = row["resident_mib"] - base_row["resident_mib"]
                row["mtp_resident_delta_mib"] = delta
                if delta is not None and abs(delta) < 16:
                    row["warning"] = "mtp_no_head_detected"
                    candidate_active = False
                    mtp_no_head = True
                    print(
                        f"[{spec_stage}] {spec}: resident delta 0 MiB vs none -> "
                        f"mtp_no_head_detected (skipping draft_n sweep)",
                        flush=True,
                    )

            if candidate_active and _better(row, best):
                best = row
                mtp_won = "mtp" in spec

        if best["spec"] and "mtp" in best["spec"] and mtp_won:
            for dn in draft_n_list:
                if dn == best["draft_n"]:
                    continue
                cand = make_cfg(
                    best["offload"], best["kv"], best["spec"], dn,
                    best["load_mode"], best["threads"],
                )
                cand["threads_batch"] = best.get("threads_batch")
                row = eval_with_backoff(eval_candidate, draft_stage, cand, axis)
                if _better(row, best):
                    best = row

    _eval_spec_and_draft("spec", "draft_n")

    # ---------------------------------------------------------- Stage 3b: load mode
    for lm in load_modes:
        if lm == best["load_mode"]:
            continue
        cand = make_cfg(best["offload"], best["kv"], best["spec"], best["draft_n"],
                        lm, best["threads"])
        row = eval_with_backoff(eval_candidate, "load_mode", cand, axis)
        if _better(row, best):
            best = row

    # ---------------------------------------------------------- Stage 4: thread decoupling
    sweep = threads_list if threads_list else default_thread_sweep
    skip_sweep = bool(threads_arg) and len(sweep) == 1 and threads_batch is None
    has_cpu_offload = (best["n_cpu_moe"] > 0) or (axis == "layers" and best["gpu_layers"] < 99)
    eff_threads_batch = threads_batch if threads_batch is not None else max_t
    if has_cpu_offload:
        # An explicit single --threads override means "use this" not "sweep it".
        if skip_sweep:
            best["threads_batch"] = None
        else:
            for th in sweep:
                if th == best["threads"] and eff_threads_batch == best.get("threads_batch"):
                    continue
                cand = make_cfg(best["offload"], best["kv"], best["spec"], best["draft_n"],
                                best["load_mode"], th)
                cand["threads_batch"] = eff_threads_batch
                row = eval_with_backoff(eval_candidate, "threads", cand, axis)
                if _better(row, best):
                    best = row
    else:
        # 100% GPU (or dense layers-only): fixed 6 threads, no sweep.
        best["threads"] = threads_list[0] if threads_list else 6
        best["threads_batch"] = None

    # ---------------------------------------------------------- Stage 5: coupled refinement
    def make_cfg_from_row(r: dict) -> dict:
        return {
            "offload": r["offload"],
            "n_cpu_moe": r["n_cpu_moe"],
            "gpu_layers": r["gpu_layers"],
            "kv": r["kv"],
            "spec": r["spec"],
            "draft_n": r["draft_n"],
            "load_mode": r["load_mode"],
            "threads": r["threads"],
            "threads_batch": r.get("threads_batch"),
        }

    for _pass in range(getattr(args, "max_refine_passes", 2)):
        prev_key = _key(best)
        prev_offload = best["offload"]

        # 1. Reclaim VRAM (step toward more GPU, up to 4 steps from fixed anchor).
        anchor_more_gpu = best["offload"]
        for step in range(1, 5):
            val = anchor_more_gpu - step if axis == "moe" else anchor_more_gpu + step
            if axis == "moe" and val < 0:
                break
            if axis == "layers" and val > 99:
                break
            cand = make_cfg(val, best["kv"], best["spec"], best["draft_n"],
                            best["load_mode"], best["threads"])
            cand["threads_batch"] = best.get("threads_batch")
            row = eval_candidate("refine_offload", cand)
            if row_over_vram(row):
                break
            if _better(row, best):
                best = row
            elif (
                row.get("status") == "ok"
                and row.get("turn_s") is not None
                and best.get("turn_s") is not None
                and row["turn_s"] > best["turn_s"] * 1.25
            ):
                # Steep regression when adding more GPU (likely VRAM spill); stop pushing.
                break

        # 2. Check 2 steps toward more CPU offload (from fixed anchor).
        # For axis=="layers" at gl==99 (all-layers sentinel), stepping 98/97 is a no-op
        # on any model with <99 layers and pollutes showdown with identical configs.
        anchor_more_cpu = best["offload"]
        if not (axis == "layers" and anchor_more_cpu == 99):
            anchor_load_mib = best.get("load_resident_mib")
            for step in (1, 2):
                val = anchor_more_cpu + step if axis == "moe" else anchor_more_cpu - step
                if val < 0:
                    continue
                cand = make_cfg(val, best["kv"], best["spec"], best["draft_n"],
                                best["load_mode"], best["threads"])
                cand["threads_batch"] = best.get("threads_batch")
                row = eval_candidate("refine_offload", cand)
                if (
                    axis == "layers"
                    and anchor_load_mib is not None
                    and row.get("load_resident_mib") == anchor_load_mib
                ):
                    break
                if _better(row, best):
                    best = row

        # 3. If offload changed, re-check spec and threads at the new offload.
        if best["offload"] != prev_offload:
            _eval_spec_and_draft("refine_spec", "refine_draft_n")

            refine_cpu = (best["n_cpu_moe"] > 0) or (
                axis == "layers" and best["gpu_layers"] < 99
            )
            if refine_cpu and not skip_sweep:
                for th in sweep:
                    if th == best["threads"] and eff_threads_batch == best.get("threads_batch"):
                        continue
                    cand = make_cfg(best["offload"], best["kv"], best["spec"],
                                    best["draft_n"], best["load_mode"], th)
                    cand["threads_batch"] = eff_threads_batch
                    row = eval_with_backoff(eval_candidate, "refine_threads", cand, axis)
                    if _better(row, best):
                        best = row

        if _key(best) == prev_key:
            break

    # ---------------------------------------------------------- Stage 6: top-K showdown
    unique_ok: dict[tuple, dict] = {}
    for r in rows:
        if (
            r.get("status") == "ok"
            and r.get("turn_s") is not None
            and r.get("warning") != "mtp_no_head_detected"
        ):
            unique_ok[_key(r)] = r  # later rows win
    ranked = sorted(unique_ok.values(), key=lambda r: r["turn_s"])
    top_k = ranked[: max(0, args.showdown_top_k)]
    if top_k and _key(best) not in {_key(r) for r in top_k}:
        top_k[-1] = best

    if args.showdown_top_k > 1 and len(top_k) > 1 and args.showdown_probes > args.probes:
        survivors: list[dict] = []
        for r in top_k:
            row = eval_candidate(
                "showdown", make_cfg_from_row(r),
                probes_override=args.showdown_probes, bypass_cache=True,
            )
            if row.get("status") == "ok" and row.get("turn_s") is not None:
                survivors.append(row)
        if survivors:
            survivors.sort(key=lambda r: r["turn_s"])
            winner = survivors[0]
            if winner["kv"] == "q4_0":
                alts = [r for r in survivors if r["kv"] != "q4_0"]
                if alts:
                    alt = alts[0]
                    if not (winner["turn_s"] < alt["turn_s"] * 0.94):
                        winner = alt
            if winner["kv"] != "f16":
                f16_alts = [r for r in survivors if r["kv"] == "f16"]
                if f16_alts and f16_alts[0]["turn_s"] <= winner["turn_s"] * 1.01:
                    winner = f16_alts[0]
            best = winner

    quality_risk = "q4_kv" if best["kv"] == "q4_0" else None
    best_payload = _payload_for(best)
    out_data = {
        "tag": args.tag,
        "model": args.model,
        "quant": args.quant,
        "vram_cap_mib": args.vram_cap_mib,
        "quality_risk": quality_risk,
        "objective": {
            "prefill_tok": args.objective_prefill_tok,
            "decode_tok": args.objective_decode_tok,
            "long_prefill_probe": args.long_prefill_probe,
        },
        "probe_sig": probe_sig,
        "env": _collect_env_fingerprint(cfg, best),
        "best": best,
        "best_payload": best_payload,
        "rows": rows,
    }
    _atomic_write_json(out_file, out_data)
    if partial_file.exists():
        partial_file.unlink()

    print("\n| Stage | Offload (moe/gl) | KV | Spec | DraftN | LoadMode | Threads | Resident MiB | Decode tok/s | Prompt tok/s | Turn s | Status | Warning |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        disp_status = "fits" if (
            r.get("stage") in ("offload_bs", "spec_baseline") and r.get("status") == "ok"
        ) else r["status"]
        print(
            f"| {r['stage']} | {r['n_cpu_moe']}/{r['gpu_layers']} | {r['kv']} | {r['spec']} | "
            f"{_fmt_num(r['draft_n'])} | {r['load_mode']} | {r['threads']}/{r.get('threads_batch')} | "
            f"{_fmt_num(r['resident_mib'])} | {_fmt_num(r['decode_tps'])} | "
            f"{_fmt_num(r['prompt_tps'])} | {_fmt_num(r.get('turn_s'))} | {disp_status} | "
            f"{r.get('warning', '')} |"
        )
    print(
        f"\nBEST {args.tag}: decode={best['decode_tps']} tok/s, "
        f"turn={_fmt_num(best.get('turn_s'))} s, resident={_fmt_num(best['resident_mib'])} MiB"
        f"{'' if not quality_risk else ' [quality_risk=q4_kv]'} -> {out_file}",
        flush=True,
    )
    return 0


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

    ws_root = ROOT_DIR / "runs" / args.tag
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
                    res = _run_code_sample(nxt, idx, seed, cfg, model_id, ws, args)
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
    return 0


def cmd_leaderboard(args: argparse.Namespace, _cfg: dict) -> int:
    print(
        format_leaderboard(
            Path(args.results_dir),
            sort_by=args.sort,
            exclude_truncated=args.exclude_truncated,
            exclude_infra=args.exclude_infra,
        )
    )
    return 0


def cmd_compare(args: argparse.Namespace, _cfg: dict) -> int:
    rdir = Path(args.results_dir)
    loaded = {}
    backends_used = {}
    for tag in (args.tag_a, args.tag_b):
        path = rdir / f"{tag}.jsonl"
        if not path.exists():
            raise SystemExit(f"Missing {path}")
        meta, samples = load_result(path)
        backends_used[tag] = meta.get("backend") or "unsloth"  # files written before the field existed are unsloth
        loaded[tag] = filter_samples(samples, args.exclude_truncated, args.exclude_infra)
    a, b = loaded[args.tag_a], loaded[args.tag_b]
    res = stats.paired_compare(a, b)
    sa, sb = stats.summarize(a), stats.summarize(b)
    print(f"A = {args.tag_a}: {sa['score'] * 100:.1f}% (n={sa['n']})")
    print(f"B = {args.tag_b}: {sb['score'] * 100:.1f}% (n={sb['n']})")
    if backends_used[args.tag_a] != backends_used[args.tag_b]:
        print(f"Warning: comparing results from different backends: {args.tag_a}={backends_used[args.tag_a]} vs {args.tag_b}={backends_used[args.tag_b]}")
    print(
        f"Paired delta (A-B) over {res['tasks']} tasks: {res['delta'] * 100:+.1f} pts "
        f"[{res['lo'] * 100:+.1f}, {res['hi'] * 100:+.1f}] -> {res['verdict']}"
    )
    return 0


def cmd_add_model(args, cfg) -> int:
    try:
        path = roster.add_model(
            {"tag": args.tag, "repo": args.repo, "quant": args.quant, "offload": args.offload,
             "role": args.role, "priority": args.priority},
            args.models,
        )
    except roster.RosterError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2
    print(f"added {args.tag} to {path}")
    return 0


def cmd_list_models(args, cfg) -> int:
    try:
        ros = roster.load(args.models)
    except roster.RosterError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2
    print(f"# roster: {ros['path']} (vram cap {ros['vram_cap_mib']} MiB)")
    for m in ros["models"]:
        print(f"{'*' if m['priority'] else ' '} {m['tag']:<36} {m['repo']} [{m['quant']}] offload={m['offload']} role={m['role']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Local LLM benchmark suite for Unsloth Studio.")
    p.add_argument("--config", default=None, help="Path to config.json (default: ./config.json or $UNSLOTH_BENCH_CONFIG)")
    p.add_argument("--backend", choices=list(backends.BACKENDS), default=None,
                   help="Inference backend (default: $BENCH_BACKEND, config.json 'backend', else unsloth)")
    sub = p.add_subparsers(dest="command", required=True)

    am = sub.add_parser("add-model", help="Add a model to the roster (models.json).")
    am.add_argument("--tag", required=True, help="Unique short name used for results/tune files")
    am.add_argument("--repo", required=True, help="Hugging Face repo id, e.g. org/Model-GGUF")
    am.add_argument("--quant", required=True, help="GGUF variant, e.g. Q4_K_M or UD-IQ3_XXS")
    am.add_argument("--offload", default="moe", choices=list(roster.OFFLOAD_AXES), help="moe = MoE model, layers = dense")
    am.add_argument("--role", type=int, default=1, choices=[1, 2], help="1 = general/coding, 2 = fast plan executor")
    am.add_argument("--priority", action="store_true")
    am.add_argument("--models", default=None, help="Roster file (default models.json)")
    lm = sub.add_parser("list-models", help="Print the model roster.")
    lm.add_argument("--models", default=None)

    sub.add_parser("status", help="Show active Unsloth Studio model and VRAM metadata.")

    pr = sub.add_parser("probe", help="Run a quick speed/VRAM probe on the loaded (or specified) model.")
    pr.add_argument("--model", default=None, help="Optional HF repo ID to load before probing")
    pr.add_argument("--quant", default=None, help="GGUF variant when loading --model")
    pr.add_argument("--n-cpu-moe", type=int, default=None)
    pr.add_argument("--gpu-layers", type=int, default=99)
    pr.add_argument("--spec", default="mtp+ngram")
    pr.add_argument("--kv", default="q4_0")
    pr.add_argument("--ctx", type=int, default=32768)
    pr.add_argument("--max-tokens", type=int, default=384)
    pr.add_argument("--temp", type=float, default=0.2)
    pr.add_argument("--reasoning-effort", default=None)
    pr.add_argument("--draft-n", type=int, default=3)
    pr.add_argument("--threads", type=int, default=12)
    pr.add_argument("--threads-batch", type=int, default=None)
    pr.add_argument("--yarn-orig-ctx", type=int, default=None, help="Inject YaRN only when --ctx exceeds this")
    pr.add_argument("--top-p", type=float, default=None)
    pr.add_argument("--top-k", type=int, default=None)
    pr.add_argument("--min-p", type=float, default=None)
    pr.add_argument("--presence-penalty", type=float, default=None)

    sw = sub.add_parser("sweep", help="Sweep n_cpu_moe and speculative decoding settings.")
    sw.add_argument("--model", required=True, help="HF repo ID")
    sw.add_argument("--quant", required=True, help="GGUF variant, e.g. IQ2_S")
    sw.add_argument("--n-cpu-moe", required=True, help="Comma-separated ints, e.g. 14,12,10")
    sw.add_argument("--spec", default="mtp+ngram", help="Comma-separated speculative modes")
    sw.add_argument("--kv", default="q4_0")
    sw.add_argument("--ctx", type=int, default=32768)
    sw.add_argument("--threads", type=int, default=12)
    sw.add_argument("--threads-batch", type=int, default=None)
    sw.add_argument("--yarn-orig-ctx", type=int, default=None)
    sw.add_argument("--draft-n", type=int, default=3)
    sw.add_argument("--gpu-layers", type=int, default=99)
    sw.add_argument("--max-tokens", type=int, default=384)
    sw.add_argument("--temp", type=float, default=0.2)
    sw.add_argument("--reasoning-effort", default=None)
    sw.add_argument("--top-p", type=float, default=None)
    sw.add_argument("--top-k", type=int, default=None)
    sw.add_argument("--min-p", type=float, default=None)
    sw.add_argument("--presence-penalty", type=float, default=None)
    sw.add_argument("--out", default=None, help="Optional JSON output path for sweep results")

    tn = sub.add_parser("tune", help="Phase 1: staged speed tuning across offload, KV quant, spec/MTP, load_mode, threads.")
    tn.add_argument("--model", required=True, help="HF repo ID")
    tn.add_argument("--quant", required=True, help="GGUF variant, e.g. IQ3_XXS")
    tn.add_argument("--tag", required=True, help="Tag for tune/<tag>.json")
    tn.add_argument("--offload-axis", default="moe", choices=["moe", "layers"])
    tn.add_argument("--offload-grid", default=None, help="Comma-separated ints overriding default offload grid")
    tn.add_argument("--max-offload", type=int, default=None,
                    help="Max offload bound for binary search when --offload-grid is unset (default: 64 for moe, 99 for layers)")
    tn.add_argument("--kv-levels", default="q8_0,f16")
    tn.add_argument("--allow-q4-kv", action="store_true", help="Allow q4_0 KV (tags result with quality_risk=q4_kv)")
    tn.add_argument("--spec-modes", default="none,ngram,mtp,mtp+ngram")
    tn.add_argument("--draft-n", default="2,3,4")
    tn.add_argument("--load-modes", default="mmap,auto")
    tn.add_argument("--threads", default=None, help="Optional -t override/list; default sweeps 50%/75%/100% of min(16, cpu_count-2) when offloaded")
    tn.add_argument("--threads-batch", type=int, default=None, help="-tb value used with thread sweeps (default: min(16, cpu_count-2))")
    tn.add_argument("--yarn-orig-ctx", type=int, default=None, help="Inject YaRN only when --ctx exceeds this")
    tn.add_argument("--vram-cap-mib", type=int, default=roster.load_cap_default(),
                    help="Max resident VRAM in MiB (default: models.json vram_cap_mib / $UNSLOTH_VRAM_CAP_MIB / 12250)")
    tn.add_argument("--ctx", type=int, default=32768)
    tn.add_argument("--probes", type=int, default=2)
    tn.add_argument("--objective-prefill-tok", type=int, default=2048)
    tn.add_argument("--objective-decode-tok", type=int, default=768)
    tn.add_argument("--long-prefill-probe", action="store_true", default=False)
    tn.add_argument("--max-refine-passes", type=int, default=2)
    tn.add_argument("--showdown-top-k", type=int, default=3)
    tn.add_argument("--showdown-probes", type=int, default=5)
    tn.add_argument("--resume", action="store_true", default=False)
    tn.add_argument("--quality-gate", action="store_true", default=False)
    tn.add_argument("--max-tokens", type=int, default=384)
    tn.add_argument("--temp", type=float, default=0.2)
    tn.add_argument("--top-p", type=float, default=None)
    tn.add_argument("--top-k", type=int, default=None)
    tn.add_argument("--min-p", type=float, default=None)
    tn.add_argument("--presence-penalty", type=float, default=None)
    tn.add_argument("--seed", type=int, default=1000)
    tn.add_argument("--reasoning-effort", default=None)
    tn.add_argument("--tune-dir", default=str(ROOT_DIR / "tune"))

    rn = sub.add_parser("run", help="Run the benchmark suite (time-budgeted, seeded) and save results/<tag>.jsonl.")
    rn.add_argument("--tag", required=True, help="Result tag, e.g. qwen4_gsq_rco_iq2_s")
    rn.add_argument("--tune-file", default=None, help="Optional tune/<tag>.json from Phase 1 to load best_payload")
    rn.add_argument("--tasks", default=None, help="Comma-separated task names (default: all)")
    rn.add_argument("--budget-min", type=float, default=10.0, help="Time budget in minutes (default 10)")
    rn.add_argument("--repeats", type=int, default=None, help="Fixed samples per task; overrides the time budget")
    rn.add_argument("--max-samples", type=int, default=None, help="Stop after N samples (budget mode)")
    rn.add_argument("--seed", type=int, default=1000, help="Base seed; sample i of a task uses seed+i")
    rn.add_argument("--preset", default=None, help="Optional skill preset to load before running")
    rn.add_argument("--max-tokens", type=int, default=None,
                    help="Override each task's max_tokens (default: per-task, usually 8192); recorded in meta")
    rn.add_argument("--reasoning-effort", default=None)
    rn.add_argument("--temp", type=float, default=0.2)
    rn.add_argument("--top-p", type=float, default=None)
    rn.add_argument("--top-k", type=int, default=None)
    rn.add_argument("--min-p", type=float, default=None)
    rn.add_argument("--presence-penalty", type=float, default=None)
    rn.add_argument("--role", type=int, choices=[1, 2], default=1,
                    help="1 = general/coding fallback (all tasks), 2 = fast plan executor (no plan writing)")
    rn.add_argument("--min-samples", type=int, default=8, help="Early stop: minimum non-infra samples")
    rn.add_argument("--stop-below", type=float, default=0.5, help="Early stop: upper-bound score threshold")
    rn.add_argument("--no-early-stop", action="store_true", help="Disable early stopping")
    rn.add_argument("--exclude-truncated", action="store_true", help="Drop truncated samples from the summary")
    rn.add_argument("--exclude-infra", action="store_true", help="Drop infra-timeout samples from the summary")
    rn.add_argument("--results-dir", default=str(ROOT_DIR / "results"))
    rn.add_argument("--run-local", default=str(uc.DEFAULT_RUN_LOCAL))

    lb = sub.add_parser("leaderboard", help="Print a Markdown comparison table of saved results.")
    lb.add_argument("--results-dir", default=str(ROOT_DIR / "results"))
    lb.add_argument("--sort", default="score", choices=["score", "speed", "wall"])
    lb.add_argument("--exclude-truncated", action="store_true")
    lb.add_argument("--exclude-infra", action="store_true")

    cp = sub.add_parser("compare", help="Paired bootstrap comparison of two tags.")
    cp.add_argument("tag_a")
    cp.add_argument("tag_b")
    cp.add_argument("--results-dir", default=str(ROOT_DIR / "results"))
    cp.add_argument("--exclude-truncated", action="store_true")
    cp.add_argument("--exclude-infra", action="store_true")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in ("add-model", "list-models"):
        return {"add-model": cmd_add_model, "list-models": cmd_list_models}[args.command](args, {})
    cfg = uc.load_config(Path(args.config) if args.config else None, backend=args.backend)
    backends.configure(cfg, args.backend)
    handlers = {
        "status": cmd_status,
        "probe": cmd_probe,
        "sweep": cmd_sweep,
        "tune": cmd_tune,
        "run": cmd_run,
        "leaderboard": cmd_leaderboard,
        "compare": cmd_compare,
    }
    return handlers[args.command](args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
