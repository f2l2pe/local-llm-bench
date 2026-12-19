"""Two-phase pipeline.
Phase 1: per model/quant, run `bench.py tune` to find the fastest config under the VRAM cap.
Phase 2: run `bench.py run --tune-file tune/<tag>.json` using the winning payload, then print leaderboard.
Usage: python pipeline.py [--phase 1|2|both] [--only TAG,...] [--priority] [--repeats 3] [--models FILE] [--list]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from llm_bench import backends, judge, roster
from llm_bench.backends import unsloth as uc

# The model roster lives in models.json (see models.example.json and docs/adding-models.md).

TUNE_DIR = Path("tune")


def _run(cmd: list[str], what: str) -> int:
    """Run a subprocess, surface its return code, and never silently swallow failure."""
    print(f"\n$ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        print(f"[error] {what} exited with code {proc.returncode}", flush=True)
    return proc.returncode


def phase1(
    tag: str,
    repo: str,
    quant: str,
    axis: str,
    args: argparse.Namespace,
    yarn_orig_ctx: int | None = None,
    max_tokens: int | None = None,
) -> int:
    if args.backend == "openai":
        print(f"[skip] {tag}: Phase 1 tuning is not applicable for openai backend", flush=True)
        return 0
    if yarn_orig_ctx is None:
        yarn_orig_ctx = getattr(args, "yarn_orig_ctx", None)
    if max_tokens is None:
        max_tokens = getattr(args, "max_tokens", None)
    print(f"\n=== PHASE 1 (tune) {tag} ===", flush=True)
    cmd = [
        sys.executable, "-u", "bench.py", "tune",
        "--tag", tag,
        "--model", repo,
        "--quant", quant,
        "--offload-axis", axis,
        "--tune-dir", str(TUNE_DIR),
        "--ctx", str(args.ctx),
        "--temp", str(args.temp),
        "--seed", str(args.seed),
    ]
    if args.reasoning_effort is not None:
        cmd.extend(["--reasoning-effort", args.reasoning_effort])
    if yarn_orig_ctx is not None:
        cmd.extend(["--yarn-orig-ctx", str(yarn_orig_ctx)])
    if max_tokens is not None:
        cmd.extend(["--max-tokens", str(max_tokens)])
    if args.offload_grid is not None:
        cmd.extend(["--offload-grid", args.offload_grid])
    if getattr(args, "max_offload", None) is not None:
        cmd.extend(["--max-offload", str(args.max_offload)])
    if args.allow_q4_kv:
        cmd.append("--allow-q4-kv")
    if getattr(args, "resume", False):
        cmd.append("--resume")
    if getattr(args, "long_prefill_probe", False):
        cmd.append("--long-prefill-probe")
    if getattr(args, "quality_gate", False):
        cmd.append("--quality-gate")
    if getattr(args, "fast", False):
        cmd.append("--fast")
    for flag, val in [
        ("--kv-levels", args.kv_levels),
        ("--spec-modes", args.spec_modes),
        ("--draft-n", args.draft_n),
        ("--load-modes", args.load_modes),
        ("--threads", args.threads),
        ("--threads-batch", args.threads_batch),
        ("--moe-cache-mib", getattr(args, "moe_cache_mib", None)),
        ("--moe-cache-cpu-share", getattr(args, "moe_cache_cpu_share", None)),
        ("--vram-cap-mib", args.vram_cap_mib),
        ("--vram-headroom-mib", getattr(args, "vram_headroom_mib", None)),
        ("--probes", args.probes),
        ("--better-margin", getattr(args, "better_margin", None)),
        ("--q4-turn-margin", getattr(args, "q4_turn_margin", None)),
        ("--f16-turn-margin", getattr(args, "f16_turn_margin", None)),
        ("--showdown-q4-win-margin", getattr(args, "showdown_q4_win_margin", None)),
        ("--showdown-f16-tolerance", getattr(args, "showdown_f16_tolerance", None)),
        ("--top-p", args.top_p),
        ("--top-k", args.top_k),
        ("--min-p", args.min_p),
        ("--presence-penalty", args.presence_penalty),
        ("--max-refine-passes", getattr(args, "max_refine_passes", None)),
        ("--showdown-top-k", getattr(args, "showdown_top_k", None)),
        ("--showdown-probes", getattr(args, "showdown_probes", None)),
        ("--screen-max-tokens", getattr(args, "screen_max_tokens", None)),
        ("--min-decode-tps", getattr(args, "min_decode_tps", None)),
        ("--strata-profile", getattr(args, "strata_profile", None)),
    ]:
        if val is not None:
            cmd.extend([flag, str(val)])
    return _run(cmd, f"phase 1 {tag}")


def phase2(tag: str, args: argparse.Namespace, role: int = 1) -> int:
    tune_file = None
    if args.backend != "openai":  # openai: the server's loaded model is used; no tune file
        tune_file = TUNE_DIR / f"{tag}.json"
        if not tune_file.exists():
            print(f"[skip] {tag}: missing {tune_file}", flush=True)
            return 0
        data = json.loads(tune_file.read_text(encoding="utf-8"))
        if not data.get("best_payload"):
            print(f"[skip] {tag}: no working best_payload in {tune_file}", flush=True)
            return 0
    print(f"\n=== PHASE 2 (run) {tag} ===", flush=True)
    cmd = [
        sys.executable, "-u", "bench.py", "run",
        "--tag", tag,
        "--seed", str(args.seed),
        "--temp", str(args.temp),
        "--role", str(role),
        "--min-samples", str(args.min_samples),
        "--stop-below", str(args.stop_below),
    ]
    if tune_file is not None:
        cmd.extend(["--tune-file", str(tune_file)])
    if args.no_early_stop:
        cmd.append("--no-early-stop")
    if args.reasoning_effort is not None:
        cmd.extend(["--reasoning-effort", args.reasoning_effort])
    if args.budget_min is not None:
        cmd.extend(["--budget-min", str(args.budget_min)])
    else:
        cmd.extend(["--repeats", str(args.repeats)])
    for flag, val in [
        ("--top-p", args.top_p),
        ("--top-k", args.top_k),
        ("--min-p", args.min_p),
        ("--presence-penalty", args.presence_penalty),
    ]:
        if val is not None:
            cmd.extend([flag, str(val)])
    return _run(cmd, f"phase 2 {tag}")


def _has_plan_samples(results_path: Path) -> bool:
    if not results_path.is_file():
        return False
    for line in results_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        plan_path = row.get("plan_path")
        if plan_path and Path(plan_path).is_file():
            return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description="Two-phase local LLM benchmark driver.")
    ap.add_argument("--models", default=None, help="Roster JSON (default: $BENCH_MODELS, models.json, else models.example.json)")
    ap.add_argument("--backend", choices=list(backends.BACKENDS), default=None, help="Inference backend (default: config.json / $BENCH_BACKEND / unsloth)")
    ap.add_argument("--list", action="store_true", help="Print the model roster and exit")
    ap.add_argument("--phase", default="both", choices=["1", "2", "both"])
    ap.add_argument("--only", default="", help="Comma-separated tags to run")
    ap.add_argument("--priority", action="store_true", help="Run only roster entries marked priority (they run first)")
    ap.add_argument("--repeats", type=int, default=3, help="Phase 2 fixed samples per task (default 3)")
    ap.add_argument("--budget-min", type=float, default=None, help="Optional Phase 2 time budget override")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--yarn-orig-ctx", type=int, default=None, help="Inject YaRN only when --ctx exceeds this")
    ap.add_argument("--max-tokens", type=int, default=None, help="Phase 1 probe token cap")
    ap.add_argument("--screen-max-tokens", type=int, default=None, help="Phase 1 slow-model screening generation cap (0/omitted disables)")
    ap.add_argument("--temp", type=float, default=0.2)
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--offload-grid", default=None)
    ap.add_argument("--max-offload", type=int, default=None)
    ap.add_argument("--allow-q4-kv", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--long-prefill-probe", action="store_true")
    ap.add_argument("--quality-gate", action="store_true")
    ap.add_argument("--max-refine-passes", type=int, default=None)
    ap.add_argument("--showdown-top-k", type=int, default=None)
    ap.add_argument("--showdown-probes", type=int, default=None)
    ap.add_argument("--kv-levels", default=None)
    ap.add_argument("--spec-modes", default=None)
    ap.add_argument("--draft-n", default=None)
    ap.add_argument("--load-modes", default=None)
    ap.add_argument("--threads", default=None)
    ap.add_argument("--threads-batch", type=int, default=None)
    ap.add_argument("--moe-cache-mib", default=None)
    ap.add_argument("--moe-cache-cpu-share", type=float, default=None)
    ap.add_argument("--vram-cap-mib", type=int, default=None)
    ap.add_argument("--vram-headroom-mib", type=int, default=None)
    ap.add_argument("--probes", type=int, default=None)
    ap.add_argument("--fast", action="store_true", help="Lighter Phase 1 probing/refinement for faster rough tuning")
    ap.add_argument("--better-margin", type=float, default=None)
    ap.add_argument("--q4-turn-margin", type=float, default=None)
    ap.add_argument("--f16-turn-margin", type=float, default=None)
    ap.add_argument("--showdown-q4-win-margin", type=float, default=None)
    ap.add_argument("--showdown-f16-tolerance", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--min-p", type=float, default=None)
    ap.add_argument("--presence-penalty", type=float, default=None)
    ap.add_argument("--min-decode-tps", type=float, default=None)
    ap.add_argument("--strata-profile", default=None)
    ap.add_argument("--min-samples", type=int, default=8, help="Early stop: minimum non-infra samples")
    ap.add_argument("--stop-below", type=float, default=0.5, help="Early stop: upper-bound score threshold")
    ap.add_argument("--no-early-stop", action="store_true")
    ap.add_argument("--no-leaderboard", action="store_true", help="Skip the final leaderboard (review plans first)")
    args = ap.parse_args()
    try:  # resolve once so phase1/phase2 see the effective backend; bench.py subprocesses inherit it
        args.backend = backends.resolve_backend_name(uc.load_config(backend=args.backend), args.backend)
    except ValueError as exc:
        raise SystemExit(f"[error] {exc}")
    os.environ["BENCH_BACKEND"] = args.backend

    try:
        ros = roster.load(args.models)
    except roster.RosterError as exc:
        raise SystemExit(f"[error] {exc}")
    if args.vram_cap_mib is None:
        args.vram_cap_mib = ros["vram_cap_mib"]
    if args.list:
        print(f"# roster: {ros['path']} (vram cap {ros['vram_cap_mib']} MiB)")
        for m in ros["models"]:
            star = "*" if m["priority"] else " "
            print(f"{star} {m['tag']:<36} {m['repo']} [{m['quant']}] offload={m['offload']} role={m['role']}")
        return 0
    only = {x.strip() for x in args.only.split(",") if x.strip()}
    models = [m for m in ros["models"] if not only or m["tag"] in only]
    unknown = only - {m["tag"] for m in ros["models"]}
    if unknown:
        raise SystemExit(f"[error] unknown tags: {', '.join(sorted(unknown))} (see --list)")
    if args.priority:
        models = [m for m in models if m["priority"]]
    if args.backend == "openai" and len(models) > 1:
        # Every tag would run against the one model the external server has loaded; one at a time.
        raise SystemExit(
            "[error] openai backend runs one loaded model at a time; pass --only <tag> "
            "(or --priority with a single priority tag) instead of multi-tag runs."
        )
    models.sort(key=lambda m: not m["priority"])
    failures: list[str] = []
    if args.phase in ("1", "both"):
        for m in models:
            if phase1(m["tag"], m["repo"], m["quant"], m["offload"], args) != 0:
                failures.append(f"phase1:{m['tag']}")
    if args.phase in ("2", "both"):
        for m in models:
            if phase2(m["tag"], args, m["role"]) != 0:
                failures.append(f"phase2:{m['tag']}")
        if args.no_leaderboard:
            print("\nBenchmarks done. Leaderboard skipped; review plans in runs/*/make_plan_agent first.", flush=True)
        else:
            jcfg = judge.resolve_judge_config(uc.load_config(backend=args.backend))
            if jcfg is not None:
                for m in models:
                    if _has_plan_samples(Path("results") / f"{m['tag']}.jsonl"):
                        print(f"\n=== REVIEW {m['tag']} ===", flush=True)
                        rv_cmd = [sys.executable, "-u", "bench.py", "review", "--tag", m["tag"]]
                        if _run(rv_cmd, f"review {m['tag']}") != 0:
                            failures.append(f"review:{m['tag']}")
            print("\n=== LEADERBOARD ===", flush=True)
            if _run([sys.executable, "-u", "bench.py", "leaderboard"], "leaderboard") != 0:
                failures.append("leaderboard")
    if failures:
        print(f"\nFAILURES: {', '.join(failures)}", flush=True)
        print("ALL DONE", flush=True)
        return 1
    print("ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
