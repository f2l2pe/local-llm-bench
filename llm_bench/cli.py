"""CLI entrypoint, status/roster commands, and argument parser."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from llm_bench import backends, roster
from llm_bench.backends import unsloth as uc
from llm_bench.config import ROOT_DIR, get_root_dir
from llm_bench.report import cmd_compare, cmd_leaderboard
from llm_bench.review import cmd_review
from llm_bench.runner import cmd_run
from llm_bench.tuner import cmd_probe, cmd_sweep, cmd_tune

def cmd_status(args: argparse.Namespace, cfg: dict) -> int:
    status = uc.get_status(cfg["base_url"], cfg["api_key"])
    meta = uc.extract_status_meta(status)
    print(json.dumps(meta, indent=2))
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
    pr.add_argument("--moe-cache-mib", default=None, help="Optional --moe-cache-mib value (e.g. auto, 2048)")
    pr.add_argument("--moe-cache-cpu-share", type=float, default=None, help="Optional --moe-cache-cpu-share float")
    pr.add_argument("--yarn-orig-ctx", type=int, default=None, help="Inject YaRN only when --ctx exceeds this")
    pr.add_argument("--top-p", type=float, default=None)
    pr.add_argument("--top-k", type=int, default=None)
    pr.add_argument("--min-p", type=float, default=None)
    pr.add_argument("--presence-penalty", type=float, default=None)
    pr.add_argument("--strata-profile", default=None, help="Optional Strata run-config JSON path for --backend strata")

    sw = sub.add_parser("sweep", help="Sweep n_cpu_moe and speculative decoding settings.")
    sw.add_argument("--model", required=True, help="HF repo ID")
    sw.add_argument("--quant", required=True, help="GGUF variant, e.g. IQ2_S")
    sw.add_argument("--n-cpu-moe", required=True, help="Comma-separated ints, e.g. 14,12,10")
    sw.add_argument("--spec", default="mtp+ngram", help="Comma-separated speculative modes")
    sw.add_argument("--kv", default="q4_0")
    sw.add_argument("--ctx", type=int, default=32768)
    sw.add_argument("--threads", type=int, default=12)
    sw.add_argument("--threads-batch", type=int, default=None)
    sw.add_argument("--moe-cache-mib", default=None, help="Optional --moe-cache-mib value (e.g. auto, 2048)")
    sw.add_argument("--moe-cache-cpu-share", type=float, default=None, help="Optional --moe-cache-cpu-share float")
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
    sw.add_argument("--strata-profile", default=None, help="Optional Strata run-config JSON path for --backend strata")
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
    tn.add_argument("--threads", default=None, help="Optional -t override/list; default sweeps 50%%/75%%/100%% of min(16, cpu_count-2) when offloaded")
    tn.add_argument("--threads-batch", type=int, default=None, help="-tb value used with thread sweeps (default: min(16, cpu_count-2))")
    tn.add_argument("--moe-cache-mib", default=None, help="Comma-separated --moe-cache-mib candidates when MoE-offloaded (e.g. off,auto,2048,3072)")
    tn.add_argument("--moe-cache-cpu-share", type=float, default=None, help="Optional --moe-cache-cpu-share fraction paired with active --moe-cache-mib")
    tn.add_argument("--yarn-orig-ctx", type=int, default=None, help="Inject YaRN only when --ctx exceeds this")
    tn.add_argument("--vram-cap-mib", type=int, default=roster.load_cap_default(),
                    help="Max resident VRAM in MiB (default: models.json vram_cap_mib / $UNSLOTH_VRAM_CAP_MIB / 12250)")
    tn.add_argument("--vram-headroom-mib", type=int, default=None,
                    help="Safety headroom subtracted from --vram-cap-mib (default: 64 for Strata, 0 otherwise)")
    tn.add_argument("--min-decode-tps", type=float, default=None, help="Minimum acceptable decode throughput in tok/s (candidates below fail)")
    tn.add_argument("--strata-profile", default=None, help="Optional Strata run-config JSON path for --backend strata")
    tn.add_argument("--fast", action="store_true", help="Lighter Phase 1 probing/refinement for faster rough tuning")
    tn.add_argument("--better-margin", type=float, default=None,
                    help="Relative turn-time improvement required to replace the incumbent (default: 0.03 for <=2 probes else 0.02)")
    tn.add_argument("--q4-turn-margin", type=float, default=0.06,
                    help="Extra turn-time margin required before choosing q4_0 KV over q8_0/f16 (default: 0.06)")
    tn.add_argument("--f16-turn-margin", type=float, default=-0.01,
                    help="Turn-time margin for choosing f16 KV (negative allows f16 up to this fraction slower; default: -0.01)")
    tn.add_argument("--showdown-q4-win-margin", type=float, default=0.06,
                    help="Showdown margin by which q4_0 must beat the best non-q4_0 KV survivor (default: 0.06)")
    tn.add_argument("--showdown-f16-tolerance", type=float, default=0.01,
                    help="Showdown tolerance for preferring f16 within this fraction of the winner's turn time (default: 0.01)")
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
    tn.add_argument("--screen-max-tokens", type=int, default=0,
                    help="Once a probe measures below 50 tok/s decode, screening stages use this smaller generation cap (showdown stays full); 0 disables")
    tn.add_argument("--temp", type=float, default=0.2)
    tn.add_argument("--top-p", type=float, default=None)
    tn.add_argument("--top-k", type=int, default=None)
    tn.add_argument("--min-p", type=float, default=None)
    tn.add_argument("--presence-penalty", type=float, default=None)
    tn.add_argument("--seed", type=int, default=1000)
    tn.add_argument("--reasoning-effort", default=None)
    tn.add_argument("--tune-dir", default=str(get_root_dir() / "tune"))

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
    rn.add_argument("--auto-review", action="store_true", default=False,
                    help="After the run, auto-score PLAN.md outputs with the judge into reviews/<tag>.json")
    rn.add_argument("--judge-mode", default=None, choices=["llamacpp", "remote"])
    rn.add_argument("--judge-url", default=None)
    rn.add_argument("--judge-model", default=None)

    rv = sub.add_parser("review", help="Auto-score PLAN.md outputs using a local CPU or remote judge.")
    rv.add_argument("--tag", required=True)
    rv.add_argument("--results-dir", default=str(ROOT_DIR / "results"))
    rv.add_argument("--reviews-dir", default=str(ROOT_DIR / "reviews"))
    rv.add_argument("--judge-mode", default=None, choices=["llamacpp", "remote"])
    rv.add_argument("--judge-url", default=None)
    rv.add_argument("--judge-model", default=None)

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
    if args.command == "review":
        # Offline: works even when Unsloth / the main llama-server is stopped.
        try:
            cfg = uc.load_config(Path(args.config) if args.config else None, backend=args.backend)
        except FileNotFoundError:
            cfg = {}
        return cmd_review(args, cfg)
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

