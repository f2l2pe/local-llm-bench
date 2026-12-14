"""Result loading, leaderboard formatting, and comparison commands."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from llm_bench.tasks import suite
from llm_bench import stats
from llm_bench.config import _fmt_num, get_root_dir
from llm_bench.tuner.probe import estimated_turn_s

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

