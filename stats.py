"""Stdlib-only statistics helpers: pass@k, bootstrap/Wilson CIs, paired comparison."""

from __future__ import annotations

import math
import random
import statistics
from math import comb


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al. 2021)."""
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def mean_sd(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    m = statistics.fmean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, sd


def bootstrap_ci(
    vals: list[float], B: int = 10000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean."""
    if not vals:
        return 0.0, 0.0
    if len(vals) == 1:
        return vals[0], vals[0]
    rng = random.Random(seed)
    n = len(vals)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    lo = means[int((alpha / 2) * B)]
    hi = means[min(B - 1, int((1 - alpha / 2) * B))]
    return lo, hi


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(q * len(sorted_vals))))
    return sorted_vals[idx]


def hierarchical_bootstrap_ci(
    groups: dict[str, list[float]],
    B: int = 4000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Two-stage (task -> sample) bootstrap CI for the macro mean.

    Tasks are resampled with replacement first, then samples are resampled
    within every selected task.  This keeps the interval non-degenerate even
    when only one sample per task is available (the usual `--repeats 1` case):
    the between-task variance still contributes to the CI.
    """
    names = sorted(groups)
    if not names:
        return 0.0, 0.0
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(B):
        chosen = [names[rng.randrange(len(names))] for _ in range(len(names))]
        task_means: list[float] = []
        for t in chosen:
            vals = groups[t]
            n = len(vals)
            task_means.append(sum(vals[rng.randrange(n)] for _ in range(n)) / n)
        boots.append(sum(task_means) / len(task_means))
    boots.sort()
    return _percentile(boots, alpha / 2), _percentile(boots, 1 - alpha / 2)


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def task_means(samples: list[dict]) -> dict[str, float]:
    """Mean partial-credit score per task (non-infra samples)."""
    by: dict[str, list[float]] = {}
    for s in samples:
        by.setdefault(s["task"], []).append(s["passed"] / s["total"] if s["total"] else 0.0)
    return {t: statistics.fmean(v) for t, v in by.items()}


def _sample_score(s: dict) -> float:
    return s["passed"] / s["total"] if s.get("total") else 0.0


def _sample_solved(s: dict) -> float:
    return 1.0 if s.get("total") and s["passed"] == s["total"] else 0.0


def summarize(samples: list[dict]) -> dict:
    """Aggregate raw samples into the headline numbers.

    Score = macro mean over tasks of per-task mean pass rate (each task weighs
    equally).  CIs use a two-stage hierarchical bootstrap (tasks, then samples)
    so they do not collapse to zero width when a task has only one sample.
    `solved`, `trunc`, and `pass@1` are macro-averaged per task too.
    """
    if not samples:
        return {"n": 0}

    grouped: dict[str, list[dict]] = {}
    for s in samples:
        grouped.setdefault(s["task"], []).append(s)

    score_groups = {t: [_sample_score(s) for s in g] for t, g in grouped.items()}
    solved_groups = {t: [_sample_solved(s) for s in g] for t, g in grouped.items()}
    trunc_groups = {t: [1.0 if s.get("truncated") else 0.0 for s in g] for t, g in grouped.items()}

    per_task = {t: statistics.fmean(v) for t, v in score_groups.items()}
    per_task_solved = {t: statistics.fmean(v) for t, v in solved_groups.items()}
    per_task_trunc = {t: statistics.fmean(v) for t, v in trunc_groups.items()}
    per_task_pass1 = {
        t: pass_at_k(len(g), sum(1 for s in g if _sample_solved(s)), 1)
        for t, g in grouped.items()
    }

    score = statistics.fmean(per_task.values())
    lo, hi = hierarchical_bootstrap_ci(score_groups)
    solved = statistics.fmean(per_task_solved.values())
    trunc = statistics.fmean(per_task_trunc.values())
    pass1 = statistics.fmean(per_task_pass1.values())
    slo, shi = hierarchical_bootstrap_ci(solved_groups)

    tps = [
        s["decode_tps"]
        for s in samples
        if isinstance(s.get("decode_tps"), (int, float)) and s["decode_tps"]
    ]
    ptps = [
        s["prompt_tps"]
        for s in samples
        if isinstance(s.get("prompt_tps"), (int, float)) and s["prompt_tps"]
    ]
    rchars = [
        s["reasoning_chars"]
        for s in samples
        if isinstance(s.get("reasoning_chars"), (int, float))
    ]
    return {
        "n": len(samples),
        "tasks": len(per_task),
        "score": score,
        "ci_lo": lo,
        "ci_hi": hi,
        "solved": solved,
        "solved_ci": (slo, shi),
        "trunc": trunc,
        "pass@1": pass1,
        "decode_tps": statistics.median(tps) if tps else None,
        "prompt_tps": statistics.median(ptps) if ptps else None,
        "reasoning_chars": statistics.median(rchars) if rchars else None,
        "wall_s": sum(s.get("wall_s", 0.0) for s in samples),
        "per_task": per_task,
    }


def _paired_groups(a: list[dict], b: list[dict]) -> dict[str, list[tuple[float, float]]]:
    """Matched (A, B) sample scores per task, paired by sample order."""
    ga: dict[str, list[float]] = {}
    gb: dict[str, list[float]] = {}
    for s in a:
        ga.setdefault(s["task"], []).append(_sample_score(s))
    for s in b:
        gb.setdefault(s["task"], []).append(_sample_score(s))
    pairs: dict[str, list[tuple[float, float]]] = {}
    for t in sorted(set(ga) & set(gb)):
        pairs[t] = list(zip(ga[t], gb[t]))
    return pairs


def paired_compare(a: list[dict], b: list[dict], B: int = 10000, seed: int = 0) -> dict:
    """Hierarchical paired bootstrap over tasks and matched samples of mean(A)-mean(B)."""
    pairs = _paired_groups(a, b)
    if not pairs:
        return {"delta": 0.0, "lo": 0.0, "hi": 0.0, "verdict": "no common tasks", "tasks": 0}

    names = sorted(pairs)
    task_deltas = {
        t: statistics.fmean(x - y for x, y in ps) for t, ps in pairs.items() if ps
    }
    delta = statistics.fmean(task_deltas.values())
    rng = random.Random(seed)
    boots: list[float] = []
    usable = [t for t in names if pairs[t]]
    for _ in range(B):
        chosen = [usable[rng.randrange(len(usable))] for _ in range(len(usable))]
        means: list[float] = []
        for t in chosen:
            ps = pairs[t]
            ds = [ps[rng.randrange(len(ps))] for _ in range(len(ps))]
            means.append(sum(x - y for x, y in ds) / len(ds))
        boots.append(sum(means) / len(means))
    boots.sort()
    lo = _percentile(boots, 0.025)
    hi = _percentile(boots, 0.975)
    if lo > 0:
        verdict = "A > B"
    elif hi < 0:
        verdict = "B > A"
    else:
        verdict = "no significant difference"
    return {"delta": delta, "lo": lo, "hi": hi, "verdict": verdict, "tasks": len(task_deltas)}
