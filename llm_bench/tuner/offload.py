"""Offload boundary search and VRAM backoff helpers."""

from __future__ import annotations

from llm_bench.backends import unsloth as uc
from llm_bench.tuner.payload import build_load_payload

def _refuse_unmanaged(cfg: dict, cmd: str) -> int | None:
    """Refuse Phase 1 (and explicit loads) on unmanaged or attach-mode backends."""
    backend = str(cfg.get("backend") or "unsloth").lower()
    backend = {"llama.cpp": "llamacpp", "llama-server": "llamacpp", "llama": "llamacpp",
               "strata-engine": "strata"}.get(backend, backend)
    if backend == "openai":
        print("openai backend is unmanaged; skip Phase 1 and run bench.py --backend openai run --tag <tag> directly")
        return 2
    if backend in ("llamacpp", "strata"):
        section = cfg.get(backend)
        manage = section.get("manage", True) if isinstance(section, dict) else True
        if not bool(manage):
            print(
                f"{backend} backend is in attach mode (manage=false); {cmd} cannot apply load settings. "
                f"Set {backend}.manage=true and restart the server."
            )
            return 2
    return None


def row_over_vram(row: dict) -> bool:
    """True when a load failed (or OOMed) because the candidate did not fit."""
    if row.get("status") == "over_vram":
        return True
    err = str(row.get("error") or "").lower()
    return row.get("status") == "load_error" and any(
        token in err for token in ("out of memory", "oom", "vram", "allocation")
    )


def find_min_fitting_offload(
    eval_load_only, lo: int, hi: int, axis: str, *, check_full: bool = True,
    cap_mib: float | None = None,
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

    When `cap_mib` is given and rows carry `resident_mib`, the next probe after
    bisection has bracketed the boundary is predicted by secant interpolation
    between the nearest fitting/over points (resident is near-linear in the
    offload value), clamped inside the bracket; anything degenerate falls back
    to the midpoint. This typically saves 1-3 load-only probes vs pure bisection.
    """
    full = 0 if axis == "moe" else 99
    samples: dict[int, float] = {}
    fit_vals: list[int] = []
    over_vals: list[int] = []

    def _fits(val: int) -> bool:
        row = eval_load_only(val)
        if row.get("status") != "ok" and not row_over_vram(row):
            row = eval_load_only(val, bypass_cache=True)
            if row.get("status") != "ok" and not row_over_vram(row):
                raise RuntimeError(
                    f"Non-VRAM load_error at {axis}={val}: {row.get('error')}"
                )
        res = row.get("resident_mib")
        if isinstance(res, (int, float)) and not isinstance(res, bool):
            samples[val] = float(res)
            (fit_vals if row.get("status") == "ok" else over_vals).append(val)
        return row.get("status") == "ok"

    def _predict(lo_: int, hi_: int) -> int | None:
        if not cap_mib or not fit_vals or not over_vals:
            return None
        if axis == "moe":
            vf, vo = min(fit_vals), max(over_vals)
        else:
            vf, vo = max(fit_vals), min(over_vals)
        if vf == vo or vf not in samples or vo not in samples:
            return None
        rf, ro = samples[vf], samples[vo]
        if ro == rf:
            return None
        pred = vf + (cap_mib - rf) * (vo - vf) / (ro - rf)
        # Aim just inside the fitting side: floor for layers, ceil for moe.
        cand = int(pred // 1) if axis != "moe" else int(-(-pred // 1))
        if lo_ <= cand <= hi_ and cand not in samples:
            return cand
        return None

    if check_full and _fits(full):
        return full

    best: int | None = None
    while lo <= hi:
        mid = _predict(lo, hi)
        if mid is None:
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

