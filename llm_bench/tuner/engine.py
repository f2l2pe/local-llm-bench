"""Multi-stage hardware/config tuner engine (`_cmd_tune_impl`)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from llm_bench import judge
from llm_bench._compat import bench_attr
from llm_bench.backends import unsloth as uc
from llm_bench.config import _atomic_write_json, _collect_env_fingerprint, _fmt_num
from llm_bench.tuner.offload import _refuse_unmanaged, eval_with_backoff, find_min_fitting_offload, row_over_vram
from llm_bench.tuner.payload import build_load_payload
from llm_bench.tuner.probe import (
    MIN_DECODE_TPS_RECHECK_FRACTION,
    SLOW_SCREEN_TPS,
    SLOW_SHOWDOWN_PROBES,
    _measure_probe,
    _quality_gate_decide,
    _run_quality_probe,
    _safe_error,
    screened_max_tokens,
)

DEFAULT_STRATA_VRAM_HEADROOM_MIB = 64
# Finer than the old 1280/2048/2560/... grid; a bracket pass refines the first fit to <=64 MiB.
STRATA_RESERVE_GRID_MIB = (
    1280, 1536, 1792, 2048, 2304, 2560, 2816, 3072, 3328, 3584, 3840,
    4096, 4608, 5120, 6144, 7168, 8192,
)
_CFG_FIELDS = (
    "offload", "n_cpu_moe", "gpu_layers", "kv", "spec", "draft_n",
    "load_mode", "threads", "threads_batch", "moe_cache_mib",
    "moe_cache_cpu_share", "vram_reserve_mib", "spec_cost", "strata_profile",
)


def _is_draft_spec(spec: str | None) -> bool:
    """True for speculative modes driven by a draft model/head (draft_n applies)."""
    return bool(spec) and any(k in spec for k in ("mtp", "dflash", "dspark"))


def _absent_warning(spec: str) -> str:
    if "dflash" in spec:
        return "dflash_no_sidecar_detected"
    if "dspark" in spec:
        return "dspark_no_sidecar_detected"
    return "mtp_no_head_detected"


def _parse_int_list(raw: str) -> list[int] | None:
    try:
        return [int(x.strip()) for x in str(raw).split(",") if x.strip()]
    except (TypeError, ValueError):
        return None


def _cmd_tune_impl(args: argparse.Namespace, cfg: dict) -> int:
    """Phase 1: granular coupled search for the fastest load config under the VRAM cap."""
    if (rc := _refuse_unmanaged(cfg, "tune")) is not None:
        return rc
    axis = args.offload_axis
    if getattr(args, "offload_grid", None):
        offload_grid = _parse_int_list(args.offload_grid)
        if offload_grid is None:
            print("[error] --offload-grid must be a comma-separated list of integers", flush=True)
            return 2
        if not offload_grid:
            print("[error] --offload-grid must contain at least one value", flush=True)
            return 2
    else:
        offload_grid = None
    max_offload_arg = getattr(args, "max_offload", None)
    max_layers = (
        max(offload_grid)
        if offload_grid
        else (max_offload_arg if max_offload_arg is not None else (64 if axis == "moe" else 99))
    )
    if max_offload_arg is not None and not offload_grid:
        max_layers = max(max_layers, max_offload_arg)
    raw_kv_levels = getattr(args, "kv_levels", "") or ""
    kv_levels = [x.strip() for x in str(raw_kv_levels).split(",") if x.strip()]
    if not kv_levels:
        print("[error] --kv-levels must contain at least one level", flush=True)
        return 2
    if not getattr(args, "allow_q4_kv", False):
        kv_levels = [k for k in kv_levels if k != "q4_0"]
    if not kv_levels:
        kv_levels = ["q8_0"]
    raw_spec_modes = getattr(args, "spec_modes", "") or ""
    spec_modes = [x.strip() for x in str(raw_spec_modes).split(",") if x.strip()]
    if not spec_modes:
        print("[error] --spec-modes must contain at least one mode", flush=True)
        return 2
    if cfg.get("backend") == "llamacpp":
        kept = [m for m in spec_modes if "mtp" not in m]
        if len(kept) != len(spec_modes):
            print("[tune] llama.cpp backend: dropping MTP speculative modes (Unsloth-only)", flush=True)
        spec_modes = kept or ["none"]
    is_strata = cfg.get("backend") == "strata"
    min_decode_tps = getattr(args, "min_decode_tps", None)
    strata_profile = getattr(args, "strata_profile", None)
    if is_strata:
        norm_spec_modes: list[str] = []
        for m in spec_modes:
            if m == "ngram":
                continue
            mapped = "mtp" if m == "mtp+ngram" else m
            if mapped not in norm_spec_modes:
                norm_spec_modes.append(mapped)
        spec_modes = norm_spec_modes or ["none"]
        if {x.strip() for x in str(raw_kv_levels).split(",") if x.strip()} == {"q8_0", "f16"}:
            if "k8v4" not in kv_levels:
                kv_levels.append("k8v4")
    draft_n_list = _parse_int_list(args.draft_n)
    if draft_n_list is None:
        print("[error] --draft-n must be a comma-separated list of integers", flush=True)
        return 2
    if not draft_n_list:
        print("[error] --draft-n must contain at least one value", flush=True)
        return 2
    if any(n <= 0 for n in draft_n_list):
        print("[error] --draft-n values must be positive integers", flush=True)
        return 2
    raw_load_modes = getattr(args, "load_modes", "") or ""
    load_modes = [x.strip() for x in str(raw_load_modes).split(",") if x.strip()]
    if not load_modes:
        print("[error] --load-modes must contain at least one mode", flush=True)
        return 2
    threads_arg = getattr(args, "threads", None)
    if threads_arg:
        threads_list = _parse_int_list(threads_arg)
        if threads_list is None:
            print("[error] --threads must be a comma-separated list of integers", flush=True)
            return 2
        if any(t <= 0 for t in threads_list):
            print("[error] --threads values must be positive integers", flush=True)
            return 2
    else:
        threads_list = []
    threads_batch = getattr(args, "threads_batch", None)
    cpu_cnt = os.cpu_count() or 8
    max_t = max(2, min(16, cpu_cnt - 2))
    default_thread_sweep = sorted({max(2, int(round(max_t * f))) for f in (0.5, 0.75, 1.0)})

    moe_cache_arg = getattr(args, "moe_cache_mib", None)
    moe_cache_cpu_share = getattr(args, "moe_cache_cpu_share", None)
    moe_cache_levels: list[str | None] = []
    if moe_cache_arg:
        for tok in str(moe_cache_arg).split(","):
            v = tok.strip()
            if not v:
                continue
            norm = None if v.lower() in ("off", "none", "0") else v
            if norm not in moe_cache_levels:
                moe_cache_levels.append(norm)

    headroom_arg = getattr(args, "vram_headroom_mib", None)
    if headroom_arg is None:
        vram_headroom_mib = DEFAULT_STRATA_VRAM_HEADROOM_MIB if is_strata else 0
    else:
        try:
            vram_headroom_mib = int(headroom_arg)
        except (TypeError, ValueError):
            print("[error] --vram-headroom-mib must be an integer", flush=True)
            return 2
        if vram_headroom_mib < 0:
            print("[error] --vram-headroom-mib must be >= 0", flush=True)
            return 2
    effective_vram_cap_mib = int(args.vram_cap_mib) - vram_headroom_mib

    fast = bool(getattr(args, "fast", False))
    base_probes = int(args.probes)
    run_probes = 1 if (fast and base_probes > 1) else base_probes
    base_refine_passes = int(getattr(args, "max_refine_passes", 2))
    run_refine_passes = min(base_refine_passes, 1) if fast else base_refine_passes
    base_showdown_probes = int(args.showdown_probes)
    run_showdown_probes = 1 if (fast and base_showdown_probes > 1) else base_showdown_probes

    def _float_arg(name: str, default: float | None) -> float | None:
        val = getattr(args, name, None)
        return default if val is None else float(val)

    better_margin = _float_arg("better_margin", None)
    if better_margin is None:
        better_margin = 0.03 if base_probes <= 2 else 0.02
    q4_turn_margin = _float_arg("q4_turn_margin", 0.06)
    # f16 keeps its quality preference, but must not be slower to displace q8_0
    # (previously -0.01 let it win while up to 1% slower, spending VRAM for nothing).
    f16_turn_margin = _float_arg("f16_turn_margin", 0.0)
    showdown_q4_win_margin = _float_arg("showdown_q4_win_margin", 0.06)
    showdown_f16_tolerance = _float_arg("showdown_f16_tolerance", 0.005)
    tuning_margins = {
        "better_margin": float(better_margin),
        "q4_turn_margin": float(q4_turn_margin),
        "f16_turn_margin": float(f16_turn_margin),
        "showdown_q4_win_margin": float(showdown_q4_win_margin),
        "showdown_f16_tolerance": float(showdown_f16_tolerance),
    }

    rows: list[dict] = []
    seen: dict[tuple, dict] = {}
    q8_baseline_probe: dict | None = None
    try:
        screen_max_tokens = max(0, int(getattr(args, "screen_max_tokens", 0) or 0))
    except (TypeError, ValueError):
        print("[error] --screen-max-tokens must be a non-negative integer", flush=True)
        return 2
    # Set once a timed row measures below SLOW_SCREEN_TPS; screening stages
    # then generate fewer tokens per probe (showdown always full length).
    screen_active = False
    judge_cfg = judge.resolve_judge_config(cfg) if getattr(args, "quality_gate", False) else None

    probe_sig = {
        "model": args.model,
        "quant": args.quant,
        "backend": cfg.get("backend") or "unsloth",
        "offload_axis": axis,
        "offload_grid": list(offload_grid) if offload_grid else None,
        "max_offload": max_layers,
        "ctx": args.ctx,
        "probes": base_probes,
        "run_probes": run_probes,
        "max_tokens": args.max_tokens,
        "screen_max_tokens": screen_max_tokens,
        "slow_screen_tps": SLOW_SCREEN_TPS if screen_max_tokens > 0 else None,
        "temp": args.temp,
        "seed": args.seed,
        "reasoning_effort": getattr(args, "reasoning_effort", None),
        "top_p": getattr(args, "top_p", None),
        "top_k": getattr(args, "top_k", None),
        "min_p": getattr(args, "min_p", None),
        "presence_penalty": getattr(args, "presence_penalty", None),
        "objective_prefill_tok": args.objective_prefill_tok,
        "objective_decode_tok": args.objective_decode_tok,
        "long_prefill_probe": bool(args.long_prefill_probe),
        "quality_gate": bool(getattr(args, "quality_gate", False)),
        "kv_levels": list(kv_levels),
        "spec_modes": list(spec_modes),
        "draft_n": list(draft_n_list),
        "load_modes": list(load_modes),
        "threads": list(threads_list) if threads_list else None,
        "threads_batch": threads_batch,
        "moe_cache_mib": moe_cache_arg,
        "moe_cache_cpu_share": moe_cache_cpu_share,
        "vram_cap_mib": args.vram_cap_mib,
        "vram_headroom_mib": vram_headroom_mib,
        "effective_vram_cap_mib": effective_vram_cap_mib,
        "max_refine_passes": base_refine_passes,
        "run_refine_passes": run_refine_passes,
        "showdown_top_k": args.showdown_top_k,
        "showdown_probes": base_showdown_probes,
        "run_showdown_probes": run_showdown_probes,
        "fast": fast,
        "strata_profile": strata_profile,
        "yarn_orig_ctx": getattr(args, "yarn_orig_ctx", None),
        "tuning_margins": tuning_margins,
    }
    if min_decode_tps is not None:
        probe_sig["min_decode_tps"] = float(min_decode_tps)

    def make_cfg(
        offload_val: int,
        kv: str,
        spec: str,
        draft_n: int | None,
        load_mode: str,
        threads: int,
        moe_cache_mib: str | None = None,
        moe_cache_share: float | None = None,
        vram_reserve_mib: int | None = None,
        spec_cost: bool | None = None,
    ) -> dict:
        n_cpu_moe = offload_val if axis == "moe" else 0
        gpu_layers = 99 if axis == "moe" else offload_val
        eff_draft = draft_n if _is_draft_spec(spec) else None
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
            "moe_cache_mib": moe_cache_mib,
            "moe_cache_cpu_share": moe_cache_share if moe_cache_mib else None,
            "vram_reserve_mib": vram_reserve_mib,
            "spec_cost": spec_cost,
            "strata_profile": strata_profile,
        }

    def _cfg_from(base: dict, **overrides) -> dict:
        """Derive a candidate from `base`, preserving every load/payload field."""
        c = {field: base.get(field) for field in _CFG_FIELDS}
        c["strata_profile"] = base.get("strata_profile") or strata_profile
        c.update(overrides)
        if "offload" in overrides:
            if "n_cpu_moe" not in overrides:
                c["n_cpu_moe"] = c["offload"] if axis == "moe" else 0
            if "gpu_layers" not in overrides:
                c["gpu_layers"] = 99 if axis == "moe" else c["offload"]
        if not _is_draft_spec(c.get("spec")):
            c["draft_n"] = None
        if not c.get("moe_cache_mib"):
            c["moe_cache_cpu_share"] = None
        return c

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
            moe_cache_mib=c.get("moe_cache_mib"),
            moe_cache_cpu_share=c.get("moe_cache_cpu_share"),
            vram_reserve_mib=c.get("vram_reserve_mib"),
            spec_cost=c.get("spec_cost"),
            strata_profile=c.get("strata_profile"),
        )

    def _key(c: dict) -> tuple:
        return (
            c["n_cpu_moe"], c["gpu_layers"], c["kv"], c["spec"], c["draft_n"],
            c["load_mode"], c["threads"], c.get("threads_batch"),
            c.get("moe_cache_mib"), c.get("moe_cache_cpu_share"),
            c.get("vram_reserve_mib"), c.get("spec_cost"),
            c.get("strata_profile"),
        )

    def _load_key(c: dict) -> tuple:
        # Load-only checks live in their own cache namespace: a cached load-only
        # row has no timings and must never be returned as a timed candidate.
        return ("load",) + _key(c)

    def _valid_row_cfg(r: dict) -> bool:
        return isinstance(r, dict) and all(
            k in r for k in ("offload", "n_cpu_moe", "gpu_layers", "kv", "spec", "load_mode", "threads")
        )

    def _cacheable_row(r: dict) -> bool:
        if r.get("status") in ("load_error", "probe_error"):
            return False
        warning = str(r.get("warning") or "")
        if warning.startswith("quality_judge_error:"):
            return False
        if warning == "quality_gate_missing_baseline":
            return False
        return r.get("status") in ("ok", "over_vram", "below_min_tps", "quality_failed")

    def _cacheable_load_row(r: dict) -> bool:
        return r.get("status") in ("ok", "over_vram")

    def _label(stage: str, c: dict) -> str:
        mc_str = f" moe_cache={c['moe_cache_mib']}" if c.get("moe_cache_mib") else ""
        vr_str = f" vram_res={c['vram_reserve_mib']}" if c.get("vram_reserve_mib") is not None else ""
        sc_str = f" spec_cost={int(bool(c['spec_cost']))}" if c.get("spec_cost") is not None else ""
        return (
            f"[{stage}] kv={c['kv']} spec={c['spec']} draft_n={c['draft_n']} "
            f"moe={c['n_cpu_moe']} gl={c['gpu_layers']} load={c['load_mode']} "
            f"t={c['threads']}/tb={c.get('threads_batch')}{mc_str}{vr_str}{sc_str}"
        )

    def _force_q8_baseline(source_cfg: dict, include_reasoning: bool) -> dict | None:
        q8_cfg = _cfg_from(source_cfg, kv="q8_0")
        try:
            st = uc.load_model(cfg["base_url"], cfg["api_key"], _payload_for(q8_cfg))
            meta = uc.extract_status_meta(st)
            if meta.get("resident_mib") is None:
                meta = uc.extract_status_meta(uc.get_status(cfg["base_url"], cfg["api_key"]))
            baseline_mib = meta.get("resident_mib")
            if isinstance(baseline_mib, (int, float)) and not isinstance(baseline_mib, bool) and baseline_mib > effective_vram_cap_mib:
                print(
                    f"[warn] quality gate q8_0 baseline over VRAM: {baseline_mib} > "
                    f"{effective_vram_cap_mib} MiB",
                    flush=True,
                )
                return None
            q8_model_id = meta.get("model_id") or args.model
            return _run_quality_probe(cfg, q8_model_id, include_reasoning=include_reasoning)
        except Exception as exc:
            print(f"[warn] quality gate q8_0 baseline failed: {_safe_error(exc)}", flush=True)
            return None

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
            err = _safe_error(exc)
            row = {
                **base_row, "resident_mib": None, "decode_tps": None, "prompt_tps": None,
                "wall_s": None, "turn_s": None, "status": "load_error", "error": err,
            }
            rows.append(row)
            # Transient load errors are not cached so a later retry can succeed.
            _save_checkpoint()
            print(f"{_label(stage, c)} | load_error: {err}", flush=True)
            return row

        res_mib = meta.get("resident_mib")
        if res_mib is not None and res_mib > effective_vram_cap_mib:
            row = {
                **base_row, "resident_mib": res_mib, "decode_tps": None, "prompt_tps": None,
                "wall_s": None, "turn_s": None, "status": "over_vram",
            }
            rows.append(row)
            seen[key] = row
            _save_checkpoint()
            print(
                f"{_label(stage, c)} | resident={res_mib} > {effective_vram_cap_mib} MiB (over_vram)",
                flush=True,
            )
            return row

        row = {
            **base_row, "resident_mib": res_mib, "decode_tps": None, "prompt_tps": None,
            "wall_s": None, "turn_s": None, "status": "ok",
        }
        if res_mib is None:
            row["warning"] = "vram_unknown"
        rows.append(row)
        seen[key] = row
        _save_checkpoint()
        print(f"{_label(stage, c)} | resident={_fmt_num(res_mib)} MiB (fits)", flush=True)
        return row

    def _validate_measured(measured: dict) -> None:
        if not isinstance(measured, dict):
            raise RuntimeError("probe returned no result")
        decode = measured.get("decode_tps")
        turn = measured.get("turn_s")
        if not isinstance(decode, (int, float)) or isinstance(decode, bool) or decode <= 0:
            raise RuntimeError("probe returned missing or nonpositive decode throughput")
        if not isinstance(turn, (int, float)) or isinstance(turn, bool) or turn <= 0:
            raise RuntimeError("probe returned missing or nonpositive turn time")

    def eval_candidate(stage: str, c: dict, *, probes_override: int | None = None,
                       bypass_cache: bool = False) -> dict:
        """Load + timed probes. Returns the cached row verbatim (never `None`)."""
        nonlocal q8_baseline_probe, screen_active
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
            err = _safe_error(exc)
            row = {
                **base_row, "resident_mib": None, "decode_tps": None, "prompt_tps": None,
                "wall_s": None, "turn_s": None, "status": "load_error", "error": err,
            }
            rows.append(row)
            # Transient load errors are not cached so a later retry can succeed.
            _save_checkpoint()
            print(f"{_label(stage, c)} | load_error: {err}", flush=True)
            return row

        load_resident_mib = meta.get("resident_mib")
        if load_resident_mib is not None and load_resident_mib > effective_vram_cap_mib:
            row = {
                **base_row,
                "load_resident_mib": load_resident_mib,
                "post_probe_resident_mib": None,
                "resident_mib": load_resident_mib, "decode_tps": None, "prompt_tps": None,
                "wall_s": None, "turn_s": None, "status": "over_vram",
            }
            rows.append(row)
            if not bypass_cache and _cacheable_row(row):
                seen[key] = row
            _save_checkpoint()
            print(
                f"{_label(stage, c)} | resident={load_resident_mib} > {effective_vram_cap_mib} MiB (over_vram)",
                flush=True,
            )
            return row

        model_id = meta.get("model_id") or args.model
        measure_tokens = screened_max_tokens(stage, args.max_tokens, screen_max_tokens, screen_active)
        screened = measure_tokens < args.max_tokens
        measure_probes = probes_override if probes_override is not None else run_probes
        measure_fn = bench_attr("_measure_probe", _measure_probe)
        recheck_used = False
        try:
            measured = measure_fn(
                cfg, model_id, measure_probes,
                measure_tokens, args.temp, args.reasoning_effort,
                args.seed, top_p=getattr(args, "top_p", None), top_k=getattr(args, "top_k", None),
                min_p=getattr(args, "min_p", None),
                presence_penalty=getattr(args, "presence_penalty", None),
                prefill_tok=args.objective_prefill_tok,
                decode_tok=args.objective_decode_tok,
                long_prefill_probe=args.long_prefill_probe,
                ctx=args.ctx,
            )
            _validate_measured(measured)
            if min_decode_tps is not None and float(min_decode_tps) > 0:
                decode_now = float(measured["decode_tps"])
                near = abs(decode_now - float(min_decode_tps)) <= (
                    float(min_decode_tps) * MIN_DECODE_TPS_RECHECK_FRACTION
                )
                if near:
                    recheck_probes = max(2, int(measure_probes) + 2)
                    try:
                        rechecked = measure_fn(
                            cfg, model_id, recheck_probes,
                            measure_tokens, args.temp, args.reasoning_effort,
                            args.seed + 1000, top_p=getattr(args, "top_p", None),
                            top_k=getattr(args, "top_k", None),
                            min_p=getattr(args, "min_p", None),
                            presence_penalty=getattr(args, "presence_penalty", None),
                            prefill_tok=args.objective_prefill_tok,
                            decode_tok=args.objective_decode_tok,
                            long_prefill_probe=args.long_prefill_probe,
                            ctx=args.ctx,
                        )
                        _validate_measured(rechecked)
                        measured = rechecked
                        recheck_used = True
                    except Exception as exc:
                        print(
                            f"[warn] near-threshold recheck failed: {_safe_error(exc)}",
                            flush=True,
                        )
        except Exception as exc:
            err = _safe_error(exc)
            row = {
                **base_row,
                "load_resident_mib": load_resident_mib,
                "post_probe_resident_mib": None,
                "resident_mib": load_resident_mib,
                "decode_tps": None, "prompt_tps": None, "wall_s": None, "turn_s": None,
                "mid_prompt_tps": None,
                "status": "probe_error", "error": err,
            }
            if load_resident_mib is None:
                row["warning"] = "vram_unknown"
            rows.append(row)
            # Probe failures are transient and must not poison the cache.
            _save_checkpoint()
            print(f"{_label(stage, c)} | probe_error: {err}", flush=True)
            return row

        if not screen_active and float(measured["decode_tps"]) < SLOW_SCREEN_TPS:
            screen_active = True
            if screen_max_tokens > 0:
                print(
                    f"[tune] slow model detected (decode={measured['decode_tps']} tok/s < "
                    f"{SLOW_SCREEN_TPS:g}); screening probes capped at "
                    f"{screened_max_tokens(stage, args.max_tokens, screen_max_tokens, True)} tokens",
                    flush=True,
                )
        measured_meta = measured.get("meta") if isinstance(measured.get("meta"), dict) else {}
        post_probe_resident_mib = measured_meta.get("resident_mib")
        vram_readings = [v for v in (load_resident_mib, post_probe_resident_mib) if v is not None]
        peak_resident_mib = max(vram_readings) if vram_readings else None
        row = {
            **base_row,
            "load_resident_mib": load_resident_mib,
            "post_probe_resident_mib": post_probe_resident_mib,
            "resident_mib": peak_resident_mib,
            "decode_tps": measured["decode_tps"],
            "prompt_tps": measured.get("prompt_tps"),
            "wall_s": measured.get("wall_s"),
            "turn_s": measured["turn_s"],
            "mid_prompt_tps": measured.get("mid_prompt_tps"),
            "status": "ok",
        }
        if "mid_prompt_skipped" in measured:
            row["mid_prompt_skipped"] = bool(measured.get("mid_prompt_skipped"))
        if measured.get("mid_prompt_rechecked"):
            row["mid_prompt_rechecked"] = True
        if screened:
            row["screened"] = True
            row["measure_max_tokens"] = measure_tokens
        if recheck_used:
            row["recheck_probes"] = recheck_probes
        if peak_resident_mib is None:
            row["warning"] = "vram_unknown"
        if peak_resident_mib is not None and peak_resident_mib > effective_vram_cap_mib:
            row["status"] = "over_vram"
            row["turn_s"] = None
            print(
                f"{_label(stage, c)} | peak resident={peak_resident_mib} > "
                f"{effective_vram_cap_mib} MiB (over_vram at generation peak)",
                flush=True,
            )
        if min_decode_tps is not None and row.get("status") == "ok":
            if float(row["decode_tps"]) < float(min_decode_tps):
                row["status"] = "below_min_tps"
                row["turn_s"] = None
                row["warning"] = f"decode_tps<{min_decode_tps}"
        if getattr(args, "quality_gate", False) and row.get("status") == "ok":
            include_reasoning = judge_cfg is not None
            if c["kv"] == "q8_0" and q8_baseline_probe is None:
                q8_baseline_probe = _run_quality_probe(cfg, model_id, include_reasoning=include_reasoning)
            elif c["kv"] == "q4_0":
                q4_probe: dict | None = None
                if q8_baseline_probe is None:
                    q8_baseline_probe = _force_q8_baseline(c, include_reasoning)
                    try:
                        # The baseline load replaced the candidate; restore the q4 candidate
                        # before probing its quality.
                        uc.load_model(cfg["base_url"], cfg["api_key"], _payload_for(c))
                    except Exception as exc:
                        print(
                            f"[warn] failed to reload q4 candidate after q8_0 baseline: "
                            f"{_safe_error(exc)}",
                            flush=True,
                        )
                        q4_probe = {}
                    else:
                        q4_probe = _run_quality_probe(
                            cfg, model_id, include_reasoning=include_reasoning,
                        )
                if q4_probe is None:
                    q4_probe = _run_quality_probe(cfg, model_id, include_reasoning=include_reasoning)
                _quality_gate_decide(row, c, q8_baseline_probe, q4_probe, judge_cfg)
        rows.append(row)
        if not bypass_cache and _cacheable_row(row):
            seen[key] = row
        _save_checkpoint()
        print(
            f"{_label(stage, c)} | resident={_fmt_num(peak_resident_mib)} MiB | "
            f"decode={row['decode_tps']} tok/s | prompt={_fmt_num(row['prompt_tps'])} tok/s | "
            f"turn={_fmt_num(row['turn_s'])} s",
            flush=True,
        )
        return row

    def _better(cand: dict, incumbent: dict | None, margin: float = better_margin) -> bool:
        if cand.get("status") == "below_min_tps" and isinstance(cand.get("decode_tps"), (int, float)):
            if incumbent is None:
                return False
            if incumbent.get("status") == "below_min_tps" and isinstance(incumbent.get("decode_tps"), (int, float)):
                return cand["decode_tps"] > incumbent["decode_tps"] * (1.0 + max(0.0, margin))
            return False
        if cand.get("status") != "ok" or cand.get("turn_s") is None:
            return False
        if incumbent is None or incumbent.get("status") != "ok" or incumbent.get("turn_s") is None:
            return True
        eff_margin = margin
        if cand.get("kv") == "q4_0" and incumbent.get("kv") != "q4_0":
            eff_margin = q4_turn_margin
        elif cand.get("kv") == "f16" and incumbent.get("kv") != "f16":
            eff_margin = f16_turn_margin
        return cand["turn_s"] < incumbent["turn_s"] * (1.0 - eff_margin)

    base_kv = "q8_0" if "q8_0" in kv_levels else kv_levels[0]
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
                if data.get("model") != args.model or data.get("quant") != args.quant:
                    print(f"[resume] ignoring {src}: model/quant mismatch", flush=True)
                elif data.get("probe_sig") != probe_sig:
                    print(f"[resume] ignoring {src}: probe signature mismatch", flush=True)
                else:
                    restored = [
                        r for r in data.get("rows", [])
                        if isinstance(r, dict) and _valid_row_cfg(r)
                    ]
                    rows.extend(restored)
                    for r in restored:
                        if r.get("stage") in ("offload_bs", "spec_baseline", "spec_mtp_check"):
                            if _cacheable_load_row(r):
                                seen[_load_key(r)] = r
                        elif r.get("stage") != "showdown" and _cacheable_row(r):
                            seen[_key(r)] = r
                    print(f"[resume] restored {len(restored)} rows from {src}", flush=True)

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
            if row.get("status") == "below_min_tps":
                break
            if _better(row, best):
                best = row

    if is_strata:
        pending_fail: int | None = None
        for res_mib in STRATA_RESERVE_GRID_MIB:
            row = eval_candidate(
                "strata_fit",
                make_cfg(0, base_kv, base_spec, base_draft, base_load, base_threads, vram_reserve_mib=res_mib),
            )
            if row.get("status") == "ok":
                best = row
                if pending_fail is not None:
                    lo, hi = pending_fail, res_mib
                    while hi - lo > 64:
                        mid = (lo + hi) // 2
                        mid_row = eval_candidate(
                            "strata_fit",
                            make_cfg(
                                0, base_kv, base_spec, base_draft, base_load, base_threads,
                                vram_reserve_mib=mid,
                            ),
                        )
                        if mid_row.get("status") == "ok":
                            best = mid_row
                            hi = mid
                        elif mid_row.get("status") == "below_min_tps":
                            break
                        else:
                            lo = mid
                break
            if row.get("status") == "below_min_tps":
                break
            pending_fail = res_mib
    elif offload_grid:
        # An explicit grid is authoritative: evaluate exactly these values, best first.
        grid_sorted = sorted(set(offload_grid), reverse=(axis == "layers"))
        for val in grid_sorted:
            row = eval_candidate(
                "offload", make_cfg(val, base_kv, base_spec, base_draft, base_load, base_threads)
            )
            if _better(row, best):
                best = row
    else:
        try:
            m_min = bench_attr("find_min_fitting_offload", find_min_fitting_offload)(
                _load_at_offload, 1, max(1, max_layers), axis,
                cap_mib=float(effective_vram_cap_mib),
            )
        except Exception as exc:
            print(f"[tune] offload search failed: {_safe_error(exc)}", flush=True)
            m_min = None
        if m_min is not None and m_min == full_offload:
            # 100% GPU fits: skip the offload sweep entirely.
            best = eval_candidate(
                "offload",
                make_cfg(full_offload, base_kv, base_spec, base_draft, base_load, base_threads),
            )
            if best.get("status") != "ok":
                # Full-GPU load fit but generation/probe OOMed: search below full GPU.
                best = None
                try:
                    m_min = bench_attr("find_min_fitting_offload", find_min_fitting_offload)(
                        _load_at_offload, 1, max(1, max_layers), axis, check_full=False,
                        cap_mib=float(effective_vram_cap_mib),
                    )
                except Exception as exc:
                    print(f"[tune] offload search failed: {_safe_error(exc)}", flush=True)
                    m_min = None
        if best is None and m_min is not None:
            _probe_around(m_min)

    def _fail_no_fitting() -> int:
        out_data = {
            "tag": args.tag, "model": args.model, "quant": args.quant,
            "vram_cap_mib": args.vram_cap_mib,
            "vram_headroom_mib": vram_headroom_mib,
            "effective_vram_cap_mib": effective_vram_cap_mib,
            "fast": fast,
            "tuning_margins": tuning_margins,
            "failed": True,
            "best": None, "best_payload": None,
            "probe_sig": probe_sig,
            "env": _collect_env_fingerprint(cfg),
            "rows": rows,
            **({"min_decode_tps": min_decode_tps} if min_decode_tps is not None else {}),
        }
        _atomic_write_json(out_file, out_data)
        if partial_file.exists():
            partial_file.unlink()
        print(f"No fitting config found for {args.tag}; saved {out_file}", flush=True)
        if min_decode_tps is not None:
            fastest = max(
                (
                    r["decode_tps"] for r in rows
                    if r.get("status") in ("ok", "below_min_tps")
                    and isinstance(r.get("decode_tps"), (int, float))
                ),
                default=None,
            )
            print(f"[tune] No config met min_decode_tps={min_decode_tps} (fastest observed: {fastest} tok/s)", flush=True)
        return 1

    if best is None and min_decode_tps is not None:
        slow_fits = [
            r for r in rows
            if r.get("status") == "below_min_tps" and isinstance(r.get("decode_tps"), (int, float))
        ]
        if slow_fits:
            # Keep the fastest VRAM-fitting row as a seed so later stages (MTP, threads, moe_cache)
            # get a chance to lift decode_tps above min_decode_tps before failing.
            best = max(slow_fits, key=lambda r: r["decode_tps"])

    if best is None:
        return _fail_no_fitting()

    # ---------------------------------------------------------- Stage 1b: KV quantization
    for kv in kv_levels:
        if kv == best["kv"]:
            continue
        cand = _cfg_from(best, kv=kv)
        if is_strata:
            row = eval_candidate("kv", cand)
        else:
            row = bench_attr("eval_with_backoff", eval_with_backoff)(eval_candidate, "kv", cand, axis)
        if _better(row, best):
            best = row
    # The Gate 2 judge is only needed for q4_0 quality checks, which all happen in the KV
    # stage above. Free its RAM now; a later showdown re-run restarts it on demand.
    if judge_cfg is not None:
        judge.stop_managed_judge()

    # ---------------------------------------------------------- Stage 1c: speculative decoding
    sweep = threads_list if threads_list else default_thread_sweep
    skip_sweep = bool(threads_arg) and len(sweep) == 1 and threads_batch is None
    eff_threads_batch = threads_batch if threads_batch is not None else max_t
    mtp_no_head = False
    dflash_absent = False
    dspark_absent = False

    def _eval_spec_and_draft(spec_stage: str, draft_stage: str) -> None:
        nonlocal best, mtp_no_head, dflash_absent, dspark_absent
        draft_won = False
        for spec in spec_modes:
            if spec == best["spec"]:
                continue
            if mtp_no_head and "mtp" in spec:
                continue
            if dflash_absent and "dflash" in spec:
                continue
            if dspark_absent and "dspark" in spec:
                continue
            cand = _cfg_from(best, spec=spec, draft_n=best.get("draft_n") or base_draft)
            if _is_draft_spec(spec):
                # Load-only drafter check first: a missing MTP head / sidecar
                # shows up as a ~0 MiB resident delta vs spec=none, sparing a
                # full timed probe.
                mtp_load = eval_load_only("spec_mtp_check", cand)
                delta = None
                if mtp_load.get("status") == "ok":
                    # Only precheck when the candidate fits at this offload; if it
                    # needs backoff, the post-probe delta check below still applies.
                    base_cfg = _cfg_from(cand, spec="none", draft_n=None)
                    base_load = eval_load_only("spec_baseline", base_cfg)
                    if isinstance(mtp_load.get("resident_mib"), (int, float)) and isinstance(
                        base_load.get("resident_mib"), (int, float)
                    ):
                        delta = mtp_load["resident_mib"] - base_load["resident_mib"]
                if delta is not None and abs(delta) < 16:
                    warning = _absent_warning(spec)
                    if "dflash" in spec:
                        dflash_absent = True
                    elif "dspark" in spec:
                        dspark_absent = True
                    else:
                        mtp_no_head = True
                    print(
                        f"[{spec_stage}] {spec}: resident delta {delta:g} MiB vs none "
                        f"-> {warning} (load-only precheck, skipping timed probe)",
                        flush=True,
                    )
                    rows.append({
                        "stage": spec_stage, **cand,
                        "load_resident_mib": mtp_load.get("resident_mib"),
                        "post_probe_resident_mib": None,
                        "resident_mib": mtp_load.get("resident_mib"),
                        "decode_tps": None, "prompt_tps": None, "wall_s": None,
                        "turn_s": None, "mid_prompt_tps": None,
                        "status": "ok" if mtp_load.get("status") == "ok" else mtp_load.get("status"),
                        "warning": warning,
                        "mtp_resident_delta_mib": delta,
                    })
                    _save_checkpoint()
                    continue
            row = bench_attr("eval_with_backoff", eval_with_backoff)(eval_candidate, spec_stage, cand, axis)
            if row.get("status") not in ("ok", "below_min_tps"):
                continue

            backed_off_to_cpu = (
                (axis == "moe" and row["n_cpu_moe"] > 0)
                or (axis == "layers" and row["gpu_layers"] < 99)
            )
            if (
                backed_off_to_cpu
                and not skip_sweep
                and row["threads"] == base_threads
                and row.get("threads_batch") is None
            ):
                th_cand = _cfg_from(row, threads=sweep[0], threads_batch=eff_threads_batch)
                th_row = eval_candidate(spec_stage, th_cand)
                if (
                    th_row.get("status") == "ok"
                    and th_row.get("turn_s") is not None
                    and (row.get("turn_s") is None or th_row["turn_s"] < row["turn_s"])
                ):
                    row = th_row

            candidate_active = True
            if _is_draft_spec(spec):
                base_cfg = _cfg_from(row, spec="none", draft_n=None)
                base_row = eval_load_only("spec_baseline", base_cfg)
                delta = None
                if isinstance(row.get("resident_mib"), (int, float)) and isinstance(
                    base_row.get("resident_mib"), (int, float)
                ):
                    delta = row["resident_mib"] - base_row["resident_mib"]
                row["mtp_resident_delta_mib"] = delta
                if delta is not None and abs(delta) < 16:
                    warning = _absent_warning(spec)
                    row["warning"] = warning
                    candidate_active = False
                    if "dflash" in spec:
                        dflash_absent = True
                    elif "dspark" in spec:
                        dspark_absent = True
                    else:
                        mtp_no_head = True
                    print(
                        f"[{spec_stage}] {spec}: resident delta 0 MiB vs none -> "
                        f"{warning} (skipping draft_n sweep)",
                        flush=True,
                    )

            if candidate_active and _better(row, best):
                best = row
                draft_won = _is_draft_spec(spec)

        if _is_draft_spec(best["spec"]) and draft_won:
            for dn in draft_n_list:
                if dn == best["draft_n"]:
                    continue
                cand = _cfg_from(best, draft_n=dn)
                row = bench_attr("eval_with_backoff", eval_with_backoff)(eval_candidate, draft_stage, cand, axis)
                if _better(row, best, margin=0.0):
                    best = row

    if is_strata:
        for spec in spec_modes:
            if spec == best["spec"]:
                continue
            cand = _cfg_from(best, spec=spec, draft_n=best.get("draft_n") or base_draft)
            row = eval_candidate("spec", cand)
            if _better(row, best):
                best = row
        if _is_draft_spec(best["spec"]):
            for dn in draft_n_list:
                if dn == best["draft_n"]:
                    continue
                cand = _cfg_from(best, draft_n=dn)
                row = eval_candidate("draft_n", cand)
                if _better(row, best, margin=0.0):
                    best = row
            for sc in (True, False):
                if sc == best.get("spec_cost"):
                    continue
                cand = _cfg_from(best, spec_cost=sc)
                row = eval_candidate("spec_cost", cand)
                if _better(row, best, margin=0.0):
                    best = row
    else:
        _eval_spec_and_draft("spec", "draft_n")

    # ---------------------------------------------------------- Stage 3b: load mode
    if not is_strata:
        for lm in load_modes:
            if lm == best["load_mode"]:
                continue
            cand = _cfg_from(best, load_mode=lm)
            row = bench_attr("eval_with_backoff", eval_with_backoff)(eval_candidate, "load_mode", cand, axis)
            if _better(row, best):
                best = row

        # ---------------------------------------------------------- Stage 4: thread decoupling
        has_cpu_offload = (best["n_cpu_moe"] > 0) or (axis == "layers" and best["gpu_layers"] < 99)
        if has_cpu_offload:
            # An explicit single --threads override means "use this" not "sweep it".
            if skip_sweep:
                best["threads_batch"] = None
            else:
                for th in sweep:
                    if th == best["threads"] and eff_threads_batch == best.get("threads_batch"):
                        continue
                    cand = _cfg_from(best, threads=th, threads_batch=eff_threads_batch)
                    row = bench_attr("eval_with_backoff", eval_with_backoff)(eval_candidate, "threads", cand, axis)
                    if _better(row, best, margin=0.0):
                        best = row
        else:
            # 100% GPU: decode threads are irrelevant, but batch (prefill)
            # threads measurably move prompt throughput on some builds, so
            # sweep threads_batch at the fixed decode-thread count.
            best["threads"] = threads_list[0] if threads_list else 6
            if not skip_sweep:
                for tb in sweep:
                    if tb == best.get("threads_batch"):
                        continue
                    cand = _cfg_from(best, threads_batch=tb)
                    row = bench_attr("eval_with_backoff", eval_with_backoff)(eval_candidate, "threads", cand, axis)
                    if _better(row, best, margin=0.0):
                        best = row

        # ---------------------------------------------------------- Stage 4b: MoE expert GPU cache
        if axis == "moe" and best["n_cpu_moe"] > 0 and moe_cache_levels:
            for mc in moe_cache_levels:
                mc_share = moe_cache_cpu_share if mc else None
                if mc == best.get("moe_cache_mib") and mc_share == best.get("moe_cache_cpu_share"):
                    continue
                cand = _cfg_from(best, moe_cache_mib=mc, moe_cache_cpu_share=mc_share)
                row = bench_attr("eval_with_backoff", eval_with_backoff)(eval_candidate, "moe_cache", cand, axis)
                if _better(row, best, margin=0.0):
                    best = row

    # ---------------------------------------------------------- Stage 5: coupled refinement
    def make_cfg_from_row(r: dict) -> dict:
        return _cfg_from(r)

    if not is_strata:
        for _pass in range(run_refine_passes):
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
                cand = _cfg_from(best, offload=val)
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
                    cand = _cfg_from(best, offload=val)
                    row = eval_candidate("refine_offload", cand)
                    if (
                        axis == "layers"
                        and anchor_load_mib is not None
                        and row.get("load_resident_mib") == anchor_load_mib
                    ):
                        break
                    if row.get("status") == "below_min_tps":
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
                        cand = _cfg_from(best, threads=th, threads_batch=eff_threads_batch)
                        row = bench_attr("eval_with_backoff", eval_with_backoff)(eval_candidate, "refine_threads", cand, axis)
                        if _better(row, best, margin=0.0):
                            best = row

            if _key(best) == prev_key:
                break

    if best.get("status") != "ok" or best.get("turn_s") is None:
        return _fail_no_fitting()

    # ---------------------------------------------------------- Stage 6: top-K showdown
    unique_ok: dict[tuple, dict] = {}
    for r in rows:
        if r.get("stage") == "showdown":
            # Showdown rows are re-measured below; never feed old showdown rows back into top-K.
            continue
        if (
            r.get("status") == "ok"
            and r.get("turn_s") is not None
            and r.get("warning") != "mtp_no_head_detected"
        ):
            unique_ok[_key(r)] = r  # later rows win
    ranked = sorted(unique_ok.values(), key=lambda r: r["turn_s"])
    limit = max(0, args.showdown_top_k)
    top_k: list[dict] = []
    # Diversity first: the best row of each spec mode gets a showdown slot
    # before filling by turn time. Screened (128-token) rows can inflate
    # speculative modes vs full-length measurements, so a pure turn-time
    # top-K may crowd the true best mode out of the showdown entirely.
    seen_specs: set = set()
    for r in ranked:
        if len(top_k) >= limit:
            break
        if r.get("spec") not in seen_specs:
            top_k.append(r)
            seen_specs.add(r.get("spec"))
    for r in ranked:
        if len(top_k) >= limit:
            break
        if _key(r) not in {_key(p) for p in top_k}:
            top_k.append(r)
    if top_k and _key(best) not in {_key(r) for r in top_k}:
        top_k[-1] = best

    effective_showdown_probes = run_showdown_probes
    if screen_active and effective_showdown_probes > SLOW_SHOWDOWN_PROBES:
        effective_showdown_probes = SLOW_SHOWDOWN_PROBES
        print(
            f"[tune] slow model: showdown probes capped at {effective_showdown_probes} "
            f"(requested {run_showdown_probes})",
            flush=True,
        )
    if args.showdown_top_k > 1 and len(top_k) > 1 and effective_showdown_probes <= run_probes:
        print(
            f"[warn] showdown skipped: --showdown-probes ({base_showdown_probes}) "
            f"must exceed effective --probes ({run_probes})",
            flush=True,
        )
    if args.showdown_top_k > 1 and len(top_k) > 1 and effective_showdown_probes > run_probes:
        pre_showdown_best = best
        survivors: list[dict] = []
        for r in top_k:
            row = eval_candidate(
                "showdown", make_cfg_from_row(r),
                probes_override=effective_showdown_probes, bypass_cache=True,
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
                    if not (winner["turn_s"] < alt["turn_s"] * (1.0 - showdown_q4_win_margin)):
                        winner = alt
            if winner["kv"] != "f16":
                f16_alts = [r for r in survivors if r["kv"] == "f16"]
                if f16_alts and f16_alts[0]["turn_s"] <= winner["turn_s"] * (1.0 + showdown_f16_tolerance):
                    winner = f16_alts[0]
            best = winner

            winner_family = (winner["spec"], winner["n_cpu_moe"], winner["gpu_layers"])
            pre_family = (
                pre_showdown_best["spec"],
                pre_showdown_best["n_cpu_moe"],
                pre_showdown_best["gpu_layers"],
            )
            if winner_family != pre_family:
                if _is_draft_spec(best["spec"]):
                    for dn in draft_n_list:
                        if dn == best["draft_n"]:
                            continue
                        cand = _cfg_from(best, draft_n=dn)
                        if is_strata:
                            row = eval_candidate("post_draft_n", cand)
                        else:
                            row = bench_attr("eval_with_backoff", eval_with_backoff)(eval_candidate, "post_draft_n", cand, axis)
                        if _better(row, best, margin=0.0):
                            best = row

                post_cpu = (best["n_cpu_moe"] > 0) or (
                    axis == "layers" and best["gpu_layers"] < 99
                )
                if not is_strata and post_cpu and not skip_sweep:
                    for th in sweep:
                        if th == best["threads"] and eff_threads_batch == best.get("threads_batch"):
                            continue
                        cand = _cfg_from(best, threads=th, threads_batch=eff_threads_batch)
                        row = bench_attr("eval_with_backoff", eval_with_backoff)(eval_candidate, "post_threads", cand, axis)
                        if _better(row, best, margin=0.0):
                            best = row

                if not is_strata and axis == "moe" and best["n_cpu_moe"] > 0 and moe_cache_levels:
                    for mc in moe_cache_levels:
                        mc_share = moe_cache_cpu_share if mc else None
                        if mc == best.get("moe_cache_mib") and mc_share == best.get("moe_cache_cpu_share"):
                            continue
                        cand = _cfg_from(best, moe_cache_mib=mc, moe_cache_cpu_share=mc_share)
                        row = bench_attr("eval_with_backoff", eval_with_backoff)(eval_candidate, "post_moe_cache", cand, axis)
                        if _better(row, best, margin=0.0):
                            best = row

                if _key(best) != _key(winner):
                    recheck = eval_candidate(
                        "showdown", make_cfg_from_row(best),
                        probes_override=effective_showdown_probes, bypass_cache=True,
                    )
                    if (
                        recheck.get("status") == "ok"
                        and recheck.get("turn_s") is not None
                        and recheck["turn_s"] < winner["turn_s"]
                    ):
                        best = recheck
                    else:
                        best = winner

    quality_risk = "q4_kv" if best["kv"] == "q4_0" else None
    best_payload = _payload_for(best)
    out_data = {
        "tag": args.tag,
        "model": args.model,
        "quant": args.quant,
        "vram_cap_mib": args.vram_cap_mib,
        "vram_headroom_mib": vram_headroom_mib,
        "effective_vram_cap_mib": effective_vram_cap_mib,
        "fast": fast,
        "tuning_margins": tuning_margins,
        **({"min_decode_tps": min_decode_tps} if min_decode_tps is not None else {}),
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
            r.get("stage") in ("offload_bs", "spec_baseline", "spec_mtp_check") and r.get("status") == "ok"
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

