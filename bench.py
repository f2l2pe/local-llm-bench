"""CLI for local LLM benchmarks: time-budgeted, seeded, repeated runs with confidence intervals."""

from __future__ import annotations

import os
import sys

import backends
import judge
import realworld as rw
import roster
import stats
import suite
import tasks as bt
import unsloth_client as uc

from llm_bench.cli import (
    build_parser,
    cmd_add_model,
    cmd_list_models,
    cmd_status,
    main,
)
from llm_bench.config import (
    PROBE_PROMPT,
    QUALITY_REASONING_PROMPT,
    ROOT_DIR,
    _atomic_write_json,
    _collect_env_fingerprint,
    _fmt_num,
)
from llm_bench.report import (
    cmd_compare,
    cmd_leaderboard,
    early_stop_check,
    filter_samples,
    format_leaderboard,
    load_result,
    load_reviews,
    wilson_upper,
)
from llm_bench.review import (
    _norm_model_ref,
    _print_review,
    _resolve_review_judge_cfg,
    _split_judge_model,
    cmd_review,
    review_tag,
)
from llm_bench.runner import (
    _cap,
    _infra_error_sample,
    _run_agent_sample,
    _run_code_sample,
    _run_exec_plan_sample,
    _run_make_plan_sample,
    cmd_run,
)
from llm_bench.tuner import (
    MID_CONTEXT_PROMPT,
    MIN_DECODE_TPS_RECHECK_FRACTION,
    _cmd_tune_impl,
    _measure_probe,
    _probe_code_is_safe,
    _quality_gate_decide,
    _refuse_unmanaged,
    _run_code_sandboxed,
    _run_probe,
    _run_quality_probe,
    _safe_error,
    build_load_payload,
    build_mid_context_prompt,
    cmd_probe,
    cmd_sweep,
    cmd_tune,
    estimated_turn_s,
    eval_with_backoff,
    find_min_fitting_offload,
    row_over_vram,
)

if __name__ == "__main__":
    raise SystemExit(main())
