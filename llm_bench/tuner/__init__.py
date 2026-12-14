"""Auto-tuner package for local LLM serving configurations."""

from llm_bench.tuner.commands import cmd_probe, cmd_sweep, cmd_tune
from llm_bench.tuner.engine import _cmd_tune_impl
from llm_bench.tuner.offload import _refuse_unmanaged, eval_with_backoff, find_min_fitting_offload, row_over_vram
from llm_bench.tuner.payload import MID_CONTEXT_PROMPT, build_load_payload, build_mid_context_prompt
from llm_bench.tuner.probe import (
    _measure_probe,
    _quality_gate_decide,
    _run_probe,
    _run_quality_probe,
    estimated_turn_s,
)

__all__ = [
    "MID_CONTEXT_PROMPT",
    "_cmd_tune_impl",
    "_measure_probe",
    "_quality_gate_decide",
    "_refuse_unmanaged",
    "_run_probe",
    "_run_quality_probe",
    "build_load_payload",
    "build_mid_context_prompt",
    "cmd_probe",
    "cmd_sweep",
    "cmd_tune",
    "estimated_turn_s",
    "eval_with_backoff",
    "find_min_fitting_offload",
    "row_over_vram",
]
