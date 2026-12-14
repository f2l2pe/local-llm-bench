"""Real-world tasks: execute a checked-in step plan, and write a step plan."""

from llm_bench.tasks.realworld_eval import (
    FEATURE_REQUEST,
    HIDDEN,
    MAKE_PLAN_TOTAL,
    TINT_TESTS,
    UNDO_TESTS,
    _COMMON,
    _parse_run_local,
    _repo_symbols,
    check_plan,
    eval_exec_plan,
    grade_workspace,
    make_plan_prompt,
    plan_digest,
    strip_fence,
)
from llm_bench.tasks.realworld_repo import (
    BASE_FILES,
    BASE_TEST_COUNT,
    HISTORY_PY,
    MODEL_PY,
    PLACEMENT_PY,
    RUN_TESTS_PY,
    SCENARIO_PY,
    _ln,
    apply_reference,
    plan_text,
    setup_repo,
)
