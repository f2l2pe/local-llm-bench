"""Benchmark task definitions, sandboxing helpers, and graders."""

from llm_bench.tasks.legacy import (
    BUGGY_CODE,
    TASK1_PROMPT,
    TASK1_TESTS,
    TASK1_TOTAL,
    TASK2_PROMPT,
    TASK2_TESTS,
    TASK2_TOTAL,
    TASK3_HIDDEN_TESTS,
    TASK3_TOTAL,
    eval_task3,
    setup_task3_workspace,
)
from llm_bench.tasks.sandbox import (
    WINDOWS_RESERVED,
    run_unittest_code,
    safe_copytree,
    safe_rmtree,
    subprocess,
)
