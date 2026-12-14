"""Compatibility shim for `llm_bench.tasks`."""

import sys as _sys
import llm_bench.tasks as _impl

_sys.modules[__name__] = _impl
