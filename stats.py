"""Compatibility shim for `llm_bench.stats`."""

import sys as _sys
from llm_bench import stats as _impl

_sys.modules[__name__] = _impl
