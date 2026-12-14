"""Compatibility shim for `llm_bench.tasks.suite`."""

import sys as _sys
from llm_bench.tasks import suite as _impl

_sys.modules[__name__] = _impl
