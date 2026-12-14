"""Compatibility shim for `llm_bench.tasks.realworld`."""

import sys as _sys
from llm_bench.tasks import realworld as _impl

_sys.modules[__name__] = _impl
