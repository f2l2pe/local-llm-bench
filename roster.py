"""Compatibility shim for `llm_bench.roster`."""

import sys as _sys
from llm_bench import roster as _impl

_sys.modules[__name__] = _impl
