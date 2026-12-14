"""Compatibility shim for `llm_bench.backends`."""

import sys as _sys
import llm_bench.backends as _impl

_sys.modules[__name__] = _impl
