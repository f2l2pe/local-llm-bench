"""Compatibility shim for `llm_bench.backends.unsloth`."""

import sys as _sys
from llm_bench.backends import unsloth as _impl

_sys.modules[__name__] = _impl
