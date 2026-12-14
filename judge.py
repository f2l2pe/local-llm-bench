"""Compatibility shim for `llm_bench.judge`."""

import sys as _sys
from llm_bench import judge as _impl

_sys.modules[__name__] = _impl
