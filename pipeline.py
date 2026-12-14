"""Compatibility shim and CLI entrypoint for `llm_bench.pipeline`."""

import sys as _sys
from llm_bench import pipeline as _impl

if __name__ != "__main__":
    _sys.modules[__name__] = _impl
else:
    raise SystemExit(_impl.main())
