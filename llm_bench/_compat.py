"""Compatibility helpers so tests patching `bench.<attr>` still intercept `llm_bench`."""

from __future__ import annotations

import sys


def bench_attr(name: str, default):
    """Return `bench.<name>` if `bench` is loaded, else `default`."""
    mod = sys.modules.get("bench")
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return default
