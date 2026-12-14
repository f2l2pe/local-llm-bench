"""User-owned model roster (`models.json`): load, validate, and edit. Stdlib only."""

from __future__ import annotations

import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS = REPO_ROOT / "models.json"
EXAMPLE_MODELS = REPO_ROOT / "models.example.json"
OFFLOAD_AXES = ("moe", "layers")
DEFAULT_VRAM_CAP_MIB = 12250


class RosterError(ValueError):
    pass


def roster_path(path: str | Path | None = None) -> Path:
    """Resolve the roster file: explicit path > $BENCH_MODELS > models.json > models.example.json."""
    if path:
        return Path(path)
    env = os.environ.get("BENCH_MODELS")
    if env:
        return Path(env)
    return DEFAULT_MODELS if DEFAULT_MODELS.exists() else EXAMPLE_MODELS


def validate_entry(m: dict) -> dict:
    for key in ("tag", "repo", "quant"):
        if not isinstance(m.get(key), str) or not m[key].strip():
            raise RosterError(f"model entry needs a non-empty '{key}': {m!r}")
    offload = m.get("offload", "moe")
    if offload not in OFFLOAD_AXES:
        raise RosterError(f"{m['tag']}: offload must be one of {OFFLOAD_AXES}, got {offload!r}")
    role = int(m.get("role", 1))
    if role not in (1, 2):
        raise RosterError(f"{m['tag']}: role must be 1 or 2, got {role}")
    return {
        "tag": m["tag"].strip(),
        "repo": m["repo"].strip(),
        "quant": m["quant"].strip(),
        "offload": offload,
        "role": role,
        "priority": bool(m.get("priority", False)),
        "notes": str(m.get("notes", "")),
    }


def load(path: str | Path | None = None) -> dict:
    """Return {'vram_cap_mib': int, 'models': [validated entries], 'path': Path}."""
    p = roster_path(path)
    if not p.exists():
        raise RosterError(f"roster file not found: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise RosterError(f"{p}: invalid JSON: {exc}") from exc
    models = [validate_entry(m) for m in raw.get("models", [])]
    tags = [m["tag"] for m in models]
    dupes = sorted({t for t in tags if tags.count(t) > 1})
    if dupes:
        raise RosterError(f"{p}: duplicate tags: {', '.join(dupes)}")
    cap = int(os.environ.get("UNSLOTH_VRAM_CAP_MIB") or raw.get("vram_cap_mib") or DEFAULT_VRAM_CAP_MIB)
    return {"vram_cap_mib": cap, "models": models, "path": p}


def add_model(entry: dict, path: str | Path | None = None) -> Path:
    """Validate `entry` and append it to the roster file (created from the example if missing)."""
    p = Path(path) if path else (Path(os.environ["BENCH_MODELS"]) if os.environ.get("BENCH_MODELS") else DEFAULT_MODELS)
    clean = validate_entry(entry)
    if p.exists():
        raw = json.loads(p.read_text(encoding="utf-8-sig"))
    else:
        raw = {"vram_cap_mib": DEFAULT_VRAM_CAP_MIB, "models": []}
    if any(m.get("tag") == clean["tag"] for m in raw.setdefault("models", [])):
        raise RosterError(f"tag already exists in {p}: {clean['tag']}")
    raw["models"].append(clean)
    p.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    return p


def load_cap_default() -> int:
    """VRAM cap for CLI defaults; never raises (falls back to the built-in default)."""
    try:
        return load()["vram_cap_mib"]
    except RosterError:
        return int(os.environ.get("UNSLOTH_VRAM_CAP_MIB") or DEFAULT_VRAM_CAP_MIB)
