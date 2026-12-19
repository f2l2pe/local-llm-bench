"""Load payload construction and deterministic mid-context prompt builder."""

from __future__ import annotations

def build_load_payload(
    model: str,
    quant: str,
    *,
    ctx: int = 32768,
    kv: str = "q4_0",
    gpu_layers: int = 99,
    n_cpu_moe: int = 0,
    spec: str | None = "none",
    draft_n: int | None = 3,
    load_mode: str = "mmap",
    threads: int | None = 12,
    threads_batch: int | None = None,
    yarn_orig_ctx: int | None = None,
    moe_cache_mib: str | int | None = None,
    moe_cache_cpu_share: float | None = None,
    vram_reserve_mib: int | None = None,
    spec_cost: bool | None = None,
    strata_profile: str | None = None,
) -> dict:
    """Build a normalized `/api/inference/load` payload.

    YaRN rope-scaling flags are only injected when the caller explicitly passes
    `yarn_orig_ctx` *and* the target context actually exceeds it.  Blindly forcing
    YaRN at every context size changes model behaviour and wastes prefill time.
    """
    spec_val = spec if spec is not None else "none"
    payload: dict = {
        "model_path": model,
        "gguf_variant": quant,
        "max_seq_length": ctx,
        "cache_type_kv": kv,
        "gpu_memory_mode": "manual",
        "gpu_layers": gpu_layers,
        "n_cpu_moe": n_cpu_moe,
        "disable_vision": True,
        "speculative_type": spec_val,
        "n_parallel": 1,
        "load_mode": load_mode,
    }
    if spec_val and draft_n is not None and any(
        s in spec_val for s in ("mtp", "dflash", "dspark")
    ):
        payload["spec_draft_n_max"] = draft_n

    extra: list[str] = []
    if yarn_orig_ctx is not None and ctx > yarn_orig_ctx:
        extra.extend(["--rope-scaling", "yarn", "--yarn-orig-ctx", str(yarn_orig_ctx)])
    if threads is not None:
        extra.extend(["-t", str(threads)])
    if threads_batch is not None:
        extra.extend(["-tb", str(threads_batch)])
    mc = str(moe_cache_mib).strip() if moe_cache_mib is not None else ""
    if mc and mc.lower() not in ("off", "none", "0"):
        extra.extend(["--moe-cache-mib", mc])
        if moe_cache_cpu_share is not None:
            extra.extend(["--moe-cache-cpu-share", str(moe_cache_cpu_share)])
    if extra:
        payload["llama_extra_args"] = extra
    if vram_reserve_mib is not None:
        payload["vram_reserve_mib"] = vram_reserve_mib
    if spec_cost is not None:
        payload["spec_cost"] = bool(spec_cost)
    if strata_profile:
        payload["strata_profile"] = strata_profile
    return {k: v for k, v in payload.items() if v is not None}


def build_mid_context_prompt(target_tokens: int = 4096) -> str:
    """Deterministic synthetic Python context (~4k tokens) for mid-context prefill probes."""
    header = (
        "Below is a large existing Python module. Read it carefully, then write a short "
        "function `summarize_records(records)` that returns a dict of counts by key.\n\n"
    )
    body: list[str] = []
    i = 0
    # Roughly 4 characters per token; emit whole deterministic functions until the budget is met.
    target_chars = target_tokens * 4
    length = len(header)
    while length < target_chars:
        chunk = (
            f"def handler_{i:04d}(payload, *, strict=False):\n"
            f"    \"\"\"Validate payload batch {i:04d} and return normalized rows.\"\"\"\n"
            f"    rows = []\n"
            f"    for index, item in enumerate(payload):\n"
            f"        if strict and item.get('kind') not in ('add', 'remove', 'update'):\n"
            f"            raise ValueError(f'invalid kind at {{index}}')\n"
            f"        rows.append((index, item.get('id', {i}), item.get('kind', 'add')))\n"
            f"    return rows\n\n"
        )
        body.append(chunk)
        length += len(chunk)
        i += 1
    return header + "".join(body) + "\nWrite the requested solution only."


MID_CONTEXT_PROMPT = build_mid_context_prompt()

