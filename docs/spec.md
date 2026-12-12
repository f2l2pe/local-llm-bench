# Spec

## Goal
A time-budgeted, seeded, repeated benchmark that scores local GGUF models on Unsloth Studio
(`http://127.0.0.1:8888`) and reports confidence intervals, so run-to-run noise is visible.

## Hard constraints
- **VRAM ceiling:** `resident_mib <= vram_cap_mib` (default 12 250 MiB, set in `models.json` or
  `UNSLOTH_VRAM_CAP_MIB`). On Windows/WDDM, exceeding physical VRAM spills to shared memory and
  decode speed can drop ~50%, so any tune payload over the cap is invalid. Pick a cap ~2-4 GiB
  below your card's VRAM.
- **No retries** on wrong answers — a wrong answer stays a failure.
- **Score never mixes speed.** Pass rate and tok/s are separate columns.
- **Seeding:** sample `i` of a task uses `seed = --seed + i`. Known exception: `ledger_agent`
  goes through `run_local.py`, which has no seed flag → not reproducible.
- **Comparability:** `results/*.jsonl` meta carries `suite_version`; the leaderboard hides
  results from other versions. Changing any prompt/test/`total` **requires** bumping
  `suite.SUITE_VERSION`.

## Suite v4 — 12 tasks (`suite.TASKS`)
| Task | Kind | Tests | max_tokens | Roles |
| :--- | :--- | ---: | ---: | :--- |
| `intervalmap` | code | 13 | 8192 | 1, 2 |
| `retryqueue_bugfix` | code | 10 | 8192 | 1, 2 |
| `ledger_agent` | agent (unseeded) | 10 | 8192 | 1, 2 |
| `ttl_cache` | code | 11 | 8192 | 1, 2 |
| `expr_eval` | code | 12 | 8192 | 1, 2 |
| `toposort` | code | 12 | 8192 | 1, 2 |
| `limiter_bugfix` | code | 10 | 8192 | 1, 2 |
| `table_spec` | code | 10 | 8192 | 1, 2 |
| `semver` | code | 12 | 8192 | 1, 2 |
| `exec_plan_agent` | plan_exec (variant `tint`) | 9 | 8192 | 1, 2 |
| `exec_plan_wiring` | plan_exec (variant `undo`) | 9 | 8192 | 1, 2 |
| `make_plan_agent` | plan_make | 5 | 8192 | 1 |

Kinds: `code` = write/fix a module, graded by hidden unittest; `agent` = multi-turn via
`run_local.py` in a workspace; `plan_exec` = execute a checked-in step plan inside the mini
scenario-editor repo; `plan_make` = author a step plan that is graded structurally.
Roles: 1 = general/coding model, 2 = fast plan executor. `tasks_for_role(role)` filters.

## Methodology (acceptance criteria)
- **Score** = mean over tasks of the mean per-sample pass rate (partial credit, equal task weight).
- **CI** = 95% percentile bootstrap, resampling within each task (`stats.py`).
- **Solved%** = share of samples passing every test in a task.
- **Trunc%** = samples hitting `max_tokens`, counted as failures; `--exclude-truncated` excludes.
- **Speed** = median decode + prompt tok/s from server timings, reported separately.
- **Significance** = `bench.py compare A B`, paired bootstrap; CI containing 0 ⇒ no difference.
- `--exclude-infra` drops `infra_timeout` samples (agent-task harness timeouts).

## Two-phase workflow
1. **Tune** (`bench.py tune`): staged coordinate search under the VRAM cap across offload
   (`n_cpu_moe` for MoE / `gpu_layers` for dense), `cache_type_kv` (`q4_0,q8_0,f16`),
   `speculative_type` (`none,ngram,mtp,mtp+ngram`), `spec_draft_n_max` (2–4), `load_mode`
   (`mmap,auto`), `threads`. The binary-search bound is `--max-offload` (default 64 for MoE,
   99 for dense layers) when `--offload-grid` is omitted. Emits `tune/<tag>.json` with `best_payload`.
2. **Run** (`bench.py run --tune-file tune/<tag>.json`): the suite against `best_payload`.

## Backends
- **Unsloth Studio** (default): loads models via its `/api/inference/*` API.
- **llama.cpp** (`--backend llamacpp`): `backends.py` launches `llama-server` per load payload (`-hf repo:quant` or `-m file`), polls `/health`, and stops it at exit. MTP speculation is Unsloth-only. Resident VRAM comes from a best-effort probe (Windows per-process counters, `nvidia-smi`, `rocm-smi`); without one the VRAM cap is not enforced.
- **OpenAI-compatible** (`--backend openai`): any server already running locally (Strata, Ollama, vLLM, LM Studio). Unmanaged: nothing is started, stopped, or loaded, so `tune`/`sweep` (Phase 1) and `--tune-file`/`--preset` are refused; `pipeline.py` skips Phase 1 and requires a single selected tag. `resident_mib` is `null`. Settings live under `openai` in `config.json` (`base_url`, `api_key`, `model`, `send_llamacpp_params`), overridable via `OPENAI_BASE_URL` / `OPENAI_API_KEY` / `OPENAI_MODEL`. When `model` is `null` or empty, status queries `GET {base_url}/models` and uses `data[0]["id"]`. If server timing metadata is absent, decode tok/s falls back to completion tokens divided by client wall time.
- Results record the backend in their meta line; `bench.py compare` warns when comparing tags across different backends (missing `meta.backend` defaults to `unsloth`).

## Out of scope
- Training/fine-tuning, cloud providers, non-GGUF formats.

## Known gaps
- `tasks.py:568` `# TODO: support fmt == "json"` is **not** a gap — it is an intentional planted
  fixture for `ledger_agent`, graded by `test_08_cli_json_output_exact_schema`.
