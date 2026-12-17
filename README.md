# local-llm-bench

A seeded, time-budgeted coding benchmark for local GGUF models served by [Unsloth Studio](https://github.com/unslothai/unsloth). It reports scores with bootstrap confidence intervals, so you can tell a real difference between two models or quants from run-to-run noise.

- **Bring your own models:** any GGUF repo on Hugging Face, listed in a roster file.
- **Two phases:** (1) tune load settings for speed under a VRAM cap, (2) run a 12-task suite with hidden tests.
- **Honest numbers:** no retries, truncation counted as failure, speed reported separately from score, paired comparisons with `compare`.
- **Standard library only**, Python 3.10+.

## Requirements

- Python 3.10+
- A backend, either:
  - [Unsloth Studio](https://github.com/unslothai/unsloth) running locally with its API enabled (`unsloth studio --api-only`), the default,
  - a plain [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server` binary (see [Running without Unsloth](#running-without-unsloth)), or
  - any already-running OpenAI-compatible server (`--backend openai`; see [OpenAI-compatible servers](#openai-compatible-servers))
- A GPU with enough VRAM for the models you want to test (the tuner enforces a VRAM cap you choose)

## Quick start

```bash
git clone https://github.com/f2l2pe/local-llm-bench.git
cd local-llm-bench

cp config.example.json config.json      # then set "api_key" (and "unsloth_bin" if needed)
python bench.py status                  # checks the server and shows the loaded model

# add a model (repo = Hugging Face GGUF repo, quant must exist in its file list)
python bench.py add-model --tag my_model_q4 --repo org/Repo-GGUF --quant Q4_K_M --offload moe

python pipeline.py --only my_model_q4 --phase 1    # tune load settings
python pipeline.py --only my_model_q4 --phase 2    # run the suite
python bench.py leaderboard
```

Windows PowerShell: use `Copy-Item config.example.json config.json`. Helper scripts: `scripts/start_server.{sh,ps1}` and `scripts/run_all.{sh,ps1}` (tune and run the whole roster).

### Running without Unsloth

The benchmark can drive a plain `llama-server` instead. It starts, restarts and stops the server itself.

```bash
python bench.py --backend llamacpp run --tag my_model --tune-file tune/my_model.json
python pipeline.py --backend llamacpp --phase both       # tune + run the roster
```

Or set it once in `config.json` (`"backend": "llamacpp"`) or `BENCH_BACKEND=llamacpp`. Settings live under `llamacpp`:

| Key | Meaning |
| --- | --- |
| `bin` | Path to `llama-server` (or `LLAMA_SERVER_BIN`). Default: looked up on `PATH`. |
| `port` | Port to serve on. Default 8080. |
| `manage` | `true` (default): the benchmark launches and relaunches the server with each tuned config. `false`: attach to a server you already started; load settings are not applied, so Phase 1 (`tune` / `sweep`) and `probe --model` are refused with exit code 2. |
| `extra_args` | Extra flags appended to every launch. |
| `load_timeout` | Seconds to wait for the model to load (includes `-hf` downloads). Default 900. |

Roster entries work unchanged (`repo` + `quant` become `-hf repo:quant`). For a local file, put its path in `repo` or load it with `-m` via `extra_args`.

Differences from Unsloth:
- Tuning maps to `-ngl`, `--n-cpu-moe`, `-ctk/-ctv`, `-c`, `-t`. MTP speculative modes are Unsloth-only and skipped; `ngram` maps to `--spec-type ngram-mod`.
- VRAM is measured per process on Windows (any GPU vendor, via performance counters), otherwise from `nvidia-smi` or `rocm-smi` as the increase over the pre-launch baseline. If none is available the VRAM cap cannot be enforced; tune results are tagged `vram_unknown` and may exceed the cap. The tune JSON records `gpu_name`, `driver_version`, and `backend_version` in `env` when detectable.
- The server log is written to `logs/llama-server.log` (gitignored).
- Results record `"backend"` in their meta line. Scores from different backends use the same suite version but different sampling stacks, so compare them with care.

### Strata backend

`--backend strata` manages `strata serve` itself and patches a saved Strata expert profile per trial (no API key needed; `strata.cmd` is auto-discovered from Unsloth's `active.json`, or set `strata.bin` / `STRATA_BIN`). Use `--strata-profile path.json` (or `strata.profile`) to supply a specific profile. Strata supports `k8v4` KV, `--vram-reserve-mib` fitting with a default 64 MiB safety headroom, and avoids `load_mode` / thread sweeps. On exit the full process tree is terminated and the port is released. As with llama.cpp, `strata.manage: false` puts the backend in attach mode and refuses Phase 1 and `probe --model` with exit code 2.

### OpenAI-compatible servers

To benchmark a server you manage yourself (Strata, Ollama, vLLM, LM Studio, or an externally launched `llama-server`), use `--backend openai` (or `"backend": "openai"` in `config.json` / `BENCH_BACKEND=openai`).

```bash
python bench.py --backend openai status
python bench.py --backend openai probe
python bench.py --backend openai run --tag my_model
python pipeline.py --backend openai --phase 2 --only my_model
```

Settings live under `openai` in `config.json` (or environment variables):

| Key | Env override | Meaning |
| --- | --- | --- |
| `base_url` | `OPENAI_BASE_URL` | Endpoint URL (`http://127.0.0.1:8080/v1` by default; `/v1` is appended if omitted). |
| `api_key` | `OPENAI_API_KEY` | Bearer token (`"none"` omits the `Authorization` header). |
| `model` | `OPENAI_MODEL` | Model id sent in `/v1/chat/completions`. When `null`/unset, auto-detected from `GET {base_url}/models` (`data[0].id`). |
| `send_llamacpp_params` | — | `false` (default): omit llama.cpp-only sampling fields (`top_k`, `min_p`, `reasoning_effort`) so strict servers don't return HTTP 400/422. Set `true` when the server accepts them. |

Differences from Unsloth and managed `llamacpp`:
- The backend never starts, stops, or loads a model. Phase 1 (`bench.py tune` / `sweep`) and `bench.py run --tune-file` / `--preset` are refused with exit code 2. `pipeline.py --backend openai` skips Phase 1; because one externally loaded model serves all requests, use `--only <tag>` or a roster with one priority tag (`--priority`) to select a single result tag.
- `resident_mib` is always `null`; this unmanaged backend cannot measure the external server's process VRAM.
- If the server omits its `timings` object, decode speed uses the client-side fallback `completion_tokens / wall_s` (and prompt speed may be unavailable).
- `bench.py compare` warns when result tags have different backends. Legacy result files without `meta.backend` are treated as `unsloth`.

### Configuration

| Setting | Where | Notes |
| --- | --- | --- |
| API key | `config.json` `api_key` or `UNSLOTH_API_KEY` | No default; never commit it. |
| Server URL | `config.json` `base_url` or `UNSLOTH_BASE_URL` | Default `http://127.0.0.1:8888/v1`. |
| Config path | `UNSLOTH_BENCH_CONFIG` | Default `./config.json`. |
| Backend | `config.json` `backend`, `BENCH_BACKEND`, or `--backend` | `unsloth` (default), `llamacpp`, or `openai` (unmanaged; config under `openai`, env `OPENAI_BASE_URL`/`OPENAI_API_KEY`/`OPENAI_MODEL`; `model: null` auto-detects via `GET {base_url}/models`). |
| llama-server binary | `llamacpp.bin` or `LLAMA_SERVER_BIN` | Only for the `llamacpp` backend. |
| Unsloth binary | `config.json` `unsloth_bin` or `UNSLOTH_BIN` | Only needed for auto-start; otherwise found on `PATH`. |
| Model roster | `models.json`, `--models FILE`, or `BENCH_MODELS` | Falls back to `models.example.json`. |
| VRAM cap | `models.json` `vram_cap_mib` or `UNSLOTH_VRAM_CAP_MIB` | Default 12250 MiB. Pick 2-4 GiB below your card's VRAM. |

## Choosing models

The roster is a JSON file you own (`models.json`, gitignored). Use `python bench.py add-model ...`, or edit it by hand. See [docs/adding-models.md](docs/adding-models.md) for fields and examples, and `models.example.json` for a starting point. Check with `python bench.py list-models`.

### Using an AI coding agent

[AGENTS.md](AGENTS.md) tells agents how to onboard you. They check the server, ask about your GPU, and either add the models you name or offer a pick-list from `models.example.json` or your own repo and quant. Point your agent at this repo and say "set up the benchmark".

## Tasks (suite v4, 12 tasks)

`roles` marks which model roles a task runs under: `1` = general/coding model, `2` = fast plan executor.

| Task | Kind | Description | Tests | Roles |
| --- | --- | --- | ---: | --- |
| `intervalmap` | `code` | write code | 13 | 1, 2 |
| `retryqueue_bugfix` | `code` | fix 5 planted bugs | 10 | 1, 2 |
| `ledger_agent` | `agent` | multi-turn agent via `run_local.py` (unseeded) | 10 | 1, 2 |
| `ttl_cache` | `code` | write code | 11 | 1, 2 |
| `expr_eval` | `code` | recursive-descent parser | 12 | 1, 2 |
| `toposort` | `code` | graph algorithm | 12 | 1, 2 |
| `limiter_bugfix` | `code` | fix planted bugs | 10 | 1, 2 |
| `table_spec` | `code` | exact-format spec following | 10 | 1, 2 |
| `semver` | `code` | SemVer 2.0 precedence | 12 | 1, 2 |
| `exec_plan_agent` | `plan_exec` | execute a checked-in step plan in the mini scenario-editor repo (`tint`) | 9 | 1, 2 |
| `exec_plan_wiring` | `plan_exec` | same repo, undo/wiring plan | 9 | 1, 2 |
| `make_plan_agent` | `plan_make` | author a step plan, graded structurally | 5 | 1 |

Kinds: `code` = write or patch one module, graded by hidden unit tests; `agent` = multi-turn tool-calling in a workspace via `scripts/run_local.py`; `plan_exec` = follow a plan inside a pre-seeded mini repo; `plan_make` = write the plan itself. Task text lives in `tasks.py`; `plan_exec`/`plan_make` fixtures and graders live in `realworld.py`. Every task runs with `max_tokens=8192`. Full contract: [docs/spec.md](docs/spec.md).

## Usage

```bash
python bench.py status
python bench.py probe                                  # quick tok/s + VRAM probe

# Default: ~10 min budget. Every task runs once, then the task with the fewest samples runs next
# until the next sample would exceed the budget. Sample i of a task uses seed = --seed + i.
python bench.py run --tag my_model_q4
python bench.py run --tag my_model_q4 --budget-min 5
python bench.py run --tag my_model_q4 --repeats 3      # fixed samples per task, ignores budget
python bench.py run --tag quick --tasks ttl_cache,semver --repeats 2

python bench.py leaderboard                            # score + 95% CI, solved%, trunc%, speed
python bench.py leaderboard --exclude-truncated --sort speed
python bench.py compare tagA tagB                      # paired bootstrap: A > B / B > A / no significant difference
```

Example leaderboard output (illustrative values, not real results):

```
| Tag          | Model / Quant            | Score (mean, 95% CI) | Pass@1 | Solved% | Trunc% | n  |
| model_a_q4   | org/Model-A-GGUF Q4_K_M  | 0.82 [0.76, 0.88]    | ...    | 58%     | 2%     | 36 |
| model_b_q3   | org/Model-B-GGUF IQ3_XXS | 0.74 [0.67, 0.81]    | ...    | 44%     | 6%     | 36 |
```

## Two-phase workflow

1. **Phase 1, speed tuning** (`bench.py tune`): staged coordinate search under `--vram-cap-mib` across offload (`n_cpu_moe` for MoE, `gpu_layers` for dense), `cache_type_kv` (`q4_0,q8_0,f16`; Strata also supports `k8v4`), `speculative_type` (`none,ngram,mtp,mtp+ngram`), `spec_draft_n_max` (`2,3,4`), `load_mode` (`mmap,auto`) and `threads`. The binary-search offload bound is `--max-offload` (default 64 for MoE, 99 for dense layers) when `--offload-grid` is not set. Saves `tune/<tag>.json` with a `best_payload`.
2. **Phase 2, task suite** (`bench.py run --tune-file tune/<tag>.json`): loads `best_payload` and runs the suite. The unmanaged `openai` backend skips Phase 1 and runs without a tune file against its already-loaded model.

`pipeline.py` runs both phases for every roster entry (`--only TAG,...`, `--priority`, `--phase 1|2|both`, `--list`). For `openai`, use `--phase 2 --only <tag>` (or a single priority tag) because all roster entries would target the same externally loaded model. `pipeline.py` exits nonzero when any phase fails.

### Tuning options

`bench.py tune` (and the matching `pipeline.py --phase 1` flags) supports:

- `--min-decode-tps N`: reject candidates below `N` decode tok/s (near-threshold results are re-probed with extra samples before deciding).
- `--moe-cache-mib off,auto,2048,3072` and `--moe-cache-cpu-share F`: sweep MoE expert GPU cache settings when `n_cpu_moe > 0`. Unsupported flags are dropped with a warning on older `llama-server` builds.
- `--kv-levels q8_0,f16,k8v4`: allowed KV cache types. Strata also auto-adds `k8v4` for the default `q8_0,f16` set.
- `--quality-gate`: run Gate 1 code/loop checks on `q4_0` KV candidates and, when a judge is configured, Gate 2 degradation checks. Missing/failed `q8_0` baselines and judge errors fail closed (the candidate is marked `quality_failed`).
- `--vram-headroom-mib N`: subtract headroom from `--vram-cap-mib` (default `64` for Strata, `0` otherwise). `--fast` reduces probes/refinement passes for quicker rough tuning.
- `--better-margin M`, `--q4-turn-margin M`, `--f16-turn-margin M`, `--showdown-q4-win-margin M`, `--showdown-f16-tolerance M`: tune the incumbent/showdown selection margins; defaults are recorded under `tuning_margins` in the tune JSON.
- `--strata-profile PATH`: optional Strata run-config JSON for `--backend strata` (also supported by `sweep` and `pipeline.py`).
- `--resume`: restore a partial run only when the model, quant, probe signature, and all tuning options match; transient load/probe errors are never cached.

When `--ctx` is small, mid/long prefill probes are clamped or skipped so they cannot exceed the configured context.

Raw samples go to `results/<tag>.jsonl` (one meta line, then one line per sample). Generated code and agent workspaces go to `runs/<tag>/<task>/s<i>/`. These directories are gitignored.

## Methodology

- **Score** = mean over tasks of the mean per-sample pass rate (partial credit; each task weighs equally). CI = 95% percentile bootstrap, resampling within each task.
- **Solved%** = share of samples passing every test. **Trunc%** = samples that hit `max_tokens` (counted as failures; `--exclude-truncated` shows the score without them).
- **Speed** is reported separately (median decode and prompt tok/s from server timings) and never mixed into the score.
- **Compare** with `compare`, not by eye: if the paired CI contains 0, the difference is noise.
- No retries on wrong answers. `ledger_agent` timeouts are tagged `infra_timeout` (`--exclude-infra` drops them).
- Any change to a prompt, hidden test, or test count **must** bump `suite.SUITE_VERSION`. The meta line in `results/*.jsonl` records it and the leaderboard only shows matching versions.
- Known limit: `run_local.py` has no seed option, so `ledger_agent` is not seed-controlled.

## Hardware notes

- On Windows (WDDM), going over physical VRAM spills to shared memory and can halve decode speed. Keep resident VRAM comfortably under the card's capacity with `vram_cap_mib`.
- Split GGUF repos load via the HF repo id plus `gguf_variant` (not raw file paths). With `mtp+ngram` speculative decoding on a multi-shard repo, make sure every shard is present in the snapshot directory.

## Tests

```bash
python -m unittest discover -s tests -q
python -m unittest scripts.test_run_local
```

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md). Licensed under [GPL-3.0](LICENSE).