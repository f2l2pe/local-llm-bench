# AGENTS.md

Guide for AI coding agents working in this repo. Humans: see [README.md](README.md).

## What this is
A seeded, time-budgeted benchmark for local GGUF models served by Unsloth Studio. Python 3.10+, stdlib only.
Layout: `bench.py` (CLI), `pipeline.py` (batch tune + run), `roster.py` (models.json), `backends.py` (Unsloth / llama.cpp / OpenAI-compatible backends), `judge.py` (CPU `llama-server` / OpenAI judge + Gate 2 degradation check), `suite.py`/`tasks.py`/`realworld.py` (tasks and hidden tests), `scripts/run_local.py` (agent runner for agent tasks), `docs/` (spec, adding models).

## Onboarding a user (do this first)
0. **Ask which backend**: Unsloth Studio (default), plain llama.cpp (`llama-server`), or an already-running OpenAI-compatible server (`openai`).
   - Unsloth: run `python bench.py status`. If the server is unreachable, ask the user to start it (`scripts/start_server.*`). If the API key is missing, tell them to copy `config.example.json` to `config.json` and fill in `api_key` (or export `UNSLOTH_API_KEY`). Never invent or print keys.
   - llama.cpp: ask for the path to `llama-server` (or check `PATH`) and set `"backend": "llamacpp"` and `llamacpp.bin` in `config.json` (or pass `--backend llamacpp`). No API key is needed. The benchmark starts and stops the server itself; MTP speculative modes are skipped.
   - OpenAI-compatible (`--backend openai`): ask for `base_url` (default `http://127.0.0.1:8080/v1`) and optional `model` / `api_key`, set `"backend": "openai"` and `openai.*` in `config.json` (or `OPENAI_BASE_URL` / `OPENAI_MODEL` / `OPENAI_API_KEY`), verify with `python bench.py --backend openai status` and `probe`, then skip Phase 1 (`tune`) and run `python bench.py --backend openai run --tag <tag>` directly.
   - Strata (`--backend strata`): auto-discovers Unsloth's installed `strata.cmd` from `active.json` (or set `strata.bin` / `STRATA_BIN`); optional `--strata-profile <json>` passes a custom launch profile; no API key needed. The benchmark manages `strata serve` itself and cleans up the Windows process tree on exit.
1. Confirm connectivity: `python bench.py status` for Unsloth; for llama.cpp the server only runs during a command, so skip this and go to step 2.
2. Ask for the GPU and its VRAM. Suggest `vram_cap_mib` about 2-4 GiB below it.
3. Run `python bench.py list-models` to show the current roster.
4. **Choose models.**
   - If the user named models, add each one.
   - Otherwise present a choice with `ask_question` (multi-select, or plain text if unavailable): the entries in `models.example.json` that plausibly fit their VRAM, plus "enter my own Hugging Face repo and quant". Add only what they pick.
5. For each model, confirm `repo`, `quant` (it must exist in the repo's GGUF file list; verify, don't guess), `offload` (`moe` for MoE, `layers` for dense) and `role` (1 general, 2 fast plan executor), then run:
   `python bench.py add-model --tag <tag> --repo <org/repo> --quant <quant> --offload <moe|layers> [--role 2] [--priority]`
6. Verify local GGUF files exist (on disk or HF cache) before batch tuning, then tune and run: `python pipeline.py --only <tag> --phase 1` (add `--allow-q4-kv --kv-levels q8_0,f16,q4_0 --quality-gate` to probe `q4_0` KV with Gate 1/2 judging), then `--phase 2`. Run offline judge review with `python bench.py review --tag <tag>`, and finish with `python bench.py leaderboard`. Tuning and runs take a long time, so tell the user before starting them.

## Rules
- Keep `config.json`, `models.json`, `results/`, `tune/`, `runs/` out of git (they are gitignored).
- Changing any prompt, hidden test, or test count requires bumping `suite.SUITE_VERSION`.
- Don't add dependencies. Don't retry wrong answers; scores must stay comparable.
- Before finishing a change: `python -m unittest discover -s tests -q` and `python -m unittest scripts.test_run_local`.
- Tests invoking `bench.py` tuning or CLI paths must pass explicit `--vram-cap-mib` so local `models.json` changes do not break test assertions.
- Inspect untracked files (`git status`) before creating or editing them; do not overwrite existing untracked tests or helpers.
- Grep before opening large files (`bench.py`, `tasks.py`, `suite.py`, `scripts/run_local.py` are big); read line ranges.
- Download GGUFs/adapters into the default Hugging Face cache via `uvx --from huggingface_hub hf download <repo> [file]` (no `--local-dir` into workspace `models/`); symlink shared sidecars (e.g. engrams) inside the HF cache snapshot when needed.
- When launching Unsloth headlessly via `scripts/start_server.ps1` on Windows, set `$env:UNSLOTH_BIN` if `unsloth` is not on PATH; after stopping the daemon, verify no `llama-server` / `unsloth` child processes remain holding VRAM.
- On Windows, `llama-server`'s `--lora-scaled FNAME:SCALE` splits on `:`: omit the drive letter (use drive-relative `/Users/.../adapter.gguf:1.5`), stack multiple adapters in one comma-separated `--lora-scaled p1:s1,p2:s2` flag, and verify active loads in the `llama-server` log (`llama_adapter_lora_init_impl: loaded N tensors`) rather than querying `/lora-adapters` (`401` under Unsloth's internal key).
- When pruning the HF cache, stop `unsloth-studio` first (killing `llama-server` alone leaves a Windows file lock on the loaded blob and stale `resident_mib` in `bench.py status`), remove unused `models--*` directories, then sweep `hub/blobs/<2-hex>/` only for files with zero remaining symlink references from surviving `models--*` repos (clearing read-only attributes with `stat.S_IWRITE` before `unlink()` on Windows) so shared engram blobs stay intact.
- Prefer dense-only LoRAs (`attn_*` / `output.weight`, `< 5 MiB` overhead) over MoE-touching LoRAs (~65–71 MiB overhead + steep speed drop) under tight `vram_cap_mib`, and pass `--tune-file tune/<base_tag>.json` when benchmarking adapters on an already-tuned base model.
- In custom `chat_complete` probes on thinking models, use `max_tokens >= 2048` and inspect `reasoning` / `finish_reason` before treating empty `content` as a refusal.
- When tuning MoE models with `n_cpu_moe > 0` (`bench.py tune` / `pipeline.py --phase 1`), pass `--moe-cache-mib off,auto,2048,3072`: dynamic expert caching avoids PCIe stalls on offloaded layers with ~0 MiB reported VRAM overhead.
- Pass `--min-decode-tps <N>` to `bench.py tune` / `pipeline.py --phase 1` to reject tuned configs whose decode throughput falls below the given tok/s floor (useful for interactive agent tasks).
- In `tests/test_tune.py`, mock `os.cpu_count` explicitly (`24` -> `[8, 12, 16]`, `16` -> `[7, 10, 14]`) whenever asserting exact thread-sweep values from `default_thread_sweep`.

## ICM context routing (multi-step work)
For multi-step tasks, work in numbered stages so each step reads only what it needs.

| Stage | Folder | Purpose | In git? |
| :--- | :--- | :--- | :--- |
| 00 | `00-spec/` | Spec, constraints, acceptance criteria | Yes |
| 01 | `01-plan/` | Step plan and target file paths | Yes (optional) |
| 02 | `02-work/` | Active edits and drafts | No |
| 03 | `03-verify/` | Test outputs and checks | No |

- On resume, read this file, then `state.md`, then only the active stage folder. Don't list or read unrelated folders.
- `state.md` (gitignored, 30 lines max): Active Stage, Goal, Done, Next Action, Key Files, Decisions. Overwrite stale bullets, don't append logs.
- When a stage finishes, update `state.md` and suggest a fresh chat or `/compact`.
- Don't run Best-of-N or extra review loops unless asked.