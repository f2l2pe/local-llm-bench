# Adding models

Models live in a roster file, `models.json` (gitignored). If it doesn't exist, the tools fall back to `models.example.json`.

```json
{
  "vram_cap_mib": 12250,
  "models": [
    {"tag": "my_model_q4", "repo": "org/Repo-GGUF", "quant": "Q4_K_M",
     "offload": "moe", "role": 1, "priority": false, "notes": ""}
  ]
}
```

| Field | Meaning |
| --- | --- |
| `tag` | Unique short name. Names `tune/<tag>.json`, `results/<tag>.jsonl`, `runs/<tag>/`. |
| `repo` | Hugging Face repo id of a GGUF repo. |
| `quant` | GGUF variant string. Must match a file in the repo (e.g. `Q4_K_M`, `UD-IQ3_XXS`, `Q8_0`). Check the repo's file list. |
| `offload` | `moe` for mixture-of-experts models (tunes `n_cpu_moe`), `layers` for dense models (tunes `gpu_layers`). |
| `role` | `1` = general/coding model (all 12 tasks). `2` = fast plan executor (skips `make_plan_agent`). |
| `priority` | `true` entries run first; `pipeline.py --priority` runs only these. |
| `vram_cap_mib` | Ceiling for resident VRAM during tuning. Choose 2-4 GiB below your card's VRAM (also `UNSLOTH_VRAM_CAP_MIB`). |

## CLI

```bash
python bench.py add-model --tag my_model_q4 --repo org/Repo-GGUF --quant Q4_K_M --offload moe
python bench.py list-models        # or: python pipeline.py --list
python pipeline.py --only my_model_q4 --phase 1     # tune
python pipeline.py --only my_model_q4 --phase 2     # run the suite
```

Use `--models FILE` (or `BENCH_MODELS`) to point at a different roster.

## Backend note

The same roster works with `unsloth` and `llamacpp`. With `--backend llamacpp`, `repo` + `quant` become `llama-server -hf repo:quant` (downloaded on first use). To use a local GGUF file, set `repo` to the file path.

With `--backend openai`, the server is unmanaged and already has a model loaded, so `repo` and `quant` are not used to load models; `tag` and `role` still control result naming and task filtering when running via `pipeline.py --backend openai --only <tag>`.

## For AI agents

See [AGENTS.md](../AGENTS.md) for the onboarding flow.