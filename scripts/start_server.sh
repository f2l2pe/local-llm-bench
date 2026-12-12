#!/usr/bin/env bash
# Start a backend for ad-hoc use. Default: Unsloth Studio headless (set UNSLOTH_BIN if not on PATH).
# With BENCH_BACKEND=llamacpp: print how to run llama-server (the benchmark launches it itself).
if [ "${BENCH_BACKEND:-unsloth}" = "llamacpp" ]; then
  echo "llama.cpp backend: no server needed. bench.py starts llama-server itself (set LLAMA_SERVER_BIN or llamacpp.bin)."
  exit 0
fi
exec "${UNSLOTH_BIN:-unsloth}" studio --api-only