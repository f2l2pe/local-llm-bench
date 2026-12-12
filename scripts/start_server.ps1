# Start a backend for ad-hoc use. Default: Unsloth Studio headless (set $env:UNSLOTH_BIN if not on PATH).
# With $env:BENCH_BACKEND = "llamacpp": nothing to start (the benchmark launches llama-server itself).
if ($env:BENCH_BACKEND -eq "llamacpp") {
    Write-Host "llama.cpp backend: no server needed. bench.py starts llama-server itself (set LLAMA_SERVER_BIN or llamacpp.bin)."
    exit 0
}
$bin = if ($env:UNSLOTH_BIN) { $env:UNSLOTH_BIN } else { "unsloth" }
& $bin studio --api-only