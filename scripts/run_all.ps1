# Tune and benchmark every model in the roster, then print the leaderboard.
# Usage: scripts\run_all.ps1 [extra pipeline.py args, e.g. --backend llamacpp --only my_tag --repeats 3]
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
python pipeline.py --phase both @args