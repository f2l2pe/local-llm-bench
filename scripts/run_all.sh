#!/usr/bin/env bash
# Tune and benchmark every model in the roster, then print the leaderboard.
# Usage: scripts/run_all.sh [extra pipeline.py args, e.g. --backend llamacpp --only my_tag --repeats 3]
set -euo pipefail
cd "$(dirname "$0")/.."
python pipeline.py --phase both "$@"