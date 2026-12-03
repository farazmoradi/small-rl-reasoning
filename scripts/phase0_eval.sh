#!/usr/bin/env bash
# Phase 0: baseline eval of the untrained 0.5B policy, and a tokens/second measurement.
set -euo pipefail
MODEL=${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}
uv run python -m srr.evaluate --task gsm8k   --model "$MODEL" --limit "${LIMIT:-200}"
uv run python -m srr.evaluate --task math500 --model "$MODEL" --limit "${LIMIT:-200}"
