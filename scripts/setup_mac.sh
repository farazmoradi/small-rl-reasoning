#!/usr/bin/env bash
# One-time setup on Apple Silicon. Needs uv: https://docs.astral.sh/uv/
set -euo pipefail
uv sync --extra mac --extra dev
uv run python -m srr.data --out data
echo "Setup done. Next: scripts/phase0_eval.sh"
