#!/usr/bin/env bash
# Phase 1 (M3 Max): reproduce published MATH-500 Pass@1 for the 1.5B references.
# Published: R1-Distill-Qwen-1.5B 82.8, DeepScaleR-1.5B-Preview 87.8 (avg of 16 samples).
# Needs long outputs: edit configs/eval.yaml max_tokens to 8192 or more first.
set -euo pipefail
for M in deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B agentica-org/DeepScaleR-1.5B-Preview; do
  uv run python -m srr.evaluate --task math500 --model "$M" --samples "${SAMPLES:-4}" ${LIMIT:+--limit $LIMIT}
done
