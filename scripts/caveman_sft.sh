#!/usr/bin/env bash
# Caveman SFT on the Mac (free). Option A (calc notes) then Option B (self-distillation).
#   bash scripts/caveman_sft.sh A    # or B
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=models/phase2
LORA="--model $MODEL --train --fine-tune-type lora --num-layers 16 --batch-size 8 \
      --learning-rate 1e-4 --mask-prompt --steps-per-eval 100 --save-every 200 --max-seq-length 512"

case "${1:-A}" in
A)
  uv run python scripts/caveman_sft_data.py calc --tag --out data/caveman_calc
  uv run mlx_lm.lora $LORA --data data/caveman_calc --iters 600 --adapter-path adapters/caveman_calc
  uv run python scripts/caveman_sft_eval.py --adapter adapters/caveman_calc --modes tag,plain --name calc
  ;;
B)
  uv run python scripts/caveman_sft_data.py distill --tag --model $MODEL --out data/caveman_distill
  N=$(wc -l < data/caveman_distill/train.jsonl)
  ITERS=$(( N * 3 / 8 )); ITERS=$(( ITERS < 200 ? 200 : ITERS ))   # ~3 epochs
  uv run mlx_lm.lora $LORA --data data/caveman_distill --iters $ITERS --adapter-path adapters/caveman_distill
  uv run python scripts/caveman_sft_eval.py --adapter adapters/caveman_distill --modes tag,plain --name distill
  ;;
esac
