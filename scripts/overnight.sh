#!/usr/bin/env bash
# Overnight unattended run (local, uncommitted). No set -e: one failed step must not stop the rest.
# Launch: nohup caffeinate -dimsu bash scripts/overnight.sh > results/overnight.log 2>&1 &
set -x
cd "$(dirname "$0")/.."
MODEL=Qwen/Qwen2.5-0.5B-Instruct
ITERS=${ITERS:-400}
stamp() { echo "=== $(date '+%F %T %Z') $* ==="; sysctl vm.swapusage; }

stamp "START (iters=$ITERS)"

stamp "a) baseline eval, full GSM8K, samples=1"
uv run python -m srr.evaluate --task gsm8k --model "$MODEL" --samples 1
stamp "a) done, rc=$?"

stamp "b) GRPO training -> adapters/phase2"
uv run mlx_lm_lora.train -c configs/grpo_gsm8k.yaml --iters "$ITERS" \
  --adapter-path adapters/phase2 --save-every 50 --steps-per-report 10 \
  --steps-per-eval 100000 --val-batches 2
stamp "b) done, rc=$?"

stamp "c) adapter eval, full GSM8K, samples=1"
uv run python -m srr.evaluate --task gsm8k --model "$MODEL" --adapter adapters/phase2 --samples 1
stamp "c) done, rc=$?"

stamp "d1) baseline MATH-500 first 100, samples=1"
uv run python -m srr.evaluate --task math500 --model "$MODEL" --limit 100 --samples 1
stamp "d1) done, rc=$?"

stamp "d2) adapter MATH-500 first 100, samples=1"
uv run python -m srr.evaluate --task math500 --model "$MODEL" --adapter adapters/phase2 --limit 100 --samples 1
stamp "d2) done, rc=$?"

stamp "ALL DONE"
