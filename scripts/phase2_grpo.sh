#!/usr/bin/env bash
# Phase 2: LoRA GRPO on GSM8K, then re-evaluate with the adapter.
set -euo pipefail
uv run mlx_lm_lora.train -c configs/grpo_gsm8k.yaml
uv run python -m srr.evaluate --task gsm8k --model Qwen/Qwen2.5-0.5B-Instruct --adapter adapters/phase2
