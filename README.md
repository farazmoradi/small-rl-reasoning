# small-rl-reasoning

Can a short, cheap RL run make a 0.5 to 1.5B open model reason better on math, and can we
control how long it thinks? GRPO with a verifiable reward (DeepScaleR-style) plus an
L1-style length target, evaluated on GSM8K and MATH-500. Built to run on an M1 Pro 16GB,
with heavier steps on an M3 Max or cloud GPUs.

Plan doc: see the project thread ("Small-model RL reasoning experiment: plan").

## Setup (Apple Silicon)

```bash
# needs uv: https://docs.astral.sh/uv/
scripts/setup_mac.sh        # installs MLX deps, writes data/*.jsonl
uv run pytest -q            # grader and reward tests
```

## Phases

| Phase | Where | Script | Gate |
| --- | --- | --- | --- |
| 0. Eval harness, 0.5B baseline | M1 Pro | `scripts/phase0_eval.sh` | Checker agrees with hand-grading on 50 answers |
| 1. Reproduce 1.5B references | M3 Max | `scripts/phase1_reference.sh` | MATH-500 within ~2 pts of 82.8 / 87.8 |
| 2. LoRA GRPO on GSM8K | M1 Pro | `scripts/phase2_grpo.sh` | GSM8K test gain above seed noise |
| 3. L1-Max length reward | M1 Pro / M3 Max | (todo) | Accuracy vs tokens beats truncation |
| 4. Scale to 1.5B | Cloud | `cloud/` | Only if 2 and 3 work |

## Layout

```
configs/    eval.yaml (fixed eval settings), grpo_gsm8k.yaml (mlx-lm-lora GRPO)
src/srr/    data.py, grading.py, evaluate.py, rewards.py
scripts/    one script per phase
results/    one JSON per eval run (raw outputs in results/raw/, gitignored)
cloud/      Phase 4 configs, unused for now
```

## References

- DeepScaleR-1.5B-Preview: https://huggingface.co/agentica-org/DeepScaleR-1.5B-Preview
- L1 / LCPO: https://arxiv.org/abs/2503.04697
- mlx-lm-lora (GRPO on MLX): https://github.com/Goekdeniz-Guelmez/mlx-lm-lora
