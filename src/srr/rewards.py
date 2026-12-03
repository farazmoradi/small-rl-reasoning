"""Reward functions for GRPO, usable from mlx-lm-lora via --reward-functions-file.

    mlx_lm_lora.train ... --reward-functions-file src/srr/rewards.py \
        --reward-functions "srr_accuracy,srr_format" --reward-weights "[0.9, 0.1]"

Each function scores a whole batch: it gets prompts, completions and answers
and returns one float per completion. The pure functions below are testable
without MLX; the registered wrappers are added only when mlx-lm-lora is installed.
"""
from __future__ import annotations

import re

from srr.grading import extract_boxed, gsm8k_correct, math_correct

_BUDGET = re.compile(r"Think for (\d+) tokens\.")


def accuracy(completion: str, answer: str, task: str = "gsm8k") -> float:
    """DeepScaleR-style binary reward: 1 if correct, else 0. No partial credit."""
    check = math_correct if task == "math500" else gsm8k_correct
    return 1.0 if check(completion, answer) else 0.0


def format_ok(completion: str) -> float:
    """Small bonus for putting an answer in \\boxed{}. Keep its weight low (reward hacking risk)."""
    return 1.0 if extract_boxed(completion) is not None else 0.0


def l1_max(correct: float, n_tokens: int, budget: int, alpha: float = 0.0003, delta: float = 0.5) -> float:
    """L1-Max (LCPO): correct * clip(alpha * (budget - n) + delta, 0, 1).

    alpha=0.0003 is unverified (see the plan's open questions); delta=0.5 is from the paper.
    """
    return correct * min(1.0, max(0.0, alpha * (budget - n_tokens) + delta))


def budget_from_prompt(prompt: str) -> int | None:
    m = _BUDGET.search(prompt)
    return int(m.group(1)) if m else None


try:  # Registered only when mlx-lm-lora is available (Apple Silicon).
    from mlx_lm_lora.trainer.grpo_reward_functions import register_reward_function

    def _task(t):
        return t if t in ("gsm8k", "math500") else "gsm8k"

    @register_reward_function()
    def srr_accuracy(prompts, completions, answer, types=None):
        types = types or [None] * len(completions)
        return [accuracy(c, a, _task(t)) for c, a, t in zip(completions, answer, types)]

    @register_reward_function()
    def srr_format(prompts, completions, answer, types=None):
        return [format_ok(c) for c in completions]

    @register_reward_function()
    def srr_l1_max(prompts, completions, answer, types=None):
        # Token count approximated by whitespace words x 1.3 until we wire in the tokenizer.
        types = types or [None] * len(completions)
        out = []
        for p, c, a, t in zip(prompts, completions, answer, types):
            acc = accuracy(c, a, _task(t))
            budget = budget_from_prompt(p)
            out.append(acc if budget is None else l1_max(acc, int(len(c.split()) * 1.3), budget))
        return out
except ImportError:
    pass
