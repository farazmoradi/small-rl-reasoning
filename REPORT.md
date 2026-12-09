# Report: RL for reasoning in a 0.5B model

Model: **Qwen2.5-0.5B-Instruct**. Test sets: **GSM8K** (1,319 grade-school word problems) and **MATH-500** (500 competition problems, levels 1-5). Every score is the average of 4 tries per problem. Total Modal spend: about $17.

**Two findings**
1. **RL alone improves accuracy**: GSM8K 46.9% → 52.2% with only a right/wrong reward (no teacher, no worked solutions).
2. **RL makes a token budget meaningful**: after the right length reward, the model gets shorter or longer when asked, and at every budget it beats simply cutting the old model off.

---

## Phase 0: baseline on the Mac
**Did:** ran the untrained 0.5B model (50 problems × 4) on the M1 Pro; speed-tested the 1.5B reference model.

| | Accuracy | Avg tokens |
|---|---|---|
| GSM8K | 45.5% | 321 |
| MATH-500 | 28.5% | 517 |

0.5B runs at ~120 tok/s; the 1.5B at ~25 tok/s with heavy swapping.
A first GRPO try on the Mac (LoRA, 1 question per step) did not move accuracy (46.6% → 45.5%).

**Decision:** heavy runs go to a cloud GPU (Modal L40S); training needs more questions per step and full fine-tuning.

## Phase 1: check the measuring tool
**Did:** evaluated two published 1.5B models on MATH-500 to make sure our scoring matches theirs.

| Model | Ours | Published |
|---|---|---|
| DeepScaleR-1.5B (R1-Distill + GRPO) | 86.6% | 87.8% |
| R1-Distill-Qwen-1.5B | 81.8% | 82.8% |

**Decision:** scores match within ~1 point, so our evaluation can be trusted. Go ahead with RL on the 0.5B. (Unlike DeepScaleR, we skip the "copy a big model's reasoning" step and go straight to RL.)

## Phase 2: plain GRPO
**Did:** 750 steps on GSM8K train (6,000 questions, 8 answers each). Reward: 1 if the final answer is right, else 0 (+0.1 for using `\boxed{}`).

| | Before | After |
|---|---|---|
| GSM8K | 46.9% | **52.2%** |
| MATH-500 | 32.0% | 32.4% |
| GSM8K avg tokens | ~310 | ~290 |

Follow-up (pass@k, 300 problems × 64 tries): RL wins at 1 try (47.9% vs 36.7%) but the gap shrinks at 64 tries (94.7% vs 91.0%). RL mostly makes the model pick its good answer first time, rather than teaching new skills.

**Decision:** RL works. Next, try to control answer length.

## Phase 3: reward short answers (L1 "Max")
**Did:** started from Phase 2. Prompt adds "Think for N tokens." (N random, 50-600). Reward = correct × (bonus for being under N, penalty for going over).

| | Phase 2 | Phase 3 |
|---|---|---|
| GSM8K | 52.6%, 290 tok | 51.5%, **157 tok** |
| MATH-500 | 32.0%, 524 tok | 30.8%, **367 tok** |

Half the tokens, same accuracy (gaps are within noise). What got cut: plans, restated question, headings, closing summaries. Every calculation stayed.
**But** it writes ~157 tokens whatever N is: the reward never punished "too short".

**Decision:** switch to a reward that punishes missing N in both directions.

## Phase 4: reward the exact length (L1 "Exact")
**Did:** started from Phase 3. Reward = correct − 0.0025 × |N − tokens used|.

![GSM8K budget comparison](results/charts/gsm8k_budget_bars.png)

| Asked N | Phase 4 accuracy | Phase 4 avg tokens | Phase 2 cut off at N |
|---|---|---|---|
| 64 | 51.7% | 128 | 4.8% |
| 128 | 54.2% | 161 | 9.9% |
| 256 | 55.9% | 218 | 41.5% |
| 512 | **56.3%** | 276 | 52.1% |

MATH-500, same pattern: 28.2% → 33.2% as N goes 64 → 512 (221 → 353 tokens).

**Result:** length now follows N (loosely: it never goes below ~128 or above ~280). Accuracy rises from 64 to 256, then flattens. 256 vs 512 is the same; 128 sits in between.

---

## Caveats
- **Noise:** with 1,319 problems, gaps under ~2 points are noise. The 64 → 512 gain (4.6 pts) is probably real, but this is one run with one seed.
- At small N the comparison flatters Phase 4: asked for 64, it actually writes 128.
- Phase numbering here differs from the original plan in README.md (there, Phase 4 meant scaling to 1.5B).

Raw results: `results/modal/`. Line chart of all phases: `results/charts/gsm8k_accuracy_vs_tokens.png`.
