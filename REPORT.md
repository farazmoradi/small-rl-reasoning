# Report: RL for reasoning in a 0.5B model

**Goal**, from the talk that motivated this work (Nathan Lambert, 22:56): *"a controlled RL environment or study and you have this hyperparameter which is like, how much do you want the model to compress its reasoning … over time? And it's like, can you get the model to have caveman speak to compress its COT and … to control it and to release the checkpoints with different reasoning behavior from the same base model and let people study it."*

Model: **Qwen2.5-0.5B-Instruct**. Test sets: **GSM8K** (1,319 grade-school word problems) and **MATH-500** (500 competition problems, levels 1-5). Phases 2-4 average 4 tries per problem; caveman phases use greedy decoding. Total Modal spend: about $27 (one L40S GPU, ~$2/h). Per-phase costs are estimates from run times; about $5 of the total went to smoke tests, failed attempts and a dropped side run.

**Findings**
1. **RL alone improves accuracy**: GSM8K 46.9% → 52.2% with only a right/wrong reward (no teacher, no worked solutions).
2. **RL makes a token budget meaningful**: after the right length reward, the model gets shorter or longer when asked, and at every budget it beats simply cutting the old model off.
3. **Main result, closest to the goal (Phase 7): one RL hyperparameter controls caveman style**: a filler-word penalty cuts filler from 0.47 to 0.17 at the same accuracy. Prompting and SFT could not.
4. **Length and style are separate knobs.** The length reward shortens without changing wording; the style reward changes wording but barely shortens.
5. **There is a compression floor** for a 0.5B model: every method that went below ~100 tokens halved accuracy.

---

## Phase 0: baseline (Mac, free)
**Did:** ran the untrained 0.5B model (50 problems × 4) on the M1 Pro; speed-tested the 1.5B reference model.

| | Accuracy | Avg tokens |
|---|---|---|
| GSM8K | 45.5% | 321 |
| MATH-500 | 28.5% | 517 |

0.5B runs at ~120 tok/s; the 1.5B at ~25 tok/s with heavy swapping.
A first GRPO try on the Mac (LoRA, 1 question per step) did not move accuracy (46.6% → 45.5%).

**Decision:** heavy runs go to a cloud GPU (Modal L40S); training needs more questions per step and full fine-tuning.

## Phase 1: check the measuring tool (Modal, ~$2)
**Did:** evaluated two published 1.5B models on MATH-500 to make sure our scoring matches theirs.

| Model | Ours | Published |
|---|---|---|
| DeepScaleR-1.5B (R1-Distill + GRPO) | 86.6% | 87.8% |
| R1-Distill-Qwen-1.5B | 81.8% | 82.8% |

**Decision:** scores match within ~1 point, so our evaluation can be trusted. Go ahead with RL on the 0.5B. (Unlike DeepScaleR, we skip the "copy a big model's reasoning" step and go straight to RL.)

## Phase 2: plain GRPO (Modal, ~$4)
**Did:** 750 steps on GSM8K train (6,000 questions, 8 answers each). Reward: 1 if the final answer is right, else 0 (+0.1 for using `\boxed{}`).

| | Before | After |
|---|---|---|
| GSM8K | 46.9% | **52.2%** |
| MATH-500 | 32.0% | 32.4% |
| GSM8K avg tokens | ~310 | ~290 |

Follow-up (pass@k, 300 problems × 64 tries): RL wins at 1 try (47.9% vs 36.7%) but the gap shrinks at 64 tries (94.7% vs 91.0%). RL mostly makes the model pick its good answer first time, rather than teaching new skills.

**Decision:** RL works. Next, try to control answer length.

## Phase 3: reward short answers (L1 "Max") (Modal, ~$4)
**Did:** started from Phase 2. Prompt adds "Think for N tokens." (N random, 50-600). Reward = correct × (bonus for being under N, penalty for going over).

| | Phase 2 | Phase 3 |
|---|---|---|
| GSM8K | 52.6%, 290 tok | 51.5%, **157 tok** |
| MATH-500 | 32.0%, 524 tok | 30.8%, **367 tok** |

Half the tokens, same accuracy (gaps are within noise). What got cut: plans, restated question, headings, closing summaries. Every calculation stayed.
**But** it writes ~157 tokens whatever N is: the reward never punished "too short".

**Decision:** switch to a reward that punishes missing N in both directions.

## Phase 4: reward the exact length (L1 "Exact") (Modal, ~$4)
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

## Caveman: how we measure it
**Filler ratio** = share of words that are glue words (a, the, is, we, need, therefore, calculate, ... ~80 words; `src/srr/caveman.py`). Numbers and math symbols don't count. Normal answers score ~0.46; "Seattle 20. Charleston 4*20=80." scores 0. It's our own rough proxy, not a standard metric.

Note: Phase 3 (short answers) already cut tokens 46% but filler only 0.46 → 0.44, so short ≠ caveman.

## Phase 5: caveman by prompting (Mac, free)
**Did:** asked the Phase 2 model to answer in caveman notes, then 17 prompt variants on one question (system rules, banned phrases, "equations only", forced first words, few-shot examples), best ones on 50 problems.

| Prompt (200 problems) | Accuracy | Tokens | Filler |
|---|---|---|---|
| normal | 54.0% | 277 | 0.47 |
| "caveman notes" instruction | 51.0% | 266 | 0.46 |
| Chain of Draft ("≤5 words per step") | 51.5% | 232 | 0.45 |

| Best few-shot (50 problems) | Accuracy | Tokens | Filler | Caveman answers |
|---|---|---|---|---|
| normal | 50% | 283 | 0.46 | 0/50 |
| 3 terse worked examples | 44% | 114 | 0.28 | 14/50 |

Instructions are ignored. Examples work only as real chat turns, and the model copies the closest example. Matches Chain of Draft's report that terse prompting is weak zero-shot and on small Qwen models.

**Decision:** style has to come from training.

## Phase 6: caveman by SFT (Mac, free)
**Did:** LoRA SFT of Phase 2 on terse answers. (A) GSM8K train solutions cut to just their equations (7,278 examples). (B) Self-distillation: the model's own correct few-shot caveman answers (401 examples).

| Data (200 problems) | Accuracy | Tokens | Filler |
|---|---|---|---|
| Phase 2 | 54.0% | 277 | 0.47 |
| A: equations only | 27.0% | 44 | 0.00 |
| B: self-distilled | 14.5% | 52 | 0.05 |

Too terse: accuracy halved. In A the model loses track of which number is what (Janet: "16\*3=48. 4\*4=16. 48+16=64. 64\*2=128."). Labels like "Charleston 80" act as variable names. B overfit (401 examples).

**Decision:** use RL, so only terse answers that stay correct are rewarded.

## Phase 7: caveman by RL (Modal, ~$5)
**Did:** GRPO from Phase 2, reward = correct − λ × filler, with λ rising linearly 0 → 0.5 over 750 steps; checkpoint every 150 steps.

**How λ works.** λ sets how much filler costs in the reward. Two correct answers, one wordy (filler 0.5), one terse (filler 0.1):

| λ | Wordy reward | Terse reward | Effect |
|---|---|---|---|
| 0 | 1.00 | 1.00 | style doesn't matter |
| 0.1 | 0.95 | 0.99 | small push toward terse |
| 0.5 | 0.75 | 0.95 | clear push toward terse |

A wrong answer scores 0 − λ × filler, always below any correct answer, so the model never trades correctness for style. GRPO pushes up answers that score above their group's average, so a bigger λ pushes harder toward terse answers. λ grows a little every step ("over time"), so each checkpoint is more caveman than the last.

| Checkpoint (full GSM8K, greedy) | Accuracy | Tokens | Filler | Answers with filler < 0.15 |
|---|---|---|---|---|
| Phase 2 | 52.8% | 292 | 0.47 | 0% |
| step 150 | 56.2% | 297 | 0.37 | 0% |
| step 300 | 55.8% | 272 | 0.32 | 5% |
| step 450 | 53.7% | 248 | 0.26 | 14% |
| step 600 | 53.1% | 236 | 0.22 | 27% |
| step 750 | 52.3% | 242 | **0.17** | 47% |

λ at each checkpoint: 0.1, 0.2, 0.3, 0.4, 0.5 (step 150 → 750).

**Checkpoints on Hugging Face** ([collection](https://huggingface.co/collections/farazmoradi98/caveman-cot-compression-qwen25-05b-6b1f2a833b73efb7f8d843b4)), each with a model card, its GSM8K numbers and an example answer:

- Phase 2 (λ = 0): [`qwen2.5-0.5b-grpo-gsm8k`](https://huggingface.co/farazmoradi98/qwen2.5-0.5b-grpo-gsm8k)
- step 150 (λ = 0.1): [`qwen2.5-0.5b-caveman-lambda0.1`](https://huggingface.co/farazmoradi98/qwen2.5-0.5b-caveman-lambda0.1)
- step 300 (λ = 0.2): [`qwen2.5-0.5b-caveman-lambda0.2`](https://huggingface.co/farazmoradi98/qwen2.5-0.5b-caveman-lambda0.2)
- step 450 (λ = 0.3): [`qwen2.5-0.5b-caveman-lambda0.3`](https://huggingface.co/farazmoradi98/qwen2.5-0.5b-caveman-lambda0.3)
- step 600 (λ = 0.4): [`qwen2.5-0.5b-caveman-lambda0.4`](https://huggingface.co/farazmoradi98/qwen2.5-0.5b-caveman-lambda0.4)
- step 750 (λ = 0.5): [`qwen2.5-0.5b-caveman-lambda0.5`](https://huggingface.co/farazmoradi98/qwen2.5-0.5b-caveman-lambda0.5)

![Accuracy vs caveman score](results/charts/caveman_accuracy_vs_filler.png)

Style changed at no accuracy cost, and one run gives a series of checkpoints from normal to caveman. But tokens fell only 17%: per answer, ~51 filler words went away while layout and LaTeX grew. It moved labels into LaTeX, e.g. `\text{Charleston's sheep} = 4 \times \text{Seattle's sheep} = 4 \times 20 = 80`, which the filler metric doesn't penalize.

## Conclusion
- **The idea from the talk works at small scale.** One RL hyperparameter (λ, the filler penalty), ramped over training, gives a series of checkpoints from the same base model that go from normal to caveman style (filler 0.47 → 0.17) with no accuracy loss (~52-56% on GSM8K).
- **RL is needed.** Prompting can't make a 0.5B model terse, and SFT on terse answers halves accuracy. RL works because it only rewards terse answers that are still correct.
- **Style is not the same as length.** Caveman style cut tokens only 17%. The model kept labeled steps, and moved some words into LaTeX, which our word-based score doesn't catch. A length reward (Phase 4) cuts tokens without changing style.
- **We haven't hit the limit.** Accuracy held up to λ = 0.5; a larger λ would show where caveman starts to cost accuracy. Separately, SFT experiments suggest a floor of ~100-130 tokens for this model.

## Open questions
Three main questions, with our current thinking:

1. **What should "caveman" mean, and how do we measure it without loopholes?** Why caveman at all: it makes answers cheaper, and it tests whether the reasoning needs the words or the words are decoration. Any single score gets gamed (our model hid words in LaTeX labels). Our current idea is two signals that cover each other: tokens (you can't fake being short) plus filler counted over all text, including `\text{}`. A learned judge is another option, but it can be gamed too.
2. **Bigger model, or compress the length-control model?** Is the ~100-130-token floor a 0.5B limit, and would 1.5B (e.g. DeepScaleR) compress further? Before scaling up, we'd add the caveman penalty to the Phase 4 model (already short and follows N). That's the order we haven't tried, and it asks whether one model can be both short and caveman.
3. **Should λ grow with time or with how good the model is?** We raised λ by step count. The alternative is a thermostat: raise λ while training accuracy stays above a target, and lower it when accuracy dips ("compress as much as possible at accuracy X", with λ as a Lagrange multiplier). The model would then find its own breaking point.

Other gaps:
- Our λ ramp mixes two effects: each later checkpoint has a bigger λ *and* more RL steps. A λ = 0 control run of the same length, or separate fixed-λ runs, would separate them.
- What would people want to study in the released checkpoints, and what else should we release with them (training samples, eval outputs)?

**Next run (planned):** start from the Phase 4 model, reward = correct − λ × filler (counted over all text, LaTeX included) − μ × tokens, with λ following training accuracy instead of the step count. This touches all three questions in one run (~$5).

---

## Caveats
- **Noise:** with 1,319 problems, gaps under ~2 points are noise. The 64 → 512 gain (4.6 pts) is probably real, but this is one run with one seed.
- At small N the comparison flatters Phase 4: asked for 64, it actually writes 128.
- Caveman results are one run each, mostly greedy decoding; the 200-problem evals have ~±3.5 pt noise.
- Phase numbering here differs from the original plan in README.md (there, Phase 4 meant scaling to 1.5B).

Raw results: `results/modal/`, `results/caveman_prompt/`, `results/caveman_iter/`, `results/caveman_sft/`. Line chart of all phases: `results/charts/gsm8k_accuracy_vs_tokens.png`.
