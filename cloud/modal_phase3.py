"""Phase 3 on Modal: L1-Max length control on top of the Phase 2 GRPO model.

Each training prompt gets "Think for N tokens." with a random budget N, and the reward is
L1-Max (arXiv 2503.04697):  r = correct * clip(alpha * (N - n_used) + delta, 0, 1),
plus a small format reward. Then we sweep budgets at eval time and compare against simply
truncating the Phase 2 model at the same budget and forcing an answer.

    uv run modal run cloud/modal_phase3.py --smoke              # 10 steps + 50-problem sweeps
    uv run modal run --detach cloud/modal_phase3.py --max-steps 750

Outputs go to the Modal volume "srr-runs" under results/<run>/ and ckpt/<run>/.
"""
from __future__ import annotations

import json
import random
import statistics
import time
from datetime import datetime, timezone

import modal

GPU = "L40S"
MINUTES = 60
PHASE2_MODEL = "/runs/ckpt/20261203-163546_grpo/final"
INSTRUCTION = "Solve the problem. Put the final answer in \\boxed{}."
EVAL_BUDGETS = [64, 128, 256, 512]

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.13.0", "trl==1.6.0", "peft", "datasets", "accelerate",
                    "sympy>=1.13", "antlr4-python3-runtime==4.11", "huggingface-hub==0.36.0")
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "TOKENIZERS_PARALLELISM": "false",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_python_source("srr")
)
hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
runs = modal.Volume.from_name("srr-runs", create_if_missing=True)
VOLS = {"/root/.cache/huggingface": hf_cache, "/runs": runs}

app = modal.App("srr-phase3")


def _prompt(problem: str, budget: int | None) -> list[dict]:
    text = f"{problem}\n\n{INSTRUCTION}"
    if budget:
        text += f" Think for {budget} tokens."
    return [{"role": "user", "content": text}]


def _train_dataset(min_budget: int, max_budget: int, seed: int = 0):
    """GSM8K train + MATH train levels 1-3 (MATH-500 comes from the test split, so no overlap)."""
    from datasets import Dataset, load_dataset

    from srr.grading import extract_boxed

    rng = random.Random(seed)
    rows = []
    for ex in load_dataset("openai/gsm8k", "main", split="train"):
        rows.append({"problem": ex["question"], "task": "gsm8k",
                     "answer": ex["answer"].split("####")[-1].strip().replace(",", "")})
    for ex in load_dataset("DigitalLearningGmbH/MATH-lighteval", split="train"):
        if ex["level"] in ("Level 1", "Level 2", "Level 3"):
            ans = extract_boxed(ex["solution"])
            if ans:
                rows.append({"problem": ex["problem"], "task": "math500", "answer": ans})
    rng.shuffle(rows)
    for r in rows:
        r["budget"] = rng.randint(min_budget, max_budget)
        r["prompt"] = _prompt(r.pop("problem"), r["budget"])
    return Dataset.from_list(rows)


def _text(c):
    return c[0]["content"] if isinstance(c, list) else c


def make_l1_reward(alpha: float, delta: float):
    def l1_max_reward(completions, answer, task, budget, completion_ids=None, **kwargs):
        from srr.rewards import accuracy, l1_max
        out = []
        for i, (c, a, t, b) in enumerate(zip(completions, answer, task, budget)):
            n = len(completion_ids[i]) if completion_ids is not None else len(_text(c)) // 4
            out.append(l1_max(accuracy(_text(c), a, t), n, int(b), alpha, delta))
        return out
    return l1_max_reward


def make_l1_exact_reward(alpha: float, filler_lam: float = 0.0):
    """L1-Exact: correct - alpha * |N - n_used|. Penalizes missing the target in either direction.
    filler_lam > 0 also subtracts filler_lam * filler_ratio (keeps the caveman style from coming back)."""
    def l1_exact_reward(completions, answer, task, budget, completion_ids=None, **kwargs):
        from srr.caveman import filler_ratio
        from srr.rewards import accuracy
        out = []
        for i, (c, a, t, b) in enumerate(zip(completions, answer, task, budget)):
            n = len(completion_ids[i]) if completion_ids is not None else len(_text(c)) // 4
            pen = filler_lam * filler_ratio(_text(c)) if filler_lam else 0.0
            out.append(accuracy(_text(c), a, t) - alpha * abs(int(b) - n) - pen)
        return out
    return l1_exact_reward


def format_reward(completions, **kwargs):
    from srr.rewards import format_ok
    return [format_ok(_text(c)) for c in completions]


@app.function(image=image, gpu=GPU, timeout=150 * MINUTES, volumes=VOLS)
def train(run_name: str, max_steps: int, alpha: float, delta: float, min_budget: int, max_budget: int,
          lr: float, beta: float, max_completion_length: int, reward: str = "max",
          init_model: str = PHASE2_MODEL, filler_lam: float = 0.0) -> str:
    from trl import GRPOConfig, GRPOTrainer

    runs.reload()
    out = f"/runs/ckpt/{run_name}"
    cfg = GRPOConfig(
        output_dir=out, max_steps=max_steps,
        per_device_train_batch_size=8, num_generations=8, gradient_accumulation_steps=8,  # 64/step
        learning_rate=lr, lr_scheduler_type="constant_with_warmup", warmup_steps=10,
        beta=beta, temperature=1.0, max_completion_length=max_completion_length,
        reward_weights=[0.9, 0.1], bf16=True, gradient_checkpointing=True,
        logging_steps=5, save_steps=100, save_total_limit=3, report_to="none",
        use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=0.3, seed=0,
    )
    length_reward = make_l1_exact_reward(alpha, filler_lam) if reward == "exact" else make_l1_reward(alpha, delta)
    trainer = GRPOTrainer(model=init_model,
                          reward_funcs=[length_reward, format_reward],
                          args=cfg, train_dataset=_train_dataset(min_budget, max_budget))
    t0 = time.time()
    trainer.train()
    trainer.save_model(f"{out}/final")
    with open(f"{out}/log_history.json", "w") as f:
        json.dump({"train_s": time.time() - t0, "reward": reward, "init_model": init_model,
                   "alpha": alpha, "delta": delta, "filler_lam": filler_lam,
                   "budget_range": [min_budget, max_budget],
                   "log_history": trainer.state.log_history}, f)
    runs.commit()
    return f"{out}/final"


def _eval_rows(task: str, limit: int):
    from datasets import load_dataset
    if task == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        rows = [{"problem": r["question"], "answer": r["answer"].split("####")[-1].strip().replace(",", "")}
                for r in ds]
    else:
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        rows = [{"problem": r["problem"], "answer": r["answer"]} for r in ds]
    return rows[:limit] if limit else rows


@app.function(image=image, gpu=GPU, timeout=90 * MINUTES, volumes=VOLS)
def sweep(model_path: str, mode: str, tag: str, run_name: str, limit: int, samples: int) -> list[dict]:
    """mode="budget": prompt says "Think for N tokens", generation is not cut (cap 1024).
    mode="truncate": no budget in the prompt; cut generation at N tokens, then force an answer."""
    from vllm import LLM, SamplingParams

    from srr.caveman import filler_ratio
    from srr.grading import is_correct

    runs.reload()
    llm = LLM(model=model_path, max_model_len=2048, gpu_memory_utilization=0.9, seed=0)
    tok = llm.get_tokenizer()
    results = []
    for task in ("gsm8k", "math500"):
        rows = _eval_rows(task, limit)
        for budget in EVAL_BUDGETS:
            t0 = time.time()
            if mode == "budget":
                convs = [_prompt(r["problem"], budget) for r in rows]
                outs = llm.chat(convs, SamplingParams(n=samples, temperature=0.6, top_p=0.95,
                                                      max_tokens=1024), use_tqdm=False)
                gens = [[(c.text, len(c.token_ids)) for c in o.outputs] for o in outs]
            else:
                heads = [tok.apply_chat_template(_prompt(r["problem"], None), tokenize=False,
                                                 add_generation_prompt=True) for r in rows]
                outs = llm.generate(heads, SamplingParams(n=samples, temperature=0.6, top_p=0.95,
                                                          max_tokens=budget), use_tqdm=False)
                forced, meta = [], []
                for h, o in zip(heads, outs):
                    for c in o.outputs:
                        if c.finish_reason == "length":
                            forced.append(h + c.text + "\n\nFinal answer: \\boxed{")
                        meta.append((c.text, len(c.token_ids), c.finish_reason == "length"))
                tails = iter([x.outputs[0].text for x in llm.generate(
                    forced, SamplingParams(temperature=0.0, max_tokens=24), use_tqdm=False)]) if forced else iter([])
                flat = []
                for text, n, cut in meta:
                    if cut:
                        tail = next(tails).split("}")[0]
                        text = text + "\\boxed{" + tail + "}"  # forced answer: a few tokens, not counted, so cut answers sit at the budget
                    flat.append((text, n))
                gens = [flat[i * samples:(i + 1) * samples] for i in range(len(rows))]
            show = {k: g[0][0] for r, g in zip(rows, gens) for k in ("Toulouse", "Janet")
                    if task == "gsm8k" and k in r["problem"]}
            per, lens, over = [], [], 0
            for r, g in zip(rows, gens):
                per.append(sum(is_correct(t, r["answer"], task) for t, _ in g) / samples)
                lens += [n for _, n in g]
                over += sum(n > budget for _, n in g)
            res = {"task": task, "mode": mode, "tag": tag, "budget": budget, "model": model_path,
                   "n_problems": len(rows), "samples": samples, "pass_at_1": statistics.mean(per),
                   "mean_tokens": statistics.mean(lens),
                   "mean_filler": statistics.mean(filler_ratio(t) for g in gens for t, _ in g),
                   "frac_over_budget": over / len(lens),
                   "examples": show, "generate_s": time.time() - t0, "time": datetime.now(timezone.utc).isoformat()}
            results.append(res)
            print(json.dumps({k: res[k] for k in ("task", "mode", "budget", "pass_at_1", "mean_tokens")}))
    import os
    os.makedirs(f"/runs/results/{run_name}", exist_ok=True)
    with open(f"/runs/results/{run_name}/sweep_{tag}_{mode}.json", "w") as f:
        json.dump(results, f, indent=2)
    runs.commit()
    return results


@app.local_entrypoint()
def main(smoke: bool = False, max_steps: int = 750, alpha: float = 0.0025, delta: float = 0.5,
         min_budget: int = 50, max_budget: int = 600, lr: float = 1e-6, beta: float = 0.04,
         max_completion_length: int = 768, skip_baseline: bool = False, reward: str = "max",
         init_model: str = PHASE2_MODEL, filler_lam: float = 0.0, tag: str = "",
         compare_model: str = "", compare_tag: str = "compare"):
    """--reward exact --init-model /runs/ckpt/20261207-163857_phase3/final --alpha 0.002 --skip-baseline
    trains L1-Exact on top of the Phase 3 (Max) model, as L1 did in the opposite order."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = f"{stamp}_{'p3smoke' if smoke else 'phase3'}{'_exact' if reward == 'exact' else ''}{('_' + tag) if tag else ''}"
    if smoke:
        max_steps = 10
    lim, samples = (50, 1) if smoke else (0, 4)

    # Baselines run in parallel with training: Phase 2 model truncated, and Phase 2 model
    # given the budget prompt it was never trained on.
    base = [] if skip_baseline else [
        sweep.spawn(PHASE2_MODEL, "truncate", "phase2", run_name, lim, samples),
        sweep.spawn(PHASE2_MODEL, "budget", "phase2", run_name, lim, samples),
    ]
    if compare_model:  # e.g. the init checkpoint, given the same budget prompts it was never trained on
        base.append(sweep.spawn(compare_model, "budget", compare_tag, run_name, lim, samples))
    final = train.remote(run_name, max_steps, alpha, delta, min_budget, max_budget, lr, beta,
                         max_completion_length, reward, init_model, filler_lam)
    ours = sweep.spawn(final, "budget", "exact" if reward == "exact" else "phase3", run_name, lim, samples)
    rows = [r for c in base + [ours] for r in c.get()]
    print(f"\n{'task':8s} {'model':7s} {'mode':9s} {'budget':>6s} {'pass@1':>7s} {'tokens':>7s} {'over':>5s} {'filler':>6s}")
    for r in sorted(rows, key=lambda r: (r["task"], r["budget"], r["tag"], r["mode"])):
        print(f"{r['task']:8s} {r['tag']:7s} {r['mode']:9s} {r['budget']:6d} {r['pass_at_1']:7.3f} "
              f"{r['mean_tokens']:7.0f} {r['frac_over_budget']:5.2f} {r.get('mean_filler', 0):6.2f}")
    print(f"Saved under volume srr-runs: results/{run_name}/ and ckpt/{run_name}/")
