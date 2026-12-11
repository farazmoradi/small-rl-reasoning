"""Caveman RL on Modal: GRPO from the Phase 2 model with a filler penalty.

    reward = correct - lambda(step) * filler_ratio(completion)     (+ 0.1 * boxed format, separate)

lambda rises linearly from 0 to --lam-max over training. filler_ratio is in [0, 1], so with
lam_max <= 0.5 a wrong answer (<= 0) never beats a right one (>= 0.5). No budget sentence in
the prompt. A checkpoint every --save-every steps; each one, plus Phase 2, is then evaluated
greedily on GSM8K test: accuracy, mean tokens, mean filler, and the sheep / Janet answers.

    uv run modal run cloud/modal_caveman.py --smoke                 # 10 steps, 50-problem evals
    uv run modal run --detach cloud/modal_caveman.py                # 750 steps, ~ $5

Outputs: volume srr-runs, ckpt/<run>/checkpoint-*/ and results/<run>/.
"""
from __future__ import annotations

import json
import os
import statistics
import time
from datetime import datetime

import modal

GPU = "L40S"
MINUTES = 60
PHASE2_MODEL = "/runs/ckpt/20261203-163546_grpo/final"
INSTRUCTION = "Solve the problem. Put the final answer in \\boxed{}."
SHOW = {"sheep": "Toulouse", "janet": "Janet"}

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
app = modal.App("srr-caveman")


def _prompt(problem: str) -> list[dict]:
    return [{"role": "user", "content": f"{problem}\n\n{INSTRUCTION}"}]


def _text(c):
    return c[0]["content"] if isinstance(c, list) else c


def _train_dataset(seed: int = 0):
    """Same data as Phase 3: GSM8K train + MATH-lighteval train levels 1-3."""
    import random

    from datasets import Dataset, load_dataset

    from srr.grading import extract_boxed

    rows = [{"problem": ex["question"], "task": "gsm8k",
             "answer": ex["answer"].split("####")[-1].strip().replace(",", "")}
            for ex in load_dataset("openai/gsm8k", "main", split="train")]
    for ex in load_dataset("DigitalLearningGmbH/MATH-lighteval", split="train"):
        if ex["level"] in ("Level 1", "Level 2", "Level 3") and (ans := extract_boxed(ex["solution"])):
            rows.append({"problem": ex["problem"], "task": "math500", "answer": ans})
    random.Random(seed).shuffle(rows)
    for r in rows:
        r["prompt"] = _prompt(r.pop("problem"))
    return Dataset.from_list(rows)


class Step:
    """Current optimizer step, set by a callback so the reward can schedule lambda."""
    value = 0


def make_caveman_reward(lam_max: float, max_steps: int, sample_path: str, sample_every: int = 25):
    seen = set()

    def caveman_reward(completions, answer, task, **kwargs):
        from srr.caveman import filler_ratio
        from srr.rewards import accuracy
        lam = lam_max * min(1.0, Step.value / max(1, max_steps))
        out, rows = [], []
        for c, a, t in zip(completions, answer, task):
            text = _text(c)
            ok, f = accuracy(text, a, t), filler_ratio(text)
            out.append(ok - lam * f)
            rows.append({"correct": ok, "filler": f, "text": text})
        if Step.value % sample_every == 0 and Step.value not in seen:  # read these for reward hacking
            seen.add(Step.value)
            with open(sample_path, "a") as fh:
                fh.write(json.dumps({"step": Step.value, "lambda": lam, "samples": rows[:4],
                                     "mean_filler": statistics.mean(r["filler"] for r in rows),
                                     "acc": statistics.mean(r["correct"] for r in rows)}) + "\n")
        return out
    return caveman_reward


def format_reward(completions, **kwargs):
    from srr.rewards import format_ok
    return [format_ok(_text(c)) for c in completions]


@app.function(image=image, gpu=GPU, timeout=180 * MINUTES, volumes=VOLS)
def train(run_name: str, max_steps: int, lam_max: float, save_every: int, lr: float, beta: float,
          max_completion_length: int) -> list[str]:
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    class StepCb(TrainerCallback):
        def on_step_begin(self, args, state, control, **kw):
            Step.value = state.global_step

    runs.reload()
    out, res = f"/runs/ckpt/{run_name}", f"/runs/results/{run_name}"
    os.makedirs(res, exist_ok=True)
    cfg = GRPOConfig(
        output_dir=out, max_steps=max_steps,
        per_device_train_batch_size=8, num_generations=8, gradient_accumulation_steps=8,  # 64/step
        learning_rate=lr, lr_scheduler_type="constant_with_warmup", warmup_steps=10,
        beta=beta, temperature=1.0, max_completion_length=max_completion_length,
        reward_weights=[1.0, 0.1], bf16=True, gradient_checkpointing=True,
        logging_steps=5, save_steps=save_every, save_only_model=True, report_to="none",
        use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=0.3, seed=0,
    )
    trainer = GRPOTrainer(
        model=PHASE2_MODEL, args=cfg, train_dataset=_train_dataset(), callbacks=[StepCb()],
        reward_funcs=[make_caveman_reward(lam_max, max_steps, f"{res}/train_samples.jsonl"), format_reward])
    t0 = time.time()
    trainer.train()
    with open(f"{res}/log_history.json", "w") as f:
        json.dump({"train_s": time.time() - t0, "lam_max": lam_max, "lr": lr, "beta": beta,
                   "log_history": trainer.state.log_history}, f)
    runs.commit()
    return sorted((f"{out}/{d}" for d in os.listdir(out) if d.startswith("checkpoint-")),
                  key=lambda p: int(p.rsplit("-", 1)[1]))


@app.function(image=image, gpu=GPU, timeout=60 * MINUTES, volumes=VOLS)
def evaluate(model_path: str, tag: str, run_name: str, limit: int) -> dict:
    from datasets import load_dataset
    from vllm import LLM, SamplingParams

    from srr.caveman import filler_ratio
    from srr.grading import is_correct

    runs.reload()
    rows = [{"problem": r["question"], "answer": r["answer"].split("####")[-1].strip().replace(",", "")}
            for r in load_dataset("openai/gsm8k", "main", split="test")]
    rows = rows[:limit] if limit else rows
    llm = LLM(model=model_path, max_model_len=2048, gpu_memory_utilization=0.9, seed=0)
    outs = llm.chat([_prompt(r["problem"]) for r in rows],
                    SamplingParams(temperature=0.0, max_tokens=768), use_tqdm=False)
    recs = []
    for r, o in zip(rows, outs):
        c = o.outputs[0]
        recs.append({"problem": r["problem"], "correct": is_correct(c.text, r["answer"], "gsm8k"),
                     "tokens": len(c.token_ids), "filler": filler_ratio(c.text), "output": c.text})
    res = {"tag": tag, "model": model_path, "n": len(recs),
           "accuracy": statistics.mean(x["correct"] for x in recs),
           "mean_tokens": statistics.mean(x["tokens"] for x in recs),
           "filler": statistics.mean(x["filler"] for x in recs),
           "caveman_frac": statistics.mean(x["filler"] < 0.15 for x in recs)}
    for name, key in SHOW.items():
        hit = next((x for x in recs if key in x["problem"]), None)
        res[name] = hit and {k: hit[k] for k in ("correct", "tokens", "filler", "output")}
    d = f"/runs/results/{run_name}"
    os.makedirs(d, exist_ok=True)
    with open(f"{d}/eval_{tag}.json", "w") as f:
        json.dump({"summary": res, "records": recs}, f)
    runs.commit()
    return res


@app.local_entrypoint()
def main(smoke: bool = False, max_steps: int = 750, lam_max: float = 0.5, save_every: int = 150,
         lr: float = 1e-6, beta: float = 0.04, max_completion_length: int = 768, eval_limit: int = 0,
         skip_baseline: bool = False):
    run_name = f"{datetime.now():%Y%m%d-%H%M%S}_{'cavesmoke' if smoke else 'caveman'}"
    if smoke:
        max_steps, save_every, eval_limit = 10, 5, 50
    base = None if skip_baseline else evaluate.spawn(PHASE2_MODEL, "phase2", run_name, eval_limit)
    ckpts = train.remote(run_name, max_steps, lam_max, save_every, lr, beta, max_completion_length)
    calls = [evaluate.spawn(p, f"step{p.rsplit('-', 1)[1]}", run_name, eval_limit) for p in ckpts]
    results = ([base.get()] if base else []) + [c.get() for c in calls]
    print(f"\n{'model':10s} {'acc':>6s} {'tokens':>7s} {'filler':>7s} {'f<0.15':>7s}")
    for r in results:
        print(f"{r['tag']:10s} {r['accuracy']:6.3f} {r['mean_tokens']:7.0f} {r['filler']:7.3f} {r['caveman_frac']:7.2f}")
    for r in results:
        for name in SHOW:
            if r.get(name):
                print(f"\n--- {r['tag']} {name} correct={r[name]['correct']} tok={r[name]['tokens']}\n{r[name]['output']}")
    with open(f"caveman_rl_{run_name}.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved under volume srr-runs: results/{run_name}/ and ckpt/{run_name}/")
