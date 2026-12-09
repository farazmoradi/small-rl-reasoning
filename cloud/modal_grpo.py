"""Phase 2 on Modal: GRPO on Qwen2.5-0.5B-Instruct (GSM8K), then eval base vs trained.

Budget-first: one A10 (24 GB, ~$0.99/h), full fine-tune of a 0.5B model,
TRL GRPOTrainer with vLLM colocated for fast rollouts, hard timeouts.

    uv run modal run cloud/modal_grpo.py --smoke             # 10 steps + tiny eval, a few cents
    uv run modal run --detach cloud/modal_grpo.py            # full run (default 600 steps)

Checkpoints and result JSONs go to the Modal Volume "srr-runs":
    uv run modal volume ls srr-runs
    uv run modal volume get srr-runs results/ ./results/modal/
"""
from __future__ import annotations

import json
import statistics
import time
from datetime import datetime, timezone

import modal

GPU = "L40S"  # A10 (24 GB) OOMed in the smoke test with vLLM colocated + full fine-tune
MINUTES = 60
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
INSTRUCTION = "Solve the problem. Put the final answer in \\boxed{}."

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

app = modal.App("srr-grpo")


def _gsm8k(split: str):
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split=split)
    return ds.map(lambda ex: {
        "prompt": [{"role": "user", "content": f"{ex['question']}\n\n{INSTRUCTION}"}],
        "answer": ex["answer"].split("####")[-1].strip().replace(",", ""),
    }, remove_columns=ds.column_names)


def _text(c):
    # TRL passes conversational completions as [{"role": "assistant", "content": ...}].
    return c[0]["content"] if isinstance(c, list) else c


def accuracy_reward(completions, answer, **kwargs):
    from srr.rewards import accuracy
    return [accuracy(_text(c), a, "gsm8k") for c, a in zip(completions, answer)]


def format_reward(completions, **kwargs):
    from srr.rewards import format_ok
    return [format_ok(_text(c)) for c in completions]


@app.function(image=image, gpu=GPU, timeout=150 * MINUTES, volumes=VOLS)
def train(run_name: str, max_steps: int, prompts_per_step: int, num_generations: int,
          lr: float, beta: float, max_completion_length: int, use_vllm: bool) -> str:
    from trl import GRPOConfig, GRPOTrainer

    out = f"/runs/ckpt/{run_name}"
    cfg = GRPOConfig(
        output_dir=out,
        max_steps=max_steps,
        # 8 completions per micro-batch (the full 64 at once OOMs an A10 on the 151k-vocab
        # logits); accumulate to prompts_per_step * num_generations completions per step.
        per_device_train_batch_size=8,
        num_generations=num_generations,
        gradient_accumulation_steps=prompts_per_step * num_generations // 8,
        learning_rate=lr,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=10,
        beta=beta,
        temperature=1.0,
        max_completion_length=max_completion_length,
        reward_weights=[0.9, 0.1],
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=5,
        save_steps=100,
        save_total_limit=3,
        report_to="none",
        use_vllm=use_vllm,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=0.3,
        seed=0,
    )
    trainer = GRPOTrainer(model=BASE_MODEL, reward_funcs=[accuracy_reward, format_reward],
                          args=cfg, train_dataset=_gsm8k("train"))
    t0 = time.time()
    trainer.train()
    trainer.save_model(f"{out}/final")
    with open(f"{out}/log_history.json", "w") as f:
        json.dump({"train_s": time.time() - t0, "log_history": trainer.state.log_history}, f)
    runs.commit()
    return f"{out}/final"


@app.function(image=image, gpu=GPU, timeout=60 * MINUTES, volumes=VOLS)
def evaluate(model_path: str, task: str, limit: int, samples: int, tag: str, run_name: str) -> dict:
    from vllm import LLM, SamplingParams

    from srr.grading import is_correct

    runs.reload()
    if task == "gsm8k":
        ds = _gsm8k("test")
        rows = [{"conv": r["prompt"], "answer": r["answer"]} for r in ds]
    else:
        from datasets import load_dataset
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        rows = [{"conv": [{"role": "user", "content": f"{r['problem']}\n\n{INSTRUCTION}"}],
                 "answer": r["answer"]} for r in ds]
    if limit:
        rows = rows[:limit]

    llm = LLM(model=model_path, max_model_len=2048, gpu_memory_utilization=0.9)
    params = SamplingParams(n=samples, temperature=0.6, top_p=0.95, max_tokens=1024)
    t0 = time.time()
    outs = llm.chat([r["conv"] for r in rows], params, use_tqdm=False)
    elapsed = time.time() - t0
    per, lens = [], []
    for r, o in zip(rows, outs):
        hits = sum(is_correct(c.text, r["answer"], task) for c in o.outputs)
        per.append(hits / samples)
        lens += [len(c.token_ids) for c in o.outputs]
    res = {"task": task, "tag": tag, "model": model_path, "n_problems": len(rows), "samples": samples,
           "pass_at_1": statistics.mean(per), "mean_tokens": statistics.mean(lens),
           "generate_s": elapsed, "gpu": GPU, "time": datetime.now(timezone.utc).isoformat()}
    import os
    os.makedirs(f"/runs/results/{run_name}", exist_ok=True)
    with open(f"/runs/results/{run_name}/{task}_{tag}.json", "w") as f:
        json.dump(res, f, indent=2)
    runs.commit()
    return res


@app.local_entrypoint()
def main(smoke: bool = False, max_steps: int = 600, prompts_per_step: int = 8, num_generations: int = 8,
         lr: float = 1e-6, beta: float = 0.04, max_completion_length: int = 512, use_vllm: bool = True,
         skip_base_eval: bool = False):
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = f"{stamp}_{'smoke' if smoke else 'grpo'}"
    if smoke:
        max_steps = 10
    lim, samples = (50, 1) if smoke else (0, 4)

    # Base evals run in parallel with training (separate containers).
    base_calls = [] if skip_base_eval else [
        evaluate.spawn(BASE_MODEL, "gsm8k", lim, samples, "base", run_name),
        evaluate.spawn(BASE_MODEL, "math500", lim, samples, "base", run_name),
    ]
    final = train.remote(run_name, max_steps, prompts_per_step, num_generations, lr, beta,
                         max_completion_length, use_vllm)
    trained = [evaluate.spawn(final, t, lim, samples, "grpo", run_name) for t in ("gsm8k", "math500")]
    results = [c.get() for c in base_calls + trained]
    for r in results:
        print(f"{r['task']:8s} {r['tag']:5s} pass@1={r['pass_at_1']:.3f} tokens={r['mean_tokens']:.0f}")
    print(f"Saved under volume srr-runs: results/{run_name}/ and ckpt/{run_name}/")
