"""Cheap follow-up analyses on the trained models (no training):

1. pass@k sharpening test: base vs Phase 2 on 300 random GSM8K test problems x 64 samples.
2. Tokens by difficulty: Phase 2 vs Phase 3 on MATH-500, grouped by level 1-5 (4 samples).
3. Side by side: greedy answers from base, Phase 2, Phase 3 on the first 50 GSM8K test problems.

    uv run modal run cloud/modal_analysis.py --smoke   # tiny sizes, about a cent
    uv run modal run cloud/modal_analysis.py           # about $1-1.50 on L40S
Results: volume srr-runs, results/<stamp>_analysis/{passk,levels,side_by_side}_<tag>.json
"""
from __future__ import annotations

import json
import os
import random
import statistics
from datetime import datetime
from math import comb

import modal

GPU = "L40S"
MODELS = {
    "base": "Qwen/Qwen2.5-0.5B-Instruct",
    "phase2": "/runs/ckpt/20261203-163546_grpo/final",
    "phase3": "/runs/ckpt/20261207-163857_phase3/final",
}
INSTRUCTION = "Solve the problem. Put the final answer in \\boxed{}."
KS = [1, 2, 4, 8, 16, 32, 64]

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.13.0", "datasets", "sympy>=1.13", "antlr4-python3-runtime==4.11",
                    "huggingface-hub==0.36.0")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("srr")
)
hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
runs = modal.Volume.from_name("srr-runs", create_if_missing=True)
app = modal.App("srr-analysis")


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator (Chen et al. 2021): 1 - C(n-c, k) / C(n, k)."""
    return 1.0 if n - c < k else 1.0 - comb(n - c, k) / comb(n, k)


def _conv(problem: str) -> list[dict]:
    return [{"role": "user", "content": f"{problem}\n\n{INSTRUCTION}"}]


@app.function(image=image, gpu=GPU, timeout=60 * 60,
              volumes={"/root/.cache/huggingface": hf_cache, "/runs": runs})
def analyze(tag: str, run_name: str, n_passk: int, n_samples: int, n_side: int, math_limit: int) -> dict:
    from datasets import load_dataset
    from vllm import LLM, SamplingParams

    from srr.grading import is_correct

    runs.reload()
    llm = LLM(model=MODELS[tag], max_model_len=2048, gpu_memory_utilization=0.9, seed=0)
    out_dir = f"/runs/results/{run_name}"
    os.makedirs(out_dir, exist_ok=True)
    gsm = [{"problem": r["question"], "answer": r["answer"].split("####")[-1].strip().replace(",", "")}
           for r in load_dataset("openai/gsm8k", "main", split="test")]
    summary = {"tag": tag}

    if tag in ("base", "phase2"):
        rows = random.Random(0).sample(gsm, n_passk)
        outs = llm.chat([_conv(r["problem"]) for r in rows],
                        SamplingParams(n=n_samples, temperature=1.0, top_p=1.0, max_tokens=1024),
                        use_tqdm=False)
        counts = [sum(is_correct(c.text, r["answer"], "gsm8k") for c in o.outputs) for r, o in zip(rows, outs)]
        ks = [k for k in KS if k <= n_samples]
        res = {"tag": tag, "n_problems": len(rows), "n_samples": n_samples, "temperature": 1.0,
               "pass_at_k": {k: statistics.mean(pass_at_k(n_samples, c, k) for c in counts) for k in ks},
               "never_solved": sum(c == 0 for c in counts), "always_solved": sum(c == n_samples for c in counts),
               "correct_counts": counts}
        json.dump(res, open(f"{out_dir}/passk_{tag}.json", "w"), indent=2)
        summary["pass_at_k"] = res["pass_at_k"]

    if tag in ("phase2", "phase3"):
        ds = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))[: math_limit or None]
        outs = llm.chat([_conv(r["problem"]) for r in ds],
                        SamplingParams(n=4, temperature=0.6, top_p=0.95, max_tokens=1024), use_tqdm=False)
        by = {}
        for r, o in zip(ds, outs):
            b = by.setdefault(int(r["level"]), {"acc": [], "tok_correct": [], "tok_wrong": []})
            for c in o.outputs:
                ok = is_correct(c.text, r["answer"], "math500")
                b["acc"].append(ok)
                (b["tok_correct"] if ok else b["tok_wrong"]).append(len(c.token_ids))
        levels = {lv: {"n_answers": len(b["acc"]), "accuracy": statistics.mean(b["acc"]),
                       "mean_tokens": statistics.mean(b["tok_correct"] + b["tok_wrong"]),
                       "mean_tokens_correct": statistics.mean(b["tok_correct"]) if b["tok_correct"] else None,
                       "mean_tokens_wrong": statistics.mean(b["tok_wrong"]) if b["tok_wrong"] else None}
                  for lv, b in sorted(by.items())}
        json.dump({"tag": tag, "levels": levels}, open(f"{out_dir}/levels_{tag}.json", "w"), indent=2)
        summary["levels"] = levels

    rows = gsm[:n_side]
    outs = llm.chat([_conv(r["problem"]) for r in rows],
                    SamplingParams(temperature=0.0, max_tokens=1024), use_tqdm=False)
    side = [{"i": i, "problem": r["problem"], "answer": r["answer"], "output": o.outputs[0].text,
             "tokens": len(o.outputs[0].token_ids),
             "correct": is_correct(o.outputs[0].text, r["answer"], "gsm8k")}
            for i, (r, o) in enumerate(zip(rows, outs))]
    json.dump(side, open(f"{out_dir}/side_by_side_{tag}.json", "w"), indent=2)
    summary["side_by_side"] = {"accuracy": statistics.mean(s["correct"] for s in side),
                               "mean_tokens": statistics.mean(s["tokens"] for s in side)}
    runs.commit()
    return summary


@app.local_entrypoint()
def main(smoke: bool = False):
    run_name = datetime.now().strftime("%Y%m%d-%H%M%S") + ("_analysis_smoke" if smoke else "_analysis")
    args = (run_name, 10, 8, 5, 20) if smoke else (run_name, 300, 64, 50, 0)
    results = [c.get() for c in [analyze.spawn(t, *args) for t in MODELS]]
    print(json.dumps(results, indent=2))
    print(f"Saved under volume srr-runs: results/{run_name}/")
