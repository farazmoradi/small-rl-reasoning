"""Phase 1 on Modal: evaluate the 1.5B reference models on MATH-500 with vLLM.

Cheapest path: one GPU container, all prompts in one vLLM call (vLLM batches
internally), weights cached in a Modal Volume so reruns skip the download.

    uv run modal run cloud/modal_phase1.py --limit 50 --samples 1            # smoke test, cents
    uv run modal run cloud/modal_phase1.py --samples 4                        # full 500, 4 tries
    uv run modal run cloud/modal_phase1.py --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --samples 4

Run `python -m srr.data` first so data/math500.jsonl exists locally.
Results are written locally to results/<stamp>_modal_math500_<model>.json (+ raw/).
"""
from __future__ import annotations

import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import modal

GPU = "L40S"  # 48 GB, ~$2/h. Alternatives: "A10" (~$1/h, 24 GB), "H100" (~$4.3/h, faster).
MINUTES = 60

# Prompt suffix used by DeepScaleR's eval (from memory of the rllm repo; verify before quoting numbers).
DEEPSCALER_SUFFIX = "Let's think step by step and output the final answer within \\boxed{}."

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.13.0", "huggingface-hub==0.36.0", "sympy>=1.13",
                    "antlr4-python3-runtime==4.11")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("srr")
)
hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("vllm-cache", create_if_missing=True)

app = modal.App("srr-phase1")


@app.function(
    image=image,
    gpu=GPU,
    timeout=120 * MINUTES,  # hard cap so a bug can't burn credits
    volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache},
)
def run_eval(rows: list[dict], model: str, samples: int, max_tokens: int,
             temperature: float, top_p: float, suffix: str) -> dict:
    from vllm import LLM, SamplingParams

    from srr.grading import is_correct

    llm = LLM(model=model, max_model_len=max_tokens + 1024, gpu_memory_utilization=0.92)
    params = SamplingParams(n=samples, temperature=temperature, top_p=top_p, max_tokens=max_tokens)
    convs = [[{"role": "user", "content": f"{r['problem']} {suffix}"}] for r in rows]

    t0 = time.time()
    outs = llm.chat(convs, params, use_tqdm=True)
    elapsed = time.time() - t0

    per_problem, lengths, records, truncated = [], [], [], 0
    for i, (row, out) in enumerate(zip(rows, outs)):
        hits = 0
        for c in out.outputs:
            ok = is_correct(c.text, row["answer"], "math500")
            n = len(c.token_ids)
            hits += ok
            lengths.append(n)
            truncated += c.finish_reason == "length"
            records.append({"i": i, "correct": ok, "tokens": n, "finish": c.finish_reason, "output": c.text})
        per_problem.append(hits / samples)

    return {
        "pass_at_1": statistics.mean(per_problem),
        "mean_tokens": statistics.mean(lengths),
        "truncated_frac": truncated / len(lengths),
        "output_tokens_per_second": sum(lengths) / elapsed,
        "generate_s": elapsed,
        "records": records,
    }


@app.local_entrypoint()
def main(model: str = "agentica-org/DeepScaleR-1.5B-Preview", limit: int = 0, samples: int = 1,
         max_tokens: int = 8192, temperature: float = 0.6, top_p: float = 0.95):
    rows = [json.loads(l) for l in Path("data/math500.jsonl").read_text().splitlines() if l.strip()]
    # data.py stores the prompt with our own instruction; recover the bare problem text.
    for r in rows:
        r["problem"] = r["prompt"].rsplit("\n\nSolve the problem.", 1)[0]
    if limit:
        rows = rows[:limit]

    t0 = time.time()
    res = run_eval.remote(rows, model, samples, max_tokens, temperature, top_p, DEEPSCALER_SUFFIX)
    wall = time.time() - t0
    records = res.pop("records")

    summary = {
        "task": "math500", "backend": "modal-vllm", "gpu": GPU, "model": model,
        "n_problems": len(rows), "samples": samples, "max_tokens": max_tokens,
        "temperature": temperature, "top_p": top_p, "prompt_suffix": DEEPSCALER_SUFFIX,
        **res, "wall_s": wall, "time": datetime.now(timezone.utc).isoformat(),
    }
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{stamp}_modal_math500_{model.split('/')[-1]}"
    Path("results/raw").mkdir(parents=True, exist_ok=True)
    Path(f"results/{name}.json").write_text(json.dumps(summary, indent=2))
    Path(f"results/raw/{name}.jsonl").write_text("\n".join(json.dumps(r) for r in records))
    print(json.dumps({k: summary[k] for k in
                      ("pass_at_1", "mean_tokens", "truncated_frac", "output_tokens_per_second", "wall_s")}, indent=2))
