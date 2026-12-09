"""Evaluate a model on GSM8K or MATH-500 with MLX and save one results JSON per run.

    python -m srr.evaluate --config configs/eval.yaml --task gsm8k \
        --model Qwen/Qwen2.5-0.5B-Instruct [--adapter adapters/phase2] [--limit 100]

Logs Pass@1 averaged over `samples` per problem and mean output tokens.
Generation is one sequence at a time: simple, but slow for long R1-style answers.
Switch to batched generation once Phase 0 measures tokens per second.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from srr.grading import is_correct

DATA = {"gsm8k": "data/gsm8k_test.jsonl", "math500": "data/math500.jsonl"}


def load_rows(task: str, limit: int | None) -> list[dict]:
    rows = [json.loads(l) for l in Path(DATA[task]).read_text().splitlines() if l.strip()]
    return rows[:limit] if limit else rows


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--task", choices=list(DATA), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--samples", type=int, default=None)
    ap.add_argument("--length-budget", type=int, default=None,
                    help="Append the L1-style 'Think for N tokens.' instruction")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    samples = args.samples or cfg["samples"]

    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    model, tok = load(args.model, adapter_path=args.adapter)
    sampler = make_sampler(temp=cfg["temperature"], top_p=cfg.get("top_p", 1.0))

    rows = load_rows(args.task, args.limit)
    per_problem, lengths, records = [], [], []
    t0 = time.time()
    for i, row in enumerate(rows):
        user = row["prompt"]
        if args.length_budget:
            user += f" Think for {args.length_budget} tokens."
        messages = [{"role": "user", "content": user}]
        if cfg.get("system"):
            messages.insert(0, {"role": "system", "content": cfg["system"]})
        prompt = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        hits = 0
        for _ in range(samples):
            out = generate(model, tok, prompt, max_tokens=cfg["max_tokens"], sampler=sampler)
            ok = is_correct(out, row["answer"], args.task)
            n = len(tok.encode(out))
            hits += ok
            lengths.append(n)
            records.append({"i": i, "correct": ok, "tokens": n, "output": out})
        per_problem.append(hits / samples)
        if (i + 1) % 10 == 0:
            print(f"{i+1}/{len(rows)}  acc={statistics.mean(per_problem):.3f}  "
                  f"tok={statistics.mean(lengths):.0f}  {time.time()-t0:.0f}s")

    elapsed = time.time() - t0
    summary = {
        "task": args.task,
        "model": args.model,
        "adapter": args.adapter,
        "length_budget": args.length_budget,
        "n_problems": len(rows),
        "samples": samples,
        "pass_at_1": statistics.mean(per_problem),
        "mean_tokens": statistics.mean(lengths),
        "tokens_per_second": sum(lengths) / elapsed,
        "elapsed_s": elapsed,
        "config": cfg,
        "commit": git_commit(),
        "time": datetime.now(timezone.utc).isoformat(),
    }
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{stamp}_{args.task}_{Path(args.model).name}"
    Path("results").mkdir(exist_ok=True)
    Path(f"results/{name}.json").write_text(json.dumps(summary, indent=2))
    raw = Path("results/raw"); raw.mkdir(parents=True, exist_ok=True)
    (raw / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in records))
    print(json.dumps({k: summary[k] for k in ("pass_at_1", "mean_tokens", "tokens_per_second")}, indent=2))


if __name__ == "__main__":
    main()
