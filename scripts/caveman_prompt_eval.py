"""Step 1 of the caveman experiment: can prompting alone make the model terse?

Runs one model on GSM8K test with several instructions (greedy, 1 sample) and reports
accuracy, mean tokens and filler_ratio (srr.caveman) per instruction.

    uv run python scripts/caveman_prompt_eval.py --model <path or HF id> --limit 200
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

from srr.caveman import filler_ratio
from srr.grading import is_correct

PROMPTS = {
    "normal": "Solve the problem. Put the final answer in \\boxed{}.",
    "caveman": ("Solve the problem. Think in short caveman notes: no full sentences, no filler "
                "words, only the key quantities and operations. Put the final answer in \\boxed{}."),
    # Chain of Draft (Xu et al. 2025) style instruction.
    "draft": ("Think step by step, but only keep a minimum draft for each thinking step, "
              "with 5 words at most. Put the final answer in \\boxed{}."),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--prompts", default=",".join(PROMPTS))
    args = ap.parse_args()

    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    model, tok = load(args.model)
    sampler = make_sampler(temp=0.0)
    rows = [json.loads(l) for l in Path("data/gsm8k_test.jsonl").read_text().splitlines() if l.strip()]
    rows = rows[: args.limit]

    summary, records = {}, []
    for name in args.prompts.split(","):
        instr = PROMPTS[name]
        acc, lens, fill = [], [], []
        t0 = time.time()
        for i, row in enumerate(rows):
            question = row["prompt"].rsplit("\n\n", 1)[0]  # strip the default instruction
            msgs = [{"role": "user", "content": f"{question}\n\n{instr}"}]
            prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            out = generate(model, tok, prompt, max_tokens=args.max_tokens, sampler=sampler)
            ok = is_correct(out, row["answer"], "gsm8k")
            n = len(tok.encode(out))
            f = filler_ratio(out)
            acc.append(ok); lens.append(n); fill.append(f)
            records.append({"prompt": name, "i": i, "correct": ok, "tokens": n, "filler": f, "output": out})
            if (i + 1) % 25 == 0:
                print(f"[{name}] {i+1}/{len(rows)} acc={statistics.mean(acc):.3f} "
                      f"tok={statistics.mean(lens):.0f} filler={statistics.mean(fill):.3f} {time.time()-t0:.0f}s",
                      flush=True)
        summary[name] = {"accuracy": statistics.mean(acc), "mean_tokens": statistics.mean(lens),
                         "filler_ratio": statistics.mean(fill), "n": len(rows)}

    print(f"\n{'prompt':8s} {'acc':>6s} {'tokens':>7s} {'filler':>7s}")
    for k, v in summary.items():
        print(f"{k:8s} {v['accuracy']:6.3f} {v['mean_tokens']:7.0f} {v['filler_ratio']:7.3f}")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path(f"results/caveman_prompt/{stamp}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"model": args.model, "prompts": PROMPTS, "results": summary}, indent=2))
    (out / "raw.jsonl").write_text("\n".join(json.dumps(r) for r in records))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
