"""Evaluate a caveman LoRA adapter on the first N GSM8K test problems (greedy, no few-shot).

Same setup as caveman_prompt_eval.py (same problems, normal instruction, 768 max tokens),
so numbers compare directly with Phase 2 normal (54.0%, 277 tok, filler 0.47).

    uv run python scripts/caveman_sft_eval.py --model models/phase2 --adapter adapters/caveman_calc \
        --modes tag,plain --name calc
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

INSTRUCTION = "Solve the problem. Put the final answer in \\boxed{}."
MODES = {"plain": INSTRUCTION, "tag": "Caveman mode. " + INSTRUCTION}
SHOW = ["Toulouse", "Janet"]  # sheep question + first test question, printed verbatim


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/phase2")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--modes", default="plain")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--max-tokens", type=int, default=768)
    args = ap.parse_args()

    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    model, tok = load(args.model, adapter_path=args.adapter)
    sampler = make_sampler(temp=0.0)
    rows = [json.loads(l) for l in Path("data/gsm8k_test.jsonl").read_text().splitlines() if l.strip()]
    rows = rows[: args.limit]

    summary, records = {}, []
    for mode in args.modes.split(","):
        acc, lens, fill, t0 = [], [], [], time.time()
        for i, row in enumerate(rows):
            question = row["prompt"].rsplit("\n\n", 1)[0]
            msgs = [{"role": "user", "content": f"{question}\n\n{MODES[mode]}"}]
            prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            out = generate(model, tok, prompt, max_tokens=args.max_tokens, sampler=sampler)
            ok, n, f = is_correct(out, row["answer"], "gsm8k"), len(tok.encode(out)), filler_ratio(out)
            acc.append(ok); lens.append(n); fill.append(f)
            records.append({"mode": mode, "i": i, "question": question, "correct": ok, "tokens": n,
                            "filler": f, "output": out})
            if (i + 1) % 50 == 0:
                print(f"[{mode}] {i+1}/{len(rows)} acc={statistics.mean(acc):.3f} "
                      f"tok={statistics.mean(lens):.0f} filler={statistics.mean(fill):.3f} "
                      f"{time.time()-t0:.0f}s", flush=True)
        summary[mode] = {"accuracy": statistics.mean(acc), "mean_tokens": statistics.mean(lens),
                         "filler_ratio": statistics.mean(fill),
                         "caveman_frac": statistics.mean(x < 0.15 for x in fill), "n": len(rows)}

    print(f"\n{'mode':6s} {'acc':>6s} {'tokens':>7s} {'filler':>7s} {'f<0.15':>7s}")
    for k, v in summary.items():
        print(f"{k:6s} {v['accuracy']:6.3f} {v['mean_tokens']:7.0f} {v['filler_ratio']:7.3f} {v['caveman_frac']:7.2f}")
    for r in records:
        if any(s in r["question"] for s in SHOW):
            print(f"\n--- [{r['mode']}] #{r['i']} correct={r['correct']} tok={r['tokens']} filler={r['filler']:.2f}\n"
                  f"{r['output']}")
    out = Path(f"results/caveman_sft/{datetime.now():%Y%m%d-%H%M%S}_{args.name}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"model": args.model, "adapter": args.adapter,
                                                  "modes": MODES, "results": summary}, indent=2))
    (out / "raw.jsonl").write_text("\n".join(json.dumps(r) for r in records))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
