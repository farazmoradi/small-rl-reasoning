"""Build LoRA SFT data (mlx-lm chat format) for the caveman experiment.

Option A, `calc`: turn GSM8K train solutions into caveman notes from their <<expr=result>> marks.
    "Natalia sold 48/2 = <<48/2=24>>24 clips in May. ... #### 72"  ->  "48/2=24. 48+24=72. \\boxed{72}"

Option B, `distill`: sample Phase 2 + the v11 few-shot prompt on GSM8K train and keep correct
answers with filler_ratio < --max-filler. The SFT prompt has NO few-shot examples, so the
model has to learn the style itself.

    uv run python scripts/caveman_sft_data.py calc --out data/caveman_calc
    uv run python scripts/caveman_sft_data.py distill --model models/phase2 --out data/caveman_distill

Each mode writes train.jsonl / valid.jsonl with {"messages": [user, assistant]}.
--tag adds "Caveman mode." to the user turn, so the style can be switched by the prompt.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from srr.caveman import filler_ratio  # noqa: E402
from srr.grading import is_correct  # noqa: E402

INSTRUCTION = "Solve the problem. Put the final answer in \\boxed{}."
TAG = "Caveman mode."
CALC = re.compile(r"<<([^<>=]+)=([^<>]+)>>")


def user_turn(question: str, tag: bool) -> str:
    return f"{question}\n\n{TAG + ' ' if tag else ''}{INSTRUCTION}"


def calc_notes(solution: str) -> str | None:
    """GSM8K solution -> 'expr=result. expr=result. \\boxed{ans}' (None if no calc marks)."""
    body, ans = solution.split("####")
    ans = ans.strip().replace(",", "")
    steps = [f"{e.strip()}={r.strip()}" for e, r in CALC.findall(body)]
    if not steps:
        return None
    return ". ".join(steps) + f". \\boxed{{{ans}}}"


def load_train():
    from datasets import load_dataset
    return list(load_dataset("openai/gsm8k", "main", split="train"))


def write_split(examples: list[dict], out: Path, n_valid: int, seed: int = 0) -> None:
    random.Random(seed).shuffle(examples)
    out.mkdir(parents=True, exist_ok=True)
    valid, train = examples[:n_valid], examples[n_valid:]
    for name, rows in (("train", train), ("valid", valid)):
        (out / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    print(f"wrote {len(train)} train / {len(valid)} valid to {out}")
    print("example:", json.dumps(train[0], indent=1)[:600])


def mode_calc(args) -> None:
    ex, skipped = [], 0
    for row in load_train():
        notes = calc_notes(row["answer"])
        if notes is None:
            skipped += 1
            continue
        ex.append({"messages": [{"role": "user", "content": user_turn(row["question"], args.tag)},
                                {"role": "assistant", "content": notes}]})
    print(f"{len(ex)} examples, skipped {skipped} without calc marks")
    fills = [filler_ratio(e["messages"][1]["content"]) for e in ex]
    print(f"mean filler of targets: {sum(fills)/len(fills):.3f}")
    write_split(ex, Path(args.out), args.n_valid)


def mode_distill(args) -> None:
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler
    from caveman_prompt_iter import VARIANTS, build_prompt

    model, tok = load(args.model)
    sampler = make_sampler(temp=args.temp)
    variant = VARIANTS["v11_tight3_shots"]
    rows = load_train()
    random.Random(1).shuffle(rows)
    rows = rows[: args.n_problems]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = (out / "samples.jsonl").open("w")
    ex, t0, n_gen, n_ok, n_kept = [], time.time(), 0, 0, 0
    for i, row in enumerate(rows):
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        prompt = build_prompt(tok, row["question"], variant)
        kept = set()
        for _ in range(args.samples):
            text = generate(model, tok, prompt, max_tokens=args.max_tokens, sampler=sampler).strip()
            ok, f = is_correct(text, gold, "gsm8k"), filler_ratio(text)
            n_gen += 1; n_ok += ok
            raw.write(json.dumps({"i": i, "correct": ok, "filler": f, "output": text}) + "\n")
            if ok and f < args.max_filler and text not in kept and len(kept) < args.keep_per_problem:
                kept.add(text)
                ex.append({"messages": [{"role": "user", "content": user_turn(row["question"], args.tag)},
                                        {"role": "assistant", "content": text}]})
        n_kept += len(kept)
        if (i + 1) % 50 == 0:
            print(f"{i+1}/{len(rows)} correct {n_ok/n_gen:.2f} kept {n_kept} ({len(ex)} ex) "
                  f"{time.time()-t0:.0f}s", flush=True)
    raw.close()
    write_split(ex, out, args.n_valid)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["calc", "distill"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", action="store_true", help='add "Caveman mode." to the prompt')
    ap.add_argument("--n-valid", type=int, default=100)
    # distill only
    ap.add_argument("--model", default="models/phase2")
    ap.add_argument("--n-problems", type=int, default=1500)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--max-filler", type=float, default=0.15)
    ap.add_argument("--keep-per-problem", type=int, default=2)
    args = ap.parse_args()
    {"calc": mode_calc, "distill": mode_distill}[args.mode](args)


if __name__ == "__main__":
    main()
