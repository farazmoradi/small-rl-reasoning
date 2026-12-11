"""Prompt-iteration loop for caveman-style answers on ONE question (greedy, fast).

Each variant changes one thing: where the instruction goes (system vs user), worked
examples (few-shot), forcing the first words of the answer (prefill), or the wording.
Prints every answer with token count and filler ratio, and writes a JSON log.

    uv run python scripts/caveman_prompt_iter.py --model models/phase2 [--match Toulouse] [--only v3,v5]
    uv run python scripts/caveman_prompt_iter.py --model models/phase2 --only v5 --n 20   # check one variant on 20 problems

Sources for the variants:
- Chain of Draft (Xu et al. 2025, arXiv 2502.18600): zero-shot CoD works much worse than
  few-shot, and the gap is larger for Qwen2.5 1.5B/3B, so few-shot examples are the main lever.
- Viral "caveman" system prompt (e.g. lmstudio.ai/fuutott/caveman-prompt): rules like
  "Drop articles", "Fragments fine", "Pattern: [thing] [action] [reason]."
"""
from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime
from pathlib import Path

from srr.caveman import filler_ratio
from srr.grading import is_correct

BOX = "Put the final answer in \\boxed{}."
CAVEMAN_RULES = ("Respond like smart caveman. Cut all filler, keep math. Drop articles (a, an, the) "
                 "and words like 'we', 'need', 'to', 'therefore'. No full sentences. Fragments fine. "
                 "Pattern: [thing] [math]. [next thing] [math].")
SHOTS = [
    ("Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
     "How many clips did Natalia sell altogether in April and May?",
     "April 48. May 48/2 = 24. Total 48 + 24 = 72. \\boxed{72}"),
    ("Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. "
     "How much did she earn?",
     "Per minute 12/60 = 0.2. 50 min: 50 * 0.2 = 10. \\boxed{10}"),
]

# Tighter shots: labels + math only, no verbs.
SHOTS_TIGHT = [
    (SHOTS[0][0], "April 48. May 48/2 = 24. Total 48+24 = 72. \\boxed{72}"),
    (SHOTS[1][0], "Per min 12/60 = 0.2. 50 min 50*0.2 = 10. \\boxed{10}"),
]
# A third shot with a "N times as many" chain (not the test question).
SHOT_TIMES = ("Ann has 3 times as many stamps as Ben. Ben has twice as many stamps as Cal. Cal has 5 stamps. "
              "How many stamps do they have in total?",
              "Cal 5. Ben 2*5 = 10. Ann 3*10 = 30. Total 5+10+30 = 45. \\boxed{45}")
SHOTS_TIGHT3 = SHOTS_TIGHT + [SHOT_TIMES]
# Same count, but the third shot is unrelated to the test question's structure (checks copying).
SHOT_OTHER = ("A store sells pens for $3 each. Mia buys 8 pens and pays with a $50 bill. How much change does she get?",
              "Pens 8*3 = 24. Change 50-24 = 26. \\boxed{26}")
SHOTS_TIGHT3_OTHER = SHOTS_TIGHT + [SHOT_OTHER]
SYS_WITH_SHOTS = CAVEMAN_RULES + "\n\nExamples:\n" + "\n\n".join(f"Q: {q}\nA: {a}" for q, a in SHOTS_TIGHT3)

# name: (system, shots (False / True = SHOTS / list), user_suffix, prefill)
VARIANTS = {
    "v0_normal":        (None, False, BOX, ""),
    "v1_user_caveman":  (None, False, "Think in short caveman notes: no full sentences. " + BOX, ""),
    "v2_system_rules":  (CAVEMAN_RULES, False, BOX, ""),
    "v3_fewshot":       (None, True, BOX, ""),
    "v4_fewshot_rules": (CAVEMAN_RULES, True, BOX, ""),
    "v5_prefill":       (CAVEMAN_RULES, False, BOX, "Notes:\n"),
    "v6_fewshot_prefill": (CAVEMAN_RULES, True, BOX, "Notes:\n"),
    "v7_equations_only": (None, False, "Write ONLY equations, one per line, no words. Then " + BOX, ""),
    "v8_negative":      (None, False, "Do not write 'To determine', 'we need to', 'Therefore', 'Thus', "
                         "headings or numbered steps. Only short notes. " + BOX, ""),
    "v9_draft":         ("Think step by step, but only keep a minimum draft for each thinking step, "
                         "with 5 words at most.", True, BOX, ""),
    # --- round 2: tweak v4 (rules + few-shot) one thing at a time
    "v10_tight_shots":   (CAVEMAN_RULES, SHOTS_TIGHT, BOX, ""),
    "v11_tight3_shots":  (CAVEMAN_RULES, SHOTS_TIGHT3, BOX, ""),
    "v12_tight3_noRules": (None, SHOTS_TIGHT3, BOX, ""),
    "v13_shots_in_system": (SYS_WITH_SHOTS, False, BOX, ""),
    "v15_tight3_other": (CAVEMAN_RULES, SHOTS_TIGHT3_OTHER, BOX, ""),
    "v16_tight3_other_noRules": (None, SHOTS_TIGHT3_OTHER, BOX, ""),
    "v14_tight3_prefill_q": (CAVEMAN_RULES, SHOTS_TIGHT3, BOX, "Seattle 20."),  # question-specific prefill
}


def build_prompt(tok, question: str, variant) -> str:
    system, use_shots, suffix, prefill = variant
    msgs = [{"role": "system", "content": system}] if system else []
    if use_shots:
        for q, a in (SHOTS if use_shots is True else use_shots):
            msgs += [{"role": "user", "content": f"{q}\n\n{suffix}"}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": f"{question}\n\n{suffix}"})
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False) + prefill


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--match", default="Toulouse", help="pick the test question containing this text")
    ap.add_argument("--only", default="", help="comma list of variant name prefixes, e.g. v3,v5")
    ap.add_argument("--n", type=int, default=0, help="instead of one question, run the first n test problems")
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args()

    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    model, tok = load(args.model)
    sampler = make_sampler(temp=0.0)
    rows = [json.loads(l) for l in Path("data/gsm8k_test.jsonl").read_text().splitlines() if l.strip()]
    rows = rows[: args.n] if args.n else [next(r for r in rows if args.match in r["prompt"])]
    names = [k for k in VARIANTS if not args.only or any(k.startswith(p) for p in args.only.split(","))]

    log = []
    for name in names:
        acc, lens, fill = [], [], []
        for row in rows:
            q = row["prompt"].rsplit("\n\n", 1)[0]
            out = generate(model, tok, build_prompt(tok, q, VARIANTS[name]), max_tokens=args.max_tokens, sampler=sampler)
            ok, n, f = is_correct(out, row["answer"], "gsm8k"), len(tok.encode(out)), filler_ratio(out)
            acc.append(ok); lens.append(n); fill.append(f)
            log.append({"variant": name, "question": q[:80], "correct": ok, "tokens": n, "filler": f, "output": out})
        print(f"\n=== {name}: acc={statistics.mean(acc):.2f} tok={statistics.mean(lens):.0f} filler={statistics.mean(fill):.2f}")
        if len(rows) == 1:
            print(log[-1]["output"])
    out = Path(f"results/caveman_iter/{datetime.now():%Y%m%d-%H%M%S}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"variants": {k: VARIANTS[k] for k in names}, "log": log}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
