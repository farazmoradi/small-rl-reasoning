"""Download eval and training sets and write them as JSONL with `prompt` and `answer`.

That format is what mlx-lm-lora's GRPO trainer reads, and what evaluate.py reads.

    python -m srr.data --out data
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

INSTRUCTION = "Solve the problem. Put the final answer in \\boxed{}."


def _write(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows):>5} rows to {path}")


def gsm8k(split: str) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split=split)
    return [
        {
            "prompt": f"{ex['question']}\n\n{INSTRUCTION}",
            "answer": ex["answer"].split("####")[-1].strip().replace(",", ""),
            "type": "gsm8k",
        }
        for ex in ds
    ]


def math500() -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    return [
        {
            "prompt": f"{ex['problem']}\n\n{INSTRUCTION}",
            "answer": ex["answer"],
            "type": "math500",
            "level": ex.get("level"),
            "subject": ex.get("subject"),
        }
        for ex in ds
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    out = Path(args.out)
    _write(gsm8k("test"), out / "gsm8k_test.jsonl")
    _write(math500(), out / "math500.jsonl")
    # GRPO training data for Phase 2. mlx-lm-lora expects train/valid files in one folder.
    train = gsm8k("train")
    _write(train[:-200], out / "grpo_gsm8k" / "train.jsonl")
    _write(train[-200:], out / "grpo_gsm8k" / "valid.jsonl")


if __name__ == "__main__":
    main()
