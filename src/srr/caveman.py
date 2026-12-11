"""Caveman score: how much of a reasoning trace is filler words.

filler_ratio = (# words in FILLER) / (# words), where "words" are alphabetic runs after
LaTeX commands (\\frac, \\times, \\boxed, ...) are stripped. 0 = pure notes/equations,
~0.5 = ordinary explanatory English. Numbers and symbols are not words, so a trace like
"Charleston 4*20=80. Toulouse 2*80=160." scores 0.
"""
from __future__ import annotations

import re

FILLER = frozenset("""
a an the is are was were be been being am of to in on at for from by with as and or but so
then thus therefore hence that this these those it its we us our let let's lets i you
need needs first next now finally step steps calculate determine find number
which who what how there here will would can could should do does did has have had
""".split())

_LATEX_CMD = re.compile(r"\\[A-Za-z]+")
_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(_LATEX_CMD.sub(" ", text))]


def filler_ratio(text: str) -> float:
    ws = words(text)
    return sum(w in FILLER for w in ws) / len(ws) if ws else 0.0
