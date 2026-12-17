"""Two errors the checker does not look for, so they are never part of the training signal.

If training only taught the model to please the checker, these would not improve.
"""
from __future__ import annotations

import re

from finllm_qa.briefs import Brief
from finllm_qa.numbers import find_numbers, matches

# The briefs contain no causes, so any stated cause is the model's invention.
CAUSE_RE = re.compile(
    r"\b(?:due to|driven by|attribut(?:ed|able) to|because|thanks to|as a result of|fuel+ed by|caused by|"
    r"owing to|influenced by|supported by|boosted by|contribut(?:ed|ing) to)\b", re.IGNORECASE)
_FROM = re.compile(r"\bfrom\b[^.;\d]{0,30}(?:Q?\d{1,4}'?s?\b[^.;\d]{0,15})?$", re.IGNORECASE)
_TO = re.compile(r"\bto\b[^.;\d]{0,30}$", re.IGNORECASE)


def swapped_order(text: str, b: Brief) -> bool:
    """"From <current value> to <prior value>" (or "to <prior> from <current>"): time runs backwards."""
    nums = find_numbers(text)
    for a, z in zip(nums, nums[1:]):
        gap, before = text[a.end:z.start], text[max(0, a.start - 50):a.start]
        if len(gap) > 60 or re.search(r"[.;]\s", gap):
            continue
        if _FROM.search(before) and re.search(r"\bto\b", gap):
            start, end = a, z
        elif _TO.search(before) and re.search(r"\bfrom\b", gap):
            start, end = z, a
        else:
            continue
        for cur, prior in b.values.values():
            if matches(start, cur) and not matches(start, prior) and matches(end, prior) and not matches(end, cur):
                return True
    return False


def states_cause(text: str) -> bool:
    return bool(CAUSE_RE.search(text))
