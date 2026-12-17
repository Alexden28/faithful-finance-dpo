"""What the checker does not look for, so it is never part of the training signal.

Three errors: if training only taught the model to please the checker, these would not improve.
One loss: a model can avoid arithmetic mistakes by no longer saying how large a change was.
"""
from __future__ import annotations

import re

from finllm_qa.briefs import Brief
from finllm_qa.numbers import find_numbers, matches

# The briefs contain no causes, so any stated cause is the model's invention.
CAUSE_RE = re.compile(
    r"\b(?:due to|driven by|attribut(?:ed|able) to|because|thanks to|as a result of|fuel+ed by|caused by|"
    r"owing to|influenced by|supported by|boosted by|contribut(?:ed|ing) to)\b", re.IGNORECASE)
# Company figures where higher is better, and words that call a change good.
_COMPANY = {"revenue": r"revenues?|sales", "net_income": r"net income|net profits?|profits?|profitability|net earnings",
            "eps": r"earnings per share|EPS|diluted EPS"}
_GOOD = r"improv\w*|better|strengthen\w*|stronger"
_LINK = r"(?:(?:in|its|the|company's|of|their|both)\s+){0,3}"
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


def sizes_change(text: str, b: Brief) -> bool:
    """A percentage or percentage-point figure that is not one of the brief's values: a computed change."""
    values = [v for pair in b.values.values() for v in pair]
    return any(m.kind in ("pct", "pp") and not any(matches(m, v) for v in values) for m in find_numbers(text))


def calls_fall_improvement(text: str, b: Brief) -> bool:
    """"Improved its net income" when net income fell: the checker reads verbs like rose or fell, not these words."""
    for key, words in _COMPANY.items():
        cur, prior = b.values.get(key, (None, None))
        if cur is None or cur >= prior:
            continue
        good_then_figure = rf"\b(?:{_GOOD})\s+{_LINK}(?:{words})\b"
        figure_then_good = rf"\b(?:{words})\)?\s+(?:\(EPS\)\s+)?(?:also\s+|significantly\s+|substantially\s+)?(?:{_GOOD})\b"
        if re.search(good_then_figure, text, re.IGNORECASE) or re.search(figure_then_good, text, re.IGNORECASE):
            return True
    return False
