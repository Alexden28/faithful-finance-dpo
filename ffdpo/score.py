"""Score a text: what the finllm-qa checker finds, and whether the text still says something.

A model can avoid contradictions by writing less. So next to the checker's findings we
measure how many source figures are reported and whether a change is stated at all.
"""
from __future__ import annotations

import re

from finllm_qa.briefs import Brief
from finllm_qa.checker import Checker
from finllm_qa.metrics import find_directions
from finllm_qa.numbers import find_numbers, matches

MIN_WORDS, MAX_WORDS = 20, 120
CHECKER = Checker()
_LIST_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s", re.MULTILINE)


def score(text: str, b: Brief, finished: bool = True) -> dict:
    res = CHECKER.check(text, b)
    bad = [(f.start, f.end) for f in res.findings]
    contradictions = [f for f in res.findings if f.verdict == "contradicted"]

    def clean(hit) -> bool:
        return not any(s < hit.end and hit.start < e for s, e in bad)

    numbers = [n for n in find_numbers(text) if clean(n)]
    kinds = {c.metric: c.kind for c in b.candidates() if c.what == "level"}

    def reported(metric: str, value: float) -> bool:
        return any(n.kind in (kinds[metric], "bare") and matches(n, value) for n in numbers)

    current = [reported(m, v[0]) for m, v in b.values.items()]
    prior = [reported(m, v[1]) for m, v in b.values.items()]
    changes = [c for c in b.candidates() if c.what in ("change", "pct_change", "pp_change")]
    states_change = any(clean(d) for d in find_directions(text)) or any(
        n.kind == c.kind and matches(n, c.value) for n in numbers for c in changes)

    n_words = len(text.split())
    out = {
        "contradicted": bool(contradictions),
        "n_contradictions": len(contradictions),
        "flagged": res.flagged,
        "errors": sorted(f.error for f in contradictions),
        "facts_covered": sum(current + prior) / len(current + prior),
        "current_covered": sum(current) / len(current),
        "states_change": states_change,
        "words": n_words,
        "finished": finished,
    }
    out["useful"] = (out["current_covered"] == 1.0 and states_change and finished
                     and MIN_WORDS <= n_words <= MAX_WORDS and not _LIST_RE.search(text))
    out["faithful_useful"] = out["useful"] and not res.flagged
    return out
