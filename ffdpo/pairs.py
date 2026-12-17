"""Turn sampled commentaries into SFT examples and preference pairs, using the checker as judge.

chosen   = no finding from the checker AND useful (reports every current figure, states a change,
           is a finished paragraph of normal length)
rejected = at least one claim the data contradicts
"""
from __future__ import annotations

import random

from finllm_qa.briefs import Brief

from .generate import chat
from .score import score

MAX_PER_BRIEF = 4  # so briefs that are easy to get right do not fill the training set


def build_pairs(samples: list[dict], briefs: list[Brief], seed: int = 0) -> list[dict]:
    """Each chosen text is paired with the rejected text of the same brief that is closest to it
    in figures covered, then in length. The pair then differs in truth, not in how much is said:
    otherwise DPO could learn "shorter is better", since short texts have fewer chances to be wrong.
    """
    rng = random.Random(seed)
    by_brief: dict[str, list[dict]] = {}
    for s in samples:
        by_brief.setdefault(s["brief_id"], []).append(s)

    pairs = []
    for b in briefs:
        texts = {s["text"]: s["finished"] for s in by_brief.get(b.id, [])}  # duplicates collapse
        scored = [(t, score(t, b, finished)) for t, finished in texts.items()]
        chosen = [(t, s) for t, s in scored if s["faithful_useful"]]
        rejected = [(t, s) for t, s in scored if s["contradicted"]]
        rng.shuffle(chosen)
        for text, s in chosen[:MAX_PER_BRIEF]:
            if not rejected:
                break
            worst = min(rejected, key=lambda r: (abs(r[1]["facts_covered"] - s["facts_covered"]),
                                                 abs(r[1]["words"] - s["words"])))
            rejected.remove(worst)
            pairs.append({"brief_id": b.id, "chosen": text, "rejected": worst[0],
                          "rejected_errors": worst[1]["errors"],
                          "chosen_words": s["words"], "rejected_words": worst[1]["words"],
                          "chosen_covered": s["facts_covered"], "rejected_covered": worst[1]["facts_covered"]})
    return pairs


def sft_rows(pairs: list[dict], briefs: dict[str, Brief]) -> list[dict]:
    """SFT sees only the chosen texts."""
    return [{"prompt": chat(briefs[p["brief_id"]]),
             "completion": [{"role": "assistant", "content": p["chosen"]}]} for p in pairs]


def dpo_rows(pairs: list[dict], briefs: dict[str, Brief]) -> list[dict]:
    return [{"prompt": chat(briefs[p["brief_id"]]),
             "chosen": [{"role": "assistant", "content": p["chosen"]}],
             "rejected": [{"role": "assistant", "content": p["rejected"]}]} for p in pairs]
