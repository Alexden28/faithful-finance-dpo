"""Build the briefs from public data and split them by company or macro series.

The facts come from the same SEC EDGAR and FRED downloads as finllm-qa, with a longer
history (2008 on for companies, 2000 on for macro series). A whole company, or a whole
macro series, goes to one split: the test set never shares an entity with training.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import pandas as pd
from finllm_qa import facts as qa_facts
from finllm_qa import sources
from finllm_qa.briefs import TOPICS, Brief, build_briefs

ROOT = Path(__file__).resolve().parents[1]
BRIEFS = ROOT / "data" / "briefs.jsonl"
SPLIT = ROOT / "data" / "split.json"

SPLIT_SEED = 0  # drawn once, before any model was run
N_COMPANIES = {"train": 7, "val": 3, "test": 5}
N_SERIES = {"train": 2, "val": 1, "test": 2}
N_MONTHS = {"train": 80, "val": 30, "test": 40}  # periods kept per macro series, evenly spaced
FIRST_FY, FIRST_MONTH = 2008, "2000-01"

# In these years P&G's XBRL revenue tag holds a different item (about a third of sales).
BAD_YEARS = {("Procter & Gamble", y) for y in (2012, 2013, 2014, 2015)}


def build_fact_table(raw: Path) -> pd.DataFrame:
    """finllm-qa's own extraction code, run on its download cache with earlier start dates."""
    sources.RAW = raw
    qa_facts.FIRST_FISCAL_YEAR = FIRST_FY - 1
    qa_facts.FIRST_MONTH = "1999-10"  # one period earlier than the first brief, as its "prior"
    return pd.concat([qa_facts.company_facts(), qa_facts.macro_facts()], ignore_index=True)


def _clean(b: Brief) -> Brief | None:
    """Drop what a writer could not compare year on year: known bad data and stock splits."""
    if b.topic != "company":
        return b
    year = int(b.period[2:])
    if (b.entity, year) in BAD_YEARS:
        return None
    if "eps" in b.values:
        (n, n_prev), (e, e_prev) = b.values["net_income"], b.values["eps"]
        shares_ratio = (n / e) / (n_prev / e_prev)
        if not 0.6 < shares_ratio < 1.6:  # the two EPS figures are on different share counts
            del b.values["eps"]
    return b


def unit_of(b: Brief) -> str:
    """The thing that must not leak: the company, or the macro series ("US inflation")."""
    return b.entity if b.topic == "company" else f"US {b.topic}"


def draw_split(companies: list[str], series: list[str], seed: int = SPLIT_SEED) -> dict[str, str]:
    """unit -> train | val | test, a random draw that keeps companies and series in each split."""
    rng = random.Random(seed)
    out: dict[str, str] = {}
    for units, sizes in ((sorted(companies), N_COMPANIES), (sorted(series), N_SERIES)):
        assert len(units) == sum(sizes.values())
        rng.shuffle(units)
        for split, n in sizes.items():
            out.update({u: split for u in units[:n]})
            units = units[n:]
    return out


def _spaced(items: list, n: int) -> list:
    if len(items) <= n:
        return items
    step = (len(items) - 1) / (n - 1)
    return [items[round(i * step)] for i in range(n)]


def build(raw: Path) -> None:
    store = qa_facts.FactStore(build_fact_table(raw))
    briefs = [c for b in build_briefs(store, first_month=FIRST_MONTH, first_fy=FIRST_FY)
              if (c := _clean(b)) is not None]
    by_unit: dict[str, list[Brief]] = {}
    for b in briefs:
        by_unit.setdefault(unit_of(b), []).append(b)
    series = [f"US {t}" for t in TOPICS if t != "company"]
    split = draw_split([u for u in by_unit if u not in series], series)

    rows = []
    for unit, group in sorted(by_unit.items()):
        kept = group if unit not in series else _spaced(group, N_MONTHS[split[unit]])
        rows += [{"split": split[unit], "unit": unit, "id": b.id, "topic": b.topic, "entity": b.entity,
                  "period": b.period, "prior": b.prior, "values": b.values} for b in kept]
    BRIEFS.parent.mkdir(parents=True, exist_ok=True)
    BRIEFS.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
    summary = {"seed": SPLIT_SEED, "units": {s: sorted(u for u in split if split[u] == s) for s in N_COMPANIES},
               "briefs": {s: sum(r["split"] == s for r in rows) for s in N_COMPANIES},
               "test_sha256": test_hash()}
    SPLIT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=2))


def test_hash() -> str:
    """Fingerprint of the frozen test briefs; a test checks it against data/split.json."""
    lines = [line for line in BRIEFS.read_text(encoding="utf-8").splitlines() if json.loads(line)["split"] == "test"]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def load(split: str) -> list[Brief]:
    out = []
    for line in BRIEFS.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["split"] == split:
            out.append(Brief(r["id"], r["topic"], r["entity"], r["period"], r["prior"],
                             {m: tuple(v) for m, v in r["values"].items()}))
    return out
