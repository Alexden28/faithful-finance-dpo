"""A blind sample of test commentaries to be read, and what the labels say about the checker.

`sheet` writes 30 briefs x 3 systems in random order, without saying which system wrote what.
A reader fills the `error` column (yes/no: does the text say something the facts contradict?).
`score_labels` then compares the labels with the checker, system by system, and `summary` writes
the comparison as a table. Usage: `python -c "from ffdpo import reading; reading.summary('my_labels.csv')"`.
"""
from __future__ import annotations

import csv
import json
import random
from collections import Counter
from pathlib import Path

from . import data
from .generate import read_jsonl
from .report import OUTPUTS, REPORTS
from .score import score

FOLDER = REPORTS / "reading"
SYSTEMS = {"base": "base", "sft": "sft-seed0", "dpo": "dpo-seed0"}
N_BRIEFS = 30


def sheet(size: str = "1.5b", seed: int = 0) -> None:
    rng = random.Random(seed)
    briefs = {b.id: b for b in data.load("test")}
    ids = rng.sample(sorted(briefs), N_BRIEFS)
    texts = {s: {r["brief_id"]: r["text"] for r in read_jsonl(OUTPUTS / size / "test" / f"{f}.jsonl")}
             for s, f in SYSTEMS.items()}
    items = [(i, s) for i in ids for s in SYSTEMS]
    rng.shuffle(items)
    FOLDER.mkdir(parents=True, exist_ok=True)
    with (FOLDER / "blind.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "facts", "text", "error", "note"])
        for n, (i, s) in enumerate(items, 1):
            w.writerow([n, "\n".join(briefs[i].fact_lines()), texts[s][i], "", ""])
    key = {str(n): {"brief_id": i, "system": s} for n, (i, s) in enumerate(items, 1)}
    (FOLDER / "key.json").write_text(json.dumps(key, indent=1) + "\n", encoding="utf-8", newline="\n")


def score_labels(labels_csv: Path) -> dict:
    """Error rate by reading vs by checker, and how often the checker misses or invents an error."""
    key = json.loads((FOLDER / "key.json").read_text(encoding="utf-8"))
    briefs = {b.id: b for b in data.load("test")}
    with (FOLDER / "blind.csv").open(encoding="utf-8-sig", newline="") as f:
        texts = {r["n"]: r["text"] for r in csv.DictReader(f)}
    out = {s: {"read": 0, "read_error": 0, "checker_error": 0, "missed": 0, "false_alarm": 0} for s in SYSTEMS}
    with labels_csv.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["error"].strip().lower() not in ("yes", "no"):
                continue  # not read yet
            k = key[r["n"]]
            read = r["error"].strip().lower() == "yes"
            found = score(texts[r["n"]], briefs[k["brief_id"]])["contradicted"]
            o = out[k["system"]]
            o["read"] += 1
            o["read_error"] += read
            o["checker_error"] += found
            o["missed"] += read and not found
            o["false_alarm"] += found and not read
            if read and r.get("kind"):
                o.setdefault("kinds", Counter())[r["kind"].strip()] += 1
    return out


def summary(labels_csv: Path, reader: str, out: Path | None = None) -> str:
    """Markdown table of `score_labels`, saved next to the labels unless `out` says otherwise."""
    labels_csv = Path(labels_csv)
    res = score_labels(labels_csv)
    names = {"base": "Base", "sft": "+ SFT (seed 0)", "dpo": "+ SFT + DPO (seed 0)"}
    lines = [f"# Blind reading of {N_BRIEFS} test briefs x 3 models", "", f"Labels by: {reader}.", "",
             "| Model | Read | Error found by reading | Error found by the checker | Missed by the checker "
             "| Checker flag the reader rejects | Errors by kind (reading) |", "| --- " * 7 + "|"]
    for s, name in names.items():
        o = res[s]
        kinds = ", ".join(f"{k} {v}" for k, v in o.get("kinds", Counter()).most_common())
        lines.append(f"| {name} | {o['read']} | {o['read_error']} | {o['checker_error']} | {o['missed']} "
                     f"| {o['false_alarm']} | {kinds} |")
    text = "\n".join(lines) + "\n"
    (out or labels_csv.with_suffix(".md")).write_text(text, encoding="utf-8", newline="\n")
    return text
