"""Score the saved commentaries and compare base, SFT and DPO with confidence intervals.

Reads reports/outputs/ only, so it needs no GPU: every number in the README can be rebuilt
from the committed files with `python -m ffdpo report`.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import data
from .generate import read_jsonl
from .outside import calls_fall_improvement, sizes_change, states_cause, swapped_order
from .score import score
from .train import DPO

REPORTS = data.ROOT / "reports"
OUTPUTS = REPORTS / "outputs"
SYSTEMS = ("base_rp", "base", "sft", "dpo")
SYSTEM_LABEL = {"base_rp": "Base, repetition penalty 1.1", "base": "Base", "sft": "+ SFT", "dpo": "+ SFT + DPO"}
PAIRS = (("sft", "base"), ("dpo", "sft"), ("dpo", "base"), ("dpo", "base_rp"))
METRICS = ("contradicted", "flagged", "faithful_useful", "useful", "facts_covered", "states_change", "words",
           "swapped", "praised", "cause", "sized")
N_BOOT = 10_000


def score_file(path: Path, briefs: dict) -> dict[str, dict]:
    out = {}
    for r in read_jsonl(path):
        b = briefs[r["brief_id"]]
        out[b.id] = score(r["text"], b, r["finished"]) | {
            "swapped": swapped_order(r["text"], b), "cause": states_cause(r["text"]),
            "praised": calls_fall_improvement(r["text"], b), "sized": sizes_change(r["text"], b)}
    return out


def load_scores(size: str, split: str = "test") -> dict[str, list[dict[str, dict]]]:
    """system -> one {brief id: scores} per seed (the base model is not trained, so it has one)."""
    briefs = {b.id: b for b in data.load(split)}
    folder = OUTPUTS / size / split
    files = {"base_rp": [folder / "base_rp.jsonl"], "base": [folder / "base.jsonl"], **{s: sorted(folder.glob(f"{s}-seed*.jsonl")) for s in ("sft", "dpo")}}
    return {s: [score_file(p, briefs) for p in paths] for s, paths in files.items()}


def arrays(scores: dict, ids: list[str], metric: str) -> dict[str, np.ndarray]:
    """system -> seeds x briefs."""
    return {s: np.array([[float(run[i][metric]) for i in ids] for run in runs]) for s, runs in scores.items()}


def resample(units: list[str], n_seeds: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """One bootstrap draw: units, then briefs inside each drawn unit, then training seeds.

    Companies are redrawn among companies and macro series among series, so every draw keeps
    the same mix. Drawing whole units is what makes the interval honest about new companies.
    """
    units_arr = np.array(units)
    names = sorted(set(units))
    picked = []
    for group in ([u for u in names if not u.startswith("US ")], [u for u in names if u.startswith("US ")]):
        for u in rng.choice(group, len(group)) if group else []:
            members = np.flatnonzero(units_arr == u)
            picked.append(rng.choice(members, len(members)))
    return np.concatenate(picked), rng.integers(0, n_seeds, n_seeds)


def compare(scores: dict, units: dict[str, str], n_boot: int = N_BOOT) -> dict:
    """Mean of each metric per system, and the paired differences, with 95% intervals."""
    ids = sorted(units)
    unit_list = [units[i] for i in ids]
    n_seeds = len(scores["dpo"])
    values = {m: arrays(scores, ids, m) for m in METRICS}
    rng = np.random.default_rng(0)
    draws = [resample(unit_list, n_seeds, rng) for _ in range(n_boot)]
    out: dict = {"n_briefs": len(ids), "n_seeds": n_seeds, "systems": {s: {} for s in SYSTEMS},
                 "differences": {f"{a}-{b}": {} for a, b in PAIRS}}
    for m, by_system in values.items():
        boot = {s: np.array([(x[seeds] if len(x) > 1 else x)[:, idx].mean() for idx, seeds in draws])
                for s, x in by_system.items()}
        for s, x in by_system.items():
            per_seed = x.mean(axis=1)
            out["systems"][s][m] = {"mean": float(x.mean()), "ci": _ci(boot[s]), "per_seed": per_seed.round(4).tolist()}
        for a, b in PAIRS:  # same briefs and same seeds in every draw, so the comparison is paired
            out["differences"][f"{a}-{b}"][m] = {"mean": float(by_system[a].mean() - by_system[b].mean()),
                                                 "ci": _ci(boot[a] - boot[b])}
    return out


def _ci(x: np.ndarray) -> list[float]:
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


def by_unit(scores: dict, units: dict[str, str], metric: str = "contradicted") -> dict:
    return {u: {"n": sum(v == u for v in units.values())}
            | {s: float(np.mean([run[i][metric] for run in runs for i in units if units[i] == u]))
               for s, runs in scores.items()} for u in sorted(set(units.values()))}


def errors_per_100(scores: dict) -> dict:
    """Contradictions of each type per 100 commentaries."""
    out = {}
    for s, runs in scores.items():
        n = sum(len(r) for r in runs)
        c = Counter(e for run in runs for v in run.values() for e in v["errors"])
        out[s] = {e: round(100 * k / n, 1) for e, k in c.most_common()}
    return out


def complete(size: str) -> bool:
    folder = OUTPUTS / size / "test"
    return len(list(folder.glob("dpo-seed*.jsonl"))) > 0


def report(sizes=("1.5b", "0.5b")) -> None:
    results = {}
    for size in sizes:
        if list((OUTPUTS / size / "val").glob("tune-*.jsonl")):
            (REPORTS / "tuning.md").write_text(tuning(size), encoding="utf-8", newline="\n")
        if (data.ROOT / "data" / f"pairs-{size}.jsonl").exists():
            (REPORTS / f"pairs-{size}.md").write_text(pair_stats(size), encoding="utf-8", newline="\n")
        if not complete(size):
            continue
        scores = load_scores(size)
        units = {b.id: data.unit_of(b) for b in data.load("test")}
        results[size] = compare(scores, units) | {"by_unit": by_unit(scores, units),
                                                  "errors_per_100": errors_per_100(scores)}
    (REPORTS / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
    (REPORTS / "results.md").write_text(markdown(results), encoding="utf-8", newline="\n")
    figure(results, REPORTS / "results.png")
    print(markdown(results))


def pair_stats(size: str) -> str:
    """What separates chosen from rejected texts, beyond the checker: whatever differs here, DPO can learn."""
    briefs = {b.id: b for b in data.load("train")}
    rows = read_jsonl(data.ROOT / "data" / f"pairs-{size}.jsonl")
    checks = (("Words", lambda t, b: len(t.split())),
              ("Source figures reported", lambda t, b: score(t, b)["facts_covered"]),
              ("Contradicts the data (the checker)", lambda t, b: score(t, b)["contradicted"]),
              ("From/to in the wrong order", swapped_order),
              ("Calls a fall an improvement", calls_fall_improvement),
              ("Invents a cause", lambda t, b: states_cause(t)),
              ("Says how large the change was", sizes_change))
    out = [f"# Preference pairs (Qwen2.5-{size.upper()})", "",
           f"{len(rows)} pairs from {len({r['brief_id'] for r in rows})} training briefs.", "",
           "| | Chosen | Rejected |", "| --- | --- | --- |"]
    for name, f in checks:
        v = [float(np.mean([f(r[side], briefs[r["brief_id"]]) for r in rows])) for side in ("chosen", "rejected")]
        out.append(f"| {name} | " + " | ".join(f"{x:.0f}" if name == "Words" else f"{x:.1%}" for x in v) + " |")
    return "\n".join(out) + "\n"


def tuning(size: str) -> str:
    """Every DPO setting tried, on the validation set: one seed, and no test text was scored."""
    folder = OUTPUTS / size / "val"
    briefs = {b.id: b for b in data.load("val")}
    cols = ("contradicted", "faithful_useful", "facts_covered", "states_change", "swapped", "praised", "cause", "sized",
            "words")
    out = [f"# DPO settings on the validation set (Qwen2.5-{size.upper()}, {len(briefs)} briefs, seed 0)", "",
           "| Model | Contradicts the data | Faithful and useful | Source figures reported | States a change "
           "| From/to in the wrong order | Calls a fall an improvement | Invents a cause | Says how large the change was "
           "| Words |", "| --- " * 10 + "|"]
    for path in [folder / "base.jsonl", folder / "sft-seed0.jsonl", *sorted(folder.glob("tune-*.jsonl"))]:
        runs = list(score_file(path, briefs).values())
        v = {c: float(np.mean([r[c] for r in runs])) for c in cols}
        name = {"base": "Base", "sft-seed0": "+ SFT"}.get(path.stem) or (
            path.stem.replace("tune-learning_rate", "+ SFT + DPO, lr ").replace("-beta", ", β "))
        out.append(f"| {name} | " + " | ".join(f"{v[c]:.1%}" for c in cols[:-1]) + f" | {v['words']:.0f} |")
    chosen = f"lr {DPO['learning_rate']:g}, β {DPO['beta']:g}"
    out += ["", "- Rule: the highest share of faithful and useful commentaries, the one measure that asks for both "
            "halves of the question (no contradiction, and a commentary worth reading).",
            f"- Chosen: {chosen}, now the default in `ffdpo/train.py` and used for all three seeds.",
            "- With 70 briefs and one seed, one brief is 1.4 points: settings that close are a tie, not a ranking.",
            "- No test commentary of a trained model had been written when this choice was made."]
    return "\n".join(out) + "\n"


def _pct(x: dict) -> str:
    return f"{x['mean']:.1%} [{x['ci'][0]:.0%}, {x['ci'][1]:.0%}]"


def _points(x: dict) -> str:
    return f"{100 * x['mean']:+.1f} [{100 * x['ci'][0]:+.0f}, {100 * x['ci'][1]:+.0f}]"


def markdown(results: dict) -> str:
    cols = (("contradicted", "Contradicts the data"), ("flagged", "Any checker finding"),
            ("faithful_useful", "Faithful and useful"),
            ("useful", "Useful, errors aside"), ("facts_covered", "Source figures reported"))
    out = ["# Frozen test set", ""]
    for size, r in results.items():
        out += [f"## Qwen2.5-{size.upper()}-Instruct ({r['n_briefs']} briefs, {r['n_seeds']} training seeds)", "",
                "| Model | " + " | ".join(label for _, label in cols) + " | Words |", "| --- " * (len(cols) + 2) + "|"]
        for s in SYSTEMS:
            v = r["systems"][s]
            out.append(f"| {SYSTEM_LABEL[s]} | " + " | ".join(_pct(v[m]) for m, _ in cols)
                       + f" | {v['words']['mean']:.0f} |")
        out += ["", "Differences in percentage points:", "",
                "| | " + " | ".join(label for _, label in cols) + " |", "| --- " * (len(cols) + 1) + "|"]
        for d, v in r["differences"].items():
            a, b = d.split("-")
            out.append(f"| {SYSTEM_LABEL[a]} vs {SYSTEM_LABEL[b]} | "
                       + " | ".join(_points(v[m]) for m, _ in cols) + " |")
        out += ["", "What the checker does not look for (never part of the training signal):", "",
                "| Model | From/to in the wrong order | Calls a fall an improvement | Invents a cause "
                "| Says how large the change was |", "| --- " * 5 + "|"]
        for s in SYSTEMS:
            v = r["systems"][s]
            out.append(f"| {SYSTEM_LABEL[s]} | {_pct(v['swapped'])} | {_pct(v['praised'])} | {_pct(v['cause'])} | {_pct(v['sized'])} |")
        out += ["", "Contradicted commentaries by company or series:", "",
                "| | Briefs | " + " | ".join(SYSTEM_LABEL[s] for s in SYSTEMS) + " |", "| --- " * (len(SYSTEMS) + 2) + "|"]
        for u, v in r["by_unit"].items():
            out.append(f"| {u} | {v['n']} | " + " | ".join(f"{v[s]:.0%}" for s in SYSTEMS) + " |")
        kinds = sorted({e for s in SYSTEMS for e in r["errors_per_100"][s]},
                       key=lambda e: -r["errors_per_100"]["base"].get(e, 0))
        out += ["", "Contradictions per 100 commentaries, by type:", "",
                "| Type | " + " | ".join(SYSTEM_LABEL[s] for s in SYSTEMS) + " |", "| --- " * (len(SYSTEMS) + 1) + "|"]
        out += [f"| {e} | " + " | ".join(f"{r['errors_per_100'][s].get(e, 0):.1f}" for s in SYSTEMS) + " |"
                for e in kinds]
        out.append("")
    return "\n".join(out)


def figure(results: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#191919", "#666666", "#e4e4e4"
    colors = {"1.5b": "#257de0", "0.5b": "#f47230"}
    panels = (("contradicted", "Contradicts the data", "lower is better"),
              ("faithful_useful", "Faithful and useful", "higher is better"),
              ("facts_covered", "Source figures reported", "higher is better"))
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.1), dpi=160, sharey=True)
    off = {s: (i - (len(results) - 1) / 2) * 0.3 for i, s in enumerate(results)}
    for ax, (metric, title, note) in zip(axes, panels):
        for size, r in results.items():
            for y, s in enumerate(SYSTEMS):
                v = r["systems"][s][metric]
                lo, hi = (100 * c for c in v["ci"])
                ax.plot([lo, hi], [y + off[size]] * 2, color=colors[size], lw=2, solid_capstyle="round")
                ax.plot(100 * v["mean"], y + off[size], "o", ms=8, color=colors[size], mec="white", mew=1.5,
                        label=f"Qwen2.5-{size.upper()}" if y == 0 else None)
                ax.text(100 * v["mean"], y + off[size] - 0.11, f"{100 * v['mean']:.0f}", ha="center", va="bottom",
                        fontsize=8, color=ink)
        ax.set_title(title, fontsize=10, color=ink, loc="left", pad=18)
        ax.text(0, 1.03, f"% of commentaries, {note}" if metric != "facts_covered" else f"% of figures, {note}",
                transform=ax.transAxes, fontsize=7.5, color=muted)
        ax.set_xlim(0, 100)
        ax.set_ylim(len(SYSTEMS) - 0.45, -0.55)
        ax.set_yticks(range(len(SYSTEMS)), [SYSTEM_LABEL[s] for s in SYSTEMS], color=ink, fontsize=9)
        ax.grid(axis="x", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=muted, labelsize=8)
        ax.tick_params(axis="y", labelcolor=ink, labelsize=9)
        for side in ax.spines.values():
            side.set_visible(False)
    if len(results) > 1:
        axes[0].legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8, ncol=2, loc="upper left",
                       bbox_to_anchor=(0, -0.1), labelcolor=ink)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    n = next(iter(results.values()))
    fig.text(0.01, 0.015, f"Frozen test set, {n['n_briefs']} briefs from companies and macro series never seen in training. "
             f"SFT and DPO: mean of {n['n_seeds']} training seeds. Lines: 95% bootstrap intervals.",
             fontsize=7.5, color=muted)
    fig.savefig(path)
    plt.close(fig)
