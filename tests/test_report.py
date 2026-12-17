import numpy as np

from ffdpo.report import METRICS, compare, resample

UNITS = {f"{u}-{i}": u for u in ("Visa", "Tesla", "US rates", "US inflation") for i in range(10)}


def _run(rate_every: int) -> dict:
    return {k: dict.fromkeys(METRICS, float(int(k.split("-")[1]) % rate_every == 0)) for k in UNITS}


def test_differences_are_paired():
    same = _run(2)
    r = compare({"base_rp": [same], "base": [same], "sft": [same] * 3, "dpo": [_run(5)] * 3}, UNITS, n_boot=200)
    d = r["differences"]["sft-base"]["contradicted"]
    assert d["mean"] == 0 and d["ci"] == [0, 0]  # identical outputs: no uncertainty about the difference
    assert r["differences"]["dpo-sft"]["contradicted"]["mean"] < 0


def test_each_draw_keeps_the_mix_of_companies_and_series():
    units = list(UNITS.values())
    for seed in range(5):
        idx, seeds = resample(units, 3, np.random.default_rng(seed))
        assert len(idx) == 40 and len(seeds) == 3
        assert sum(units[i].startswith("US ") for i in idx) == 20
