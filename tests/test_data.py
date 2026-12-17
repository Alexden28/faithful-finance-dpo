import json

from ffdpo import data


def test_no_company_or_series_is_in_two_splits():
    units = {s: {data.unit_of(b) for b in data.load(s)} for s in ("train", "val", "test")}
    assert not units["train"] & units["test"]
    assert not units["val"] & units["test"]
    assert not units["train"] & units["val"]
    assert all("US" in " ".join(u) for u in units.values())  # each split has at least one macro series


def test_test_set_is_frozen():
    assert data.test_hash() == json.loads(data.SPLIT.read_text(encoding="utf-8"))["test_sha256"]


def test_split_is_reproducible():
    units = json.loads(data.SPLIT.read_text(encoding="utf-8"))["units"]
    flat = {u: s for s, us in units.items() for u in us}
    companies = [u for u in flat if not u.startswith("US ")]
    series = [u for u in flat if u.startswith("US ")]
    assert data.draw_split(companies, series) == flat


def test_eps_is_dropped_when_the_share_count_jumps():
    apple_2012 = next(b for b in data.load("train") if b.id == "Apple-FY2012")  # later restated for a 7:1 split
    assert "eps" not in apple_2012.values and "revenue" in apple_2012.values
