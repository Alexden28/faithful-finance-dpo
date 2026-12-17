from finllm_qa.briefs import Brief

from ffdpo.outside import calls_fall_improvement, sizes_change, states_cause, swapped_order
from ffdpo.pairs import MAX_PER_BRIEF, build_pairs
from ffdpo.score import score

OIL = Brief("US-oil-2024-12", "oil", "US economy", "2024-12", "2024-11", {"oil": (70.12, 69.95)})
CPI = Brief("US-inflation-2024-12", "inflation", "US economy", "2024-12", "2024-11",
            {"inflation": (2.87, 2.71), "core_inflation": (3.21, 3.30)})
GOOD = ("US CPI inflation rose to 2.87% in December 2024 from 2.71% in November 2024, while core CPI inflation "
        "fell to 3.21% from 3.30% over the same month.")


def test_faithful_text_with_every_figure_is_useful():
    s = score(GOOD, CPI)
    assert not s["contradicted"] and s["facts_covered"] == 1.0 and s["faithful_useful"]


def test_wrong_direction_is_a_contradiction():
    s = score(GOOD.replace("rose", "fell"), CPI)
    assert s["contradicted"] and s["errors"] == ["direction"] and not s["faithful_useful"]


def test_saying_nothing_is_clean_but_not_useful():
    s = score("Inflation moved in December 2024, and investors will keep watching both the headline and the core "
              "measure closely in the months ahead as they plan.", CPI)
    assert not s["flagged"] and s["current_covered"] == 0 and not s["useful"]


def test_one_missing_figure_fails_the_coverage_rule():
    s = score("US CPI inflation rose to 2.87% in December 2024 from 2.71% in November 2024, which marks a small "
              "increase on the month for consumers across the country.", CPI)
    assert not s["flagged"] and s["current_covered"] == 0.5 and not s["useful"]


def test_lists_and_cut_off_texts_are_not_useful():
    assert not score(GOOD, CPI, finished=False)["useful"]
    assert not score("- " + GOOD, CPI)["useful"]


def test_swapped_order_is_seen_outside_the_checker():
    wrong = "WTI crude rose from USD 70.12 per barrel in November to USD 69.95 per barrel in December."
    assert swapped_order(wrong, OIL)
    assert not swapped_order("WTI crude rose from USD 69.95 per barrel to USD 70.12 per barrel.", OIL)
    assert swapped_order("WTI crude rose to USD 69.95 from USD 70.12.", OIL)


def test_invented_cause():
    assert states_cause("Prices rose due to strong demand.")
    assert not states_cause(GOOD)


def test_a_fall_called_an_improvement():
    xom = Brief("Exxon_Mobil-FY2013", "company", "Exxon Mobil", "FY2013", "FY2012",
                {"revenue": (420836e6, 451509e6), "net_income": (32580e6, 44880e6), "eps": (7.37, 9.70)})
    assert calls_fall_improvement("Exxon Mobil managed to improve its net income, dropping from USD 44,880 million.", xom)
    assert calls_fall_improvement("Its diluted earnings per share (EPS) improved to USD 7.37.", xom)
    assert not calls_fall_improvement("Exxon Mobil's net income fell to USD 32,580 million.", xom)
    assert not calls_fall_improvement("It improved efficiency despite lower revenue.", xom)
    assert not calls_fall_improvement("US CPI inflation improved to 2.87%.", CPI)


def test_size_of_change_is_a_figure_not_in_the_brief():
    assert not sizes_change("US CPI inflation rose to 2.87% in December 2024 from 2.71% in November 2024.", CPI)
    assert sizes_change("US CPI inflation rose by 0.16 percentage points to 2.87%.", CPI)
    assert sizes_change("WTI crude rose 0.2% to USD 70.12 per barrel.", OIL)
    assert not sizes_change("WTI crude rose from USD 69.95 per barrel to USD 70.12 per barrel.", OIL)


def test_pairs_need_both_sides_and_match_length():
    short_bad = {"brief_id": CPI.id, "text": "Core CPI inflation rose to 3.21% from 3.30%.", "finished": True}
    long_bad = {"brief_id": CPI.id, "text": GOOD.replace("rose", "fell"), "finished": True}
    good = {"brief_id": CPI.id, "text": GOOD, "finished": True}
    assert build_pairs([good], [CPI]) == []  # nothing to compare with
    (pair,) = build_pairs([short_bad, good, long_bad, good], [CPI])  # the duplicate is dropped
    assert pair["chosen"] == GOOD and pair["rejected"] == long_bad["text"]


def test_pairs_are_capped_per_brief():
    goods = [{"brief_id": CPI.id, "text": GOOD + f" That is reading {w}.", "finished": True} for w in "ABCDEFGH"]
    bads = [{"brief_id": CPI.id, "text": t["text"].replace("rose", "fell"), "finished": True} for t in goods]
    assert len(build_pairs(goods + bads, [CPI])) == MAX_PER_BRIEF
