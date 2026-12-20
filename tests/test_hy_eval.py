"""Tests for hy_eval.py on small synthetic data. The source data are not needed."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import hy_eval as hy  # noqa: E402


def pool(size, month="2022-01-31", events=()):
    """One month of bonds A000, A001, ... with events at the given positions."""
    return pd.DataFrame({
        "decision_month": pd.Timestamp(month), "cusip": [f"A{i:03d}" for i in range(size)],
        "event": [int(i in events) for i in range(size)],
    })


@pytest.mark.parametrize("size, budget, expected", [(338, 5, 16), (338, 10, 33), (338, 20, 67), (9, 10, 0), (10, 10, 1)])
def test_shortlist_size_is_floor(size, budget, expected):
    assert hy.shortlist_size(size, budget) == expected
    ranked = hy.rank_by_month(pool(size), np.arange(size))
    assert hy.on_shortlist(ranked, budget).sum() == expected


def test_ties_are_broken_by_cusip_whatever_the_row_order():
    bonds = pool(10)
    for rows in (bonds, bonds.iloc[::-1]):
        ranked = hy.rank_by_month(rows, np.ones(10))
        assert ranked["cusip"].tolist() == sorted(bonds["cusip"])
        assert ranked["rank"].tolist() == list(range(1, 11))


def test_highest_score_ranks_first_and_months_are_separate():
    bonds = pd.concat([pool(10), pool(20, "2022-02-28")], ignore_index=True)
    ranked = hy.rank_by_month(bonds, np.arange(30))
    first = ranked.loc[ranked["rank"].eq(1)].set_index("decision_month")["cusip"]
    assert first.tolist() == ["A009", "A019"]
    assert ranked.groupby("decision_month")["eligible"].first().tolist() == [10, 20]


def test_scores_must_be_finite():
    with pytest.raises(ValueError):
        hy.rank_by_month(pool(3), [1, np.nan, 2])


def test_hits_count_only_listed_events():
    ranked = hy.rank_by_month(pool(20, events=(0, 1, 5, 19)), -np.arange(20))  # A000 ranks first
    table = hy.monthly_hits(ranked).set_index("budget")
    assert table["selected"].to_dict() == {5: 1, 10: 2, 20: 4}
    assert table["hits"].to_dict() == {5: 1, 10: 2, 20: 2}
    assert table["events"].eq(4).all()
    assert table.loc[20, "precision"] == .5


def test_block_interval_shape_order_and_determinism():
    values = np.random.default_rng(0).normal(size=46)
    interval = hy.block_interval(values)
    assert interval.shape == (2,) and interval[0] < values.mean() < interval[1]
    assert np.array_equal(interval, hy.block_interval(values))
    assert not np.array_equal(interval, hy.block_interval(values, seed=1))
    assert np.allclose(hy.block_interval(np.full(10, 2.5)), 2.5)
    with pytest.raises(ValueError):
        hy.block_interval([1, 2])


def test_bootstrap_reproduces_the_published_intervals():
    """ml_summary.json holds monthly totals, so this needs no bond-level data."""
    summary = json.loads((PROJECT / "ml_summary.json").read_text())
    hits = pd.DataFrame(summary["monthly"]).set_index(["Model", "budget", "decision_month"])["hits"].sort_index()
    for row in summary["financial_lift"]:
        name, budget = row["Algorithm"], row["budget"]
        result = hy.compare_months(hits[f"{name} | Market", budget], hits[f"{name} | + Financials", budget])
        assert result["difference"] == row["Extra hits"]
        assert result["block_95_low"] == pytest.approx(row["Block 95% low"], abs=1e-9)
        assert result["block_95_high"] == pytest.approx(row["Block 95% high"], abs=1e-9)
        assert result["months_higher"] == row["Months better"]


def test_price_change_formula():
    assert hy.spread_price_change(5, 100) == pytest.approx(-5)
    assert hy.spread_price_change(5, 100, half_convexity=15) == pytest.approx(-4.85)
    assert hy.spread_price_change(5, -100) == pytest.approx(5)


def test_repricing_matches_duration_and_convexity_for_small_moves():
    coupon, yield_, years = 6.0, .07, 8.25
    _, duration, convexity = hy.bond_value(coupon, yield_, years)
    bond = pd.DataFrame({"coupon": [coupon], "yield_to_maturity": [yield_], "tmt": [years], "spread_change_bp": [20.]})
    approximate = hy.spread_price_change(duration, 20, half_convexity=convexity / 2)
    assert hy.repriced_change(bond)[0] == pytest.approx(approximate, abs=1e-4)


def test_par_bond_is_worth_par():
    assert hy.bond_value(6.0, .06, 5)[0] == pytest.approx(100)


def test_every_model_input_has_a_label():
    assert len(hy.FEATURES) == len(set(hy.FEATURES)) == 21
    assert set(hy.FEATURE_LABELS) == set(hy.FEATURES)
    assert len(set(hy.FEATURE_LABELS.values())) == 21


@pytest.mark.parametrize("percentile, words", [
    (1, "high (top 10% this month)"), (.9, "high (top 25% this month)"), (.7, "above this month's median"),
    (.5, "near this month's median"), (.3, "below this month's median"), (.2, "low (bottom 25% this month)"),
    (.01, "low (bottom 10% this month)"), (np.nan, "not available"),
])
def test_level_wording(percentile, words):
    assert hy.reason_text("yield_to_maturity", percentile) == f"yield to maturity {words}"


def test_top_reasons_use_positive_contributions_in_order():
    inputs = pd.DataFrame({"tmt": np.arange(20.), "Cash": np.arange(20.)[::-1], "coupon": 1.})
    contributions = pd.DataFrame({"tmt": .2, "Cash": .5, "coupon": -.1}, index=inputs.index)
    reasons = hy.top_reasons(inputs, contributions, pd.Series("2022-01", index=inputs.index))
    last = reasons.iloc[-1]
    assert last["reason_1"] == "cash / assets low (bottom 10% this month)"
    assert last["reason_2"] == "years to maturity high (top 10% this month)"
    assert reasons["reason_3"].isna().all() and reasons["contribution_3"].isna().all()
