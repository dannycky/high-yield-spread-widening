"""Tests for the replay app on made-up data. Needs app/requirements.txt; skipped where it is missing."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT), str(PROJECT / "app")]
import hy_eval as hy  # noqa: E402
import prepare_data  # noqa: E402

APP = str(PROJECT / "app" / "app.py")
RULE, MARKET, MAIN = prepare_data.METHODS.values()
MONTHS = ["2025-01", "2025-02", "2025-03", "2025-04"]
POOL = 40


@pytest.fixture
def watchlist(tmp_path, monkeypatch):
    """40 bonds a month, of which 10 widen. The app reads this file instead of the real one."""
    random = np.random.default_rng(1)
    rows = []
    for month in MONTHS:
        widened = random.permutation(np.repeat([True, False], [10, POOL - 10]))
        loss = np.where(widened, 5.0, -1.0)
        for method in (RULE, MARKET, MAIN):
            for rank, bond in enumerate(random.permutation(POOL)[:hy.shortlist_size(POOL, 20)], 1):
                rows.append({
                    "decision_month": month, "bond_id": f"Bond {bond + 1:04d}", "rating": "B" if bond % 2 else "BB",
                    "method": method, "rank": rank,
                    **{f"list_{budget}": rank <= hy.shortlist_size(POOL, budget) for budget in hy.BUDGETS},
                    "widened": widened[bond], "reason_1": hy.reason_text("yield_to_maturity", .95),
                    "reason_2": hy.reason_text("tmt", .05), "reason_3": None, "spread_loss_pct": loss[bond],
                    "pool_size": POOL, "pool_widened": 10, "pool_loss": 50.0,
                })
    table = pd.DataFrame(rows)[prepare_data.PUBLIC_COLUMNS]
    path = tmp_path / "watchlist.parquet"
    table.to_parquet(path, index=False)
    monkeypatch.setenv("WATCHLIST_DATA", str(path))
    return table


def run_app():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    return app


def table_with(app, column):
    return next(table.value for table in app.dataframe if column in table.value)


def test_opens_on_march_2025_with_the_base_rate(watchlist):
    app = run_app()
    assert [app.selectbox(key=key).value for key in ("month", "budget", "method")] == ["2025-03", 10, MAIN]
    cards = {card.label: card.value for card in app.metric}
    assert cards["Bonds on the list"] == "4"
    assert cards["All bonds that month"] == "25%"


@pytest.mark.parametrize("budget", hy.BUDGETS)
@pytest.mark.parametrize("method", [RULE, MARKET, MAIN])
def test_every_view_agrees_with_the_data(watchlist, budget, method):
    app = run_app()
    app.selectbox(key="month").set_value("2025-02")
    app.selectbox(key="budget").set_value(budget)
    app.selectbox(key="method").set_value(method).run()
    assert not app.exception

    listed = watchlist.loc[watchlist[f"list_{budget}"] & watchlist["method"].eq(method)]
    month = listed.loc[listed["decision_month"].eq("2025-02")]
    cards = {card.label: card.value for card in app.metric}
    assert cards["Widened by 50 bp or more"] == str(month["widened"].sum())
    assert cards["Price loss caught"] == f"{5 * month['widened'].sum()} points"

    totals = table_with(app, "Share of all widenings").set_index("Method").loc[method]
    assert totals["Widened"] == listed["widened"].sum()
    assert totals["Share of all widenings"] == pytest.approx(100 * listed["widened"].sum() / 40)

    groups = table_with(app, "Group")
    assert groups["Bonds"][:2].sum() == len(month)  # on both lists + only on this one


def test_overlap_is_compared_with_same_size_lists(watchlist):
    groups = table_with(run_app(), "Bonds in group")
    listed = watchlist.loc[watchlist["list_10"]]
    assert groups["Bonds"][[0, 1]].sum() == listed["method"].eq(MAIN).sum()
    assert groups["Bonds"][[0, 2]].sum() == listed["method"].eq(RULE).sum()
    assert groups["Bonds"][[0, 3, 4]].nunique() == 1


def test_rating_filter_leaves_the_results_alone(watchlist):
    app = run_app()
    app.selectbox(key="budget").set_value(20).run()
    before = app.metric[1].value
    app.multiselect[0].set_value(["BB"]).run()
    assert not app.exception
    assert set(table_with(app, "Reason 1")["Rating"]) == {"BB"}
    assert app.metric[1].value == before


def test_reasons_are_shortened(watchlist):
    shown = table_with(run_app(), "Reason 1").iloc[0]
    assert (shown["Reason 1"], shown["Reason 2"], shown["Reason 3"]) == ("Yield: top 10%", "Maturity: bottom 10%", "")


def test_bond_history_lists_each_month_once(watchlist):
    app = run_app()
    app.selectbox(key="budget").set_value(20)
    bond = watchlist["bond_id"].iloc[0]
    app.selectbox(key="bond").set_value(bond).run()
    assert not app.exception
    history = app.dataframe[-1].value
    assert len(history) == watchlist.loc[watchlist["bond_id"].eq(bond), "decision_month"].nunique()


def test_missing_and_outdated_files_give_a_message(watchlist, tmp_path, monkeypatch):
    old = tmp_path / "old.parquet"
    watchlist.drop(columns="pool_size").to_parquet(old)
    for path, message in ((old, "older version"), (tmp_path / "none.parquet", "No data file")):
        monkeypatch.setenv("WATCHLIST_DATA", str(path))
        app = run_app()
        assert message in app.error[0].value


def test_public_file_has_no_source_fields():
    assert not set(prepare_data.PUBLIC_COLUMNS) & set(prepare_data.RAW_COLUMNS)


def test_neutral_ids_are_unique_and_survive_a_rebuild(tmp_path):
    key = tmp_path / "bond_ids.parquet"
    first = prepare_data.neutral_ids(["A", "B", "C"], key)
    second = prepare_data.neutral_ids(["B", "D"], key)
    assert len(set(second.values())) == 4
    assert all(second[name] == bond_id for name, bond_id in first.items())
    assert not any(name in bond_id.removeprefix("Bond ") for name, bond_id in second.items())
