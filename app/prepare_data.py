"""Build the app's data file from the results that run.sh writes.

    .venv/bin/python app/prepare_data.py            derived fields only -> app/data/watchlist.parquet
    .venv/bin/python app/prepare_data.py --full     adds raw source fields -> app/data/watchlist_full.parquet

The public file names bonds by neutral IDs ("Bond 0014") instead of CUSIPs. The IDs are drawn at random,
not hashed or seeded, so they cannot be recomputed from a CUSIP. app/data/bond_ids.parquet keeps the
key, so a rebuild gives each bond the same ID.

Everything in app/data/ is gitignored. The full file and the key are for local use only.
"""
import argparse
import secrets
import sys
from pathlib import Path

import pandas as pd

APP = Path(__file__).resolve().parent
PROJECT = APP.parent
sys.path.insert(0, str(PROJECT))
import hy_eval as hy  # noqa: E402

METHODS = {
    "Current spread": "Spread rule",
    "XGBoost | Market": "XGBoost, market inputs",
    "XGBoost | + Financials": "XGBoost, + fundamentals",
}
PUBLIC_COLUMNS = [
    "decision_month", "bond_id", "rating", "method", "rank", "list_5", "list_10", "list_20",
    "widened", "reason_1", "reason_2", "reason_3", "spread_loss_pct",
    "pool_size", "pool_widened", "pool_loss",  # monthly totals over every bond, listed or not
]
RAW_COLUMNS = ["cusip", "price_eom", "yield_to_maturity", "yield_spread", "spread_change_bp", "duration",
               *hy.FINANCE]
KEYS = ["cusip", "decision_month"]
BOND_IDS = APP / "data" / "bond_ids.parquet"


def rating_bucket(rating_num):
    """Letter bucket of the numeric rating (11 = BB+, 21 = C)."""
    return pd.cut(rating_num, [10, 13, 16, 19, 21], labels=["BB", "B", "CCC", "CC/C"]).astype(str)


def neutral_ids(cusips, path=BOND_IDS):
    """Map each CUSIP to a random ID, keeping the IDs already saved in the key file."""
    known = pd.read_parquet(path).set_index("cusip")["bond_id"].to_dict() if path.is_file() else {}
    new = sorted(set(cusips) - set(known))
    if new:
        secrets.SystemRandom().shuffle(new)
        known.update({cusip: f"Bond {n:04d}" for n, cusip in enumerate(new, len(known) + 1)})
        path.parent.mkdir(exist_ok=True)
        pd.DataFrame(sorted(known.items()), columns=["cusip", "bond_id"]).to_parquet(path, index=False)
    assert len(set(known.values())) == len(known)
    return known


def build(full=False):
    ranked = pd.read_parquet(PROJECT / "ml_test_rankings.parquet",
                             columns=[*KEYS, "Model", "rank", "eligible", "event", "rating_num"])
    ranked["decision_month"] = pd.to_datetime(ranked["decision_month"])
    ranked = ranked.loc[ranked["Model"].isin(METHODS)]
    for budget in hy.BUDGETS:
        ranked[f"list_{budget}"] = hy.on_shortlist(ranked, budget)
    ranked = ranked.loc[ranked["list_20"]]  # bonds on no list are never shown, so leave them out

    test = hy.split_by_time(hy.load_main_sample(PROJECT / "matched_panel.parquet"))["Test"]
    test["spread_loss_pct"] = (-hy.repriced_change(test)).round(1) + 0.0  # + 0.0 turns -0.0 into 0.0
    pool = (test.assign(loss=test["spread_loss_pct"].where(test["event"].eq(1), 0))
            .groupby("decision_month", as_index=False)
            .agg(pool_size=("event", "size"), pool_widened=("event", "sum"), pool_loss=("loss", "sum")))
    pool["pool_loss"] = pool["pool_loss"].round(1)
    reasons = pd.read_parquet(PROJECT / "bond_reasons.parquet",
                              columns=[*KEYS, "reason_1", "reason_2", "reason_3"])
    reasons["decision_month"] = pd.to_datetime(reasons["decision_month"])
    raw = RAW_COLUMNS if full else []
    values = [name for name in raw if name not in KEYS]
    table = (ranked.merge(test[[*KEYS, "spread_loss_pct", *values]], on=KEYS, how="left", validate="many_to_one")
             .merge(reasons, on=KEYS, how="left", validate="many_to_one")
             .merge(pool, on="decision_month", how="left", validate="many_to_one"))
    assert table["pool_size"].eq(table["eligible"]).all()
    table = table.assign(
        bond_id=table["cusip"].map(neutral_ids(table["cusip"])),
        method=table["Model"].map(METHODS), rating=rating_bucket(table["rating_num"]),
        widened=table["event"].astype(bool), decision_month=table["decision_month"].dt.strftime("%Y-%m"),
    ).sort_values(["decision_month", "method", "rank"])
    assert table[["bond_id", "spread_loss_pct", "reason_1"]].notna().all().all()
    return table[[*PUBLIC_COLUMNS, *raw]].reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--public", action="store_true", help="derived fields only (default)")
    mode.add_argument("--full", action="store_true", help="add raw source fields, for local use only")
    full = parser.parse_args().full

    table = build(full)
    if not full:
        assert list(table.columns) == PUBLIC_COLUMNS  # no CUSIP or raw field may slip into the public file
    (APP / "data").mkdir(exist_ok=True)
    path = APP / "data" / ("watchlist_full.parquet" if full else "watchlist.parquet")
    table.to_parquet(path, index=False, compression="zstd")
    print(f"Wrote {path.relative_to(PROJECT)}: {len(table):,} rows, {path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
