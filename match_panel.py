import argparse
import json
from pathlib import Path

import duckdb


ACCOUNTING = ("Cash", "roaq", "Leverage", "NetDebtPrice", "CBOperProf", "AssetGrowth")
EQUITY = ("Mom12m", "IdioVol3F")
PANEL_STATS = """
    count(*) AS labeled_bonds,
    count(*) FILTER (WHERE permno IS NOT NULL) AS with_permno,
    count(*) FILTER (WHERE matched) AS matched_bonds,
    count(*) FILTER (WHERE accounting_count >= 4) AS four_plus_bonds,
    count(*) FILTER (WHERE accounting_count = 6) AS complete_bonds,
    count(*) FILTER (WHERE label) AS positive_bonds,
    count(*) FILTER (WHERE matched AND label) AS matched_positives,
    count(*) FILTER (WHERE accounting_count >= 4 AND label) AS four_plus_positives,
    count(*) FILTER (WHERE accounting_count = 6 AND label) AS complete_positives,
    count(DISTINCT permno) FILTER (WHERE matched) AS matched_permnos,
    count(DISTINCT permno) FILTER (WHERE accounting_count >= 4) AS four_plus_permnos,
    count(DISTINCT issuer_cusip) FILTER (WHERE accounting_count >= 4) AS four_plus_issuer_prefixes,
    count(DISTINCT cusip) FILTER (WHERE accounting_count = 6) AS complete_cusips,
    count(DISTINCT permno) FILTER (WHERE accounting_count = 6) AS complete_permnos,
    count(DISTINCT permno) FILTER (WHERE accounting_count = 6 AND label) AS positive_permnos,
    count(DISTINCT issuer_cusip) FILTER (WHERE accounting_count = 6) AS complete_issuer_prefixes,
    count(DISTINCT (permno, decision_month)) FILTER (WHERE accounting_count = 6) AS complete_permno_months,
    count(DISTINCT (permno, decision_month)) FILTER (WHERE accounting_count = 6 AND label)
        AS positive_permno_months,
    count(DISTINCT decision_month) AS months
"""


def records(database, query):
    result = database.execute(query)
    columns = [column[0] for column in result.description]
    return [dict(zip(columns, row)) for row in result.fetchall()]


def require_unique(database, table, keys):
    duplicate = database.execute(
        f"SELECT {keys} FROM {table} GROUP BY {keys} HAVING count(*) > 1 LIMIT 1"
    ).fetchone()
    if duplicate is not None:
        raise ValueError(f"{table} contains duplicate keys: {duplicate}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bond_csv", type=Path)
    parser.add_argument("predictor_parquet", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    database = duckdb.connect()
    database.execute("SET threads=4")
    database.execute(
        """
        CREATE TABLE bonds AS
        SELECT date::DATE AS decision_month, cusip, left(cusip, 6) AS issuer_cusip,
               permno::INTEGER AS permno, rating_group, rating_num,
               yield_spread, yield AS yield_to_maturity, duration, convexity,
               coupon, tmt, bond_age_pct, amount_outstanding, market_value,
               price_eom, ret_exc, ret_texc, exit_month
        FROM read_csv(?, header=true, types={'cusip':'VARCHAR'})
        """,
        [str(args.bond_csv)],
    )
    require_unique(database, "bonds", "cusip, decision_month")
    database.execute(
        """
        CREATE TABLE candidates AS
        WITH history AS (
            SELECT *, lead(decision_month) OVER bond AS outcome_month,
                      lead(yield_spread) OVER bond AS next_spread
            FROM bonds
            WINDOW bond AS (PARTITION BY cusip ORDER BY decision_month)
        )
        SELECT *, CASE
            WHEN date_diff('month', decision_month, outcome_month) = 1 AND isfinite(next_spread)
            THEN round((next_spread - yield_spread) * 10000, 8)
        END AS spread_change_bp
        FROM history
        WHERE rating_group = 'SG' AND rating_num BETWEEN 11 AND 21
          AND isfinite(yield_spread)
        """
    )
    fields = ", ".join(
        f'CASE WHEN isfinite("{name}") THEN "{name}" END AS "{name}"'
        for name in (*ACCOUNTING, *EQUITY)
    )
    database.execute(
        f"""
        CREATE TABLE finance AS
        SELECT permno, yyyymm, {fields}
        FROM read_parquet(?)
        WHERE permno IN (SELECT DISTINCT permno FROM candidates)
          AND yyyymm BETWEEN 200207 AND 202511
        """,
        [str(args.predictor_parquet)],
    )
    require_unique(database, "finance", "permno, yyyymm")
    field_list = ", ".join(f'finance."{name}"' for name in (*ACCOUNTING, *EQUITY))
    nonmissing = " + ".join(f'(finance."{name}" IS NOT NULL)::INT' for name in ACCOUNTING)
    database.execute(
        f"""
        CREATE TABLE panel AS
        SELECT candidates.*, finance.permno IS NOT NULL AS matched,
               {nonmissing} AS accounting_count, {field_list},
               spread_change_bp >= 50 AS label
        FROM candidates
        LEFT JOIN finance ON candidates.permno = finance.permno AND
            year(decision_month) * 100 + month(decision_month) = finance.yyyymm
        """
    )
    candidate_rows = database.execute("SELECT count(*) FROM candidates").fetchone()[0]
    if database.execute("SELECT count(*) FROM panel").fetchone()[0] != candidate_rows:
        raise ValueError("Join expanded or dropped the bond universe.")
    monthly = records(
        database,
        f"""
        SELECT strftime(decision_month, '%Y-%m') AS month, {PANEL_STATS}
        FROM panel WHERE label IS NOT NULL GROUP BY decision_month ORDER BY decision_month
        """,
    )
    periods = records(
        database,
        f"""
        WITH periods(name, first_month, last_month) AS (VALUES
          ('full', DATE '2002-07-01', DATE '2025-11-30'),
          ('train', DATE '2002-07-01', DATE '2016-12-31'),
          ('validation', DATE '2017-01-01', DATE '2021-12-31'),
          ('test', DATE '2022-01-01', DATE '2025-11-30'),
          ('april_2025_case', DATE '2025-03-01', DATE '2025-04-30')
        )
        SELECT name, {PANEL_STATS}
        FROM periods JOIN panel
          ON decision_month >= first_month AND outcome_month <= last_month
        WHERE label IS NOT NULL
          AND (name <> 'april_2025_case' OR decision_month < DATE '2025-04-01')
        GROUP BY name, first_month, last_month ORDER BY first_month, last_month
        """,
    )
    features = records(
        database,
        f"""
        SELECT count(*) AS matched_test_bonds, {
            ', '.join(f'count("{name}") AS "{name}"' for name in (*ACCOUNTING, *EQUITY))
        }
        FROM panel
        WHERE decision_month >= DATE '2022-01-01' AND label IS NOT NULL AND matched
        """,
    )[0]
    exclusions = records(
        database,
        """
        SELECT count(*) AS candidate_bonds,
               count(*) FILTER (WHERE label IS NULL) AS unavailable_labels,
               count(*) FILTER (WHERE label IS NULL AND decision_month < DATE '2025-11-01')
                 AS unavailable_labels_before_final_month,
               count(*) FILTER (WHERE label IS NULL AND exit_month = 1) AS exit_rows,
               count(*) FILTER (WHERE label IS NULL
                    AND date_diff('month', decision_month, outcome_month) = 1
                    AND next_spread IS NULL) AS next_month_without_spread
        FROM panel WHERE decision_month >= DATE '2022-01-01'
        """,
    )[0]
    report = {
        "sources": {
            "bonds": "https://www.feldhutter.com/bond_returns.zip",
            "firm_features": "https://huggingface.co/datasets/OpenSourceAP/CrossSection/tree/Data-Release-2026.10",
        },
        "threshold_bp": 50,
        "accounting_features": ACCOUNTING,
        "periods": periods,
        "monthly": monthly,
        "test_feature_coverage": features,
        "test_unavailable_labels": exclusions,
    }
    (args.output_dir / "match_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    destination = str(args.output_dir / "matched_panel.parquet").replace("'", "''")
    database.execute(
        f"""
        COPY (SELECT * FROM panel WHERE matched ORDER BY decision_month, cusip)
        TO '{destination}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    print(json.dumps({key: value for key, value in report.items() if key != "monthly"}, indent=2))


if __name__ == "__main__":
    main()
