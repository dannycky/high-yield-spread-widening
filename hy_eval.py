"""Shared helpers for notebooks 03-05, the replay app and the tests.

The ranking, shortlist, bootstrap, sample and training rules are copied from 02_ml.ipynb, which
stays the reference: the notebooks check these copies against its saved results before using them.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 4303
BUDGETS = (5, 10, 20)
CUTOFF = 50
MARKET = [
    "rating_num", "coupon", "tmt", "duration", "convexity", "bond_age_pct",
    "amount_outstanding", "price_eom", "market_value", "yield_to_maturity",
    "yield_spread", "ret_exc", "ret_texc", "Mom12m", "IdioVol3F",
]
FINANCE = ["Cash", "roaq", "Leverage", "NetDebtPrice", "CBOperProf", "AssetGrowth"]
FEATURES = MARKET + FINANCE

TRAIN_END = pd.Timestamp("2016-11-30")
VALIDATION_START = pd.Timestamp("2017-01-01")
VALIDATION_END = pd.Timestamp("2021-11-30")
TEST_START = pd.Timestamp("2022-01-01")
TEST_END = pd.Timestamp("2025-10-31")
CASE = pd.Timestamp("2025-03-31")

# Readable name of each model input, used in the per-bond reasons.
FEATURE_LABELS = {
    "rating_num": "rating risk",
    "coupon": "coupon",
    "tmt": "years to maturity",
    "duration": "duration",
    "convexity": "convexity",
    "bond_age_pct": "bond age (share of original life)",
    "amount_outstanding": "amount outstanding",
    "price_eom": "bond price",
    "market_value": "bond market value",
    "yield_to_maturity": "yield to maturity",
    "yield_spread": "current spread",
    "ret_exc": "last month's return over T-bills",
    "ret_texc": "last month's return over matched Treasuries",
    "Mom12m": "stock's 12-month momentum",
    "IdioVol3F": "stock's idiosyncratic volatility",
    "Cash": "cash / assets",
    "roaq": "quarterly return on assets",
    "Leverage": "liabilities / market equity",
    "NetDebtPrice": "net debt / market equity",
    "CBOperProf": "cash-based operating profitability",
    "AssetGrowth": "asset growth",
}


# --- Ranking and shortlists -------------------------------------------------------------------

def shortlist_size(candidates, budget):
    """Bonds to review: floor(candidates x budget%), in integer arithmetic."""
    return candidates * budget // 100


def rank_by_month(frame, scores):
    """Rank each month's bonds by score, highest first, with CUSIP as the tie-break.

    Returns a sorted copy of `frame` with `score`, `rank` (from 1) and `eligible` (pool size).
    """
    scores = np.asarray(scores)
    if len(frame) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("Need one finite score per row.")
    ranked = frame.assign(score=scores).sort_values(
        ["decision_month", "score", "cusip"], ascending=[True, False, True])
    ranked["rank"] = ranked.groupby("decision_month").cumcount() + 1
    ranked["eligible"] = ranked.groupby("decision_month")["rank"].transform("size")
    return ranked


def on_shortlist(ranked, budget):
    """Boolean mask: is each ranked row inside its month's shortlist?"""
    return ranked["rank"].le(shortlist_size(ranked["eligible"], budget))


def monthly_hits(ranked):
    """Pool size, events, slots, hits and precision for every month and budget."""
    outputs = []
    for budget in BUDGETS:
        picked = on_shortlist(ranked, budget)
        monthly = (ranked.assign(_picked=picked.astype(int),
                                 _hit=ranked["event"].where(picked, 0))
                   .groupby("decision_month")
                   .agg(eligible=("event", "size"), events=("event", "sum"),
                        selected=("_picked", "sum"), hits=("_hit", "sum")))
        monthly["precision"] = monthly["hits"] / monthly["selected"].replace(0, np.nan)
        outputs.append(monthly.reset_index().assign(budget=budget))
    return pd.concat(outputs, ignore_index=True)


# --- Uncertainty ------------------------------------------------------------------------------

def block_interval(values, block=3, draws=5000, seed=SEED):
    """95% interval for the mean of a monthly series, from a moving-block bootstrap.

    Each draw joins randomly placed blocks of `block` consecutive months, cut to the original
    length. `values` must be in time order.
    """
    values = np.asarray(values, dtype=float)
    count = len(values)
    if count < block:
        raise ValueError("Series is shorter than one block.")
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, count - block + 1, size=(draws, int(np.ceil(count / block))))
    indices = (starts[..., None] + np.arange(block)).reshape(draws, -1)[:, :count]
    return np.quantile(values[indices].mean(axis=1), [.025, .975])


def compare_months(before, after):
    """Summarise month-by-month differences (after - before) with a block-bootstrap interval."""
    delta = (after - before).sort_index()
    low, high = block_interval(delta)
    return {
        "difference": float(delta.sum()), "difference_per_month": float(delta.mean()),
        "block_95_low": float(low), "block_95_high": float(high),
        "months_higher": int(delta.gt(0).sum()), "months_equal": int(delta.eq(0).sum()),
        "months_lower": int(delta.lt(0).sum()),
    }


# --- Economic value ---------------------------------------------------------------------------

def spread_price_change(duration, spread_change_bp, half_convexity=None):
    """Approximate price change, in % of price, caused by a spread change alone.

    First order: -duration x ds. With `half_convexity`: + half_convexity x ds^2. The panel's
    `convexity` column already includes the 1/2 of the usual formula (checked in
    03_economic_value.ipynb), so it is passed as is and must not be halved again.
    """
    change = np.asarray(spread_change_bp, dtype=float) / 10_000
    result = -np.asarray(duration, dtype=float) * change
    if half_convexity is not None:
        result = result + np.asarray(half_convexity, dtype=float) * change ** 2
    return 100 * result


def bond_value(coupon, yield_to_maturity, years):
    """Value, modified duration and (full) convexity of one semiannual bullet bond.

    `coupon` is in % of par and `yield_to_maturity` a decimal. The value includes accrued interest.
    """
    times = years - np.arange(int(np.ceil(years * 2))) / 2
    times = times[times > 1e-9]
    flows = np.full(len(times), coupon / 2)
    flows[0] += 100
    growth = 1 + yield_to_maturity / 2
    present = flows * growth ** (-2 * times)
    value = present.sum()
    duration = (present * times).sum() / value / growth
    convexity = (present * times * (times + .5)).sum() / value / growth ** 2
    return value, duration, convexity


def repriced_change(frame):
    """Price change in % from discounting each bond's cash flows again at yield + spread change.

    Unlike the duration formula this stays sensible for spread moves of thousands of bp.
    """
    columns = zip(frame["coupon"], frame["yield_to_maturity"], frame["tmt"],
                  frame["spread_change_bp"] / 10_000)
    return np.array([100 * (bond_value(c, y + ds, t)[0] / bond_value(c, y, t)[0] - 1)
                     for c, y, t, ds in columns])


# --- Main sample and model --------------------------------------------------------------------

def load_main_sample(path):
    """Labeled bond-months of the main sample (>= 4 of 6 fundamentals), in 02_ml's row order."""
    panel = pd.read_parquet(Path(path))
    for field in ("decision_month", "outcome_month"):
        panel[field] = pd.to_datetime(panel[field])
    panel[FEATURES] = panel[FEATURES].replace([np.inf, -np.inf], np.nan)
    panel = panel.sort_values(["decision_month", "cusip"]).reset_index(drop=True)
    if panel.duplicated(["cusip", "decision_month"]).any():
        raise ValueError("Duplicate cusip + decision_month.")
    sample = panel.loc[panel["accounting_count"].ge(4) & panel["spread_change_bp"].notna()].copy()
    sample["event"] = sample["spread_change_bp"].ge(CUTOFF).astype("int8")
    return sample


def split_by_time(sample):
    """Train, validation and test rows, with the one-month gaps used in 02_ml."""
    date = sample["decision_month"]
    return {
        "Train": sample.loc[date.le(TRAIN_END)].copy(),
        "Validation": sample.loc[date.between(VALIDATION_START, VALIDATION_END)].copy(),
        "Test": sample.loc[date.between(TEST_START, TEST_END)].copy(),
    }


# Fixed XGBoost settings of 02_ml; tree depth and count are the ones chosen on validation.
XGB_SETTINGS = dict(
    tree_method="hist", learning_rate=.05, min_child_weight=20, reg_lambda=5, subsample=.85,
    colsample_bytree=.9, n_jobs=4, random_state=SEED, verbosity=0,
)


def fit_xgboost(params, features, train):
    """Fit the classifier of 02_ml on the given rows and inputs."""
    from xgboost import XGBClassifier  # imported here so the rest of the module does not need it

    estimator = XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                              **XGB_SETTINGS, **params)
    return estimator.fit(train[features], train["event"].to_numpy(dtype=int))


# --- Per-bond reasons -------------------------------------------------------------------------

def describe_level(percentile):
    """Put a within-month percentile (0-1, higher = larger value) into words."""
    if pd.isna(percentile):
        return "not available"
    if percentile > .90:
        return "high (top 10% this month)"
    if percentile > .75:
        return "high (top 25% this month)"
    if percentile > .60:
        return "above this month's median"
    if percentile >= .40:
        return "near this month's median"
    if percentile >= .25:
        return "below this month's median"
    if percentile >= .10:
        return "low (bottom 25% this month)"
    return "low (bottom 10% this month)"


def reason_text(feature, percentile):
    """One plain-English reason, e.g. 'yield to maturity high (top 10% this month)'."""
    return f"{FEATURE_LABELS[feature]} {describe_level(percentile)}"


def top_reasons(inputs, contributions, months, count=3):
    """The `count` inputs that push each bond furthest up the list, with their wording.

    `inputs` and `contributions` share index and columns; `months` gives each row's pool. Only
    positive contributions qualify, so a bond can have fewer than `count` reasons.
    """
    percentiles = inputs.groupby(months).rank(pct=True).to_numpy()
    values = contributions.to_numpy()
    order = np.argsort(-values, axis=1, kind="stable")[:, :count]
    names = np.asarray(inputs.columns)
    rows = np.arange(len(inputs))
    result = {}
    for place in range(count):
        column = order[:, place]
        size = values[rows, column]
        level = percentiles[rows, column]
        keep = size > 0
        result[f"driver_{place + 1}"] = [names[c] if k else None for c, k in zip(column, keep)]
        result[f"reason_{place + 1}"] = [
            reason_text(names[c], p) if k else None for c, p, k in zip(column, level, keep)]
        result[f"contribution_{place + 1}"] = np.where(keep, size, np.nan)
    return pd.DataFrame(result, index=inputs.index)
