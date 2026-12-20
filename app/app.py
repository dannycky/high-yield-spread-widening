"""Watchlist replay: each method's review list for any test month, what happened next, and how the
methods compare over all test months."""
import os
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP.parent))
import hy_eval as hy  # noqa: E402

DATA = APP / "data" / "watchlist.parquet"
RESULTS_URL = "https://github.com/dannycky/high-yield-spread-widening/blob/main/RESULTS.md"
RULE, MARKET, MAIN = "Spread rule", "XGBoost, market inputs", "XGBoost, + fundamentals"
METHODS = [RULE, MARKET, MAIN]
# Checked for color blindness and contrast on white. The grey and teal of the figures are too alike.
COLORS = alt.Scale(domain=METHODS, range=["#C2410C", "#2563EB", "#0D9488"])
WIDENED, HELD = "Widened", "Did not widen"
OUTCOMES = [WIDENED, HELD]
DEFAULT_MONTH = "2025-03"
RAW_LABELS = {"cusip": "CUSIP", "price_eom": "Price", "yield_to_maturity": "Yield", "yield_spread": "Spread",
              "spread_change_bp": "Spread change (bp)", "duration": "Duration"}
# Short names that keep the three reason columns readable without scrolling.
SHORT_NAMES = {
    "rating_num": "Rating risk", "coupon": "Coupon", "tmt": "Maturity", "duration": "Duration",
    "convexity": "Convexity", "bond_age_pct": "Bond age", "amount_outstanding": "Issue size",
    "price_eom": "Price", "market_value": "Bond value", "yield_to_maturity": "Yield",
    "yield_spread": "Spread", "ret_exc": "Excess return", "ret_texc": "Matched return",
    "Mom12m": "Momentum", "IdioVol3F": "Volatility", "Cash": "Cash",
    "roaq": "Return on assets", "Leverage": "Leverage", "NetDebtPrice": "Net debt",
    "CBOperProf": "Cash profit", "AssetGrowth": "Asset growth",
}
SHORT_LEVELS = {
    "high (top 10% this month)": "top 10%", "high (top 25% this month)": "top 25%",
    "above this month's median": "above median", "near this month's median": "near median",
    "below this month's median": "below median", "low (bottom 25% this month)": "bottom 25%",
    "low (bottom 10% this month)": "bottom 10%", "not available": "missing",
}

st.set_page_config(page_title="High-yield watchlist replay", layout="wide")


# --- Data -------------------------------------------------------------------------------------

def data_source():
    """Local file first (WATCHLIST_DATA overrides it), then a private link in Streamlit secrets."""
    path = Path(os.environ.get("WATCHLIST_DATA", DATA))
    if path.is_file():
        return str(path), path.stat().st_mtime  # a rebuilt file gets a new cache entry
    try:
        return st.secrets["watchlist_url"], None
    except (KeyError, FileNotFoundError):
        return None, None


@st.cache_data(show_spinner="Loading watchlists")
def load(source, version):
    return pd.read_parquet(source)


@st.cache_data
def monthly_results(table):
    """Listed bonds, hits and price loss of the hits, per month, method and budget."""
    table = table.assign(hit_loss=table["spread_loss_pct"].where(table["widened"], 0))
    parts = [table.loc[table[f"list_{budget}"]].groupby(["decision_month", "method"], as_index=False)
             .agg(listed=("widened", "size"), hits=("widened", "sum"), loss=("hit_loss", "sum"))
             .assign(budget=budget) for budget in hy.BUDGETS]
    return pd.concat(parts, ignore_index=True)


@st.cache_data
def leads_over_rule(monthly):
    """Average monthly lead over the spread rule, with the study's block-bootstrap interval."""
    rows = []
    for measure in ("hits", "loss"):
        for budget in hy.BUDGETS:
            wide = (monthly.loc[monthly["budget"].eq(budget)]
                    .pivot(index="decision_month", columns="method", values=measure))
            for method in (MARKET, MAIN):
                rows.append({"measure": measure, "budget": budget, "method": method,
                             **hy.compare_months(wide[RULE], wide[method])})
    return pd.DataFrame(rows)


# --- Wording ----------------------------------------------------------------------------------

def month_name(month, offset=0):
    return (pd.Period(month, "M") + offset).strftime("%B %Y")


def short_reason(text):
    """'yield to maturity high (top 10% this month)' -> 'Yield: top 10%'."""
    if not isinstance(text, str):
        return ""
    for feature, label in hy.FEATURE_LABELS.items():
        level = text.removeprefix(label + " ")
        if level in SHORT_LEVELS:
            return f"{SHORT_NAMES[feature]}: {SHORT_LEVELS[level]}"
    return text


def outcome_text(widened):
    return widened.map({True: WIDENED, False: HELD})


def color_outcomes(table):
    return table.style.map(
        lambda value: "background-color: #FBD5D5; color: #7F1D1D" if value == WIDENED else "",
        subset=["Outcome"])


def price_loss_column():
    return st.column_config.NumberColumn(
        width=70, format="%.1f", help="Estimated price loss from the spread change alone. Negative means a gain.")


# --- Views ------------------------------------------------------------------------------------

def bar_chart(values, title, number_format):
    """One horizontal bar per method, with the value at its end."""
    base = alt.Chart(values.rename("value").reset_index()).encode(
        y=alt.Y("method:N", sort=METHODS, title=None, axis=alt.Axis(labelLimit=200)),
        x=alt.X("value:Q", title=title, axis=alt.Axis(tickMinStep=1, tickCount=5, format="d"),
                scale=alt.Scale(domain=[0, 1.15 * max(values.max(), 1)], nice=False)),  # room for the labels
        tooltip=[alt.Tooltip("method:N", title="Method"),
                 alt.Tooltip("value:Q", title=title, format=number_format)])
    bars = base.mark_bar(size=20, cornerRadiusEnd=4).encode(color=alt.Color("method:N", scale=COLORS, legend=None))
    return (bars + base.mark_text(align="left", dx=5).encode(text=alt.Text("value:Q", format=number_format))
            ).properties(height=140)


def compare_lists(lists, method):
    """Which bonds two methods agree on, and which only one of them listed."""
    st.subheader("Where two lists agree")
    others = [name for name in METHODS if name != method]
    other = st.selectbox("Compare with", others, index=0 if method != RULE else others.index(MAIN), key="other")
    ranks = (lists.loc[lists["method"].isin([method, other])]
             .pivot(index=["bond_id", "rating", "widened", "spread_loss_pct"], columns="method", values="rank")
             .reset_index())
    here, there = ranks[method].notna(), ranks[other].notna()
    groups = {"On both lists": here & there, f"Only {method}": here & ~there, f"Only {other}": there & ~here}
    summary = pd.DataFrame([{
        "Group": name, "Bonds": int(mask.sum()), "Widened": int(ranks.loc[mask, "widened"].sum()),
        "Precision": 100 * ranks.loc[mask, "widened"].mean() if mask.any() else None,
        "Price loss caught": ranks.loc[mask & ranks["widened"], "spread_loss_pct"].sum(),
    } for name, mask in groups.items()])
    st.dataframe(summary, hide_index=True, column_config={
        "Precision": st.column_config.NumberColumn(format="%.0f%%", help="Share of the group that widened"),
        "Price loss caught": st.column_config.NumberColumn(format="%.1f", help="Points, as in the cards above")})
    group = st.radio("Show the bonds", list(groups), horizontal=True, key="group")
    bonds = ranks.loc[groups[group]].sort_values([method, other])
    st.dataframe(color_outcomes(pd.DataFrame({
        "Bond": bonds["bond_id"], "Rating": bonds["rating"], "Outcome": outcome_text(bonds["widened"]),
        "Loss (%)": bonds["spread_loss_pct"],
        f"Rank, {method}": bonds[method].astype("Int64"), f"Rank, {other}": bonds[other].astype("Int64"),
    })), hide_index=True, column_config={"Loss (%)": price_loss_column()})


def show_month(watchlist, monthly, budget, method):
    months = sorted(watchlist["decision_month"].unique(), reverse=True)
    month = st.selectbox(
        "List built at the end of", months, format_func=month_name, key="month",
        index=months.index(DEFAULT_MONTH) if DEFAULT_MONTH in months else 0)
    lists = watchlist.loc[watchlist["decision_month"].eq(month) & watchlist[f"list_{budget}"]]
    chosen = lists.loc[lists["method"].eq(method)].sort_values("rank")
    result = (monthly.loc[monthly["decision_month"].eq(month) & monthly["budget"].eq(budget)]
              .set_index("method").loc[METHODS])
    pool = chosen.iloc[0]
    size, hits, loss = len(chosen), result["hits"], result["loss"]

    if month == DEFAULT_MONTH:
        st.info("This list was built days before the 2 April 2025 tariff announcement. The month was picked "
                "because it is a striking case, so it is an illustration, not typical performance.")

    st.subheader(f"What the list caught in {month_name(month, 1)}")
    versus = {name: None if method == RULE else text for name, text in {
        "hits": f"{int(hits[method] - hits[RULE]):+d} vs spread rule",
        "loss": f"{loss[method] - loss[RULE]:+.0f} vs spread rule"}.items()}
    cards = st.columns(5)
    cards[0].metric("Bonds on the list", size)
    cards[1].metric("Widened by 50 bp or more", int(hits[method]), versus["hits"])
    cards[2].metric("Precision", f"{hits[method] / size:.0%}", help="Share of the list that widened")
    cards[3].metric("All bonds that month", f"{pool['pool_widened'] / pool['pool_size']:.0%}",
                    help=f"Share of all {int(pool['pool_size'])} bonds that widened. A list picked at random "
                         "would have about this precision.")
    cards[4].metric("Price loss caught", f"{loss[method]:.0f} points", versus["loss"],
                    help="Price losses of the listed bonds that widened, in % of price, added up. "
                         "Estimated from the spread change alone.")
    left, right = st.columns(2)
    left.altair_chart(bar_chart(hits, "Listed bonds that widened", "d"))
    right.altair_chart(bar_chart(loss, "Price loss caught (points)", ".0f"))

    st.subheader("The watchlist")
    ratings = [name for name in ("BB", "B", "CCC", "CC/C") if name in set(chosen["rating"])]
    wanted = st.multiselect("Ratings", ratings, placeholder="All ratings", key=f"ratings_{'_'.join(ratings)}")
    listed = chosen.loc[chosen["rating"].isin(wanted or ratings)]
    if wanted:
        st.caption(f"Showing {len(listed)} of {size} bonds. The results above cover the whole list.")
    st.dataframe(color_outcomes(pd.DataFrame({
        "Rank": listed["rank"], "Bond": listed["bond_id"], "Rating": listed["rating"],
        "Outcome": outcome_text(listed["widened"]), "Loss (%)": listed["spread_loss_pct"],
        **{f"Reason {n}": listed[f"reason_{n}"].map(short_reason) for n in (1, 2, 3)},
        **{label: listed[name] for name, label in RAW_LABELS.items() if name in listed},
    })), hide_index=True, height=420, column_config={
        "Rank": st.column_config.NumberColumn(width=45), "Bond": st.column_config.Column(width=80),
        "Rating": st.column_config.Column(width=55), "Outcome": st.column_config.Column(width=100),
        "Loss (%)": price_loss_column(),
        **{f"Reason {n}": st.column_config.Column(width=168) for n in (1, 2, 3)}})
    st.caption("Bonds carry neutral IDs, the same in every month, in place of their CUSIPs. Reasons are the three "
               "inputs that raised the model's score most, with the bond's level among that month's bonds. They do "
               "not show what caused a spread to widen."
               + ("" if method == MAIN else f" They explain the score from “{MAIN}”, not this method's ranking."))
    with st.expander("What the reason names mean"):
        st.markdown("\n".join(f"- **{SHORT_NAMES[name]}**: {label}" for name, label in hy.FEATURE_LABELS.items()))

    compare_lists(lists, method)


def interval_chart(leads, measure, title):
    """Average monthly lead over the rule (dot) with its 95% interval (line)."""
    data = leads.loc[leads["measure"].eq(measure)].assign(
        zero=0, size=lambda table: table["budget"].map("{}%".format))
    number = ".2f" if measure == "hits" else ".1f"
    base = alt.Chart(data).encode(
        y=alt.Y("size:N", sort=None, title="Share reviewed"),
        yOffset=alt.YOffset("method:N", sort=[MARKET, MAIN]),
        color=alt.Color("method:N", scale=COLORS, legend=None),
        tooltip=[alt.Tooltip("method:N", title="Method"), alt.Tooltip("size:N", title="Share reviewed"),
                 alt.Tooltip("difference_per_month:Q", title="Average per month", format=number),
                 alt.Tooltip("block_95_low:Q", title="95% interval, low", format=number),
                 alt.Tooltip("block_95_high:Q", title="95% interval, high", format=number)])
    zero = alt.Chart(data).mark_rule(color="#8A8A8A").encode(x=alt.X("zero:Q", title=title))
    line = base.mark_rule(strokeWidth=2).encode(x=alt.X("block_95_low:Q", title=title), x2="block_95_high:Q")
    dots = base.mark_point(filled=True, size=90, opacity=1).encode(x=alt.X("difference_per_month:Q", title=title))
    return (zero + line + dots).properties(height=200)


def overlap_groups(listed, method):
    """Shared and unshared bonds of two lists, next to same-size cuts of each method's own ranking."""
    wide = (listed.loc[listed["method"].isin([RULE, method])]
            .pivot(index=["decision_month", "bond_id", "widened", "spread_loss_pct"], columns="method", values="rank")
            .reset_index())
    rule, model = wide[RULE].notna(), wide[method].notna()
    shared = (rule & model).groupby(wide["decision_month"]).transform("sum")
    groups = {"On both lists": rule & model, f"Only {method}": model & ~rule, f"Only {RULE}": rule & ~model,
              f"Same size: top of {method}": wide[method].le(shared), f"Same size: top of {RULE}": wide[RULE].le(shared)}
    return pd.DataFrame([{
        "Bonds in group": name, "Bonds": int(mask.sum()), "Widened": int(wide.loc[mask, "widened"].sum()),
        "Precision": 100 * wide.loc[mask, "widened"].mean(),
        "Price loss caught": wide.loc[mask & wide["widened"], "spread_loss_pct"].sum(),
    } for name, mask in groups.items()])


def show_all_months(watchlist, monthly, budget, method):
    months = monthly["decision_month"].nunique()
    pool = watchlist.drop_duplicates("decision_month")[["pool_size", "pool_widened", "pool_loss"]].sum()
    now = monthly.loc[monthly["budget"].eq(budget)]
    total = now.groupby("method")[["listed", "hits", "loss"]].sum().loc[METHODS]

    st.subheader(f"Totals over all {months} test months, reviewing {budget}%")
    st.dataframe(pd.DataFrame({
        "Method": METHODS, "Bonds listed": total["listed"].to_numpy(), "Widened": total["hits"].to_numpy(),
        "Precision": (100 * total["hits"] / total["listed"]).to_numpy(),
        "Share of all widenings": (100 * total["hits"] / pool["pool_widened"]).to_numpy(),
        "Price loss caught": total["loss"].to_numpy(),
        "Share of all price loss": (100 * total["loss"] / pool["pool_loss"]).to_numpy(),
    }), hide_index=True, column_config={
        **{name: st.column_config.NumberColumn(format="%.1f%%")
           for name in ("Precision", "Share of all widenings", "Share of all price loss")},
        "Bonds listed": st.column_config.NumberColumn(format="localized"),
        "Price loss caught": st.column_config.NumberColumn(format="localized", step=1, help="Points")})
    st.caption(f"For scale, {pool['pool_widened'] / pool['pool_size']:.1%} of all bonds widened over the period. "
               "Price loss is estimated by repricing each bond's cash flows. The main table in section 7 of "
               f"[RESULTS.md]({RESULTS_URL}#7-economic-value) uses a duration formula, so its totals differ slightly.")

    other = method if method != RULE else MAIN
    st.subheader("Hits month by month")
    lines = now.loc[now["method"].isin([RULE, other])].assign(
        date=lambda table: pd.to_datetime(table["decision_month"]),
        precision=lambda table: table["hits"] / table["listed"])
    base = alt.Chart(lines).encode(
        x=alt.X("date:T", title="List built at the end of", axis=alt.Axis(format="%b %Y", labelAngle=0, tickCount=8)),
        y=alt.Y("hits:Q", title="Listed bonds that widened"),
        color=alt.Color("method:N", scale=COLORS, sort=METHODS, title=None, legend=alt.Legend(
            orient="top", values=[RULE, other], labelLimit=300)))
    points = base.mark_point(filled=True, size=60, opacity=1).encode(tooltip=[
        alt.Tooltip("date:T", title="List built", format="%B %Y"), alt.Tooltip("method:N", title="Method"),
        alt.Tooltip("hits:Q", title="Widened"), alt.Tooltip("listed:Q", title="Bonds listed"),
        alt.Tooltip("precision:Q", title="Precision", format=".0%")])
    st.altair_chart((base.mark_line(strokeWidth=2) + points).properties(height=300))
    wide = now.pivot(index="decision_month", columns="method", values="hits")
    gap = wide[other] - wide[RULE]
    st.caption(f"{other} caught more than the spread rule in {int(gap.gt(0).sum())} months, the same in "
               f"{int(gap.eq(0).sum())} and fewer in {int(gap.lt(0).sum())}.")

    st.subheader("Is the difference reliable?")
    st.write("Dots show each model's average monthly lead over the spread rule; lines show the 95% interval. "
             "If a line crosses zero, the difference could be chance.")
    st.markdown(" &nbsp; ".join(f"<span style='color:{color}'>●</span> {name}" for name, color in
                                list(zip(COLORS.domain, COLORS.range))[1:]), unsafe_allow_html=True)
    leads = leads_over_rule(monthly)
    left, right = st.columns(2)
    left.altair_chart(interval_chart(leads, "hits", "Extra widening bonds per month"))
    right.altair_chart(interval_chart(leads, "loss", "Extra price loss caught per month (points)"))
    with st.expander("The same numbers as a table"):
        st.dataframe(pd.DataFrame({
            "Measure": leads["measure"].map({"hits": "Widening bonds", "loss": "Price loss (points)"}),
            "Share reviewed": leads["budget"].map("{}%".format), "Method": leads["method"],
            "Average per month": leads["difference_per_month"], "95% low": leads["block_95_low"],
            "95% high": leads["block_95_high"],
        }), hide_index=True, column_config={name: st.column_config.NumberColumn(format="%.2f")
                                          for name in ("Average per month", "95% low", "95% high")})
    st.caption("Intervals come from resampling blocks of three consecutive months, as in the study.")

    st.subheader("Are bonds on both lists a better pick?")
    st.write(f"**Exploratory.** This compares {other} with the spread rule. Shared bonds tend to rank near the top "
             "of each list anyway, so the fair comparison is with the last two rows: each method's own top picks, "
             "cut to the same number of bonds every month.")
    st.dataframe(overlap_groups(watchlist.loc[watchlist[f"list_{budget}"]], other), hide_index=True, column_config={
        "Bonds": st.column_config.NumberColumn(format="localized"),
        "Precision": st.column_config.NumberColumn(format="%.1f%%", help="Share of the group that widened"),
        "Price loss caught": st.column_config.NumberColumn(format="localized", step=1, help="Points")})
    st.caption("This question came up after the test results were known, so it needs new data to confirm it.")


def show_bond(watchlist, budget):
    bonds = sorted(watchlist["bond_id"].unique())
    bond = st.selectbox("Bond (type a number to search)", bonds, key="bond")
    rows = watchlist.loc[watchlist["bond_id"].eq(bond) & watchlist[f"list_{budget}"]]
    if rows.empty:
        st.info(f"{bond} was on no {budget}% list. Choose a larger share of bonds to review.")
        return
    times = rows.groupby("method")["widened"].agg(["size", "sum"]).reindex(METHODS, fill_value=0)
    for card, name in zip(st.columns(3), METHODS):
        card.metric(name, f"Listed {times.loc[name, 'size']}×", help="Months on this method's list")
        card.caption(f"Widened the month after: {times.loc[name, 'sum']}")

    marks = rows.assign(date=pd.to_datetime(rows["decision_month"]), outcome=outcome_text(rows["widened"]))
    span = pd.to_datetime([watchlist["decision_month"].min(), watchlist["decision_month"].max()])
    st.altair_chart(alt.Chart(marks).mark_point(filled=True, size=110, opacity=1).encode(
        x=alt.X("date:T", title="List built at the end of", axis=alt.Axis(format="%b %Y", labelAngle=0, tickCount=8),
                scale=alt.Scale(domain=[day.isoformat() for day in span])),
        y=alt.Y("method:N", title=None, scale=alt.Scale(domain=METHODS), axis=alt.Axis(labelLimit=200, grid=True)),
        color=alt.Color("outcome:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=OUTCOMES, range=["#DC3C3D", "#8A8A8A"])),
        shape=alt.Shape("outcome:N", title=None, scale=alt.Scale(domain=OUTCOMES, range=["triangle-up", "circle"])),
        tooltip=[alt.Tooltip("date:T", title="List built", format="%B %Y"), alt.Tooltip("method:N", title="Method"),
                 alt.Tooltip("rank:Q", title="Rank"), alt.Tooltip("outcome:N", title="Outcome"),
                 alt.Tooltip("spread_loss_pct:Q", title="Price loss (%)", format=".1f")],
    ).properties(height=200))

    history = (rows.pivot(index=["decision_month", "rating", "widened", "spread_loss_pct"], columns="method",
                          values="rank").reindex(columns=METHODS).reset_index()
               .sort_values("decision_month", ascending=False))
    st.dataframe(color_outcomes(pd.DataFrame({
        "List built": history["decision_month"].map(month_name), "Rating": history["rating"],
        "Outcome": outcome_text(history["widened"]), "Loss (%)": history["spread_loss_pct"],
        **{f"Rank: {label}": ["–" if pd.isna(rank) else f"{rank:.0f}" for rank in history[name]]
           for name, label in zip(METHODS, ("rule", "market inputs", "+ fundamentals"))},
    })), hide_index=True, column_config={"Loss (%)": price_loss_column()})
    st.caption("Only months when the bond was on at least one list are shown; a dash means not on that list. In a missing month it was either "
               "not listed or not in the data, so this is not its full history.")


# --- Page -------------------------------------------------------------------------------------

source, version = data_source()
if source is None:
    st.error("No data file found. Run `python app/prepare_data.py` first (see app/README.md).")
    st.stop()
watchlist = load(source, version)
if "pool_size" not in watchlist:
    st.error("The data file is from an older version of the app. Rebuild it with `python app/prepare_data.py`.")
    st.stop()
monthly = monthly_results(watchlist)

st.title("High-yield watchlist replay")
st.write("Each month, three methods pick the high-yield bonds most worth reviewing. See any month's list as it "
         "stood at that month-end, which spreads widened by 50 bp or more the month after, and how the methods "
         "compare over the whole test period.")
st.caption("Research demo, not investment advice. Covers 2022–2025 months the models were not trained on.")

budget_box, method_box = st.columns(2)
budget = budget_box.selectbox("Share of bonds to review", hy.BUDGETS, index=1, format_func="{}%".format, key="budget")
method = method_box.selectbox("Method", METHODS, index=2, key="method")

overall = monthly.loc[monthly["budget"].eq(budget)].groupby("method")[["hits", "loss"]].sum()
change = overall.loc[MAIN, "loss"] / overall.loc[RULE, "loss"] - 1
st.markdown(f"**Over all {monthly['decision_month'].nunique()} months at {budget}%:** XGBoost with fundamentals caught "
            f"**{int(overall.loc[MAIN, 'hits'])}** widening bonds against **{int(overall.loc[RULE, 'hits'])}** for the "
            f"spread rule, but its lists held **{abs(change):.0%} {'less' if change < 0 else 'more'}** price loss.")

month_tab, all_tab, bond_tab = st.tabs(["One month", "All months", "Bond history"])
with month_tab:
    show_month(watchlist, monthly, budget, method)
with all_tab:
    show_all_months(watchlist, monthly, budget, method)
with bond_tab:
    show_bond(watchlist, budget)

with st.expander("About the method"):
    st.markdown(f"""
- The **spread rule** lists the bonds with the widest current spread. It needs no model.
- **XGBoost** was trained on 2002–2021 data to predict a widening of 50 bp or more in the next month.
  One version sees 15 market inputs, the other adds 6 firm fundamentals.
- XGBoost catches more widening bonds than the rule, but the rule's lists contain more price loss,
  because XGBoost favors shorter bonds. Fundamentals add little.
- Only bonds with a spread in the following month are included, so defaults and bonds that stopped
  trading are missing.
- Full results: [RESULTS.md]({RESULTS_URL}).
""")
