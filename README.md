# Which high-yield bonds widen next?

A portfolio team can only review part of its high-yield (HY) book each month. This project asks whether machine learning can build a better monthly review list than a simple rule, and whether adding the issuing firm's fundamentals helps find the bonds whose spread is about to widen sharply.

![Widening events caught by each method at three review budgets](figures/00_headline.png)

At the 10% budget, XGBoost with fundamentals caught 525 widening events on the 2022–2025 test months, against 464 for the spread rule (+13%). Its list contained 11% less spread-driven price loss, though, because it favors shorter bonds.

Detailed results, figures and discussion: **[RESULTS.md](RESULTS.md)**.

## Background

**The simple rule.** The obvious way to rank bonds for review is by their current spread: the widest bonds are the riskiest, so look at them first. It needs no model, which makes it a hard baseline to beat. But a wide spread already prices in known risk; it does not necessarily mean the spread will widen *further*.

**Where machine learning can help.** Next-month widening plausibly depends on combinations of signals rather than on spread alone: a low-rated bond with long duration behaves differently in a sell-off from a short, high-coupon one; a falling share price or rising equity volatility can show stress before the bond market reprices. A model that learns these interactions from history could rank bonds better than spread alone. This project compares the spread rule against two models:

- **L2 logistic regression** — a linear benchmark.
- **Shallow gradient-boosted trees (XGBoost, depth 3)** — able to capture non-linear effects and interactions.

Each model is trained twice: on **15 market inputs** (rating, bond terms, price, yield, spread, recent bond returns, and the linked stock's 12-month momentum and idiosyncratic volatility), and on those plus **6 firm fundamentals**. The fundamentals cover the classic credit channels:

| Fundamental | Credit intuition |
|---|---|
| Cash / assets | Liquidity buffer against refinancing stress |
| Quarterly return on assets | Profitability that services debt |
| Leverage (liabilities / market equity) | Debt burden relative to the equity cushion |
| Net debt / market equity | Leverage after netting out cash |
| Cash-based operating profitability | Earnings quality, less exposed to accruals |
| Asset growth | Aggressive expansion, often debt-financed |

The study measures whether these six fundamentals *together* improve the review list, then looks inside the best model to see which inputs it actually relies on. In that model, balance-sheet stress points the expected way: higher net debt and leverage push a bond up the review list, while more cash and higher ROA push it down. But the model leans on fundamentals far less than on market data, and only net debt / market equity carries consistent weight.

**Setup in brief.** Each month-end from 2002 to 2025, every US-traded HY bond linked to a listed stock, with at least four of the six fundamentals available, is scored. A bond is a "widening event" if its spread to Treasuries rises by **50 bp or more** by the next month-end. Each method picks the top **5%, 10% or 20%** of bonds as that month's review list, and is judged by how many widening events it catches. A second test weighs the same lists by price loss. Models are tuned on 2017–2021 and tested out of time on **2022-01 to 2025-10** (46 months, 17,124 bond-months, 1,932 widening events).

## Key findings

1. **Gradient-boosted trees beat the spread rule at every review budget.** At the 10% budget, XGBoost on market inputs caught **518** widening events against **464** for the current-spread rule (+54; precision 30.7% vs 27.5%). It also led at 5% (+33) and 20% (+87), although the 5% lead is within the margin of error. The linear model did not: logistic regression matched the rule at 10% (464) and fell behind at 20%.
2. **Firm fundamentals added little, and the gain is not reliable.** Adding the six fundamentals lifted XGBoost to **525** hits at 10% (+7), but the 95% interval for the average monthly gain (−0.22 to +0.54 hits) includes zero, and the gain turned negative in several robustness checks, e.g. **−10** when the fundamentals are lagged one extra month. Inside the model, last month's bond return and yield to maturity dominate the ranking; of the fundamentals, only net debt / market equity matters consistently (about 6 of 525 hits).
3. **In the April 2025 tariff shock, the models' lists held up better.** Ranking 338 bonds on end-of-March data, the 10% list (33 bonds) from either XGBoost model caught **22** of the bonds that widened in April, against **17** for the spread rule. Adding fundamentals swapped six bonds on the list without changing the number caught.
4. **More hits did not mean more money caught.** At the 10% budget, the list from XGBoost with fundamentals contained **11% less** spread-driven price loss than the spread rule's list, despite catching more widening bonds, because it favors shorter bonds and its average hit costs less. Averaged over the whole list, though, its bonds did worse than the rule's. Both results depend on weighting every bond equally. An exploratory check found that bonds on both lists are a compromise, not a stronger signal: they widened **37.6%** of the time, against **41.0%** for XGBoost's own top picks cut to the same number ([details](RESULTS.md#7-economic-value)).
5. **Retraining helped a little; a ranking model did not help reliably.** Refitting XGBoost every month raised hits at 10% from 525 to **539**, but that gain is no longer clear when a one-month gap is left before each test month. A model trained to rank bonds reached 546, but its interval includes zero and it was no better at 5% or 20% ([details](RESULTS.md#8-extensions)).

## Using this repository

### Prerequisites

- **Python 3.12.** The exact package versions are pinned in [requirements.txt](requirements.txt); with them the results reproduce exactly.
- **macOS only:** XGBoost needs the OpenMP runtime: `brew install libomp`.
- **The two public datasets below.** They are not included in this repository; you download them and rebuild the analysis panel locally.

### Getting the data

| Dataset | Where | What it provides |
|---|---|---|
| Corporate bond returns (Dick-Nielsen, Feldhütter, Pedersen & Stolborg) | [bond_returns.zip](https://www.feldhutter.com/bond_returns.zip) · [data notes](https://www.feldhutter.com/Factors_errors_pricing%20models.zip) | Monthly bond panel built from FINRA TRACE trades: spreads, ratings, bond terms, and each bond's link to its issuer's stock (`permno`) |
| Open Source Asset Pricing signals (Chen & Zimmermann), release 2026.10 | [Hugging Face: OpenSourceAP/CrossSection](https://huggingface.co/datasets/OpenSourceAP/CrossSection/tree/Data-Release-2026.10) · [signal dictionary](https://huggingface.co/datasets/OpenSourceAP/CrossSection/blob/Data-Release-2026.10/SignalDoc.csv) | Stock-month signals; this project uses `Cash`, `roaq`, `Leverage`, `NetDebtPrice`, `CBOperProf`, `AssetGrowth`, `Mom12m`, `IdioVol3F` |

1. Download and unzip the bond file, and download the predictors parquet file from the OpenAP 2026.10 release.
2. Create the environment:
   ```bash
   python3.12 -m venv .venv
   ```
   ```bash
   .venv/bin/pip install -r requirements.txt
   ```
3. Build the matched panel. This filters to HY bonds, joins each bond-month to its linked firm's signals for the same month, computes the label, and writes `matched_panel.parquet` and `match_audit.json`:
   ```bash
   .venv/bin/python match_panel.py <path/to/bond_returns.csv> <path/to/predictors.parquet> .
   ```
4. Point the ML notebook at the predictors file (it extracts the one-month-lagged fundamentals for a robustness check):
   ```bash
   export OPENAP_PREDICTORS_PARQUET=<path/to/predictors.parquet>
   ```
5. Run everything:
   ```bash
   ./run.sh
   ```
   This runs every notebook in order and regenerates the JSON summaries, `ml_test_rankings.parquet`, `bond_reasons.parquet` and every figure in `figures/`. It warns if your panel differs from the one behind the published results (for example, if the bond file has since been updated).

### Replay app

[app/](app) holds a small Streamlit app that replays any test month (each method's list, the main reasons for each bond, and which spreads widened the month after), compares the methods over all 46 months, and traces single bonds. Bonds appear under neutral IDs instead of CUSIPs. The app estimates price loss by full repricing, so it shows a gap of 10% where the duration formula used above gives 11%. [app/README.md](app/README.md) explains how to run it locally.

### Repository contents

| File | Purpose |
|---|---|
| [match_panel.py](match_panel.py) | Builds the bond–firm panel and label from the raw data (DuckDB) |
| [01_eda.ipynb](01_eda.ipynb) | Data checks, sample construction, feature coverage, event rates over time |
| [02_ml.ipynb](02_ml.ipynb) | Model tuning, out-of-time test, April 2025 replay, robustness checks, input importance |
| [make_headline_figure.py](make_headline_figure.py) | Draws the chart at the top of this page from `ml_summary.json` |
| [03_economic_value.ipynb](03_economic_value.ipynb) | Weighs each list by spread-driven price loss instead of counting hits; exploratory check of bonds on both lists |
| [04_explanations.ipynb](04_explanations.ipynb) | Gives each listed bond its three main reasons in plain English |
| [05_ranking_and_retraining.ipynb](05_ranking_and_retraining.ipynb) | Tests a ranking model and monthly retraining |
| [hy_eval.py](hy_eval.py) | Shared helpers: ranking, shortlists, bootstrap, price changes, reasons |
| [run.sh](run.sh) | Recreates the environment and reruns everything in order |
| `eda_summary.json`, `ml_summary.json`, `economic_summary.json`, `explanations_summary.json`, `ranking_summary.json`, `match_audit.json` | Machine-readable results |
| [app/](app) | Watchlist replay app and its data preparation script |
| [tests/](tests) | Tests of the shared helpers (`requirements-dev.txt`) and the app (`app/requirements-dev.txt`); they need no data |
| [figures/](figures) | All charts used on this page and in [RESULTS.md](RESULTS.md) |

Files with bond- or firm-level source data are not included: `matched_panel.parquet`, `openap_prior_month.parquet`, `ml_test_rankings.parquet`, `bond_reasons.parquet` and the app's data in `app/data/`. The steps above recreate the first four, and `app/prepare_data.py` builds the last.

For `ml_test_rankings.parquet`, each model is refit on the training and validation periods, scores every bond in the 46 test months, and ranks them within each month (ties broken by CUSIP). The current-spread rule uses the spread itself as its score. The five methods are stacked into one table of 85,620 rows (17,124 bond-months × 5).
