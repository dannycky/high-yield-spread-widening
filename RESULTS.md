# Results

Detailed results for [Which high-yield bonds widen next?](README.md). The main numbers come from [`ml_summary.json`](ml_summary.json) and [`eda_summary.json`](eda_summary.json); later sections name their own summary file. [`run.sh`](run.sh) regenerates all of them.

**Contents:** [How to read the results](#how-to-read-the-results) · [Sample](#1-sample) · [Main results](#2-main-results-models-vs-the-spread-rule) · [Do fundamentals help?](#3-do-firm-fundamentals-help) · [Which inputs matter?](#4-which-inputs-drive-the-ranking) · [April 2025 replay](#5-april-2025-tariff-shock-replay) · [Robustness](#6-robustness) · [Economic value](#7-economic-value) · [Extensions](#8-extensions) · [Possible causes](#9-possible-causes) · [Limitations](#10-limitations) · [Conclusion](#11-conclusion)

## How to read the results

- **Review list.** Each month, every method ranks the same pool of bonds once and keeps the top 5%, 10% or 20% (rounded down; ties broken by CUSIP).
- **Hit.** A bond on the list whose spread widens by ≥ 50 bp by the next month-end.
- **Precision** = hits ÷ list size. **Recall** = hits ÷ all widening events in the pool. Totals pool all 46 test months.
- **Financial lift** = hits of a model with fundamentals − hits of the same model without them, at the same budget. Its 95% interval comes from a moving-block bootstrap that resamples blocks of three consecutive months, for the *average monthly* lift.
- **Time split.** Train on decision months 2002-07 to 2016-11, tune on 2017-01 to 2021-11, then refit on both and test on 2022-01 to 2025-10. A one-month gap between periods keeps each label inside its own period. No parameter was chosen on the test period.

## 1. Sample

| Stage | All periods (bond-months) | Test bond-months | Test events | Test event rate |
|---|---:|---:|---:|---:|
| Labeled HY bonds | 309,640 | 28,996 | 3,420 | 11.8% |
| Matched to a stock | 224,561 | 23,274 | 2,601 | 11.2% |
| **Main sample: ≥ 4 of 6 fundamentals** | **191,560** | **17,124** | **1,932** | **11.3%** |
| Robustness: all 6 fundamentals | 86,114 | 7,314 | 1,039 | 14.2% |

![Sample funnel](figures/02_sample_funnel.png)

Requiring all six fundamentals would keep only 25% of the test universe, against 59% for the main sample, and would tilt it toward riskier bonds (14.2% event rate). The fundamental with the weakest coverage is net debt / market equity (54.5% of the main sample), followed by cash-based operating profitability (75.2%).

![Financial feature coverage](figures/03_financial_coverage.png)

**Widening is clustered in time.** The monthly event rate in the test period ranges from **1.7% to 77.3%**, and a typical month has only about 110 distinct linked stocks. Bond-months are therefore far from independent events, which is why uncertainty is estimated by resampling whole months.

![Monthly event rate and coverage](figures/04_monthly_risk_and_coverage.png)

The 50 bp threshold was fixed before modeling. For reference, the test event rate would be 22.4% at 25 bp, 6.8% at 75 bp and 4.6% at 100 bp.

![Threshold sensitivity](figures/05_threshold_sensitivity.png)

## 2. Main results: models vs the spread rule

Hits over the 46 test months (precision in brackets). All methods compete for the same slots each month.

| Method | 5% (833 slots) | 10% (1,690 slots) | 20% (3,403 slots) |
|---|---:|---:|---:|
| Current-spread rule | 291 (34.9%) | 464 (27.5%) | 737 (21.7%) |
| Logistic regression, market inputs | 303 (36.4%) | 464 (27.5%) | 727 (21.4%) |
| Logistic regression, + fundamentals | 303 (36.4%) | 465 (27.5%) | 741 (21.8%) |
| XGBoost, market inputs | 324 (38.9%) | 518 (30.7%) | 824 (24.2%) |
| **XGBoost, + fundamentals** | **326 (39.1%)** | **525 (31.1%)** | **834 (24.5%)** |

**XGBoost's lead over the spread rule:**

| Budget | Extra hits (market inputs) | Months better / tied / worse | Extra hits (+ fundamentals) | Months better / tied / worse |
|---|---:|---:|---:|---:|
| 5% | +33 | 24 / 10 / 12 | +35 | 23 / 12 / 11 |
| 10% | +54 | 26 / 7 / 13 | +61 | 25 / 10 / 11 |
| 20% | +87 | 23 / 10 / 13 | +97 | 26 / 9 / 11 |

For XGBoost on market inputs, the 95% interval for the average monthly lead is −0.09 to +1.54 hits at 5%, +0.11 to +2.22 at 10% and +0.78 to +3.13 at 20%, so the lead is clear at 10% and 20% but not at 5%.

One crisis month does not drive the lead: excluding May 2022, the month with the highest widening rate, XGBoost (market inputs) still beats the rule by 53 hits at 10%. Logistic regression does not beat the rule: it ties at 10% and trails at 20% with market inputs only.

Average precision over the pooled test sample (a threshold-free ranking score) tells the same story:

| Method | Average precision |
|---|---:|
| Current-spread rule | 0.215 |
| Logistic regression, market / + fundamentals | 0.201 / 0.205 |
| XGBoost, market / + fundamentals | 0.242 / 0.241 |

Validation chose depth-3 trees with 120 rounds for XGBoost and C = 0.1 for logistic regression; each setting is shared by the two input sets so that the fundamentals comparison is not a tuning comparison.

## 3. Do firm fundamentals help?

| Model | Budget | Extra hits | Per month | 95% interval (per month) | Months better / tied / worse |
|---|---|---:|---:|---|---:|
| XGBoost | 5% | +2 | +0.04 | −0.24 to +0.30 | 12 / 19 / 15 |
| XGBoost | 10% | +7 | +0.15 | −0.22 to +0.54 | 14 / 19 / 13 |
| XGBoost | 20% | +10 | +0.22 | −0.17 to +0.63 | 14 / 19 / 13 |
| Logistic regression | 5% | 0 | 0.00 | −0.26 to +0.15 | 10 / 28 / 8 |
| Logistic regression | 10% | +1 | +0.02 | −0.28 to +0.26 | 15 / 17 / 14 |
| Logistic regression | 20% | +14 | +0.30 | +0.09 to +0.59 | 18 / 20 / 8 |

The lift is positive in five of six cases but small, and for XGBoost every interval includes zero. The only interval that excludes zero (logistic regression at 20%) reverses to −12 in the all-six-fundamentals sample (section 6). On the threshold-free measure, adding fundamentals leaves XGBoost's average precision essentially unchanged (0.242 → 0.241).

![Financial lift across budgets](figures/06_financial_lift.png)

Month by month, the 10% lift swings between gains and losses with no persistent pattern:

![Monthly financial lift](figures/07_monthly_lift.png)

## 4. Which inputs drive the ranking?

Section 3 measures what the fundamentals add *together*. To see which individual inputs matter, the main model (XGBoost with all 21 inputs) is examined on the test period in two ways:

- **Hits lost when shuffled.** Each input's values are shuffled across bonds within each month, the bonds are re-ranked, and the loss of hits on the 10% list (525 hits) is counted. This is averaged over 20 shuffles; the range is the 5th–95th percentile.
- **Direction.** XGBoost's per-bond contributions (TreeSHAP) show whether a higher value of the input pushes a bond *up* the review list (more widening risk) or *down*.

![Input importance](figures/09_input_importance.png)

**The model leans mainly on market data:**

| Input | Hits lost at 10% (range) | Higher value → |
|---|---:|---|
| Last month's bond return over matched Treasuries | 106.9 (92.8 to 124.2) | non-linear |
| Yield to maturity | 77.7 (67.7 to 89.1) | more risk |
| Years to maturity | 28.5 (17.0 to 39.4) | less risk |
| *All 15 market inputs shuffled together* | *321.2 (304.0 to 339.2)* | |

**The fundamentals, individually:**

| Fundamental | Hits lost at 10% (range) | Higher value → |
|---|---:|---|
| Net debt / market equity | 6.2 (3.0 to 10.3) | more risk |
| Asset growth | 0.8 (−3.1 to 5.2) | more risk |
| Leverage (liabilities / market equity) | −0.3 (−4.1 to 3.2) | more risk |
| Cash-based operating profitability | −1.8 (−4.1 to 0.0) | more risk |
| Cash / assets | −3.2 (−7.1 to 1.1) | less risk |
| Quarterly return on assets | −3.8 (−5.3 to −2.0) | less risk |
| *All 6 shuffled together* | *8.4 (3.0 to 14.2)* | |

- **Which fundamentals matter.** Only **net debt / market equity** carries consistent weight: shuffling it costs hits in every repeat. None of the other five helps the list consistently. Shuffling **quarterly ROA** slightly *improved* it in every repeat, which suggests the model learned a pattern in it that did not hold in 2022–2025. Shuffling all six together costs about 8 hits, in line with the +7 lift from adding them in section 3.
- **Direction.** Most fundamentals point the way credit intuition predicts: more net debt, leverage and asset growth raise a bond's risk score; more cash and higher ROA lower it. The exception is cash-based operating profitability, which the model links to *higher* risk, against intuition.
- **Market signals.** Among the stock signals, falling 12-month momentum and rising idiosyncratic volatility both raise risk, as expected. Last month's bond return enters non-linearly: its effect on the score does not move in one direction as the return rises.
- **Correlated inputs share credit.** Shuffling one of two similar inputs lets the other stand in for it. That is likely why the current spread (close to yield to maturity) and last month's return over T-bills (close to the return over Treasuries) do not show up as important. Shuffling last month's return over T-bills even improved the list (by 15.5 hits on average), a sign that the model over-relies on it. Low importance here means "replaceable within this model", not "irrelevant".

### Reasons for each bond

The tables above describe the model as a whole. [`04_explanations.ipynb`](04_explanations.ipynb) applies the same TreeSHAP contributions to every bond-month and puts the three inputs that push it furthest up the list into words, for example "yield to maturity high (top 10% this month)". The refitted model is checked first: its scores match the saved ones exactly and give the same 525 hits. Totals are in [`explanations_summary.json`](explanations_summary.json).

On the 10% lists of all 46 months, yield to maturity is among the top three reasons for 58% of bonds, years to maturity for 42% and bond price for 36%. Of the fundamentals, net debt / market equity appears for 6%; each of the others appears for at most 0.8%.

![Reasons on the April 2025 list](figures/11_april_reasons.png)

On the April 2025 list (33 bonds, 22 of which widened), the most common reasons were last month's return over T-bills (21 bonds) and yield to maturity (20). Yield to maturity was a top reason for 64% of the bonds that widened and 55% of those that did not, so a reason explains the score, not the outcome. With 33 bonds, such differences are only indicative.

A reason says what moved the model's score relative to its average prediction. It does not show what caused a spread to widen, and similar inputs can stand in for each other.

## 5. April 2025 tariff shock replay

After the 2 April 2025 tariff announcement, HY spreads gapped wider before a partial reversal. In the panel, 94 of the 338 bonds scored at end-March (27.8%) widened by ≥ 50 bp in April, against 11.3% over the whole test period. This case was chosen during data exploration to illustrate how the lists differ, so it is a narrative example, not an independent test.

**Opening example.** Two Ford Motor Credit bonds share the same linked stock (Ford Motor) and therefore identical fundamentals, yet only one crossed the threshold:

| Bond | March spread | April spread | Change | Widening event? |
|---|---:|---:|---:|---|
| 6.798% due 2028 | 200.22 bp | 253.58 bp | +53.35 bp | Yes |
| 7.122% due 2033 | 258.20 bp | 296.68 bp | +38.48 bp | No |

![Ford Credit pair](figures/01_ford_case.png)

**What each method's end-of-March list caught in April:**

| Method | 5% (16 slots) | 10% (33 slots) | 20% (67 slots) |
|---|---:|---:|---:|
| Current-spread rule | 13 | 17 | 36 |
| Logistic regression, market / + fundamentals | 12 / 12 | 20 / 19 | 37 / 35 |
| XGBoost, market / + fundamentals | 11 / 11 | 22 / 22 | 43 / 43 |

![April 2025 replay](figures/08_april_replay.png)

At 10% and 20%, XGBoost caught more of the April wideners than the rule; at the tightest 5% budget the rule did slightly better (13 vs 11). Adding fundamentals to XGBoost swapped six bonds on the 10% list; four of the bonds it added widened and four of those it dropped had widened too, so the count stayed at 22. The 2028 Ford bond that widened moved up from rank 180 to 128 with fundamentals, still outside the 33-bond list.

## 6. Robustness

Financial lift (extra hits from adding fundamentals) under alternative samples, timing and labels:

| Check | Logit 5% | Logit 10% | Logit 20% | XGBoost 5% | XGBoost 10% | XGBoost 20% |
|---|---:|---:|---:|---:|---:|---:|
| Main sample (reference) | 0 | +1 | +14 | +2 | +7 | +10 |
| All six fundamentals present | −4 | 0 | −12 | −4 | +2 | +9 |
| One bond per linked stock per month | +3 | +1 | +1 | −4 | −4 | +11 |
| Timing sample, same-month fundamentals | −1 | 0 | +3 | 0 | +3 | −14 |
| Timing sample, fundamentals lagged one month | −5 | −5 | +5 | +5 | −10 | −15 |
| Label threshold 25 bp | +10 | −7 | +11 | +13 | +7 | +8 |
| Label threshold 75 bp | −6 | +2 | +10 | +4 | 0 | −1 |
| Label threshold 100 bp | −8 | +9 | +6 | +2 | −1 | +2 |

Excluding the highest-risk month (May 2022) changes the 10% lift to 0 for logistic regression and +8 for XGBoost.

- **Complete sample:** both models are refit on bonds with all six fundamentals. Here the spread rule is hard to beat at 5% (159 hits vs 156 and 152 for XGBoost).
- **One bond per linked stock:** keeps the largest bond of each linked stock per month, checking whether a few issuers with many bonds drive the result.
- **Timing:** compares same-month and one-month-lagged fundamentals on the same bonds. The XGBoost 10% lift drops from +3 to −10 when fundamentals are lagged, but the intervals overlap, so this shows that the lift is fragile rather than why.
- **Label threshold:** refits at 25, 75 and 100 bp with the validation-chosen settings.

No variant produces a lift that is consistently positive across budgets and both models.

## 7. Economic value

A hit counts the same whether the bond loses 1% or 30% of its price. This section reweighs the same lists by the price change that the spread move implies, using `ΔP/P ≈ −duration × Δs + ½ × convexity × Δs²`. Numbers are in [`economic_summary.json`](economic_summary.json), from [`03_economic_value.ipynb`](03_economic_value.ipynb).

**In price terms, XGBoost's lead over the spread rule disappears.** It catches more widening bonds, but its list contains less price loss at every budget.

**Price loss captured:** the spread-driven losses of the hits, summed in percentage points of price (share of all widening losses in the pool, in brackets).

| Method | 5% | 10% | 20% | Loss per hit, 10% (points) | Average duration of the list, 10% (years) |
|---|---:|---:|---:|---:|---:|
| Current-spread rule | 2,665 (28.8%) | 3,674 (39.7%) | 5,015 (54.2%) | 7.9 | 4.9 |
| Logistic regression, market inputs | 2,435 (26.3%) | 2,997 (32.4%) | 3,928 (42.4%) | 6.5 | 2.8 |
| Logistic regression, + fundamentals | 2,425 (26.2%) | 3,026 (32.7%) | 3,995 (43.1%) | 6.5 | 2.7 |
| XGBoost, market inputs | 2,202 (23.8%) | 3,159 (34.1%) | 4,350 (47.0%) | 6.1 | 3.3 |
| XGBoost, + fundamentals | 2,297 (24.8%) | 3,256 (35.2%) | 4,472 (48.3%) | 6.2 | 3.5 |

**XGBoost minus spread rule, points per month (95% block-bootstrap interval):**

| Budget | Market inputs | + fundamentals | Total, + fundamentals vs rule |
|---|---:|---:|---:|
| 5% | −10.1 (−20.5 to −3.5) | −8.0 (−13.4 to −4.0) | −13.8% |
| 10% | −11.2 (−19.5 to −5.3) | −9.1 (−16.4 to −3.8) | −11.4% |
| 20% | −14.5 (−23.3 to −7.7) | −11.8 (−19.0 to −6.2) | −10.8% |

![Economic value](figures/10_economic_value.png)

- **Why more hits can mean less loss.** XGBoost's 10% list is shorter in duration (3.5 years against 4.9), and its hits widened by slightly less (median 121 bp against 134 bp). Each hit therefore costs 6.2 points on average, against 7.9 for the rule. The models were trained to find moves of 50 bp, not large price losses.
- **The spread rule's list also contains more bonds that rebound.** Averaged over *every* bond on the list, including those that tightened, the rule's list gained from spread moves while XGBoost's fared worse, which is what a risk list should do:

| Budget | Average price change, spread rule | Average price change, XGBoost + fundamentals | Difference per month (95% interval) |
|---|---:|---:|---:|
| 5% | +0.40% | −0.32% | −0.73 (−1.23 to −0.21) |
| 10% | +0.33% | −0.10% | −0.47 (−0.75 to −0.18) |
| 20% | +0.34% | +0.10% | −0.25 (−0.45 to −0.08) |

The average over the whole pool is +0.10%.

**Sensitivity at the 10% budget:**

| Check | Loss share, rule | Loss share, XGBoost + fund. | Average change, rule | Average change, XGBoost + fund. |
|---|---:|---:|---:|---:|
| Main measure | 39.7% | 35.2% | +0.33% | −0.10% |
| Duration only | 44.9% | 40.3% | −0.56% | −0.90% |
| Full repricing of the cash flows | 41.6% | 37.3% | +0.13% | −0.29% |
| Without moves above 1,000 bp | 36.0% | 31.5% | +0.65% | +0.20% |
| Weighted by amount outstanding | 36.2% | 36.4% | −0.39% | −0.31% |

The gap in loss captured has the same sign under every pricing method and without the 26 most extreme moves. It closes when bonds are weighted by amount outstanding (36.4% against 36.2%), but that weighting also removes XGBoost's advantage on the average change. Neither result is independent of how bonds are weighted.

**April 2025 replay.** The spread rule's 33-bond list contained 131 points of loss from 17 hits; XGBoost with fundamentals had 126 points from 22 hits (121 with market inputs only).

**Exploratory: bonds on both lists.** Is a bond a better pick when both the spread rule and XGBoost with fundamentals list it? This question came up after the test results were known, so the answer needs new data to confirm it. At the 10% budget:

| Group | Bonds | Widened | Precision | Price loss (points) |
|---|---:|---:|---:|---:|
| On both lists | 817 | 307 | 37.6% | 2,689 |
| Only on XGBoost's list | 873 | 218 | 25.0% | 567 |
| Only on the rule's list | 873 | 157 | 18.0% | 985 |
| *XGBoost's own top picks, same size* | 817 | 335 | 41.0% | 2,367 |
| *The rule's own top picks, same size* | 817 | 301 | 36.8% | 2,781 |

- **Shared bonds widened more often than the rest, but agreement is not a better signal.** Shared bonds tend to rank near the top of each list anyway. Cut to the same number of bonds each month, XGBoost's own top picks found 28 more widening bonds (0.61 per month, interval 0.09 to 1.15).
- **Agreement is a compromise.** The shared bonds contained more price loss than XGBoost's same-size list (+7.0 points per month, 3.7 to 11.0). Against the rule's same-size list, neither hits nor price loss differed clearly.
- The comparison with XGBoost's list points the same way at 5% and 20%, though the gap in hits is not clear at 5%.

**Caveats**

- This is spread-driven price change only. It leaves out Treasury-rate moves, coupon income and transaction costs.
- It covers only bonds with an observed next-month spread, so losses on bonds that stopped trading or defaulted are missing.
- It measures how much loss a list contains, meaning what reviewers could have acted on. It is not the return of a trading strategy.
- The formula is an approximation that breaks down for spread moves of thousands of basis points, which is why full repricing is shown as a check.
- Units were checked by recomputing both measures from coupon, yield and maturity: `duration` is modified duration in years, and the data's `convexity` column is half the standard definition, so it already includes the ½ in the formula.

## 8. Extensions

Two changes to the main model (XGBoost + fundamentals), each tested on the same bonds, months and budgets. Numbers are in [`ranking_summary.json`](ranking_summary.json), from [`05_ranking_and_retraining.ipynb`](05_ranking_and_retraining.ipynb).

- **Ranking model.** `XGBRanker` learns to order the bonds within each month instead of predicting each bond separately. Validation chose the pairwise objective with depth 3 and 240 trees.
- **Monthly retraining.** The classifier is refitted before every test month on all earlier months, with unchanged parameters. The newest label it uses is observed at the month-end when the list is built. A stricter version leaves the one-month gap used in the main study.

**Hits over the 46 test months (precision in brackets):**

| Method | 5% | 10% | 20% |
|---|---:|---:|---:|
| Current-spread rule | 291 (34.9%) | 464 (27.5%) | 737 (21.7%) |
| Original XGBoost, + fundamentals | 326 (39.1%) | 525 (31.1%) | 834 (24.5%) |
| Ranking model | 324 (38.9%) | 546 (32.3%) | 835 (24.5%) |
| Monthly retraining | 333 (40.0%) | 539 (31.9%) | 855 (25.1%) |
| Monthly retraining, one-month gap | 330 (39.6%) | 534 (31.6%) | 862 (25.3%) |

**Extra hits per month against the original XGBoost (95% block-bootstrap interval):**

| Budget | Ranking model | Monthly retraining | Monthly retraining, one-month gap |
|---|---:|---:|---:|
| 5% | −0.04 (−0.46 to +0.57) | +0.15 (0.00 to +0.41) | +0.09 (−0.09 to +0.35) |
| 10% | +0.46 (−0.07 to +1.26) | +0.30 (+0.02 to +0.63) | +0.20 (−0.20 to +0.61) |
| 20% | +0.02 (−0.59 to +0.85) | +0.46 (+0.20 to +0.91) | +0.61 (+0.33 to +1.11) |

![Ranking model and monthly retraining](figures/12_ranker_and_retraining.png)

- **The ranking model is not a reliable improvement.** It found 21 more hits at 10%, but the interval includes zero, and it was level with the original at 5% (−2) and 20% (+1). It also scored slightly below the classifier on validation (0.347 against 0.350 average monthly precision), so validation would not have picked it.
- **Monthly retraining helped a little.** It added 14 hits at 10% and 21 at 20%, with intervals just above zero at 10% and clearly above it at 20%. With the stricter gap, the 20% gain holds (+28) but the 10% gain (+9) is no longer clear.
- **Read both with care.** Several variants and budgets were compared on one 46-month test period, so some intervals could exclude zero by chance. The gains count hits; price loss (section 7) was not tested here.

## 9. Possible causes

These are interpretations, not proven causes. Each one is listed with the evidence for it and what remains uncertain. The supporting checks are in section 7 of [`02_ml.ipynb`](02_ml.ipynb), except where another section is named.

### Why XGBoost beats the spread rule and logistic regression does not

XGBoost and logistic regression see the same 15 market inputs, so the gap between them comes from how each model uses the inputs. The table shows the share of test bonds that widened, after sorting bonds into five equal groups each month:

| Sorted by | Lowest fifth | 2nd | 3rd | 4th | Highest fifth |
|---|---:|---:|---:|---:|---:|
| Current spread | 11.1% | 6.8% | 7.1% | 9.8% | 21.5% |
| Last month's return over matched Treasuries | 11.8% | 7.2% | 8.0% | 10.2% | 17.2% |
| Years to maturity | 14.8% | 12.9% | 11.6% | 9.2% | 8.0% |

1. **Risk does not rise in a straight line.** Widening is most common at both ends of the spread and return rankings. The spread rule can only rank from widest to tightest, and a linear term can only push in one direction, while trees can treat both ends as risky. *Uncertain:* this does not separate curved effects from interactions between inputs. A logistic regression with non-linear terms would.
2. **Strong recent returns tend to reverse.** Bonds with the best return last month widened more often (17.2%) than those in the middle (8.0%). Part of this may be noise in month-end prices: if a thinly traded bond is priced temporarily high, its spread looks too tight and then "widens" when the price normalizes. *Uncertain:* some hits may therefore reflect pricing noise rather than worsening credit. Trade-level data would be needed to tell them apart.
3. **Short bonds cross 50 bp more easily.** The same percentage price fall moves the yield of a short bond more than that of a long one, which fits the higher event rate for short maturities. *Uncertain:* this is partly a feature of the label, not of credit risk. A threshold scaled by duration would test it.

### Why more hits did not mean more price loss

**The label rewards any move of 50 bp or more, however little the bond loses.** The numbers here come from [section 7](#7-economic-value), at the 10% budget.

- **Shorter bonds.** The list averages 3.5 years of duration for XGBoost with fundamentals, against 4.9 for the spread rule. The same short-bond effect that raises the hit count lowers the loss per hit.
- **Slightly smaller moves.** Its hits widened by a median of 121 bp, against 134 bp for the rule.
- **Result.** Each hit costs 6.2 points of price on average, against 7.9.

*Uncertain:* the gap depends on counting every bond equally. Weighted by amount outstanding, the two lists hold about the same share of all widening losses (36.4% against 36.2%). Training on a threshold scaled by duration, or on price loss directly, would test whether the label is the cause.

### Why fundamentals add little

1. **Market data already carries much of the same information.** Fundamentals are informative on their own: the event rate rises from 5.7% in the least leveraged fifth of bonds to 21.0% in the most leveraged. Yet adding all six to the market inputs gains only 7 hits at the 10% budget. More leveraged companies also tend to have higher-yielding bonds (rank correlation 0.43), so the model can already see part of that risk. *Uncertain:* overlap is the most likely reading, but the correlation is moderate, so it may not be the whole story. The reasons in [section 4](#4-which-inputs-drive-the-ranking) point the same way: net debt / market equity is among the top three for only 6% of listed bonds, and no other fundamental passes 1%.
2. **Fundamentals cannot separate bonds of the same company.** They are identical for every bond linked to the same stock, and 88% of test observations have at least one such sibling bond. Among the 677 company-months with several bonds and at least one widening, 79% had mixed outcomes, like the two Ford bonds in section 5. *Uncertain:* this is not the full explanation, because the 10% lift is still not positive (−4) when only one bond per company is ranked.

**Two explanations the evidence does not settle**

- **Missing data** is probably not the main reason. Net debt / market equity is available for only 54.5% of the main sample, but the 10% lift stays small (+2) when all six fundamentals are present.
- **Timing** is inconclusive. Lagging fundamentals by one month moves the 10% lift from +3 to −10, but the two intervals overlap. Less timely data, later data revisions and chance could each explain it.

### Why monthly retraining helped a little

Retraining every month added 14 hits at the 10% budget and 21 at 20% ([section 8](#8-extensions)). Two readings fit:

1. **Relationships shifted after 2021**, so the most recent months carry useful information.
2. **More training data helps**, whatever its date.

*Uncertain:* this study does not separate the two, and the 10% gain is no longer clear when a one-month gap is left before each test month. Comparing the growing training window with one of fixed length would help tell them apart.

## 10. Limitations

- **Observable outcomes only.** Bonds are evaluated only if they have a spread at the next month-end; 2,873 test-period candidate rows (before the final month) lack one. Results may not hold for bonds that stop trading, exit or default.
- **Not a point-in-time dataset.** OpenAP applies publication lags to accounting data, but ratings, bond–stock links and accounts can still be revised after the fact.
- **Linked company, not legal issuer.** Fundamentals describe the listed company linked to each bond, and one company can back many bonds.
- **The test period was seen during data exploration.** It was never used to fit or tune a model, but it is not a fully blind test.
- **Ranking, not trading.** The study measures review-list quality, not trading returns or portfolio performance.
- **A small test window.** 46 months contain only a few stress episodes, so intervals are wide.

## 11. Conclusion

**Machine learning improved the review list, modestly.** With the same number of bonds to review, XGBoost on market inputs found 518 widening events at the 10% budget against 464 for the spread rule, about 12% more. The lead is clear at 10% and 20%, where the 95% intervals exclude zero, but not at 5%. Logistic regression given the same inputs did not beat the rule, which points to the shape of the relationships, rather than the extra data alone, as the source of the gain.

**Finding more events did not mean finding more loss.** At the 10% budget, XGBoost on market inputs caught 54 more widening bonds than the spread rule, but its list contained 14% less spread-driven price loss (11% less with fundamentals). It favored shorter bonds, which lose less when spreads widen. The model is therefore the better list for a team that wants to find spread events, not for one that wants to find the largest price losses. The gap nearly closes when bonds are weighted by amount outstanding (4% less with market inputs, level with fundamentals).

The average over every listed bond tells the other side: spread moves cost XGBoost's list with fundamentals 0.10% of price, while the rule's list gained 0.33%, because it also held more bonds that rebounded. That advantage disappears with size weighting too.

**Firm fundamentals did not reliably add to the market inputs.** They gained 7 hits at the 10% budget, with an interval that includes zero, and the sign changed across the robustness checks. This does not mean fundamentals are irrelevant to credit risk. It means that, over one month and alongside market data, these six added little that could be measured.

**The list is a screening aid, not a forecast to act on alone.** About 69% of the bonds on XGBoost's 10% list did not widen by 50 bp, and the list missed about 73% of those that did. It can help decide what to review first, but it does not replace the review.

**Next steps.** Four tests would address the main open questions:

1. Scale the widening threshold by duration, or train on price loss directly, to check that the model is finding credit risk and not just short bonds. Section 7 shows why this matters: the current label favors short bonds that lose little.
2. Add non-linear terms to the logistic regression, to see how much of XGBoost's lead comes from curved effects and how much from interactions.
3. Compare a fixed-length training window with the growing one, to see whether monthly retraining helps because the data is recent or because there is more of it.
4. Repeat the comparison on months after October 2025, which played no part in this study.
