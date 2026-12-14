> **Historical report — V0 to interim V1 only.** This report predates the final corrected V2 run and must not be used as the current project metrics. The final V2 dataset contains 2,086 rows, with 1,655 Direction_1d and 1,637 Trend_Up walk-forward test dates. See `final_corrected_results_2026-11-28.md` and `v2_*.csv` for canonical results. The original side-by-side CSVs have been retained with `_v1_interim` suffixes.

# Price validation and RSI: original versus corrected results (26 Nov 2026)

Research only, not investment advice. Nothing below replaces the results reported in the README; both sets of numbers are kept side by side until you decide.

## 1. Verdict

* **The classifier and regression results do not change in any way that matters.** Walk-forward accuracy moves by at most 0.8 points for the real models (largest moves are on the shuffled and always-UP baselines, 1.6 and 1.5 points), every move is below one third of the half-width of its own confidence interval, the model chosen by nested selection is the same in all 14 target-years, and all 22 paired comparisons keep their significance (one near-zero difference changes sign, see section 4).
* **The backtest numbers change, mostly because of lost coverage, not because of the corrected prices.** About 50 sessions in March - June 2025 have no features (and so no signal) after one placeholder candle is removed. Strategies are in cash on those sessions, and that period was a strong rebound, so "always UP" drops from +99.9 % to +74.6 % (Direction_1d) and strategy B for the calibrated rule from +47.7 % to +42.2 %. Replaying the **original** predictions on the corrected calendar (same dates, same cash sessions) gives +41.8 %: the data correction itself accounts for +0.4 points, the lost coverage for -6.0.
* **RSI: zero RELIANCE.NS rows change** under the new both-averages-zero rule (old and new function compared on all 2,196 sessions).
* **The raw price files were not touched.** The comparison ran on a snapshot of the prices through 23 Nov 2026 (SHA-256 of `RELIANCE.NS.csv` identical in both arms: `015a6afc…fc560`). Your own `data/raw/prices` files were refreshed after that snapshot (they now end on 25 Nov 2026 and carry slightly different dividend-adjusted values); I validated them with the new rules and they give the same two exclusions and nothing else. Your file's SHA-256 (`369f9ee8…738bfd`) was the same before and after this work.

## 2. The two placeholder candles (verified, not assumed)

| Date | Yahoo row | Finding | Treatment |
|---|---|---|---|
| 2025-03-18 | Open = High = Low = Close = 1,228.24 (the 17 Mar close), Volume 0 | NSE **traded normally** that day: Nifty 50 closed at 22,834.30 (+1.5 %), 46 of 50 Nifty stocks rose. The Yahoo row is a vendor placeholder, not a real flat day | invalid session: kept in the calendar as an **empty session** (no prices, never forward-filled) |
| 2026-01-15 | Open = High = Low = Close = 1,452.09 (the 14 Jan close), Volume 0 | **NSE trading holiday** (municipal elections; NSE circular of 12 Jan 2026, trading resumed 16 Jan). `^NSEI` has no row that day | **removed from the calendar** (not a trading session) |

Both are listed with their evidence in `configs/config.yaml` (`data_quality.verified_sessions`) and in `reports/data_quality_log_2026-11-26.csv`. No other row of the three price files fails a rule or looks like a placeholder (no other flat zero-volume candle exists), so the two verified dates are the only exclusions.

## 3. What changed in the data

| | Original | Corrected |
|---|---|---|
| Dataset rows | 2,136 | 2,085 (-51) |
| Rows with a `Direction_1d` label | 2,135 | 2,083 (-52) |
| Rows with a `Trend_Up` label | 2,126 | 2,065 (-61) |
| Walk-forward test days, `Direction_1d` | 1,706 | 1,654 |
| Walk-forward test days, `Trend_Up` | 1,697 | 1,636 |
| Backtest days | 1,706 | 1,704 |

* The 51 dataset rows lost are 2025-03-18 ... 2025-06-02 (50 rows: the session itself, the day after, and every row whose 50-day moving-average window contains the empty session) plus 2026-01-15. Close was 1,228 on 17 Mar and 1,402 on 2 Jun (+14 %), with a low of 1,156 in between, so the lost stretch includes the April 2025 sell-off and rebound.
* 10 earlier rows (3 - 17 Mar 2025) lose their `Trend_Up` label because their 10-session look-ahead needs the empty session. That is the 10-trading-session horizon being kept (Trend_Up still means 10 real sessions ahead).
* **On the 2,085 dates both datasets share, no label differs** (0 of 2,083 and 0 of 2,065). Features differ only after the first removal: 365 of 2,085 rows differ by more than 1e-9 in at least one feature, all from 2025-06-03 on. The 15 Jan 2026 removal shifts 5/10/20-session windows by one session for about 20 rows (largest changes: a few sentiment and Brent features for 1 - 6 rows); the exponentially smoothed indicators (RSI, MACD, ATR) carry a small tail, RSI by at most 0.50 points.
* News: the 2 headlines assigned to 15 Jan 2026 moved to 16 Jan; no other headline changed its trading date.

## 4. Walk-forward results (same code, same folds, same seeds)

Accuracy with the 95 % block-bootstrap interval of the original run. "Common" = both arms restricted to the same test dates.

**Trend_Up** (test days 1,697 -> 1,636)

| Model | Accuracy original | Accuracy corrected | Change | Original CI | AUC original -> corrected | Accuracy on common dates, original -> corrected |
|---|---|---|---|---|---|---|
| calibrated_rule (= nested selection) | 83.4 % | 83.8 % | +0.4 | 80.7 - 86.9 | 0.924 -> 0.929 | 83.7 -> 83.8 |
| simple_rule (no learning) | 84.1 % | 84.4 % | +0.3 | 81.3 - 87.5 | 0.841 -> 0.844 | 84.4 -> 84.4 |
| logistic | 81.9 % | 82.2 % | +0.3 | 79.0 - 85.3 | 0.905 -> 0.908 | 82.1 -> 82.2 |
| random_forest | 82.7 % | 82.9 % | +0.2 | 79.9 - 86.1 | 0.906 -> 0.909 | 82.9 -> 82.9 |
| bagging | 81.1 % | 81.3 % | +0.2 | 78.1 - 84.4 | 0.889 -> 0.894 | 81.3 -> 81.3 |
| lightgbm | 80.0 % | 79.9 % | -0.1 | 77.0 - 83.7 | 0.879 -> 0.884 | 80.1 -> 79.9 |
| adaboost | 77.6 % | 77.6 % | 0.0 | 74.2 - 81.4 | 0.861 -> 0.864 | 77.7 -> 77.6 |
| always UP (baseline) | 50.3 % | 48.8 % | -1.5 | 44.3 - 56.9 | 0.5 | 48.8 -> 48.8 |

**Direction_1d** (test days 1,706 -> 1,654)

| Model | Accuracy original | Accuracy corrected | Change | Original CI | AUC original -> corrected |
|---|---|---|---|---|---|
| logistic (= nested selection) | 51.7 % | 51.75 % | +0.05 | 49.4 - 54.0 | 0.516 -> 0.518 |
| random_forest | 51.8 % | 51.9 % | +0.2 | 49.5 - 54.0 | 0.514 -> 0.515 |
| bagging | 52.1 % | 51.3 % | -0.8 | 49.7 - 54.4 | 0.512 -> 0.503 |
| lightgbm | 51.1 % | 51.0 % | -0.1 | 48.8 - 53.4 | 0.516 -> 0.516 |
| adaboost | 48.7 % | 49.0 % | +0.3 | 46.4 - 51.0 | 0.500 -> 0.502 |
| always UP (baseline) | 51.5 % | 51.4 % | -0.1 | 49.2 - 53.9 | 0.5 |

* Largest change of any real model: bagging on Direction_1d (-0.8 points, 0.33 of its CI half-width). Direction_1d is still a coin flip: no model beats "always UP" in either arm (paired differences between -2.5 and +0.5 points, every interval contains zero).
* **Nested selection**: identical choice in all 14 target-years (Direction_1d: logistic, except bagging in 2024; Trend_Up: calibrated_rule every year). Nested accuracy 51.70 % -> 51.75 % (Direction_1d), 83.44 % -> 83.80 % (Trend_Up).
* **Paired comparisons**: all 22 keep their significance (14 intervals exclude zero in both arms, 8 contain it in both) and 21 keep their sign; the one that flips is Direction_1d bagging against always UP (+0.5 -> -0.2 points, interval contains zero both times). Examples (corrected): calibrated_rule minus simple_rule -0.55 points [-1.71, +0.49] (was -0.65 [-1.77, +0.41]); calibrated_rule minus always UP +35.0 points [28.3, 41.9] (was +33.2).
* **Non-overlap robustness** (10 offsets of every 10th day): calibrated_rule 83.4 % -> 83.8 %, offsets 80.0 - 85.3 % -> 82.2 - 85.3 %; same ordering of models.
* **Shuffled-label control** stays at chance in both arms (Direction_1d 49.1 % -> 48.7 %, Trend_Up 48.6 % -> 46.9 %, intervals contain 50 %).
* Prediction stability on the shared dates: for the real Direction_1d models the mean absolute change in P(up) is 0.0007 (logistic) to 0.0077 (lightgbm); the class flips on 2 of 1,636 days for the calibrated rule and 6 of 1,654 for logistic.

## 5. Return regression

Same conclusion in both arms: no model beats the "predict zero" baseline. `rmse_vs_zero` is at or above 1.00 for the three models, out-of-sample R² is negative for all of them (1-day: -0.011 -> -0.011 ridge, -0.005 -> -0.006 random forest, -0.015 -> -0.016 lightgbm; 10-day: -0.097 -> -0.105 ridge, -0.076 -> -0.079 random forest, -0.120 -> -0.130 lightgbm). Full table: `regression_side_by_side_v1_interim.csv`.

## 6. Backtest: data effect versus coverage effect

The corrected dataset has no row, so no prediction, for about 50 sessions (2025-03-18 ... 2025-06-02) and for 2026-01-15. A session without a prediction is treated as **no signal** (cash for A, no new cohort for B), and buy-and-hold is unchanged (+100.2 % after costs over the Direction_1d span, +96.3 % over the Trend_Up span, in both arms). To separate the two causes, the **original** predictions were also replayed on the corrected calendar, with the signals for the lost dates removed ("same dates"). Total return after costs, 2020 - 2026:

| Target / model / strategy | Original, all dates | Original, same dates | Corrected | Coverage effect | Data effect |
|---|---|---|---|---|---|
| Trend_Up calibrated_rule, B netted (the realistic line) | +47.7 % | +41.8 % | +42.2 % | -6.0 | +0.4 |
| Trend_Up calibrated_rule, B each-trade | +17.4 % | +14.1 % | +14.5 % | -3.3 | +0.4 |
| Trend_Up calibrated_rule, A2 daily | +12.7 % | +12.4 % | +15.5 % | -0.4 | +3.1 |
| Trend_Up simple_rule, B netted | +45.9 % | +40.0 % | +40.0 % | -5.9 | 0.0 |
| Trend_Up simple_rule, A2 daily | +18.8 % | +18.4 % | +18.4 % | -0.4 | 0.0 |
| Trend_Up logistic, B netted | +48.4 % | +42.4 % | +42.6 % | -6.0 | +0.2 |
| Trend_Up always UP, B netted | +93.6 % | +63.8 % | +63.8 % | -29.8 | 0.0 |
| Direction_1d logistic, A1 daily | -9.1 % | -10.9 % | -10.6 % | -1.8 | +0.3 |
| Direction_1d random_forest, A1 daily | -10.4 % | -7.6 % | +0.3 % | +2.8 | +7.9 |
| Direction_1d always UP, A1 daily | +99.9 % | +74.6 % | +74.6 % | -25.2 | 0.0 |

* The two rule models, which have no fitted parameters, show a data effect of 0.0 to +0.4 points: the corrected prices do not matter for them. The fitted models (random forest, adaboost, bagging, lightgbm) show data effects of -6.5 to +7.9 points per strategy in both directions: that is ordinary model-to-model variation when the training set and the features change slightly, not an improvement or a deterioration.
* Every conclusion of the backtest section holds: after costs no classifier beats buy-and-hold in any arm; the best daily lines remain the simple rule and the calibrated rule; strategy B still beats strategy A for the Trend_Up models and still loses to buy-and-hold.
* Because "always UP" has the same coverage hole, its large drop is the clearest picture of the coverage effect: the strategies are simply not invested during a +14 % rebound. This is a property of dropping a session that needs its windows, not of the rule being tested. See section 8.

## 7. RSI

* New rule: both smoothed averages exactly 0 -> 50; gains only -> 100; losses only -> 0; otherwise `100 - 100 / (1 + gain / loss)`. Wilder smoothing (alpha = 1/14, `min_periods = 14`) is unchanged.
* **Old versus new function on the 2,196 RELIANCE.NS sessions: 0 rows differ.** No row has RSI exactly 100, 50 or 0, so the rule never fired.
* Before 2025-03-18 the feature values of the two arms are identical (max difference 0.0). After that date RSI differs (max 0.50 points) only because the calendar changed: the empty session removes two daily changes and the holiday row removal removes one decay step. This is the calendar effect and not the RSI rule.
* Eleven automated tests cover the cases: only gains, only losses, a series that never moved, a flat stretch after movement (value held), safe division, equality with the previous implementation everywhere else, and the smoothing.

## 8. What this changes and does not change

* Nothing in the model-selection logic, the folds, the purge, the scalers or the backtest costs was modified. The data loader, the RSI rule and the places that counted rows instead of sessions were.
* **A consequence you should know about**: strict rolling windows mean one bad candle in the middle of the history costs about 50 dataset rows. On the real data that is Mar - Jun 2025. If a similar row appeared in the last 50 sessions, the live prediction would be blocked until the window clears (the page and `predict_next_day` now say so). A tolerant window (for example, SMA50 computed from 49 valid sessions of the 50) would keep most of those rows; it was not implemented because it changes the features (a decision for you; I can propose it with pros and cons).
* Not changed on purpose: `src/build_features.py` still aligns the Nifty and Brent closes onto the Reliance calendar with `ffill(limit=3)` and `ffill(limit=5)`. That is a different series being aligned (Brent does not trade on Indian holidays), not a Reliance candle being repaired, and it is bounded.
* A backtest hold of "10 sessions" now means 10 sessions that have prices; across the one empty session it is one real session longer. A return across that step is a ratio of two real closes.

## 9. How to reproduce

```
python -m src.sentiment_scorer     # re-assigns headlines to the corrected calendar (no FinBERT if no new headlines)
python -m src.build_features       # writes data/processed/reliance_data_quality_log.csv
python -m src.train_model
python -m src.backtest
python -m src.regression
```

The scratch runs behind this report used the same data, code and seeds in both arms (original code with the original calendar, corrected code with the corrected calendar). Files: `walkforward_comparison_v1_interim.csv` (every model, with the common-date columns), `metrics_side_by_side_v1_interim.csv`, `backtest_three_way_v1_interim.csv`, `regression_side_by_side_v1_interim.csv`, `data_quality_log_2026-11-26.csv`.

## 10. Live-prediction validation: incomplete candle, then recovery (26 Nov 2026, 01:23 IST)

Both tests are end to end: raw price file -> `sentiment_scorer` -> `build_features` -> `predict_next_day` (with logging on) -> the data the web page reads (`api_data.build_summary`), on a scratch copy of the project (models trained on the corrected data, forward log with the real 23 Nov entry). The scratch `src/`, `configs/`, `frontend/`, `app/` and `tests/` are byte-identical to the files delivered to D:. The raw price file was changed only inside the scratch copy. Evidence: `reports/validation_evidence_2026-11-26/` (console transcripts of each step and `results.json`).

A first run used a scratch copy that still held the previous `predict_next_day.py`: the incomplete candle was rejected but **no warning appeared**, which reproduces the gap that was fixed. The results below are from the corrected copy.

**Baseline** (prices end 23 Nov, 2,196 rows): signal for 25 Nov from the close of 23 Nov, no warning; Direction_1d NOT SURE 54.1 %, Trend_Up UP 89.8 %; dataset 2,085 rows ending 23 Nov; forward log 2 rows.

### Test 1: the newest candle (25 Nov) arrives incomplete

| Check | Expected | Observed | Result |
|---|---|---|---|
| Row rejected, not repaired | 25 Nov removed from the end of the series, nothing forward-filled | `removed (start or end of the series, nothing is compressed)`, reason `missing Open/High/Low/Close value`; dataset still 2,085 rows ending 23 Nov and **identical to the baseline dataset** | pass |
| Signal | made from the last complete close, 23 Nov | as of 2026-11-23, close 1,351.00, Direction_1d NOT SURE 54.1 %, Trend_Up UP 89.8 % (unchanged from baseline) | pass |
| Warning in the console | names the rejected date, the reason and the date of the signal | `WARNING: the newest price row(s) (2026-11-25) were rejected as incomplete or invalid (missing Open/High/Low/Close value) and are not used: this signal is for the last complete close, 2026-11-23. Run python -m src.fetch_prices again once the exchange's final candle is available.` | pass |
| Warning in `reliance_latest_prediction.json` and on the web page | the same text | `api_data.build_summary()["latest"]["warning"]` equals the JSON warning (the page and the Streamlit dashboard show this field) | pass |
| Forward-test log | nothing added | Direction_1d and Trend_Up both `not logged: <the warning>`; log stays at 2 rows | pass |
| Data-quality log | lists the rejected row | the 2 verified dates plus `2026-11-25 removed (start or end of the series, nothing is compressed)` | pass |
| Second variant (25 Nov Close missing, other prices present) | same behaviour | same warning, same signal, 0 rows logged | pass |

### Test 2: recovery, the complete candle replaces it

The complete 25 Nov candle is the real Yahoo row from your refreshed price file: Open 1,359.80, High 1,394.20, Low 1,357.00, Close 1,373.90, Volume 18,776,265. It is written over the incomplete row (as a re-run of `fetch_prices` does), and the pipeline is run again.

| Check | Expected | Observed | Result |
|---|---|---|---|
| Candle accepted unchanged | 25 Nov kept, prices equal the raw file | the live row's Close equals 1,373.900024 exactly; raw file row = the candle above | pass |
| Dataset | one new row, nothing else changes | 2,086 rows ending 25 Nov; the only new row is 2026-11-25; the 2,085 shared rows differ by at most **0.0** from the Test 1 dataset; no 24 Nov row (no trading session that day) | pass |
| Live row complete | every feature present | every feature column is finite on the 25 Nov row | pass |
| Warning cleared | no warning anywhere | no `warning` in the console, in the JSON, or on the web page data (`page_warning` = None) | pass |
| Signal moves forward | as of 25 Nov, for 26 Nov | as of 2026-11-25, close 1,373.90, signal for 2026-11-26: Direction_1d NOT SURE 53.6 %, Trend_Up UP 91.3 % | pass |
| Web page price data | last close 25 Nov, previous close = 23 Nov | last 1,373.90 (25 Nov), previous 1,351.00 (23 Nov) | pass |
| Forward-test log | the new signal is logged | 2 rows added: as of 2026-11-25, next trading day 2026-11-26, logged 2026-11-26 01:24 IST (before the open); the 23 Nov entries are untouched | pass |
| Data-quality log | the rejection is gone | only the 2 verified dates remain | pass |

Conclusion: an incomplete newest candle is rejected visibly and never reaches the forward-test log; once the complete candle arrives the pipeline recovers on its own with no leftover state (no stale warning, no extra rows, earlier rows unchanged). The scratch forward log and the scratch prediction file were used for these tests; your own `logs/` and `data/processed/` on D: were not touched.
