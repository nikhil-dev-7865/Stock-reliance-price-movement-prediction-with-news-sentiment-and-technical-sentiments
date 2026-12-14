# Scaling audit: clipping, exact 0/1 values and four scalers (26 Nov 2026)

Research only, not investment advice. Test-only experiment: the production scaler, `models/`, the live prediction pipeline and `src/` were not modified (check at the end of section 9).

## 1. Question and short answer

**Question.** Test values in the normalized CSV look binary (many exact 0 and 1). Reviewer's reading: deliberate Min-Max clipping plus naturally sparse sentiment features. Does clipping need to be improved, and should the models use another scaler?

**Short answer.**
1. The reviewer's reading is correct (section 3). In the view-only CSV, 5.40 % of test cells are exactly 0 or 1: 3.56 points are clipping, 1.84 points are the sparse feature `sent_5d_new_energy` sitting at its training minimum.
2. Four scalers give the same model quality on the corrected dataset (sections 4 and 5). No variant is better than the current one on accuracy, ROC-AUC, Brier score or log loss; no accuracy difference is statistically distinguishable from zero.
3. Where a difference IS statistically distinguishable (4 of 39 model comparisons, on both Brier score and log loss), the alternative is WORSE than the current setting. Accuracy never differs significantly.
4. **Recommendation: keep Min-Max fitted on the training rows of each fold, clipped to [0, 1] (variant A).** No change to the production scaler or live prediction. The normalized CSV stays a view-only export; its 0/1 runs are explained, not an error.

## 2. Method

- **Data.** The corrected final dataset (2,086 rows, 2018-04-02 to 2026-11-25, 40 features; the two verified placeholder candles handled as in `claude/ohlc_validation_and_rsi_fix_2026-11-26.md`). The dataset is the one rebuilt by `python -m src.build_features` on your PC; scalers are then re-fitted inside every fold. 1,655 Direction_1d and 1,637 Trend_Up test days.
- **Variants.** A: Min-Max on the fold's training rows, clipped to [0, 1] (production). B: Min-Max with a 25 % margin on each side of the training range, clipped to [0, 1]. C: Min-Max, no clipping. D: sigmoid of the z-score (training mean and standard deviation; never exactly 0 or 1).
- **Identical for all variants.** Same chronological walk-forward folds (`make_folds`, test years 2020-2026, `purge_days` 10, `min_train_rows` 250), same models and seeds (logistic, random forest, AdaBoost, bagging, LightGBM, calibrated rule for Trend_Up), the project's own `walk_forward` and `nested_selection`. The scaler is fitted ONLY on the training rows of each fold; test rows are transformed with it. The two targets are fitted and evaluated separately.
- **Metrics.** Accuracy, ROC-AUC, Brier score, log loss (hard 0/1 baselines have no log loss). Differences to variant A on the same days use the project's paired moving-block bootstrap (block 1 day for Direction_1d, 10 days for Trend_Up, 5,000 replications, 95 %). ROC-AUC differences are shown without an interval.
- **Backtest.** The project's own `simulate`, `simulate_cohorts`, `summarize`, `summarize_cohorts` with the configured NSE costs: Strategy A1 (Direction_1d daily), A2 (Trend_Up daily), B netted and B each trade (10-day cohorts).
- **Harness check.** Variant A reproduces the production walk-forward exactly: 29,610 prediction rows, 0 different UP/DOWN answers, largest probability difference 3.4e-9 (floating point). Its backtest summary equals `python -m src.backtest` on the same predictions in all 34 rows and every numeric column (difference 0.0). The shuffled-label logistic stays at coin-flip level in every variant (Direction_1d 48.5-49.1 %, Trend_Up 46.2-47.9 %), so no scaler lets the labels leak (a leak would push it far above coin-flip level).

## 3. Where the exact 0 and 1 come from

The export itself is current: `data/exports/reliance_final_dataset_normalized.csv` on your PC has 2,086 rows (2018-04-02 to 2026-11-25), the same dates as the model dataset, and is identical in every numeric cell to a fresh rebuild from that dataset (the old file had 2,136 rows, 50 more, from the original data).

View-only CSV (one scaler fitted on 2018-2019 only, applied to every row, `python -m src.normalize`): 5.40 % of the 1,657 x 40 test cells are exactly 0 or 1, split as

| Cause | Share of cells | Where |
|---|---|---|
| Clipping: raw value outside the 2018-2019 range | 3.56 points | 2020 crash and rebound (12.8 % of 2020 cells are exactly 0/1, other years 3.3-4.8 %), `atr_pct`, `rs_ratio_vs_sma50`, the 20-day returns |
| Sparse feature at its training minimum, NOT clipped | 1.84 points | all of it `sent_5d_new_energy` (73 % of its test days equal the training minimum 0; the feature was non-zero on 1.2 % of the 2018-2019 days) |

Features with at least 10 % exact 0/1 in the view copy: `sent_5d_new_energy` 95.5 %, `atr_pct` 16.9 %, `sent_5d_retail` 12.4 %, `sent_5d_deals_regulatory` 10.1 %; all other features are at or below 8.7 %.

The models do not read this file. They use a scaler refitted every fold, so their inputs are less extreme (next section).

## 4. Clipping and exact 0/1 in the walk-forward (what the models actually see)

Test values over all folds, per-fold scalers. "Outside the training range" is the share that variants A and B clip and variant C leaves below 0 or above 1; D has no range.

| variant | target | outside the training range % | exactly 0 or 1 % | within 0.01 of 0 or 1 % | features with >= 10 % exactly 0/1 |
|---|---|---|---|---|---|
| A current | Direction_1d | 2.05 | 2.70 | 3.06 | 2 |
| A current | Trend_Up | 2.07 | 2.73 | 3.08 | 2 |
| B +25 % margin | Direction_1d | 0.83 | 0.83 | 0.86 | 0 |
| B +25 % margin | Trend_Up | 0.84 | 0.84 | 0.87 | 0 |
| C no clip | Direction_1d | 2.05 | 0.65 | 3.06 | 1 |
| C no clip | Trend_Up | 2.07 | 0.66 | 3.08 | 1 |
| D sigmoid(z) | Direction_1d | 0.00 | 0.03 | 0.81 | 0 |
| D sigmoid(z) | Trend_Up | 0.00 | 0.03 | 0.82 | 0 |

Features with the most exact 0/1 values, Trend_Up (Direction_1d is within 0.4 points of these; the full tables for all 40 features and both targets are in `clipping_and_exact01_per_feature.csv`):

| feature | A current: outside % / exact 0-1 % | B +25 % margin: outside % / exact 0-1 % | C no clip: outside % / exact 0-1 % | D sigmoid(z): outside % / exact 0-1 % |
|---|---|---|---|---|
| sent_5d_new_energy | 4.8 / 30.8 | 3.9 / 3.9 | 4.8 / 26.0 | 0.0 / 1.2 |
| atr_pct | 10.1 / 10.1 | 2.0 / 2.0 | 10.1 / 0.0 | 0.0 / 0.0 |
| rs_ratio_vs_sma50 | 5.6 / 5.6 | 3.2 / 3.2 | 5.6 / 0.0 | 0.0 / 0.0 |
| volatility_20 | 4.7 / 4.7 | 2.0 / 2.0 | 4.7 / 0.0 | 0.0 / 0.0 |
| sma20_vs_sma50 | 4.4 / 4.4 | 1.6 / 1.6 | 4.4 / 0.0 | 0.0 / 0.0 |
| ema12_vs_ema26 | 4.3 / 4.3 | 1.3 / 1.3 | 4.3 / 0.0 | 0.0 / 0.0 |
| macd_pct | 4.2 / 4.2 | 1.2 / 1.2 | 4.2 / 0.0 | 0.0 / 0.0 |
| rel_ret_20d | 3.7 / 3.7 | 1.4 / 1.4 | 3.7 / 0.0 | 0.0 / 0.0 |
| nifty_ret_20d | 3.7 / 3.7 | 1.5 / 1.5 | 3.7 / 0.0 | 0.0 / 0.0 |
| bb_width | 3.4 / 3.4 | 2.6 / 2.6 | 3.4 / 0.0 | 0.0 / 0.0 |

By test year, Trend_Up (all features pooled):

| test year | A current: outside % / exact 0-1 % | B +25 % margin: outside % / exact 0-1 % | C no clip: outside % / exact 0-1 % | D sigmoid(z): outside % / exact 0-1 % |
|---|---|---|---|---|
| 2020 | 10.4 / 12.9 | 4.9 / 4.9 | 10.4 / 2.5 | 0.0 / 0.0 |
| 2021 | 0.7 / 2.5 | 0.6 / 0.6 | 0.7 / 1.8 | 0.0 / 0.2 |
| 2022 | 0.2 / 0.2 | 0.0 / 0.0 | 0.2 / 0.0 | 0.0 / 0.0 |
| 2023 | 1.6 / 1.6 | 0.0 / 0.0 | 1.6 / 0.0 | 0.0 / 0.0 |
| 2024 | 0.1 / 0.1 | 0.0 / 0.0 | 0.1 / 0.0 | 0.0 / 0.0 |
| 2025 | 0.3 / 0.3 | 0.0 / 0.0 | 0.3 / 0.0 | 0.0 / 0.0 |
| 2026 | 0.5 / 0.5 | 0.1 / 0.1 | 0.5 / 0.0 | 0.0 / 0.0 |

Reading: clipping is a 2020 problem (about 10 % of cells outside the 2018-2019 range) and a small one afterwards (0.1-1.6 %). In variant C the remaining exact 0/1 cells are sparse features that really equal their training minimum (`sent_5d_new_energy`: 26 %), which no scaler can change. D almost removes exact 0/1 (0.03 %) but 0.8 % of its cells are within 0.01 of 0 or 1, because the very thin tails of a sigmoid still saturate.

## 5. Model quality (walk-forward, test years 2020-2026)

Average over the models that learn something (Direction_1d: logistic, random forest, AdaBoost, bagging, LightGBM; Trend_Up: the same plus the calibrated rule). Always-UP scores 51.5 % on Direction_1d and 48.8 % on Trend_Up.

| target | metric | A current | B +25 % margin | C no clip | D sigmoid(z) |
|---|---|---|---|---|---|
| Direction_1d | accuracy % | 51.1 | 51.2 | 51.1 | 51.3 |
| Direction_1d | ROC-AUC | 0.511 | 0.510 | 0.510 | 0.511 |
| Direction_1d | Brier | 0.2564 | 0.2564 | 0.2569 | 0.2566 |
| Direction_1d | log loss | 0.7080 | 0.7078 | 0.7092 | 0.7083 |
| Trend_Up | accuracy % | 81.2 | 81.2 | 81.2 | 81.2 |
| Trend_Up | ROC-AUC | 0.898 | 0.898 | 0.897 | 0.898 |
| Trend_Up | Brier | 0.1377 | 0.1379 | 0.1381 | 0.1376 |
| Trend_Up | log loss | 0.4380 | 0.4395 | 0.4389 | 0.4377 |

Direction_1d: every model has a log loss above 0.693 (the score of a constant 50 % answer) in every variant, so its probabilities carry no usable information whichever scaler is used. Trend_Up is where the signal is (the calibrated rule, AUC about 0.93).

Per model, accuracy %, Direction_1d:

| model | A current | B +25 % margin | C no clip | D sigmoid(z) |
|---|---|---|---|---|
| logistic | 51.7 | 51.3 | 51.7 | 51.7 |
| random_forest | 52.0 | 52.0 | 52.0 | 51.9 |
| adaboost | 49.0 | 49.0 | 49.0 | 49.0 |
| bagging | 51.2 | 51.2 | 51.2 | 51.2 |
| lightgbm | 51.7 | 52.4 | 51.7 | 52.4 |
| nested_selection | 51.7 | 51.6 | 51.4 | 51.7 |
| always_up | 51.5 | 51.5 | 51.5 | 51.5 |

Per model, accuracy %, Trend_Up:

| model | A current | B +25 % margin | C no clip | D sigmoid(z) |
|---|---|---|---|---|
| logistic | 82.2 | 82.0 | 81.9 | 82.0 |
| random_forest | 82.8 | 82.8 | 82.8 | 82.8 |
| adaboost | 77.8 | 77.6 | 77.8 | 77.8 |
| bagging | 81.3 | 81.3 | 81.3 | 81.3 |
| lightgbm | 79.4 | 79.5 | 79.4 | 79.5 |
| calibrated_rule | 83.8 | 84.1 | 83.8 | 83.9 |
| nested_selection | 83.8 | 84.1 | 83.8 | 83.9 |
| always_up | 48.8 | 48.8 | 48.8 | 48.8 |
| simple_rule | 84.4 | 84.4 | 84.4 | 84.4 |

ROC-AUC, Direction_1d / Trend_Up:

| model | A current | B +25 % margin | C no clip | D sigmoid(z) |
|---|---|---|---|---|
| logistic | 0.518 | 0.514 | 0.516 | 0.521 |
| random_forest | 0.515 | 0.515 | 0.515 | 0.515 |
| adaboost | 0.502 | 0.502 | 0.502 | 0.502 |
| bagging | 0.503 | 0.503 | 0.503 | 0.503 |
| lightgbm | 0.516 | 0.515 | 0.516 | 0.515 |
| nested_selection | 0.515 | 0.507 | 0.509 | 0.521 |
| always_up | n/a | n/a | n/a | n/a |

| model | A current | B +25 % margin | C no clip | D sigmoid(z) |
|---|---|---|---|---|
| logistic | 0.908 | 0.910 | 0.904 | 0.907 |
| random_forest | 0.910 | 0.910 | 0.910 | 0.910 |
| adaboost | 0.864 | 0.864 | 0.864 | 0.864 |
| bagging | 0.894 | 0.894 | 0.894 | 0.894 |
| lightgbm | 0.883 | 0.883 | 0.883 | 0.883 |
| calibrated_rule | 0.929 | 0.928 | 0.929 | 0.929 |
| nested_selection | 0.929 | 0.928 | 0.929 | 0.929 |
| always_up | n/a | n/a | n/a | n/a |
| simple_rule | 0.844 | 0.844 | 0.844 | 0.844 |

Brier score, Direction_1d / Trend_Up:

| model | A current | B +25 % margin | C no clip | D sigmoid(z) |
|---|---|---|---|---|
| logistic | 0.2514 | 0.2508 | 0.2539 | 0.2519 |
| random_forest | 0.2533 | 0.2533 | 0.2533 | 0.2533 |
| adaboost | 0.2522 | 0.2522 | 0.2522 | 0.2521 |
| bagging | 0.2544 | 0.2544 | 0.2544 | 0.2544 |
| lightgbm | 0.2709 | 0.2711 | 0.2709 | 0.2711 |
| nested_selection | 0.2521 | 0.2530 | 0.2556 | 0.2519 |
| always_up | 0.4852 | 0.4852 | 0.4852 | 0.4852 |

| model | A current | B +25 % margin | C no clip | D sigmoid(z) |
|---|---|---|---|---|
| logistic | 0.1236 | 0.1234 | 0.1260 | 0.1239 |
| random_forest | 0.1223 | 0.1223 | 0.1223 | 0.1223 |
| adaboost | 0.1912 | 0.1911 | 0.1912 | 0.1912 |
| bagging | 0.1325 | 0.1325 | 0.1325 | 0.1325 |
| lightgbm | 0.1461 | 0.1459 | 0.1461 | 0.1459 |
| calibrated_rule | 0.1105 | 0.1122 | 0.1105 | 0.1095 |
| nested_selection | 0.1105 | 0.1122 | 0.1105 | 0.1095 |
| always_up | 0.5119 | 0.5119 | 0.5119 | 0.5119 |
| simple_rule | 0.1564 | 0.1564 | 0.1564 | 0.1564 |

Log loss, Direction_1d / Trend_Up:

| model | A current | B +25 % margin | C no clip | D sigmoid(z) |
|---|---|---|---|---|
| logistic | 0.6960 | 0.6948 | 0.7018 | 0.6971 |
| random_forest | 0.7001 | 0.7001 | 0.7001 | 0.7001 |
| adaboost | 0.6976 | 0.6976 | 0.6976 | 0.6975 |
| bagging | 0.7022 | 0.7022 | 0.7022 | 0.7022 |
| lightgbm | 0.7440 | 0.7443 | 0.7440 | 0.7443 |
| nested_selection | 0.6974 | 0.6994 | 0.7055 | 0.6971 |
| always_up | n/a | n/a | n/a | n/a |

| model | A current | B +25 % margin | C no clip | D sigmoid(z) |
|---|---|---|---|---|
| logistic | 0.3826 | 0.3850 | 0.3880 | 0.3838 |
| random_forest | 0.3858 | 0.3858 | 0.3858 | 0.3859 |
| adaboost | 0.5711 | 0.5709 | 0.5711 | 0.5711 |
| bagging | 0.4601 | 0.4601 | 0.4601 | 0.4601 |
| lightgbm | 0.4808 | 0.4802 | 0.4808 | 0.4802 |
| calibrated_rule | 0.3474 | 0.3553 | 0.3474 | 0.3452 |
| nested_selection | 0.3474 | 0.3553 | 0.3474 | 0.3452 |
| always_up | n/a | n/a | n/a | n/a |
| simple_rule | n/a | n/a | n/a | n/a |

Tree models depend mainly on the order of the values, so they hardly move: bagging is identical in every variant, random forest in B and C, and AdaBoost and LightGBM change by at most 0.7 points (LightGBM bins the values, so a different scale shifts a few split points). The scale matters most to the logistic regression and the calibrated rule (a one-feature logistic regression).

## 6. Paired comparison with the current setting (variant A)

39 comparisons (model x target x variant B/C/D), each on the same test days, three metrics each. Largest accuracy difference: 0.66 points. Intervals that exclude zero: accuracy 0, Brier 4, log loss 4. The most UP/DOWN answers that change in any comparison: 262 days (the nested selection of Direction_1d, which picks different models in different variants; for a single model the maximum is 232 days).

| target | model | variant | days with a different UP/DOWN answer | accuracy diff (95 % CI) | Brier diff (95 % CI) | log-loss diff (95 % CI) |
|---|---|---|---|---|---|---|
| Direction_1d | logistic | C no clip | 17 | -0.06 (-0.54 to +0.42) pts | +0.0025 (+0.0009 to +0.0041) | +0.0058 (+0.0022 to +0.0097) |
| Trend_Up | calibrated_rule | B +25 % margin | 8 | +0.24 (-0.12 to +0.61) pts | +0.0018 (+0.0009 to +0.0027) | +0.0079 (+0.0049 to +0.0115) |
| Direction_1d | nested_selection | C no clip | 161 | -0.30 (-1.75 to +1.15) pts | +0.0036 (+0.0014 to +0.0059) | +0.0081 (+0.0033 to +0.0132) |
| Trend_Up | nested_selection | B +25 % margin | 8 | +0.24 (-0.12 to +0.61) pts | +0.0018 (+0.0009 to +0.0027) | +0.0079 (+0.0049 to +0.0115) |

Reading. Positive Brier and log-loss differences mean the variant is worse. All 4 significant rows are worse than A (they are two findings: the nested-selection rows partly pick the same models). Removing the clipping (C) hurts the logistic regression's probabilities on Direction_1d (log loss +0.0058); the 25 % margin (B) makes the calibrated rule less confident (log loss +0.0079: its single feature is squeezed into a narrower range, so its regularised logistic fit gets weaker, which is probably the reason). With 39 x 3 intervals, a few such cases could also occur by chance, which is one more reason not to read them as improvements for anyone. Variant D is never significantly different from A on any metric (calibrated rule log loss -0.0022, interval -0.0060 to +0.0010).

## 7. Backtest (out-of-sample, NSE costs per `configs/config.yaml`, next-open execution)

Total return over the test period; the full table with CAGR, win rate, exposure and trades is in `backtest_by_variant.csv`. DD = maximum drawdown.

**Strategy A1** (Direction_1d signal, daily):

| model | A current | B +25 % margin | C no clip | D sigmoid(z) |
|---|---|---|---|---|
| logistic | -14.6 % (Sharpe 0.01, DD -46 %) | -20.8 % (Sharpe -0.03, DD -45 %) | -21.5 % (Sharpe -0.04, DD -47 %) | -18.7 % (Sharpe -0.01, DD -60 %) |
| random_forest | +3.1 % (Sharpe 0.13, DD -38 %) | +3.1 % (Sharpe 0.13, DD -38 %) | +3.1 % (Sharpe 0.13, DD -38 %) | +3.4 % (Sharpe 0.13, DD -40 %) |
| lightgbm | -30.0 % (Sharpe -0.18, DD -38 %) | -33.8 % (Sharpe -0.21, DD -40 %) | -30.0 % (Sharpe -0.18, DD -38 %) | -33.8 % (Sharpe -0.21, DD -40 %) |
| nested_selection | -16.4 % (Sharpe 0.00, DD -47 %) | -23.8 % (Sharpe -0.06, DD -46 %) | -31.4 % (Sharpe -0.13, DD -54 %) | -18.7 % (Sharpe -0.01, DD -60 %) |

Buy and hold over the same 1705 days: +104.4 % gross, +103.6 % after costs.

**Strategy A2** (Trend_Up signal, daily):

| model | A current | B +25 % margin | C no clip | D sigmoid(z) |
|---|---|---|---|---|
| calibrated_rule | +16.4 % (Sharpe 0.21, DD -39 %) | +13.4 % (Sharpe 0.19, DD -41 %) | +16.4 % (Sharpe 0.21, DD -39 %) | +17.8 % (Sharpe 0.22, DD -36 %) |
| logistic | -25.2 % (Sharpe -0.15, DD -57 %) | -20.2 % (Sharpe -0.11, DD -53 %) | -26.2 % (Sharpe -0.17, DD -53 %) | -17.2 % (Sharpe -0.07, DD -52 %) |
| random_forest | +6.4 % (Sharpe 0.14, DD -44 %) | +6.4 % (Sharpe 0.14, DD -44 %) | +6.4 % (Sharpe 0.14, DD -44 %) | +6.4 % (Sharpe 0.14, DD -44 %) |
| nested_selection | +16.4 % (Sharpe 0.21, DD -39 %) | +13.4 % (Sharpe 0.19, DD -41 %) | +16.4 % (Sharpe 0.21, DD -39 %) | +17.8 % (Sharpe 0.22, DD -36 %) |

Buy and hold over the same 1696 days: +98.7 % gross, +97.9 % after costs.

**Strategy B, netted orders** (10-day cohorts):

| model | A current | B +25 % margin | C no clip | D sigmoid(z) |
|---|---|---|---|---|
| calibrated_rule | +43.0 % (Sharpe 0.40, DD -37 %) | +49.3 % (Sharpe 0.44, DD -37 %) | +43.0 % (Sharpe 0.40, DD -37 %) | +40.2 % (Sharpe 0.39, DD -37 %) |
| logistic | +43.5 % (Sharpe 0.42, DD -38 %) | +45.8 % (Sharpe 0.44, DD -37 %) | +39.3 % (Sharpe 0.40, DD -38 %) | +40.0 % (Sharpe 0.39, DD -39 %) |
| random_forest | +33.0 % (Sharpe 0.35, DD -38 %) | +33.0 % (Sharpe 0.35, DD -38 %) | +33.0 % (Sharpe 0.35, DD -38 %) | +33.0 % (Sharpe 0.35, DD -38 %) |
| nested_selection | +43.0 % (Sharpe 0.40, DD -37 %) | +49.3 % (Sharpe 0.44, DD -37 %) | +43.0 % (Sharpe 0.40, DD -37 %) | +40.2 % (Sharpe 0.39, DD -37 %) |

Buy and hold over the same 1696 days: +98.7 % gross, +97.9 % after costs.

**Strategy B, every trade charged separately**:

| model | A current | B +25 % margin | C no clip | D sigmoid(z) |
|---|---|---|---|---|
| calibrated_rule | +15.1 % (Sharpe 0.21, DD -40 %) | +19.7 % (Sharpe 0.24, DD -40 %) | +15.1 % (Sharpe 0.21, DD -40 %) | +13.5 % (Sharpe 0.20, DD -40 %) |
| logistic | +18.8 % (Sharpe 0.24, DD -40 %) | +20.1 % (Sharpe 0.25, DD -39 %) | +15.6 % (Sharpe 0.22, DD -40 %) | +16.1 % (Sharpe 0.22, DD -41 %) |
| random_forest | +8.8 % (Sharpe 0.16, DD -40 %) | +8.8 % (Sharpe 0.16, DD -40 %) | +8.8 % (Sharpe 0.16, DD -40 %) | +8.8 % (Sharpe 0.16, DD -40 %) |
| nested_selection | +15.1 % (Sharpe 0.21, DD -40 %) | +19.7 % (Sharpe 0.24, DD -40 %) | +15.1 % (Sharpe 0.21, DD -40 %) | +13.5 % (Sharpe 0.20, DD -40 %) |

Buy and hold over the same 1696 days: +98.7 % gross, +97.9 % after costs.

Reading. Random forest and bagging are identical or nearly so in all variants; LightGBM and AdaBoost move a little. The differences that exist come from very few changed UP/DOWN days (calibrated rule: 8 days in B, 0 in C, 11 in D). A backtest is one path: a few changed entry days move the total return by several points without telling us that the scaler is better. B's higher calibrated-rule return goes with a significantly WORSE log loss; D's lower return goes with a (non-significant) better one. Neither ordering is a reason to choose a scaler. Direction_1d strategies lose money or earn little in every variant (best: random forest, about +3 %, against buy and hold at more than +100 %), consistent with its accuracy.

## 8. Options compared

| Option | Exact 0/1 in the walk-forward | Model quality vs A | Live prediction / production | Verdict |
|---|---|---|---|---|
| A. Min-Max, clip to [0, 1] (current) | 2.7 % | reference | already used, matches the live path | **keep** |
| B. 25 % margin, clip | 0.8 % | calibrated rule worse (log loss, significant) | production scaler and `scaler_<target>.pkl` would change | no |
| C. remove clipping | 0.65 % (sparse zeros remain) | logistic probabilities worse (Brier and log loss, significant for Direction_1d) | live inputs become unbounded: a new extreme day gives a feature value far outside 0..1 | no |
| D. sigmoid of z-score | 0.03 % | no significant difference on any metric | production scaler, saved scalers and all stored predictions would change | no (cosmetic gain only) |

## 9. Decision and what stays the same

- **Retain Min-Max with clipping to [0, 1] fitted on each fold's training rows.** Clipping is not the cause of any measurable loss: accuracy, ROC-AUC, Brier and log loss are the same within noise across all four scalers, and the only significant differences favour the current setting.
- **The normalized CSV remains a view-only export** (`python -m src.normalize`, then `python -m src.export_csv`). Its exact 0/1 runs are values outside the 2018-2019 range (clipping, mainly March-May 2020) and a sparse feature at its minimum. They do not enter the models. Sections 3 and 4 can be used to explain them.
- **Not done, on purpose:** no change to `src/normalize.py`, `configs/config.yaml`, `models/scaler_*.pkl`, the dashboard or `predict_next_day`; no new code in the project. The experiment scripts are in `scaling_experiment_2026-11-26/code/` and import the project's own functions from a scratch copy.
- **Separate observation, not a scaling problem:** `sent_5d_new_energy` was almost always 0 before 2021 (30.9 % of its pooled test values are exactly 0 or 1 under A, 26.0 % under C). In the 2020 and 2021 folds it carries almost no information whatever the scaler (finding of 25 Nov, `claude/exact_0_1_cells_in_normalized_csv_2026-11-25.md`; not re-tested here). If this feature ever needs attention it is a feature-design question (for example a minimum history before a feature is used), to be asked separately.
- **Limits.** One stock, one history, test years 2020-2026; the model results are the corrected-data walk-forward and are not the numbers printed in the README (those are from the original data). The paired intervals are for the procedure, not forecasts. A different clipping rule for the view copy only (margin, sigmoid or a clipped-cell flag) was not chosen; it would not affect the models.

Production files checked after the run: no file of the project (`src/`, `configs/`, `models/`, `data/`) was modified by the experiment; everything ran in a scratch copy.

## 10. Files

`reports/scaling_experiment_2026-11-26/`: `metrics_by_variant.csv`, `metrics_average_over_models.csv`, `paired_vs_current.csv`, `clipping_and_exact01_per_feature.csv` (4 variants x 2 targets x 40 features: outside-range %, below %, above %, exact 0 %, exact 1 %, near 0/1 %), `clipping_and_exact01_per_year.csv`, `clipping_and_exact01_summary.csv`, `train_exact01_all.csv`, `backtest_by_variant.csv`, `nested_selection_by_variant.csv`, `code/exp.py`, `code/analyze.py`, `code/gen_report.py`, `logs/`.
