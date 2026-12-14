# Final corrected V2 results — 28 Nov 2026

**Canonical project results.** This report supersedes the interim corrected arm in `data_correction_comparison_2026-11-26.md` for current model, regression, stationarity and backtest metrics. It is based on the saved V2 artifacts in `data/processed/`; it does not retrain models.

## 1. Dataset and model configuration

- Final **evaluation** dataset (frozen V2 snapshot): **2,086 rows**, 2018-04-02 through 2026-11-25. Every metric, walk-forward and backtest result in this report describes this frozen snapshot and is unchanged by later data refreshes.
- Model inputs: **40 features**.
- Normalization: **MinMax**, clipped to [0, 1], with scalers fitted on training rows only.
- Models: logistic, random forest, AdaBoost, bagging, LightGBM and calibrated rule (Trend_Up only).
- Final target-specific model training rows: Direction_1d **2,084** through 2026-11-23; Trend_Up **2,066** through 2026-11-09.
- Walk-forward test: Direction_1d **1,655** dates; Trend_Up **1,637** dates; years 2020-2026.
- Confidence intervals: 95% moving-block bootstrap, 5,000 replications, seed 42; block length 1 for Direction_1d and 10 for Trend_Up, resampled within test years.

**Evaluation snapshot vs. operational data.** The operational data files were subsequently refreshed to **2,088 rows** through **2026-11-27** by `python -m src.predict_next_day --refresh`. That refresh re-downloaded prices/news and rebuilt the dataset but did **not** retrain or re-evaluate the models; the registered model artifacts and per-target scalers are unchanged. The frozen 2,086-row snapshot above remains the basis for every metric, walk-forward result and backtest figure in this report.

## 2. Classification results

| Target | Registered model | Accuracy | 95% block-bootstrap CI | ROC-AUC | Baseline |
|---|---|---:|---:|---:|---:|
| Direction_1d | Logistic Regression | 51.72% | 49.31-54.14% | 0.518 | always-UP 51.48% |
| Trend_Up | Calibrated Rule | 83.81% | 81.06-87.23% | 0.929 | simple rule 84.36% |

Nested selection produced 51.72% accuracy (AUC 0.515) for Direction_1d and 83.81% (AUC 0.929) for Trend_Up. The Direction_1d result remains at the always-UP level. Trend_Up is much stronger than always-UP, but the simple no-learning rule is slightly more accurate.

## 3. Calibrated Rule versus Simple Rule

- Calibrated Rule: **83.81%** (1,372 / 1,637 correct).
- Simple Rule: **84.36%** (1,381 / 1,637 correct).
- Paired difference (calibrated minus simple): **-0.55 percentage points**.
- Paired 95% block-bootstrap CI: **[-1.71, +0.49] percentage points**.
- The rules disagree on **41 / 1,637 dates (2.5%)**; Calibrated Rule is correct on 16 disagreements and Simple Rule on 25.

The interval includes zero. The data do not distinguish their accuracy; this is not proof of equivalence. The Simple Rule remains the no-learning benchmark. Calibrated Rule remains the registered model and has higher ROC-AUC, which is a ranking metric rather than an accuracy comparison.

## 4. Backtest

The current saved backtest contains 1,696 market sessions. All returns below are after the configured transaction costs unless labelled gross.

| Strategy | Total return | CAGR | Sharpe | Max drawdown | Exposure | Costs paid (% capital) |
|---|---:|---:|---:|---:|---:|---:|
| Calibrated Rule A2 daily | +16.4% | 2.3% | 0.21 | -39.3% | 51.1% | 27.9% |
| Calibrated Rule B cohorts netted | +43.0% | 5.5% | 0.40 | -37.1% | 50.8% | 12.3% |
| Calibrated Rule B cohorts each trade | +15.1% | 2.1% | 0.21 | -39.8% | 50.8% | 34.0% |
| Buy and hold, gross | +98.7% | 10.7% | 0.50 | -44.1% | 100.0% | 0.0% |
| Buy and hold, net | +97.9% | 10.7% | 0.50 | -44.1% | 100.0% | 0.4% |

Buy-and-hold outperformed the Calibrated Rule strategies in this historical period. B netted had lower trading costs and a smaller maximum drawdown than buy-and-hold, but lower total return and Sharpe. This is one historical path and is not evidence of future profitability.

## 5. Return regression

No fitted regression model beats the zero-return baseline on RMSE in the saved V2 results. One-day RMSE ratios versus zero are 1.003-1.008, with out-of-sample R² from -0.6% to -1.6%. Ten-day RMSE ratios are 1.039-1.063, with R² from -7.9% to -12.9%. The negative ten-day correlations should not be interpreted as a reliable contrarian signal because the outcomes overlap.

## 6. Stationarity report

`data/processed/reliance_stationarity_report.csv` has been regenerated from the corrected V2 dataset (2,086 rows; 44 rows: 40 model features and 4 raw price reference columns) using ADF with AIC autolag and KPSS with constant regression and automatic lag selection. ADF rejects a unit-root null for all 40 model features (largest p-value 0.0009). KPSS rejects stationarity at the 5% level for 11 of the 40 (reported as "stationary by ADF, KPSS disagrees"): `bb_width`, `volatility_20`, `atr_pct`, `hl_range_pct`, `sent_1d` and `sent_5d_new_energy` (each p=0.01, the smallest value the KPSS table reports), `sent_5d_retail` (p=0.010), `sent_5d` (p=0.031), `sent_5d_telecom_jio` (p=0.032), `rs_ratio_vs_sma50` (p=0.039) and `close_vs_sma50` (p=0.049). The other 29 features pass both tests. The raw Open/High/Low/Close columns are non-stationary by both tests and are not model inputs. Interpret the tests together; do not claim every feature is unambiguously stationary.

## 7. Scaling decision

The corrected-data four-variant scaling audit found no significant accuracy differences across 39 paired comparisons. It supports retaining MinMax with clipping to [0, 1], with each fold's scaler fitted on training rows only. The normalized export remains view-only. No production scaler or model was changed by that scratch experiment.

## 8. Validation, artifact status and cautions

Test validation (28 November 2026): The complete project test suite was executed locally using `python -m pytest -q`. Result: 257 passed, 1 skipped in 33.19 seconds, with no collection errors or test failures. Pytest discovery is restricted to the active `tests/` directory through `pytest.ini`; the historical backup directory is preserved but excluded from test collection.

- V2 source tables: `data/processed/reliance_model_metrics.csv`, `reliance_paired_comparisons.csv`, `reliance_backtest_summary.csv`, `reliance_regression_metrics.csv`, `reliance_stationarity_report.csv`.
- Report copies: `v2_model_metrics.csv`, `v2_paired_comparisons.csv`, `v2_backtest_summary.csv`, `v2_regression_metrics.csv`, `v2_regression_yearly.csv`, `v2_stationarity_report.csv`, `v2_data_quality_log.csv`, `v2_nested_selection.csv`, `v2_nonoverlap_robustness.csv`, `v2_yearly_accuracy.csv`, `v2_yearly_performance.csv` and `v2_normalization_table.csv`.
- The old `data_correction_comparison_2026-11-26.md` and `*_v1_interim.csv` files are retained as historical V0-to-V1 evidence, not current V2 results. The corrected-data four-scaler experiment is documented in `scaling_audit_2026-11-26.md`.
- The bundled `reliance_latest_prediction.json` is a **live operational signal** generated on 2026-11-28 at 13:06 IST from the existing registered models (`model_trained_on` 2026-11-26T16:14:53, matching the registry): as-of close **27 Nov 2026**, next trading day **30 Nov 2026**. It is an operational prediction, not a new evaluation result or evidence of improved model performance.
- Forward-test log files (`logs/prediction_log.csv`, `logs/prediction_log_scored.csv`) are append-only operational records and are not rewritten. The log now holds **six** entries: the earliest four were generated by models that preceded the final V2 retraining, while the two most recent (logged 2026-11-28 for the 27 Nov 2026 close) were produced by the final registered models (`logistic` and `calibrated_rule`, `model_trained_on` 2026-11-26T16:14:53, matching the registry). All are single operational records and do not change the frozen V2 evaluation results; prospective validation still requires accumulating fresh post-retraining signals.

Research output only; not investment advice.
