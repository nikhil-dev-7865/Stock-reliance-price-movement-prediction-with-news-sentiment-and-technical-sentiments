# Raw Features vs Min-Max Normalization — Walk-Forward Accuracy Comparison

**Generated:** 28 November 2026
**Scope:** additional academic experiment. It retrains nothing in production and changes no production model, scaler, dataset, report, prediction file or log. All inputs are read-only; all outputs are in `reports/normalization_comparison/`.

---

## 1. Objective

My academic guide requested a comparative table of model accuracy **before normalization** (original, unscaled features) versus **after normalization** (the project's Min-Max scaling). This report presents a scientifically fair comparison that isolates the effect of feature scaling while holding every other part of the pipeline constant.

The goal is a reproducible comparison, **not** to improve accuracy.

## 2. Dataset and features

| Item | Value |
|---|---|
| Dataset file | `data/processed/reliance_final_dataset.parquet` (read via the production `load_dataset`) |
| Rows | **2,088** (2018-04-02 → 2026-11-27) |
| Labelled rows | Direction_1d **2,086**, Trend_Up **2,068** |
| Model features | **40** (identical set for both experiments; `model_registry.json` feature list) |
| Targets | `Direction_1d` (next-day close up/down), `Trend_Up` (20-day average higher in 10 trading days) |

> **Note on dataset version.** This experiment uses the project's **current operational dataset (2,088 rows)**, loaded exactly as the production pipeline loads it. That is two rows newer than the frozen V2 evaluation snapshot (2,086 rows, through 25 Nov 2026), because an operational `--refresh` later appended the 26–27 Nov sessions without retraining. The two extra rows fall in the 2026 test fold, so the walk-forward test here has **1,657 / 1,639** test days versus the frozen V2 report's **1,655 / 1,637** (exactly +2 each). This does not affect the fairness of the raw-vs-normalized comparison, because Experiment A and Experiment B use the identical dataset.

## 3. Experimental methodology

Two configurations were run through the **same** walk-forward pipeline; the **only** difference is whether the Min-Max scaler is applied.

- **Experiment A — "raw":** the classifier is fitted on the original, unscaled features. No `MinMaxScaler`, no clipping.
- **Experiment B — "minmax":** the project's `FeatureNormalizer` (Min-Max → [0, 1] with clipping) is fitted on the **training rows of each fold only** and applied to that fold's train and test rows. This is the production behaviour.

Everything else is taken directly from the production code and is therefore identical between A and B:

- Chronological **walk-forward folds** (`src.train_model.make_folds`): for each test year *Y* (2020–2026), train on all labelled rows before *Y* minus a 10-row purge, test on year *Y*.
- **Models and hyper-parameters** (`src.train_model.make_model`), **random seed 42**, **missing-value handling** (`dropna` on the target), and **metrics** (`src.train_model.evaluate` with the project's `IntervalEngine`).
- No test data ever reaches the scaler or the model (the scaler is fitted on each fold's training rows only).

**Fold structure (identical for A and B, both targets):**

| Test year | Train rows | Direction_1d test days | Trend_Up test days | Test window |
|---|---:|---:|---:|---|
| 2020 | 419 | 251 | 251 | 2020-01-01 … 2020-12-31 |
| 2021 | 670 | 248 | 248 | 2021 |
| 2022 | 918 | 248 | 248 | 2022 |
| 2023 | 1,166 | 245 | 245 | 2023 |
| 2024 | 1,411 | 246 | 246 | 2024 |
| 2025 | 1,657 | 198 | 189 | 2025 |
| 2026 | 1,855 / 1,846 | 221 | 212 | 2026-01-01 … 2026-11-26 / 11-12 |
| **Total** | | **1,657** | **1,639** | |

**Models compared:** Logistic Regression, Random Forest, AdaBoost, Bagging, LightGBM — the five ML classifiers of the V2 pipeline. The rule-based `calibrated_rule` is **excluded**: it is a threshold on a single feature (`dropout_gap`), not a model that consumes the scaled feature vector, so a raw-vs-normalized comparison does not apply to it.

**Metrics:** accuracy, precision, recall, F1, ROC-AUC and number of test observations per model and configuration, plus the paired accuracy difference (MinMax − Raw) on identical test dates with a 95% moving-block-bootstrap confidence interval (block 1 day for Direction_1d, 10 days for Trend_Up — the project's own interval method).

## 4. Before-vs-after accuracy

### Direction_1d (1,657 test observations)

| Model | Raw Accuracy (%) | MinMax Accuracy (%) | Difference (pp) | 95% CI of difference (pp) | Significant? |
|---|---:|---:|---:|---:|:--:|
| Logistic Regression | 50.88 | 51.84 | +0.97 | [−0.97, +2.90] | no |
| Random Forest | 52.02 | 52.02 | 0.00 | [0.00, 0.00] | no |
| AdaBoost | 49.06 | 49.06 | 0.00 | [−0.60, +0.60] | no |
| Bagging | 51.18 | 51.18 | 0.00 | [0.00, 0.00] | no |
| LightGBM | 52.08 | 51.42 | −0.66 | [−2.23, +0.84] | no |

### Trend_Up (1,639 test observations)

| Model | Raw Accuracy (%) | MinMax Accuracy (%) | Difference (pp) | 95% CI of difference (pp) | Significant? |
|---|---:|---:|---:|---:|:--:|
| Logistic Regression | 82.06 | 82.25 | +0.18 | [−1.40, +1.83] | no |
| Random Forest | 82.92 | 82.92 | 0.00 | [0.00, 0.00] | no |
| AdaBoost | 77.73 | 77.73 | 0.00 | [0.00, 0.00] | no |
| Bagging | 81.33 | 81.33 | 0.00 | [0.00, 0.00] | no |
| LightGBM | 79.74 | 79.62 | −0.12 | [−0.85, +0.67] | no |

"Significant?" = does the paired 95% confidence interval exclude zero. For every model and both targets, it does **not**.

### Supplementary metrics

Full precision / recall / F1 / ROC-AUC / n for both configurations are in `normalization_metrics_comparison.csv`. Highlights (raw → minmax):

| Target | Model | ROC-AUC raw → minmax | F1 raw → minmax |
|---|---|---|---|
| Direction_1d | Logistic Regression | 0.513 → 0.518 | 0.593 → 0.576 |
| Direction_1d | LightGBM | 0.515 → 0.517 | 0.555 → 0.547 |
| Trend_Up | Logistic Regression | 0.912 → 0.908 | 0.821 → 0.818 |
| Trend_Up | Random Forest | 0.9097 → 0.9098 | 0.828 → 0.828 |

**Prediction agreement (raw vs Min-Max) on identical test dates** (`prediction_agreement.csv`):

| Target | Model | Prediction flips | Hard labels identical | Probabilities identical |
|---|---|---:|:--:|:--:|
| Direction_1d | Random Forest | 0 / 1,657 | yes | no (max Δ 2.4e-3) |
| Direction_1d | AdaBoost | **26 / 1,657 (1.57%)** | **no** | no (max Δ 2.6e-2) |
| Direction_1d | Bagging | 0 / 1,657 | yes | yes |
| Trend_Up | Random Forest | 0 / 1,639 | yes | no (max Δ 3.3e-3) |
| Trend_Up | AdaBoost | 0 / 1,639 | yes | yes |
| Trend_Up | Bagging | 0 / 1,639 | yes | no (max Δ 9.5e-3) |

So **Bagging** and **Random Forest** give identical hard predictions on both targets (Random Forest's averaged class probabilities differ only at the 3rd–4th decimal, which is why its ROC-AUC moves at the 4th–5th). **AdaBoost is identical on Trend_Up but flips 26 of 1,657 Direction_1d predictions**: those flips cancel out in the overall count (accuracy is unchanged at 49.06%), but they change its precision, recall, F1 and ROC-AUC. This is a floating-point effect of the rescaling, explained in §5 — not a difference in methodology, and not statistically significant (the paired difference is 0.00 pp with a CI that includes 0).

## 5. Interpretation

- **Normalization did not materially change accuracy for any model on this dataset.** No model's change was statistically distinguishable from zero — every paired 95% block-bootstrap confidence interval includes 0. This is consistent with the project's existing four-variant scaling audit, which also found no significant accuracy differences.
- **Tree-based models are scale-invariant in principle, and nearly so in practice.** A decision tree splits a feature at a threshold and depends only on the **rank order** of that feature's values; Min-Max scaling is a strictly increasing per-feature transform, so in exact arithmetic it preserves every ordering, every split and every prediction. In this experiment **Bagging** and **Random Forest** gave identical hard predictions on both targets (Random Forest's averaged class probabilities differed only at the 3rd–4th decimal, moving its ROC-AUC negligibly; Bagging on Direction_1d was identical to the last bit).
- **AdaBoost was identical on Trend_Up but flipped 26 of 1,657 (1.6%) Direction_1d predictions.** The cause is floating-point rounding: Min-Max rescaling does not reproduce the original feature values to the last bit, so when two samples sit almost on top of each other in a feature, or a split's impurity gain is near-tied, rounding can send a borderline sample to the other side of a threshold. Random Forest and Bagging average 100–300 independent trees, which washes these rare per-tree perturbations out of the hard vote; AdaBoost is **sequential** and reweights the samples after each weak learner, so a tiny change in one early tree propagates and is amplified. On Direction_1d — a near-coin-flip, low-signal target where many samples sit close to the boundary — that amplification flipped 26 predictions; on the stronger-signal Trend_Up nothing was close enough to flip. The flips offset, so AdaBoost's accuracy is unchanged (49.06%) and the paired difference is 0.00 pp with a CI that includes 0; only precision, recall, F1 and ROC-AUC move. This is a numerical artifact of rescaling, not genuine sensitivity to feature scale.
- **LightGBM is effectively invariant** (−0.66 pp and −0.12 pp, both non-significant). It is also tree-based but bins continuous features into histograms; binning raw versus scaled values can occasionally move a split boundary between a different pair of adjacent values, producing tiny, non-systematic differences.
- **Logistic Regression is the only scale-sensitive model**, and it improved slightly with Min-Max (+0.97 pp Direction_1d, +0.18 pp Trend_Up) — but not significantly. A linear model weights features by magnitude, so scaling can help conditioning and the solver. Here the effect was small: the project's features are already modest in magnitude (returns ≈ 0.01, ratios ≈ 1, RSI 0–100, z-scored sentiment), and **the unscaled model still converged** (0 convergence warnings at `max_iter=2000`).
- **We do not claim normalization improves every model** — it does not. Three of five models are exactly unchanged, LightGBM is marginally lower (non-significant), and only Logistic Regression is marginally higher (non-significant).

**Practical reading:** for this feature set and these models, Min-Max normalization is a safe, standard preprocessing choice that neither helps nor hurts accuracy to a measurable degree. Its value is in conditioning scale-sensitive models (here, Logistic Regression) and keeping the pipeline consistent, not in raising headline accuracy.

## 6. Validation performed

- **Identical test dates and labels** across A and B for both targets (asserted in the script; `fairness_checks` in `run_metadata.json`): Direction_1d 1,657 days, Trend_Up 1,639 days, folds 2020–2026.
- **Identical feature columns and fold structure** (see `fold_dates.csv`; train/test windows match exactly between configurations).
- **No data leakage:** each fold's scaler is fitted on training rows only; the test year is never in training (10-row purge). Raw has no fitting step at all.
- **No failed or missing folds:** 7 folds per target, all non-empty; no NaN probabilities.
- **Prediction-level agreement** between A and B was checked per model on the identical test dates (`prediction_agreement.csv`, summarised in §4): Bagging and Random Forest keep identical hard predictions; AdaBoost flips 26 of 1,657 Direction_1d predictions (accuracy unchanged).
- **Production artifacts unchanged:** MD5 checksums of the dataset, model metrics, registry, both scalers, prediction JSON, prediction log and `v2_model_metrics.csv` are identical before and after the run.

## 7. Limitations

- Uses the **current operational dataset (2,088 rows)**, not the frozen 2,086-row V2 snapshot; Experiment B therefore differs from the published V2 table by ~0.1 pp (two extra 2026 rows). The internal A-vs-B comparison is unaffected. To reproduce the published V2 numbers exactly, run against the frozen snapshot dataset.
- Uses the **default hyper-parameters** from `make_model`, not the tuned variants from `tune_models.py`.
- Accuracy is measured at the 0.5 decision threshold; the confidence-gated behaviour (UP/DOWN/NOT SURE at 0.70) is not compared here.
- Experiment B applies the production **clipping** policy; Experiment A applies none — i.e. the comparison is "production normalization on vs off", as requested.
- Single ticker (RELIANCE.NS) over one historical path; results need not generalise to other instruments or periods.

## 8. Reproducibility

Deterministic (fixed seed 42). From the project root:

```
# run all four walk stages and build the tables in one go
python reports/normalization_comparison/normalization_comparison.py all

# or run each stage separately (useful on a slow machine; each stage caches its predictions)
python reports/normalization_comparison/normalization_comparison.py walk raw    Direction_1d
python reports/normalization_comparison/normalization_comparison.py walk minmax Direction_1d
python reports/normalization_comparison/normalization_comparison.py walk raw    Trend_Up
python reports/normalization_comparison/normalization_comparison.py walk minmax Trend_Up
python reports/normalization_comparison/normalization_comparison.py combine
```

**Outputs** (this folder):

| File | Contents |
|---|---|
| `normalization_accuracy_comparison.csv` | the two accuracy tables (raw, minmax, difference, paired CI) |
| `normalization_metrics_comparison.csv` | full accuracy / precision / recall / F1 / ROC-AUC / n per model and config |
| `prediction_agreement.csv` | per-model prediction-flip count and probability delta between raw and Min-Max |
| `fold_dates.csv` | the walk-forward fold train/test windows (identical for A and B) |
| `convergence_warnings.csv` | any solver warnings captured during fitting (none occurred) |
| `run_metadata.json` | dataset version, feature list, validation settings, fairness checks |
| `_cache/` | intermediate per-stage predictions (safe to delete) |

*Research output only; not investment advice.*
