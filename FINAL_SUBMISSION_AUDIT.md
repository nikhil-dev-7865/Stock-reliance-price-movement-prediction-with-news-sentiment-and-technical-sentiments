# FINAL SUBMISSION AUDIT — reliance-sentiment-ml

**Audit date:** 28 November 2026
**Project folder (submission source):** `D:\Stock and news prediction\reliance-sentiment-ml`
**Auditor:** Claude (Opus 4.8), operating on the user's machine `nikhilkumar` via the desktop bridge.
**Scope:** Work in place in the existing folder only. No ZIP extraction, no project duplication, no rename/move of the project directory, no final submission ZIP created.

---

## 1. Final verdict

**READY FOR SUBMISSION.**

The test suite passes (257 passed, 1 skipped, 0 failures, 0 collection errors), the frozen V2 evaluation artifacts are preserved byte-for-byte, and the three documentation statements that had drifted from the on-disk files after the user's `--refresh` run have been reconciled and verified against the actual files.

---

## 2. Files modified

| File | Change |
|---|---|
| `README.md` | 3 statements reconciled (canonical-snapshot paragraph, bundled-prediction paragraph, forward-log bullet). Evaluation vs. operational data now clearly separated. |
| `reports/final_corrected_results_2026-11-28.md` | 4 edits: section 1 dataset bullet relabelled as the frozen evaluation snapshot; a new "Evaluation snapshot vs. operational data" note added; section 8 bundled-prediction and forward-log bullets reconciled. |

No source code, model, scaler, dataset, log, or `v2_*` report file was modified.

## 3. Files created

| File | Purpose |
|---|---|
| `D:\Stock and news prediction\_backup_pre_final_audit_2026-11-28\` | Full pre-modification snapshot of the project (excludes only the reproducible `.venv` and cache dirs). |
| `README.md.bak_2026-11-28_pre_reconcile` | Per-file backup of README before the reconciliation edits. |
| `reports/final_corrected_results_2026-11-28.md.bak_2026-11-28_pre_reconcile` | Per-file backup of the final report before edits. |
| `FINAL_SUBMISSION_AUDIT.md` | This audit. |

## 4. Files removed (safe, regenerable only)

Git-ignored Python caches at the project root were deleted (with the user's explicit delete approval): `.pytest_cache/`, `app/__pycache__/`, `src/__pycache__/`, `tests/__pycache__/`. These are regenerated automatically and are listed in `.gitignore`. **The historical backup `_backup_before_price_validation_2026-11-26/` and its own `__pycache__` folders were left untouched.**

---

## 5. Issues discovered and fixed

The project had already received user-approved fixes A–D earlier on 28 Nov (pytest.ini added; stationarity, test-status, forward-log wording corrected; V1 CSVs archived). **After** those approvals, the user ran `python -m src.predict_next_day --refresh`, which rebuilt the operational data files but did **not** retrain or re-evaluate. That left three statements describing the pre-refresh state. All three were reconciled in this audit (Option 1), with every figure verified against the real files:

| # | Statement (before) | Reconciled to (verified from files) |
|---|---|---|
| 1 | "Canonical V2 dataset: 2,086 rows, through 2026-11-25" | Frozen **evaluation** snapshot = 2,086 rows (metrics basis). Operational files were refreshed to **2,088 rows, through 2026-11-27** without retraining. (Verified: parquet has 2,088 rows, min 2018-04-02, max 2026-11-27; labels Direction_1d 2,086 / Trend_Up 2,068.) |
| 2 | "Bundled prediction is historical, dated 25 Nov; run --refresh before relying" | Bundled prediction is a **live operational signal**: generated 2026-11-28 13:06 IST, as-of close 27 Nov, next trading day 30 Nov, `model_trained_on` 2026-11-26T16:14:53 = registry `created`; Direction_1d `logistic` p_up 0.538 (NOT SURE), Trend_Up `calibrated_rule` p_up 0.876 (UP). Labelled an operational prediction, not a new evaluation result. |
| 3 | "All four bundled log entries predate retraining" | Log now has **6 entries**: the earliest 4 predate the final retraining; the 2 most recent (logged 2026-11-28, 27 Nov close) were produced by the **final registered models** (`logistic`, `calibrated_rule`, `model_trained_on` 2026-11-26T16:14:53 = registry). Framed as operational records, not evaluation. |

**Framing safeguard applied:** the live 27 Nov→30 Nov prediction is explicitly documented as an *operational signal from the existing V2 models*, not as a new evaluation result or evidence of improved performance. The frozen 2,086-row evaluation snapshot remains the basis for every reported metric.

---

## 6. Actual pytest results

Run from the project directory. The project's own `.venv` is a **Windows** environment and its executables cannot run through the Linux desktop bridge, so the suite was reproduced in a clean Linux venv (Ubuntu, CPython 3.10.12, pytest 9.2.0, `fastparquet` as the parquet engine). Collection is restricted to `tests/` by `pytest.ini`.

```
258 tests collected, 0 collection errors
257 passed, 1 skipped, 2 warnings in 28.45s
```

- **1 skipped** = `test_fetch_and_sentiment.py::...finbert...` — intentionally skipped (downloads the ~440 MB FinBERT model).
- **2 warnings** = benign pandas `FutureWarning` (concat with empty/all-NA) in `fetch_news.py` and `sentiment_scorer.py`; not failures.
- Control run without a parquet engine reproduced the documented "252 passed, 5 failed (missing pyarrow), 1 skipped"; installing a parquet engine yields the clean result. Three independent runs all returned **257 passed / 1 skipped**.
- This matches the user's own authoritative Windows `.venv` run recorded in the docs (257 passed, 1 skipped, 33.19 s; the time differs only by hardware/OS).

---

## 7. V2 evaluation artifacts — PRESERVED (confirmed)

All 12 `reports/v2_*.csv` files, `reports/final_corrected_results_2026-11-28.md` tables (sections 2–7, numbers unchanged), and `reports/validation_evidence_2026-11-26/results.json` are **byte-identical** to their pre-audit state (MD5 verified before and after the test runs and the doc edits). The models, registry, per-target scalers, the final dataset parquet, the latest-prediction JSON, and the prediction log were also confirmed byte-identical to the pre-audit backup — the test runs wrote nothing to tracked artifacts (tests use temp dirs).

V2 CSV MD5 (unchanged throughout):

```
4e966c222f9ba34019abcd150a659462  v2_backtest_summary.csv
2078ea4c2cb85dc18c3c80c7574e5cbf  v2_data_quality_log.csv
8f32402d2463c6e2bd36eecec024a626  v2_model_metrics.csv
a35de201f70d8074c75cb4407969912b  v2_nested_selection.csv
33cdc2672681e78301385cbdcb594683  v2_nonoverlap_robustness.csv
f02016eef20057d020b68ed4e0fd1374  v2_normalization_table.csv
0b3fb18e9d16ded8c1895660c8f393b4  v2_paired_comparisons.csv
040f4dbc5ea2cdee206c47325eac31e6  v2_regression_metrics.csv
9b4fd36c6308147e6b6bb7d8593c176f  v2_regression_yearly.csv
8ad7b1e0abe6815607529a259b9496ce  v2_stationarity_report.csv
4ca56323b9550ba40c6e1a8afccd85c1  v2_yearly_accuracy.csv
8f8679ca38dc9edfd839a41adbe060b3  v2_yearly_performance.csv
```

---

## 8. Open / unresolved items

- **`prediction_log_scored.csv`** has not been regenerated since the refresh (`python -m src.prediction_log`); the 25 Nov-close rows are now scorable. This is operational housekeeping, not a submission blocker.
- **Normalized dataset, `data/exports/*.csv`, walk-forward and backtest tables, and `v2_*` copies** still correspond to the frozen 2,086-row snapshot by design — this is correct and is now documented as such.
- **Test environment note:** the authoritative pass/skip counts are the user's own Windows `.venv` run; the Linux reproduction corroborates them. If an examiner requires the run inside the project's own `.venv`, re-run `python -m pytest -q` on Windows (expected: 257 passed, 1 skipped).

---

## 9. Interface consolidation — Streamlit removed (added 28 Nov 2026)

**Decision (user-approved):** keep a single primary interface — the local web application `python -m src.serve` (serving `frontend/`) — and remove the Streamlit dashboard.

**Verification before removal**
- The web app serves `frontend/` plus one JSON endpoint `/api/summary`, built by `src/api_data.build_summary`, which reads the project's own output files and the V2 metric/registry artifacts dynamically — no hardcoded result values (confirmed in `src/api_data.py` and `frontend/app.js`).
- Live test of `python -m src.serve`: `GET /` -> 200 (index.html), `GET /api/summary` -> 200 (112 KB JSON), `POST` -> 405 (read-only). Payload carried the current data: latest prediction 27 Nov -> 30 Nov (Direction_1d logistic NOT SURE p_up 0.538; Trend_Up calibrated_rule UP p_up 0.876), price to 27 Nov (close 1,382.60, 250-day series), registry (40 features; best = logistic / calibrated_rule), 18 walk-forward rows, 34 backtest, 10 regression, 126 yearly, 6 forward-test rows, `notes: []`.
- **Essential-feature checklist — all present in the web app:** latest prediction; Direction_1d; Trend_Up; model information (registry + model names); model evaluation results (walk-forward, per-year, non-overlap, paired, regression); historical performance + charts (price+SMA20 chart, backtest table, forward-test table); data freshness + prediction warnings (banner from `notes`, `latest.warning`, and a stale-price check).
- `streamlit` and `plotly` were confirmed to be imported **only** by `app/reliance_dashboard.py` — no `src/` module, test, or the frontend uses them.

**Feature deltas (Streamlit-only extras not carried over; none are in the essential checklist):** candlestick chart with SMA50/Bollinger-band overlays and a volume sub-panel; a sentiment-over-time chart with a topic filter; an interactive equity-curve chart with strategy multiselect; a normalization-table viewer; and an in-app "Refresh" button. The web app conveys the same underlying information through indicator readings, tables, a price+SMA20 chart, and its read-only design; data refresh is done via the CLI `python -m src.predict_next_day --refresh` (the web server is intentionally read-only).

**Backups before removal:** `app/reliance_dashboard.py` is preserved in the full snapshot `_backup_pre_final_audit_2026-11-28\reliance-sentiment-ml\app\reliance_dashboard.py` and as a dedicated labelled copy `_backup_pre_final_audit_2026-11-28\reliance_dashboard.py.removed_2026-11-28` (both MD5 `d732d6072580495008bcf79cf6ac0f32`).

**Changes made**
- Removed `app/reliance_dashboard.py` and the now-empty `app/` folder.
- `requirements.txt`: removed the `# dashboard` block (`streamlit>=1.35`, `plotly>=5.20`) after confirming no other component needs them.
- `README.md`: removed the `streamlit run ...` quickstart line and the `app/reliance_dashboard.py` structure entry; updated three inline references so the single documented UI is `python -m src.serve`. No `streamlit`/`plotly`/`dashboard` references remain.

**Tests after removal:** `257 passed, 1 skipped` (no regression). Web app re-tested after removal: `GET /` 200, `GET /api/summary` 200 with live data.

**Primary interface (single, documented):** `python -m src.serve`  ->  http://127.0.0.1:8000

---

*Research output only; not investment advice.*
