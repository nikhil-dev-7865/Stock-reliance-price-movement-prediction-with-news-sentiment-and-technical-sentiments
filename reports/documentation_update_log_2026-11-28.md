# Documentation and artifact alignment — 28 Nov 2026

- Made corrected V2 the canonical README/report result set.
- Updated README model metrics, paired comparison, confidence intervals, stationarity summary, regression summary, backtest values, target-specific scaler row counts and known limitations.
- Preserved the original V0-to-interim-V1 comparison report and its CSVs; renamed the side-by-side CSVs with `_v1_interim` suffixes and added an explicit historical-only notice.
- Generated V2 report copies from the saved `data/processed/` tables.
- Recomputed the 44-row stationarity table from the corrected 2,086-row exported dataset using ADF (AIC autolag) and KPSS (constant regression, automatic lags).
- Added `pytest.ini` so pytest does not collect duplicate modules from the retained dated backup directory. The backup itself is preserved.
- Copied the corrected-data four-scaler audit into `reports/`.
- No model, scaler, feature pipeline, prediction log or model registry was modified.

## Validation in this environment

- `python -m compileall -q src app tests`: passed.
- `python -m pytest -q`: 252 passed, 5 failed due solely to missing `pyarrow`, 1 skipped.
- `pyarrow>=15.0` is declared in `requirements.txt`; installation could not be completed in this offline audit environment.
- The bundled latest prediction JSON is a historical 25 Nov 2026 snapshot and must be refreshed before it is used as a current signal.
