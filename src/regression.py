"""Walk-forward regression of the future RETURN (stationary target) instead of the up/down label.

    python -m src.regression                              # fwd_ret_1d and fwd_ret_10d, all regressors
    python -m src.regression --targets fwd_ret_1d --models ridge lightgbm
    python -m src.regression --exclude-spread             # same run without the price-spread features (comparison)

Same rules as the classifiers (train_model.py): for each test year Y the model is trained on all rows before Y
(minus `purge_days` rows), the scaler is fitted on those rows only, and nothing from year Y is seen.

The target is a percentage return, so it has no price-level drift. During training it is winsorized at the
`regression.clip_quantiles` of the TRAINING rows (a few huge days otherwise dominate a squared-error fit);
the test returns are never clipped.

Baselines (the honest yardstick - a model has to beat both):
    zero        always predicts a 0 % return
    train_mean  predicts the mean return of the training rows (the "drift" the models should not just copy)

Metrics per target and model (out-of-sample, all test years pooled):
    mae, rmse            error in return units (0.01 = 1 %)
    rmse_vs_zero         rmse / rmse of "zero" (below 1 = better than predicting nothing)
    r2_oos               1 - SSE / SSE_zero (the out-of-sample R squared against "zero"; negative = worse than nothing)
    corr, spearman       linear and rank correlation of prediction and real return (with p-values)
    hit_rate             share of days where sign(prediction) == sign(real return); `up_share` is the always-UP score
    long_short_mean      mean of sign(prediction) * real return per day (before any cost; research number only)

Outputs: data/processed/reliance_regression_metrics.csv, reliance_regression_predictions.parquet,
reliance_regression_yearly.csv. Research only: the live signal (predict_next_day.py) is not changed.
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from .build_features import SPREAD_FEATURES, load_dataset
from .config import load_config, path_of
from .normalize import from_config
from .train_model import make_folds

log = logging.getLogger(__name__)
BASELINES = ["zero", "train_mean"]
REG_TARGETS = ["fwd_ret_1d", "fwd_ret_10d"]


# --------------------------------------------------------------------------- models
def make_regressor(name: str, seed: int = 42):
    if name == "ridge":
        return Ridge(alpha=10.0, random_state=seed)
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=300, min_samples_leaf=30, max_depth=6, max_features="sqrt",
                                     n_jobs=-1, random_state=seed)
    if name == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMRegressor(n_estimators=150, learning_rate=0.03, num_leaves=4, min_child_samples=100,
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
                                 random_state=seed, verbose=-1, n_jobs=-1)
    raise ValueError(f"unknown regressor {name!r}")


def winsorize(y: np.ndarray, quantiles: tuple[float, float]) -> np.ndarray:
    """Clip to quantiles of `y` itself (call it on training returns only)."""
    low, high = np.quantile(y, quantiles)
    return np.clip(y, low, high)




# --------------------------------------------------------------------------- walk-forward
def walk_forward_regression(df: pd.DataFrame, features: list[str], target: str, model_names: list[str], cfg: dict) -> pd.DataFrame:
    seed = cfg["validation"]["random_state"]
    quant = tuple(cfg["regression"]["clip_quantiles"])
    labelled = df.dropna(subset=[target])
    folds = make_folds(labelled.index, cfg["validation"]["first_test_year"], cfg["validation"]["purge_days"],
                       cfg["validation"]["min_train_rows"])
    if not folds:
        raise RuntimeError(f"no walk-forward fold has enough training rows for {target}")
    rows = []
    for year, tr, te in folds:
        train, test = labelled.iloc[tr], labelled.iloc[te]
        ytr, yte = train[target].to_numpy(dtype=float), test[target].to_numpy(dtype=float)
        ytr_fit = winsorize(ytr, quant)
        norm = from_config(cfg).fit(train[features])                       # TRAIN rows only
        Xtr, Xte = norm.transform(train[features]), norm.transform(test[features])

        def add(model: str, pred: np.ndarray) -> None:
            rows.append(pd.DataFrame({"date": test.index, "target": target, "model": model, "fold_year": year,
                                      "y_true": yte, "pred": pred}))

        for name in model_names:
            add(name, make_regressor(name, seed).fit(Xtr, ytr_fit).predict(Xte))
        add("zero", np.zeros(len(test)))
        add("train_mean", np.full(len(test), float(ytr.mean())))
    return pd.concat(rows, ignore_index=True)


# --------------------------------------------------------------------------- metrics
def _safe_corr(fn, a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return (np.nan, np.nan)
    r, p = fn(a, b)
    return (float(r), float(p))


def evaluate_regression(preds: pd.DataFrame) -> pd.DataFrame:
    out = []
    for target, gt in preds.groupby("target", sort=False):
        zero = gt[gt["model"] == "zero"]
        sse_zero = float(((zero["y_true"] - zero["pred"]) ** 2).sum())
        rmse_zero = float(np.sqrt(sse_zero / len(zero)))
        for model, g in gt.groupby("model", sort=False):
            y, p = g["y_true"].to_numpy(), g["pred"].to_numpy()
            err = y - p
            sse = float((err ** 2).sum())
            r, rp = _safe_corr(stats.pearsonr, p, y)
            s, sp = _safe_corr(stats.spearmanr, p, y)
            sign = np.sign(p)
            out.append({
                "target": target, "model": model, "n_test_days": len(g),
                "mae": float(np.abs(err).mean()), "rmse": float(np.sqrt(sse / len(g))),
                "rmse_vs_zero": float(np.sqrt(sse / len(g)) / rmse_zero),
                "r2_oos": 1 - sse / sse_zero,
                "corr": r, "corr_p": rp, "spearman": s, "spearman_p": sp,
                "hit_rate": float((sign == np.sign(y)).mean()) if model not in BASELINES else np.nan,
                "up_share": float((y > 0).mean()),
                "long_short_mean": float((sign * y).mean()) if model not in BASELINES else np.nan,
            })
    return pd.DataFrame(out)


def yearly_regression(preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (target, model, year), g in preds.groupby(["target", "model", "fold_year"], sort=False):
        zero = preds[(preds["target"] == target) & (preds["model"] == "zero") & (preds["fold_year"] == year)]
        sse = float(((g["y_true"] - g["pred"]) ** 2).sum())
        sse_zero = float((zero["y_true"] ** 2).sum())
        rows.append({"target": target, "model": model, "fold_year": year, "r2_oos": 1 - sse / sse_zero,
                     "corr": _safe_corr(stats.pearsonr, g["pred"].to_numpy(), g["y_true"].to_numpy())[0]})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- command line
def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--targets", nargs="+", choices=REG_TARGETS, default=REG_TARGETS)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--exclude-spread", action="store_true", help="drop the price-spread features (comparison run)")
    parser.add_argument("--no-save", action="store_true", help="print only, do not overwrite the output files")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    model_names = args.models or cfg["regression"]["models"]
    df, spec = load_dataset(cfg)
    features = [f for f in spec["features"] if not (args.exclude_spread and f in SPREAD_FEATURES)]
    log.info("%d features%s, regressors = %s", len(features), " (without spread features)" if args.exclude_spread else "", model_names)

    preds = pd.concat([walk_forward_regression(df, features, t, model_names, cfg) for t in args.targets], ignore_index=True)
    metrics = evaluate_regression(preds)
    if not args.no_save:
        preds.to_parquet(path_of(cfg, "regression_predictions", make_parent=True), index=False)
        metrics.to_csv(path_of(cfg, "regression_metrics", make_parent=True), index=False)
        yearly_regression(preds).to_csv(path_of(cfg, "regression_yearly", make_parent=True), index=False)
    show = ["model", "n_test_days", "mae", "rmse", "rmse_vs_zero", "r2_oos", "corr", "corr_p", "hit_rate", "up_share", "long_short_mean"]
    for t in args.targets:
        print(f"\n=== {t}  (walk-forward, out-of-sample) ===")
        print(metrics[metrics["target"] == t][show].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
