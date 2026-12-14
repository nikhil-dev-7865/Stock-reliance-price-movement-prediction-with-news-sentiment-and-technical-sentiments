"""Hyperparameter tuning that cannot flatter the result (nested walk-forward).

    python -m src.tune_models                       # both targets, all models (about 5 - 10 minutes)
    python -m src.tune_models --targets Trend_Up --models logistic lightgbm

For every test year of the normal walk-forward test (train_model.py):

  1. the training rows (everything before that year, minus the purge) are cut again in time order into
     `tuning.inner_splits` expanding windows, with a `purge_days` gap between each inner train and
     validation part;
  2. every setting in `tuning.grids[model]` is fitted on the inner-train part (scaler fitted on that part
     only) and scored on the inner-validation part with log loss;
  3. the setting with the lowest mean log loss wins (ties: the first one, the simplest);
  4. only then is the model fitted on all training rows with that setting and tested on the year.

The test year never influences the choice (tests/test_tune_models.py checks this), so the "tuned" numbers are
as honest as the untuned ones. Both versions are written side by side: `<model>` (the settings in
train_model.make_model) and `<model>_tuned`.

Why log loss: with next-day direction the accuracy of every setting is within noise of 50 %, while log loss
shows which setting overfits (above 0.693 = worse than knowing nothing).

Outputs: data/processed/reliance_tuned_metrics.csv, reliance_tuned_params.csv (setting chosen per year;
if it jumps around, tuning is fitting noise), reliance_tuned_predictions.parquet.
The live signal (predict_next_day.py) keeps using models/model_registry.json; tuning is an experiment.
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import TimeSeriesSplit

from .build_features import TARGETS, load_dataset
from .config import load_config, path_of
from .normalize import from_config
from .train_model import evaluate, make_folds, make_model

log = logging.getLogger(__name__)
EPS = 1e-4


def inner_splits(n_rows: int, n_splits: int, gap: int):
    """Expanding-window splits in time order with a gap between train and validation."""
    return list(TimeSeriesSplit(n_splits=n_splits, gap=gap).split(np.arange(n_rows)))


def _fit_predict(name: str, params: dict, Xa: pd.DataFrame, ya: np.ndarray, Xb: pd.DataFrame, cfg: dict, seed: int) -> np.ndarray:
    norm = from_config(cfg).fit(Xa)                                   # scaler sees the training part only
    clf = make_model(name, seed)
    if params:
        clf.set_params(**params)
    return clf.fit(norm.transform(Xa), ya).predict_proba(norm.transform(Xb))[:, 1]


def select_params(name: str, grid: list[dict], X: pd.DataFrame, y: np.ndarray, cfg: dict, seed: int = 42):
    """Index of the best setting in `grid` and the mean inner log loss of every setting."""
    t = cfg["tuning"]
    splits = inner_splits(len(X), t["inner_splits"], cfg["validation"]["purge_days"])
    scores = []
    for params in grid:
        losses = []
        for a, b in splits:
            proba = _fit_predict(name, params, X.iloc[a], y[a], X.iloc[b], cfg, seed)
            losses.append(log_loss(y[b], np.clip(proba, EPS, 1 - EPS), labels=[0, 1]))
        scores.append(float(np.mean(losses)))
    return int(np.argmin(scores)), scores


def tuned_walk_forward(df: pd.DataFrame, features: list[str], target: str, model_names: list[str], cfg: dict):
    """Returns (predictions, chosen settings) in the layout of train_model.walk_forward / evaluate()."""
    seed = cfg["validation"]["random_state"]
    labelled = df.dropna(subset=[target])
    folds = make_folds(labelled.index, cfg["validation"]["first_test_year"], cfg["validation"]["purge_days"],
                       cfg["validation"]["min_train_rows"])
    if not folds:
        raise RuntimeError(f"no walk-forward fold has enough training rows for {target}")
    rows, chosen = [], []
    for year, tr, te in folds:
        train, test = labelled.iloc[tr], labelled.iloc[te]
        ytr, yte = train[target].astype(int).to_numpy(), test[target].astype(int).to_numpy()
        for name in model_names:
            grid = cfg["tuning"]["grids"][name]
            best, scores = select_params(name, grid, train[features], ytr, cfg, seed)
            for label, params in ((name, {}), (f"{name}_tuned", grid[best])):
                proba = _fit_predict(name, params, train[features], ytr, test[features], cfg, seed)
                rows.append(pd.DataFrame({"date": test.index, "target": target, "model": label, "fold_year": year,
                                          "y_true": yte, "proba": proba, "pred": (proba >= 0.5).astype(int)}))
            chosen.append({"target": target, "fold_year": year, "model": name, "setting": str(grid[best]),
                           "setting_index": best, "inner_log_loss": scores[best], "inner_log_loss_worst": max(scores)})
        log.info("%s %d done", target, year)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(chosen)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--targets", nargs="+", choices=TARGETS, default=TARGETS)
    parser.add_argument("--models", nargs="+", default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    df, spec = load_dataset(cfg)
    model_names = args.models or [m for m in cfg["models"] if m in cfg["tuning"]["grids"]]

    parts, chosen = [], []
    for target in args.targets:
        p, c = tuned_walk_forward(df, spec["features"], target, model_names, cfg)
        parts.append(p)
        chosen.append(c)
    preds, params = pd.concat(parts, ignore_index=True), pd.concat(chosen, ignore_index=True)
    metrics = evaluate(preds, cfg["validation"]["confidence"], cfg)
    preds.to_parquet(path_of(cfg, "tuned_predictions", make_parent=True), index=False)
    metrics.to_csv(path_of(cfg, "tuned_metrics", make_parent=True), index=False)
    params.to_csv(path_of(cfg, "tuned_params", make_parent=True), index=False)

    for target in args.targets:
        up = float(preds[(preds["target"] == target) & (preds["model"] == model_names[0])]["y_true"].mean())
        print(f"\n=== {target}: untuned vs tuned (nested walk-forward; always guessing UP = {up:.1%}; log loss 0.693 = knows nothing) ===")
        sub = metrics[metrics["target"] == target].set_index("model")
        rows = []
        for name in model_names:
            a, b = sub.loc[name], sub.loc[f"{name}_tuned"]
            rows.append({"model": name, "acc": a["accuracy"], "acc_tuned": b["accuracy"], "auc": a["roc_auc"], "auc_tuned": b["roc_auc"]})
        print(pd.DataFrame(rows).round(4).to_string(index=False))
        counts = params[params["target"] == target].groupby("model")["setting"].nunique()
        print("different settings chosen over the years (1 = stable):", counts.to_dict())
    print(f"\nsaved: {path_of(cfg, 'tuned_metrics')}, {path_of(cfg, 'tuned_params')}")


if __name__ == "__main__":
    main()
