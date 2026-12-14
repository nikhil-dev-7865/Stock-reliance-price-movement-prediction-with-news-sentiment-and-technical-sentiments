#!/usr/bin/env python
"""Raw features vs Min-Max normalization: a fair walk-forward accuracy comparison.

Academic experiment (read-only). It reuses the project's own walk-forward pipeline and changes
ONE thing between the two runs: whether the per-fold Min-Max scaler is applied.

    Experiment A - "raw":    the classifier is fitted on the original, unscaled features.
    Experiment B - "minmax": the project's MinMaxScaler is fitted on the TRAIN rows of each fold
                             only and applied (with clipping) to that fold's train and test rows.

Everything else is taken straight from the production code and is therefore identical between A and B:
the dataset, the feature set, the target definitions, the chronological walk-forward folds
(src.train_model.make_folds), the models and hyper-parameters (src.train_model.make_model), the random
seed, the missing-value handling (df.dropna(subset=[target])) and the metric computation
(src.train_model.evaluate with src.intervals.IntervalEngine).

The script writes ONLY into its own folder (reports/normalization_comparison/). It never retrains or
overwrites a production model, scaler, dataset, report, prediction JSON or log.

Usage (each walk stage is cached so a slow machine can run them one at a time):

    python reports/normalization_comparison/normalization_comparison.py all        # run everything
    python reports/normalization_comparison/normalization_comparison.py walk raw Direction_1d
    python reports/normalization_comparison/normalization_comparison.py walk minmax Trend_Up
    python reports/normalization_comparison/normalization_comparison.py combine     # build the tables
"""
from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CACHE = HERE / "_cache"
ROOT = HERE.parents[1]                     # reports/normalization_comparison -> project root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config                       # noqa: E402
from src.build_features import load_dataset              # noqa: E402
from src.normalize import from_config                    # noqa: E402
from src.train_model import make_folds, make_model, models_for, evaluate  # noqa: E402
from src.intervals import IntervalEngine                 # noqa: E402

ML_MODELS = ["logistic", "random_forest", "adaboost", "bagging", "lightgbm"]
TARGETS = ["Direction_1d", "Trend_Up"]
CONFIGS = {"raw": False, "minmax": True}                 # label -> apply_normalization
MODEL_LABEL = {"logistic": "Logistic Regression", "random_forest": "Random Forest",
               "adaboost": "AdaBoost", "bagging": "Bagging", "lightgbm": "LightGBM"}


def assert_finite(X: pd.DataFrame) -> None:
    v = X.to_numpy(dtype=float)
    if not np.isfinite(v).all():
        bad = X.columns[~np.isfinite(v).all(axis=0)].tolist()
        raise ValueError(f"non-finite values in feature columns {bad}")


def run_walk_forward(df, features, target, cfg, normalize):
    """Mirror of src.train_model.walk_forward for the 5 ML models, with normalization as the only toggle."""
    seed = cfg["validation"]["random_state"]
    labelled = df.dropna(subset=[target])
    folds = make_folds(labelled.index, cfg["validation"]["first_test_year"],
                       cfg["validation"]["purge_days"], cfg["validation"]["min_train_rows"])
    if not folds:
        raise RuntimeError(f"no walk-forward fold has enough training rows for {target}")
    rows, fold_info, warn_log = [], [], []
    for year, tr, te in folds:
        train, test = labelled.iloc[tr], labelled.iloc[te]
        ytr = train[target].astype(int).to_numpy()
        yte = test[target].astype(int).to_numpy()
        assert_finite(train[features])
        assert_finite(test[features])
        if normalize:
            norm = from_config(cfg).fit(train[features])        # fitted on TRAIN rows only
            Xtr, Xte = norm.transform(train[features]), norm.transform(test[features])
        else:
            Xtr, Xte = train[features].copy(), test[features].copy()   # raw, unscaled
        fold_info.append({"target": target, "fold_year": year, "n_train": int(len(train)),
                          "n_test": int(len(test)), "train_start": str(train.index[0].date()),
                          "train_end": str(train.index[-1].date()), "test_start": str(test.index[0].date()),
                          "test_end": str(test.index[-1].date())})
        for name in models_for(target, ML_MODELS):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                clf = make_model(name, seed).fit(Xtr, ytr)
                proba = clf.predict_proba(Xte)[:, 1]
            for wi in caught:
                warn_log.append({"config": "minmax" if normalize else "raw", "target": target, "model": name,
                                 "fold_year": year, "warning": wi.category.__name__, "message": str(wi.message)[:300]})
            rows.append(pd.DataFrame({"date": test.index, "target": target, "model": name, "fold_year": year,
                                      "y_true": yte, "proba": proba, "pred": (proba >= 0.5).astype(int)}))
        up = int(ytr.mean() >= 0.5)                           # scale-invariant baseline, identical in A and B
        rows.append(pd.DataFrame({"date": test.index, "target": target, "model": "always_up", "fold_year": year,
                                  "y_true": yte, "proba": float(up), "pred": up}))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(fold_info), pd.DataFrame(warn_log)


def cmd_walk(config_label, target):
    assert config_label in CONFIGS and target in TARGETS
    CACHE.mkdir(exist_ok=True)
    cfg = load_config()
    df, spec = load_dataset(cfg)
    preds, folds, warns = run_walk_forward(df, spec["features"], target, cfg, CONFIGS[config_label])
    preds.to_parquet(CACHE / f"preds_{config_label}_{target}.parquet", index=False)
    folds.to_csv(CACHE / f"folds_{config_label}_{target}.csv", index=False)
    warns.to_csv(CACHE / f"warns_{config_label}_{target}.csv", index=False)
    print(f"cached {config_label}/{target}: {len(preds)} prediction rows, {len(folds)} folds, {len(warns)} warnings")


def paired_difference(engine, target, raw_g, mm_g):
    """Paired minmax - raw accuracy difference on identical test dates, with the project's block-bootstrap CI."""
    raw_g = raw_g.sort_values("date", kind="stable")
    mm_g = mm_g.sort_values("date", kind="stable")
    assert np.array_equal(raw_g["date"].to_numpy(), mm_g["date"].to_numpy()), "dates differ between raw and minmax"
    assert np.array_equal(raw_g["y_true"].to_numpy(), mm_g["y_true"].to_numpy()), "labels differ between raw and minmax"
    a = (mm_g["y_true"].to_numpy() == mm_g["pred"].to_numpy()).astype(float)    # minmax correctness
    b = (raw_g["y_true"].to_numpy() == raw_g["pred"].to_numpy()).astype(float)  # raw correctness
    years = mm_g["fold_year"].to_numpy()
    low, high = engine.difference(target, a, b, years)         # CI of (a - b) = minmax - raw
    return float(a.mean() - b.mean()), float(low), float(high), int(len(a))


def cmd_combine():
    cfg = load_config()
    conf = cfg["validation"]["confidence"]
    engine = IntervalEngine(cfg)
    df, spec = load_dataset(cfg)
    features = spec["features"]

    preds, folds_all, warns_all = {}, [], []
    for label in CONFIGS:
        parts = []
        for target in TARGETS:
            f = CACHE / f"preds_{label}_{target}.parquet"
            if not f.exists():
                raise SystemExit(f"missing cache {f.name}; run:  walk {label} {target}")
            parts.append(pd.read_parquet(f))
            folds_all.append(pd.read_csv(CACHE / f"folds_{label}_{target}.csv").assign(config=label))
            wf = CACHE / f"warns_{label}_{target}.csv"
            try:
                w = pd.read_csv(wf)
            except pd.errors.EmptyDataError:
                w = pd.DataFrame()
            if len(w):
                warns_all.append(w)
        preds[label] = pd.concat(parts, ignore_index=True)

    metrics = {label: evaluate(preds[label], conf, cfg).assign(config=label) for label in CONFIGS}

    # ---- fairness checks: A vs B must share dates, labels, folds ----
    checks = {}
    for target in TARGETS:
        rd = preds["raw"].query("target==@target and model=='logistic'").sort_values("date")
        md = preds["minmax"].query("target==@target and model=='logistic'").sort_values("date")
        checks[target] = {
            "same_test_dates": bool(np.array_equal(rd["date"].to_numpy(), md["date"].to_numpy())),
            "same_labels": bool(np.array_equal(rd["y_true"].to_numpy(), md["y_true"].to_numpy())),
            "n_test_days": int(len(rd)),
            "fold_years": sorted(int(y) for y in rd["fold_year"].unique()),
        }
    for label in preds:
        assert preds[label]["proba"].notna().all(), f"NaN proba in {label}"

    keep = ["config", "target", "model", "n_test_days", "accuracy", "precision", "recall", "f1", "roc_auc",
            "acc_ci_low", "acc_ci_high", "up_share_in_test"]
    metrics_long = pd.concat([metrics["raw"], metrics["minmax"]], ignore_index=True)
    metrics_long = metrics_long[metrics_long["model"].isin(ML_MODELS + ["always_up"])][keep].copy()
    metrics_long["model_name"] = metrics_long["model"].map(lambda m: MODEL_LABEL.get(m, m))

    acc_rows = []
    for target in TARGETS:
        for model in ML_MODELS:
            ra = metrics["raw"].query("target==@target and model==@model")["accuracy"].iloc[0]
            ma = metrics["minmax"].query("target==@target and model==@model")["accuracy"].iloc[0]
            diff, lo, hi, n = paired_difference(engine, target,
                                                preds["raw"].query("target==@target and model==@model"),
                                                preds["minmax"].query("target==@target and model==@model"))
            acc_rows.append({"target": target, "model": model, "model_name": MODEL_LABEL[model],
                             "n_test_days": n, "raw_accuracy_pct": round(100 * ra, 2),
                             "minmax_accuracy_pct": round(100 * ma, 2),
                             "difference_pp": round(100 * (ma - ra), 2),
                             "paired_diff_pp": round(100 * diff, 2),
                             "diff_ci_low_pp": round(100 * lo, 2), "diff_ci_high_pp": round(100 * hi, 2),
                             "excludes_zero": bool(lo > 0 or hi < 0)})
    acc_cmp = pd.DataFrame(acc_rows)

    acc_cmp.to_csv(HERE / "normalization_accuracy_comparison.csv", index=False)
    metrics_long.to_csv(HERE / "normalization_metrics_comparison.csv", index=False)
    pd.concat(folds_all, ignore_index=True).drop_duplicates(["config", "target", "fold_year"]).to_csv(
        HERE / "fold_dates.csv", index=False)
    warns_df = pd.concat(warns_all, ignore_index=True) if warns_all else pd.DataFrame(
        columns=["config", "target", "model", "fold_year", "warning", "message"])
    warns_df.to_csv(HERE / "convergence_warnings.csv", index=False)

    meta = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_rows": int(len(df)), "dataset_first_date": str(df.index[0].date()),
        "dataset_last_date": str(df.index[-1].date()), "n_features": len(features), "features": features,
        "labelled_rows": {t: int(df[t].notna().sum()) for t in TARGETS},
        "models": ML_MODELS, "targets": TARGETS,
        "normalization": {"method": cfg["normalization"]["method"], "clip": cfg["normalization"]["clip"]},
        "validation": {k: cfg["validation"][k] for k in ("first_test_year", "purge_days", "min_train_rows",
                                                          "confidence", "random_state")},
        "fairness_checks": checks, "convergence_warnings_total": int(len(warns_df)),
        "convergence_warnings_by_config_model": {f"{c}/{m}": int(n) for (c, m), n in
                                                 warns_df.groupby(["config", "model"]).size().items()} if len(warns_df) else {},
    }
    (HERE / "run_metadata.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    print(f"Dataset: {meta['dataset_rows']} rows {meta['dataset_first_date']}..{meta['dataset_last_date']}, "
          f"{meta['n_features']} features. Labelled: {meta['labelled_rows']}")
    print(f"Fairness: {json.dumps(checks)}")
    print(f"Convergence warnings: {len(warns_df)} total; {meta['convergence_warnings_by_config_model']}")
    for target in TARGETS:
        print(f"\n=== {target} ===")
        print(acc_cmp[acc_cmp["target"] == target][
            ["model_name", "raw_accuracy_pct", "minmax_accuracy_pct", "difference_pp",
             "diff_ci_low_pp", "diff_ci_high_pp", "excludes_zero"]].to_string(index=False))
    print("\nWrote: normalization_accuracy_comparison.csv, normalization_metrics_comparison.csv, "
          "fold_dates.csv, convergence_warnings.csv, run_metadata.json")


def main(argv):
    if not argv or argv[0] == "all":
        for label in CONFIGS:
            for target in TARGETS:
                cmd_walk(label, target)
        cmd_combine()
    elif argv[0] == "walk":
        cmd_walk(argv[1], argv[2])
    elif argv[0] == "combine":
        cmd_combine()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
