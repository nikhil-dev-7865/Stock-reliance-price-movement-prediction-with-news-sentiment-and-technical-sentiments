"""Train and test the classifiers (normalization first, then the model).

    python -m src.train_model                       # both targets, all models, then final models
    python -m src.train_model --targets Trend_Up --models logistic lightgbm
    python -m src.train_model --no-final            # walk-forward test only

Pipeline for every fold and for the final models:

    raw features --FeatureNormalizer (fitted on TRAIN rows only)--> normalized features --> classifier

Walk-forward test: for each test year Y (first_test_year ... last year) the models are trained on all
labelled rows before Y (minus `purge_days` rows so labels that look 10 days ahead cannot overlap the
test year) and tested on year Y. Nothing from the test year reaches the scaler or the model.

Model selection is tested the same way (nested): the live model per target is the one with the best
walk-forward ROC-AUC, but quoting that winner's accuracy would be optimistic, because the winner was picked
on the same test years. So for every test year Y the algorithm is also chosen on the years BEFORE Y only
(an inner walk-forward on the training rows, ROC-AUC), and the chosen algorithm's predictions for Y are
scored. The pooled result is the row `nested_selection` in the metrics table: the honest estimate of the
whole "pick the best algorithm" procedure. `--no-nested` skips it.

Uncertainty: `acc_ci_low/high` is a 95 % moving-block bootstrap interval (block 10 days for Trend_Up, whose outcome windows
overlap, block 1 for Direction_1d; fixed seed; resampled inside each test year; see src/intervals.py). The old Wilson
interval, which counts every day as independent, is kept in `acc_wilson_low/high`. `--metrics-only` recomputes the metrics
and these tables from the saved walk-forward predictions without refitting any model.

Outputs
-------
data/processed/reliance_walkforward_predictions.parquet   every out-of-sample prediction
data/processed/reliance_model_metrics.csv                 accuracy, precision, recall, F1, ROC-AUC ...
data/processed/reliance_yearly_accuracy.csv               accuracy per test year (wide, as before)
data/processed/reliance_yearly_performance.csv            per target, model and test year: n, accuracy, 95 % block-bootstrap interval, edge vs always-UP, ROC-AUC
data/processed/reliance_paired_comparisons.csv            every model minus always-UP / minus the no-learning rule, paired block-bootstrap interval
data/processed/reliance_nonoverlap_robustness.csv         Trend_Up on non-overlapping 10-day samples, all 10 start days
data/processed/reliance_nested_selection.csv              which algorithm the nested selection chose for each test year
models/scaler_direction_1d.pkl, scaler_trend_up.pkl        scaler of each target's final models (fitted on that target's training rows)
models/reliance_<model>_<target>.joblib                   final classifiers
models/model_registry.json                                features, metrics and the best model per target
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from .build_features import TARGETS, load_dataset
from .config import load_config, path_of
from .intervals import IntervalEngine, nonoverlap_accuracy, settings as interval_settings, wilson_interval  # noqa: F401  (wilson_interval is re-exported)
from .normalize import from_config
from .rule_model import GapRuleModel

log = logging.getLogger(__name__)

SLUG = {"Direction_1d": "direction_1d", "Trend_Up": "trend_up"}
BASELINES = ["always_up", "simple_rule"]
TARGET_ONLY = {"calibrated_rule": "Trend_Up"}         # models that only make sense for one target
SHUFFLED = "logistic_shuffled"
NESTED = "nested_selection"                           # pseudo model: the algorithm chosen on earlier years only


# --------------------------------------------------------------------------- models
def models_for(target: str, model_names: list[str]) -> list[str]:
    return [m for m in model_names if TARGET_ONLY.get(m, target) == target]


def make_model(name: str, seed: int = 42):
    if name == "calibrated_rule":
        return GapRuleModel()
    if name == "logistic":
        return LogisticRegression(C=1.0, max_iter=2000, random_state=seed)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_features="sqrt", n_jobs=-1, random_state=seed)
    if name == "adaboost":
        return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=2), n_estimators=200, learning_rate=0.5, random_state=seed)
    if name == "bagging":
        return BaggingClassifier(estimator=DecisionTreeClassifier(max_depth=6, min_samples_leaf=5), n_estimators=100, n_jobs=-1, random_state=seed)
    if name == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8,
                                  subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, verbose=-1, n_jobs=-1)
    raise ValueError(f"unknown model {name!r}")


# --------------------------------------------------------------------------- walk-forward folds
def make_folds(index: pd.DatetimeIndex, first_test_year: int, purge: int, min_train: int):
    """List of (year, train_positions, test_positions) over a sorted, labelled index."""
    years = np.asarray(index.year)
    folds = []
    for year in sorted(set(years[years >= first_test_year])):
        test_pos = np.where(years == year)[0]
        before = np.where(index < pd.Timestamp(f"{year}-01-01"))[0]
        train_pos = before[:-purge] if purge else before
        if len(train_pos) >= min_train and len(test_pos):
            folds.append((int(year), train_pos, test_pos))
    return folds


def walk_forward(df: pd.DataFrame, features: list[str], target: str, model_names: list[str], cfg: dict,
                 shuffle_check: bool = True) -> pd.DataFrame:
    seed = cfg["validation"]["random_state"]
    labelled = df.dropna(subset=[target])
    folds = make_folds(labelled.index, cfg["validation"]["first_test_year"], cfg["validation"]["purge_days"],
                       cfg["validation"]["min_train_rows"])
    if not folds:
        raise RuntimeError(f"no walk-forward fold has enough training rows for {target}")
    rows = []
    rng = np.random.default_rng(seed)
    for year, tr, te in folds:
        train, test = labelled.iloc[tr], labelled.iloc[te]
        ytr, yte = train[target].astype(int).to_numpy(), test[target].astype(int).to_numpy()
        norm = from_config(cfg).fit(train[features])                  # TRAIN rows only
        Xtr, Xte = norm.transform(train[features]), norm.transform(test[features])

        def add(model: str, proba: np.ndarray) -> None:
            rows.append(pd.DataFrame({"date": test.index, "target": target, "model": model, "fold_year": year,
                                      "y_true": yte, "proba": proba, "pred": (proba >= 0.5).astype(int)}))

        for name in models_for(target, model_names):
            clf = make_model(name, seed).fit(Xtr, ytr)
            add(name, clf.predict_proba(Xte)[:, 1])
        if shuffle_check and "logistic" in model_names:               # labels in random order: must score ~ always-UP
            add(SHUFFLED, make_model("logistic", seed).fit(Xtr, rng.permutation(ytr)).predict_proba(Xte)[:, 1])
        add("always_up", np.full(len(test), float(ytr.mean() >= 0.5)))
        if target == "Trend_Up" and "dropout_gap" in features:
            add("simple_rule", (test["dropout_gap"].to_numpy() > 0).astype(float))
    return pd.concat(rows, ignore_index=True)


# --------------------------------------------------------------------------- metrics
def evaluate(preds: pd.DataFrame, confidence: float, cfg: dict | None = None) -> pd.DataFrame:
    """One row per target and model. `acc_ci_low/high` = 95 % moving-block bootstrap interval of the accuracy (blocks inside
    each test year; block 10 days for Trend_Up, 1 for Direction_1d); `acc_wilson_low/high` = the naive Wilson interval that
    counts every day as independent, kept for comparison. Neither changes the accuracy itself."""
    engine = IntervalEngine(cfg)
    out = []
    for (target, model), g in preds.groupby(["target", "model"], sort=False):
        g = g.sort_values("date", kind="stable")
        y, p, yhat = g["y_true"].to_numpy(), g["proba"].to_numpy(), g["pred"].to_numpy()
        n, correct = len(g), int((y == yhat).sum())
        low, high = wilson_interval(correct, n)
        ci_low, ci_high = engine.accuracy(target, (y == yhat).astype(float), g["fold_year"].to_numpy())
        sure = (p >= confidence) | (p <= 1 - confidence)
        is_baseline = model in BASELINES
        out.append({
            "target": target, "model": model, "n_test_days": n,
            "accuracy": correct / n, "acc_ci_low": ci_low, "acc_ci_high": ci_high,
            "acc_wilson_low": low, "acc_wilson_high": high, "ci_block_days": engine.block(target),
            "precision": precision_score(y, yhat, zero_division=0),
            "recall": recall_score(y, yhat, zero_division=0),
            "f1": f1_score(y, yhat, zero_division=0),
            "roc_auc": roc_auc_score(y, p) if len(np.unique(y)) > 1 and not model == "always_up" else np.nan,
            "up_share_in_test": float(y.mean()),
            "confident_accuracy": np.nan if is_baseline or sure.sum() == 0 else float((y[sure] == yhat[sure]).mean()),
            "confident_share_of_days": np.nan if is_baseline else float(sure.mean()),
        })
    table = pd.DataFrame(out)
    base = table[table["model"] == "always_up"].set_index("target")["accuracy"]
    table["edge_vs_always_up"] = table["accuracy"] - table["target"].map(base)
    return table


def yearly_accuracy(preds: pd.DataFrame) -> pd.DataFrame:
    acc = preds.assign(ok=(preds["y_true"] == preds["pred"]).astype(float)).groupby(["target", "model", "fold_year"])["ok"].mean()
    return acc.unstack("fold_year").reset_index()


def yearly_performance(preds: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Per target, model and test year: n, accuracy, 95 % block-bootstrap interval (blocks inside the year), edge vs always-UP
    of that year and ROC-AUC. Shows whether a pooled result is stable across market regimes."""
    engine = IntervalEngine(cfg)
    ordered = preds.sort_values("date", kind="stable")
    always = ordered[ordered["model"] == "always_up"].assign(ok=lambda d: (d["y_true"] == d["pred"]).astype(float)) \
        .groupby(["target", "fold_year"])["ok"].mean()
    rows = []
    for (target, model, year), g in ordered.groupby(["target", "model", "fold_year"], sort=False):
        ok = (g["y_true"] == g["pred"]).to_numpy().astype(float)
        low, high = engine.year_accuracy(target, int(year), ok)
        base = always.get((target, year), np.nan)
        rows.append({
            "target": target, "model": model, "fold_year": int(year), "n_days": len(g), "accuracy": float(ok.mean()),
            "acc_ci_low": low, "acc_ci_high": high, "ci_block_days": engine.block(target),
            "edge_vs_always_up": float(ok.mean() - base) if not np.isnan(base) else np.nan,
            "roc_auc": roc_auc_score(g["y_true"], g["proba"]) if g["y_true"].nunique() > 1 and model != "always_up" else np.nan,
        })
    return pd.DataFrame(rows)


def paired_comparisons(preds: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Accuracy of every model minus the accuracy of a baseline (always-UP; for Trend_Up also the no-learning rule) on the
    same days, with a 95 % paired block-bootstrap interval (the two series are resampled with the same blocks)."""
    engine = IntervalEngine(cfg)
    rows = []
    for target, tp in preds.groupby("target", sort=False):
        tp = tp.assign(ok=(tp["y_true"] == tp["pred"]).astype(float))
        wide = tp.pivot_table(index="date", columns="model", values="ok", aggfunc="first")
        years = tp.drop_duplicates("date").set_index("date")["fold_year"]
        baselines = [b for b in BASELINES if b in wide.columns]
        for model in wide.columns:
            if model.endswith("_shuffled"):
                continue
            for base in baselines:
                if model == base:
                    continue
                pair = wide[[model, base]].dropna().sort_index()
                if pair.empty:
                    continue
                a, b = pair[model].to_numpy(), pair[base].to_numpy()
                low, high = engine.difference(target, a, b, years.loc[pair.index].to_numpy())
                diff = float((a - b).mean())
                rows.append({"target": target, "model": model, "baseline": base, "n_days": len(pair),
                             "accuracy_model": float(a.mean()), "accuracy_baseline": float(b.mean()), "diff": diff,
                             "diff_ci_low": low, "diff_ci_high": high, "excludes_zero": bool(low > 0 or high < 0),
                             "ci_block_days": engine.block(target)})
    return pd.DataFrame(rows)


def nonoverlap_robustness(preds: pd.DataFrame, metrics: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Robustness check for the targets whose outcome windows overlap (Trend_Up): accuracy on every `step`-th day for each of
    the `step` start days. `offset_acc_min/max` is the sensitivity to the start day, NOT a confidence interval;
    `nonoverlap_ci_*` is a Wilson interval on the mean with n = the observations of one offset. The daily block-bootstrap
    result is repeated beside it for comparison."""
    engine = IntervalEngine(cfg)
    step = int(interval_settings(cfg)["nonoverlap_step_days"])
    daily = metrics.set_index(["target", "model"])
    rows = []
    for (target, model), g in preds.sort_values("date", kind="stable").groupby(["target", "model"], sort=False):
        if engine.block(target) <= 1 or model.endswith("_shuffled"):
            continue
        r = nonoverlap_accuracy((g["y_true"] == g["pred"]).to_numpy().astype(float), step, engine.level)
        d = daily.loc[(target, model)] if (target, model) in daily.index else None
        rows.append({
            "target": target, "model": model, "step_days": step, "offsets": r["offsets"],
            "n_per_offset_min": r["n_min"], "n_per_offset_max": r["n_max"],
            "nonoverlap_accuracy_mean": r["acc_mean"], "offset_acc_min": r["acc_min"], "offset_acc_max": r["acc_max"],
            "nonoverlap_ci_low": r["ci_low"], "nonoverlap_ci_high": r["ci_high"],
            "daily_accuracy": np.nan if d is None else d["accuracy"],
            "daily_ci_low": np.nan if d is None else d["acc_ci_low"], "daily_ci_high": np.nan if d is None else d["acc_ci_high"],
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- nested model selection
def nested_selection(df: pd.DataFrame, features: list[str], target: str, model_names: list[str], cfg: dict,
                     outer: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Honest estimate of "choose the best algorithm".

    For every test year Y of the outer walk-forward predictions `outer`:
      1. take the labelled rows before Y (the last `purge_days` are left out: their labels are not known yet on 1 Jan of Y),
      2. run an inner walk-forward on them (inner test years first_test_year-1 ... Y-1) for every candidate algorithm,
      3. choose the algorithm with the best pooled inner ROC-AUC,
      4. keep that algorithm's out-of-sample predictions for year Y.
    Returns (the kept predictions with model = "nested_selection", one row per year saying what was chosen and why).
    Nothing from year Y or later reaches the choice.
    """
    ncfg = cfg.get("nested_selection", {})
    inner_cfg = copy.deepcopy(cfg)
    inner_cfg["validation"]["first_test_year"] = ncfg.get("inner_first_test_year", cfg["validation"]["first_test_year"] - 1)
    inner_cfg["validation"]["min_train_rows"] = ncfg.get("inner_min_train_rows", 150)
    purge = cfg["validation"]["purge_days"]
    candidates = [m for m in models_for(target, model_names) if m in set(outer["model"])]
    labelled = df.dropna(subset=[target])
    kept, picks = [], []
    for year in sorted(int(y) for y in outer["fold_year"].unique()):
        before = labelled[labelled.index.year < year]
        known = before.iloc[:-purge] if purge else before
        pick = {"target": target, "fold_year": year, "chosen": None, "inner_auc": np.nan, "inner_folds": 0}
        try:
            inner = walk_forward(known, features, target, candidates, inner_cfg, shuffle_check=False)
        except RuntimeError:                                          # not enough history to choose
            picks.append(pick)
            continue
        inner = inner[inner["model"].isin(candidates)]
        auc = {m: (roc_auc_score(g["y_true"], g["proba"]) if g["y_true"].nunique() > 1 else np.nan) for m, g in inner.groupby("model")}
        auc = {m: v for m, v in auc.items() if not np.isnan(v)}
        if not auc:
            picks.append(pick)
            continue
        win = max(auc, key=auc.get)
        rows = outer[(outer["model"] == win) & (outer["fold_year"] == year)].copy()
        rows["model"] = NESTED
        kept.append(rows)
        picks.append({**pick, "chosen": win, "inner_auc": auc[win], "inner_folds": int(inner["fold_year"].nunique()),
                      **{f"inner_auc_{m}": auc.get(m, np.nan) for m in candidates}})
    nested = pd.concat(kept, ignore_index=True) if kept else outer.iloc[0:0]
    return nested, pd.DataFrame(picks)


def annotate_selection(metrics: pd.DataFrame, model_names: list[str]) -> pd.DataFrame:
    """Add a `note` column: mark the winner that was picked on these same test years and the nested row."""
    out = metrics.copy()
    out["note"] = ""
    for target in out["target"].unique():
        cand = out[(out["target"] == target) & out["model"].isin(model_names)]
        if len(cand):
            out.loc[cand.sort_values("roc_auc", ascending=False).index[0], "note"] = "live model: chosen on these same years, so optimistic"
        out.loc[(out["target"] == target) & (out["model"] == NESTED), "note"] = "honest estimate: algorithm chosen on earlier years only"
    return out


# --------------------------------------------------------------------------- final models
def pick_best(metrics: pd.DataFrame, target: str, model_names: list[str]) -> str:
    sub = metrics[(metrics["target"] == target) & (metrics["model"].isin(model_names))]
    return str(sub.sort_values("roc_auc", ascending=False).iloc[0]["model"])


def train_final(df: pd.DataFrame, features: list[str], targets: list[str], model_names: list[str], cfg: dict,
                metrics: pd.DataFrame | None, nested_picks: pd.DataFrame | None = None) -> dict:
    seed = cfg["validation"]["random_state"]
    models_dir = path_of(cfg, "models_dir", make_parent=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    # One scaler PER TARGET, fitted on exactly the rows that target's models train on (features only, no labels), like
    # the scaler inside every walk-forward fold. Trend_Up looks 10 trading days ahead, so it has 9 fewer labelled rows than
    # Direction_1d; a shared scaler would also see 9 newer feature rows its own training does not use.
    registry = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "features": features,
        "normalization": {"method": cfg["normalization"]["method"], "clip": cfg["normalization"]["clip"]},
        "confidence": cfg["validation"]["confidence"],
        "selection_metric": "walk-forward ROC-AUC",
        "targets": {},
    }
    for target in targets:
        rows = df.dropna(subset=[target])                         # the newest, unlabelled rows play no part
        norm = from_config(cfg).fit(rows[features])
        scaler_file = f"scaler_{SLUG[target]}.pkl"
        norm.save(models_dir / scaler_file)
        X, y = norm.transform(rows[features]), rows[target].astype(int)
        entry = {"slug": SLUG[target], "train_rows": int(len(rows)), "last_train_date": str(rows.index[-1].date()),
                 "scaler": scaler_file, "normalization": {"method": norm.method, "clip": norm.clip, **norm.fit_info_}, "models": {}}
        target_models = models_for(target, model_names)
        for name in target_models:
            clf = make_model(name, seed).fit(X, y)
            file = f"reliance_{name}_{SLUG[target]}.joblib"
            joblib.dump(clf, models_dir / file)
            info = {"file": file}
            if metrics is not None:
                m = metrics[(metrics["target"] == target) & (metrics["model"] == name)]
                if len(m):
                    info["walk_forward"] = {k: (None if pd.isna(m.iloc[0][k]) else float(m.iloc[0][k]))
                                            for k in ("accuracy", "roc_auc", "f1", "confident_accuracy", "confident_share_of_days", "edge_vs_always_up")}
            entry["models"][name] = info
        if metrics is not None:
            entry["best_model"] = pick_best(metrics, target, target_models)
            nm = metrics[(metrics["target"] == target) & (metrics["model"] == NESTED)]
            if len(nm):
                picks = {} if nested_picks is None else {int(r.fold_year): r.chosen for r in nested_picks[nested_picks["target"] == target].itertuples()}
                entry["nested_selection"] = {
                    "accuracy": float(nm.iloc[0]["accuracy"]), "roc_auc": None if pd.isna(nm.iloc[0]["roc_auc"]) else float(nm.iloc[0]["roc_auc"]),
                    "n_test_days": int(nm.iloc[0]["n_test_days"]), "chosen_by_year": picks,
                    "note": "algorithm chosen on earlier years only; the honest estimate. The accuracy of best_model above was chosen on the same years."}
            entry["baselines"] = {b: float(metrics[(metrics["target"] == target) & (metrics["model"] == b)]["accuracy"].iloc[0])
                                  for b in BASELINES if len(metrics[(metrics["target"] == target) & (metrics["model"] == b)])}
        else:
            entry["best_model"] = target_models[0]
        registry["targets"][target] = entry
        log.info("final models saved for %s (%d rows, up to %s)", target, len(rows), entry["last_train_date"])
    with open(path_of(cfg, "model_registry", make_parent=True), "w", encoding="utf-8") as fh:
        json.dump(registry, fh, indent=2)
    return registry


def write_result_tables(preds: pd.DataFrame, metrics: pd.DataFrame, cfg: dict) -> None:
    """The metrics table and the tables that go with it (all computed from the walk-forward predictions only)."""
    metrics.to_csv(path_of(cfg, "model_metrics", make_parent=True), index=False)
    yearly_accuracy(preds).to_csv(path_of(cfg, "yearly_accuracy", make_parent=True), index=False)
    yearly_performance(preds, cfg).to_csv(path_of(cfg, "yearly_performance", make_parent=True), index=False)
    paired_comparisons(preds, cfg).to_csv(path_of(cfg, "paired_comparisons", make_parent=True), index=False)
    nonoverlap_robustness(preds, metrics, cfg).to_csv(path_of(cfg, "nonoverlap_robustness", make_parent=True), index=False)


# --------------------------------------------------------------------------- command line
def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--targets", nargs="+", choices=TARGETS, default=TARGETS)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--first-test-year", type=int, default=None)
    parser.add_argument("--no-final", action="store_true", help="skip the final models, only run the walk-forward test")
    parser.add_argument("--no-nested", action="store_true", help="skip the nested model-selection estimate (saves a few minutes)")
    parser.add_argument("--metrics-only", action="store_true",
                        help="recompute the metrics and interval tables from the saved walk-forward predictions; no model is refitted")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    if args.first_test_year:
        cfg["validation"]["first_test_year"] = args.first_test_year
    model_names = args.models or cfg["models"]
    if args.metrics_only:
        preds = pd.read_parquet(path_of(cfg, "walkforward_predictions"))
        metrics = annotate_selection(evaluate(preds, cfg["validation"]["confidence"], cfg), model_names)
        write_result_tables(preds, metrics, cfg)
        log.info("metrics and interval tables rewritten from the saved predictions (no model was refitted)")
        return
    df, spec = load_dataset(cfg)
    features = spec["features"]
    log.info("%d features, normalization = %s, models = %s", len(features), cfg["normalization"]["method"], model_names)

    parts = [walk_forward(df, features, t, model_names, cfg) for t in args.targets]
    preds = pd.concat(parts, ignore_index=True)

    # Honest estimate of "pick the best algorithm": choose on earlier years only, score on the next year.
    nested_picks = None
    if cfg.get("nested_selection", {}).get("enabled", True) and not args.no_nested:
        nested_parts, pick_parts = [], []
        for target in args.targets:
            if len(models_for(target, model_names)) < 2:                 # nothing to choose between
                continue
            kept, picks = nested_selection(df, features, target, model_names, cfg, preds[preds["target"] == target])
            nested_parts.append(kept)
            pick_parts.append(picks)
        if nested_parts:
            preds = pd.concat([preds, *nested_parts], ignore_index=True)
            nested_picks = pd.concat(pick_parts, ignore_index=True)
            nested_picks.to_csv(path_of(cfg, "nested_selection", make_parent=True), index=False)

    preds.to_parquet(path_of(cfg, "walkforward_predictions", make_parent=True), index=False)
    metrics = annotate_selection(evaluate(preds, cfg["validation"]["confidence"], cfg), model_names)
    write_result_tables(preds, metrics, cfg)

    show = ["model", "n_test_days", "accuracy", "acc_ci_low", "acc_ci_high", "precision", "recall", "f1", "roc_auc", "confident_accuracy",
            "confident_share_of_days", "edge_vs_always_up"]
    for target in args.targets:
        print(f"\n=== {target}  (walk-forward test, normalization fitted on training rows only; acc_ci = 95 % block-bootstrap, "
              f"block {interval_settings(cfg)['block_days'].get(target, 1)} day(s)) ===")
        print(metrics[metrics["target"] == target][show].round(3).to_string(index=False))
        notes = metrics[(metrics["target"] == target) & (metrics["note"] != "")]
        for r in notes.itertuples():
            print(f"  note: {r.model}: {r.note}")
        if nested_picks is not None and len(nested_picks[nested_picks["target"] == target]):
            chosen = nested_picks[nested_picks["target"] == target].set_index("fold_year")["chosen"].fillna("none (too little history)")
            print("  nested selection chose per test year: " + ", ".join(f"{y}: {m}" for y, m in chosen.items()))

    if not args.no_final:
        train_final(df, features, args.targets, model_names, cfg, metrics, nested_picks)
        log.info("one scaler per target (scaler_<target>.pkl) -> %s", path_of(cfg, "models_dir"))


if __name__ == "__main__":
    main()
