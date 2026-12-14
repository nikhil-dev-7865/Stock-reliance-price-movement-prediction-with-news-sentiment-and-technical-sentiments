"""Nested model selection: the algorithm for each test year is chosen on the years before it only."""
import copy
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

import src.train_model as tm

TARGET = "Direction_1d"
FEATURES = list("abcd")
MODELS = ["good", "bad"]


def _fake_make_model(name, seed=42):
    """'good' learns; 'bad' always answers with the training prior (no ranking, ROC-AUC about 0.5)."""
    if name == "good":
        return LogisticRegression(max_iter=500)
    return DummyClassifier(strategy="prior")


@pytest.fixture(autouse=True)
def fast_models(monkeypatch):
    monkeypatch.setattr(tm, "make_model", _fake_make_model)


def _frame(start="2018-01-01", end="2023-12-31", seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end, name="Date")
    X = pd.DataFrame(rng.uniform(0, 1, (len(idx), len(FEATURES))), index=idx, columns=FEATURES)
    flip = rng.uniform(size=len(idx)) < 0.10
    X[TARGET] = ((X["a"] > 0.5) ^ flip).astype(float)
    return X


def _run(df, cfg):
    outer = tm.walk_forward(df, FEATURES, TARGET, MODELS, cfg, shuffle_check=False)
    nested, picks = tm.nested_selection(df, FEATURES, TARGET, MODELS, cfg, outer)
    return outer, nested, picks


def test_nested_rows_are_the_chosen_models_own_outer_predictions(cfg):
    df = _frame()
    outer, nested, picks = _run(df, cfg)
    assert set(nested["model"]) == {tm.NESTED}
    for row in picks.dropna(subset=["chosen"]).itertuples():
        kept = nested[nested["fold_year"] == row.fold_year].reset_index(drop=True)
        own = outer[(outer["model"] == row.chosen) & (outer["fold_year"] == row.fold_year)].reset_index(drop=True)
        assert len(kept) == len(own) > 0
        np.testing.assert_array_equal(kept["proba"].to_numpy(), own["proba"].to_numpy())
        np.testing.assert_array_equal(kept["y_true"].to_numpy(), own["y_true"].to_numpy())


def test_the_choice_uses_inner_roc_auc_and_prefers_the_model_that_learns(cfg):
    _, _, picks = _run(_frame(), cfg)
    assert (picks["chosen"] == "good").all()
    assert (picks["inner_auc_good"] > 0.8).all()
    assert (picks["inner_auc_bad"] < 0.6).all()                              # a constant answer: about a coin flip, pooled over the folds
    assert (picks["inner_auc_good"] > picks["inner_auc_bad"] + 0.3).all()


def test_choice_for_a_year_does_not_depend_on_that_year_or_later(cfg):
    """Scramble every row from 2021 on (features and labels): the choice for 2021 and the earlier ones must not move."""
    df = _frame()
    _, _, before = _run(df, cfg)
    later = df.index.year >= 2021
    rng = np.random.default_rng(1)
    broken = df.copy()
    broken.loc[later, FEATURES] = rng.uniform(0, 1, (int(later.sum()), len(FEATURES)))
    broken.loc[later, TARGET] = rng.integers(0, 2, int(later.sum())).astype(float)
    _, _, after = _run(broken, cfg)
    cols = ["fold_year", "chosen", "inner_auc", "inner_folds", "inner_auc_good", "inner_auc_bad"]
    a, b = before[before["fold_year"] <= 2021][cols], after[after["fold_year"] <= 2021][cols]
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_labels_not_yet_known_on_1_january_are_left_out_of_the_choice(cfg):
    """The last purge_days labelled rows before the test year look into the test year, so the inner run must not see them."""
    df = _frame()
    _, _, base = _run(df, cfg)
    purge = cfg["validation"]["purge_days"]
    edited = df.copy()
    last = edited[edited.index.year < 2022].index[-purge:]                  # rows whose labels reach into 2022
    edited.loc[last, TARGET] = 1 - edited.loc[last, TARGET]
    _, _, after = _run(edited, cfg)
    year = lambda p: p[p["fold_year"] == 2022].reset_index(drop=True)       # noqa: E731
    pd.testing.assert_frame_equal(year(base)[["chosen", "inner_auc", "inner_auc_good"]], year(after)[["chosen", "inner_auc", "inner_auc_good"]])


def test_a_year_with_too_little_history_is_skipped_not_a_crash(cfg):
    cfg = copy.deepcopy(cfg)
    cfg["validation"]["min_train_rows"] = 200
    df = _frame(start="2019-01-01", end="2022-12-31")                       # 2020 has only 2019 before it: no inner fold
    outer, nested, picks = _run(df, cfg)
    assert sorted(outer["fold_year"].unique()) == [2020, 2021, 2022]
    row2020 = picks[picks["fold_year"] == 2020].iloc[0]
    assert pd.isna(row2020["chosen"]) and row2020["inner_folds"] == 0
    assert 2020 not in set(nested["fold_year"])                              # nothing scored for that year
    assert set(nested["fold_year"]) == {2021, 2022}
    assert picks.loc[picks["fold_year"] > 2020, "chosen"].notna().all()


def test_too_strict_inner_settings_skip_every_year(cfg):
    cfg = copy.deepcopy(cfg)
    cfg["nested_selection"] = {"inner_min_train_rows": 100_000}
    _, nested, picks = _run(_frame(), cfg)
    assert nested.empty and picks["chosen"].isna().all()


def test_annotate_marks_the_winner_and_the_nested_row_but_not_the_baselines():
    metrics = pd.DataFrame({
        "target": [TARGET] * 5 + ["Trend_Up"] * 3,
        "model": ["a", "b", "always_up", tm.NESTED, "logistic_shuffled", "a", "b", tm.NESTED],
        "roc_auc": [0.52, 0.55, np.nan, 0.51, 0.50, 0.9, 0.8, 0.88],
    })
    out = tm.annotate_selection(metrics, ["a", "b"])
    note = out.set_index(["target", "model"])["note"]
    assert "optimistic" in note[(TARGET, "b")] and note[(TARGET, "a")] == ""
    assert "earlier years only" in note[(TARGET, tm.NESTED)]
    assert note[(TARGET, "always_up")] == "" and note[(TARGET, "logistic_shuffled")] == ""
    assert "optimistic" in note[("Trend_Up", "a")] and "earlier years only" in note[("Trend_Up", tm.NESTED)]


def test_pick_best_never_returns_the_nested_row():
    metrics = pd.DataFrame({"target": [TARGET] * 3, "model": ["a", "b", tm.NESTED], "roc_auc": [0.52, 0.55, 0.99]})
    assert tm.pick_best(metrics, TARGET, ["a", "b"]) == "b"


def test_evaluate_scores_the_nested_row_like_any_model(cfg):
    outer, nested, _ = _run(_frame(), cfg)
    table = tm.evaluate(pd.concat([outer, nested], ignore_index=True), 0.70).set_index("model")
    assert tm.NESTED in table.index
    assert table.loc[tm.NESTED, "n_test_days"] == table.loc["good", "n_test_days"]
    assert table.loc[tm.NESTED, "accuracy"] == pytest.approx(table.loc["good", "accuracy"])     # 'good' is chosen every year


def test_registry_carries_the_nested_estimate_and_keeps_the_live_model(cfg, tmp_path):
    cfg = copy.deepcopy(cfg)
    cfg["paths"].update({"models_dir": str(tmp_path / "models"), "scaler": str(tmp_path / "models" / "scaler.pkl"),
                         "model_registry": str(tmp_path / "models" / "registry.json")})
    df = _frame()
    outer, nested, picks = _run(df, cfg)
    metrics = tm.annotate_selection(tm.evaluate(pd.concat([outer, nested], ignore_index=True), 0.70), MODELS)
    reg = tm.train_final(df, FEATURES, [TARGET], MODELS, cfg, metrics, picks)
    entry = reg["targets"][TARGET]
    assert entry["best_model"] == "good"                                    # the live model is unchanged by the nested row
    assert entry["nested_selection"]["accuracy"] == pytest.approx(float(metrics[metrics["model"] == tm.NESTED]["accuracy"].iloc[0]))
    assert set(entry["nested_selection"]["chosen_by_year"].values()) == {"good"}
    assert tm.NESTED not in entry["models"]                                 # no model file is made for the pseudo model
    saved = json.loads((tmp_path / "models" / "registry.json").read_text(encoding="utf-8"))
    assert saved["targets"][TARGET]["nested_selection"]["roc_auc"] is not None
