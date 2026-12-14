"""Walk-forward folds keep a gap before each test year; metrics are computed correctly."""
import numpy as np
import pandas as pd
import pytest

from src.train_model import evaluate, make_folds, make_model, wilson_interval


def test_folds_are_ordered_and_purged():
    idx = pd.bdate_range("2018-01-01", "2024-12-31")
    folds = make_folds(idx, first_test_year=2021, purge=10, min_train=250)
    assert [y for y, _, _ in folds] == [2021, 2022, 2023, 2024]
    for year, train, test in folds:
        assert idx[test].year.unique().tolist() == [year]                       # test = exactly that year
        assert idx[train].max() < idx[test].min()                               # train strictly before test
        assert test.min() - train.max() - 1 >= 10                               # at least 10 rows purged
        assert train.min() == 0                                                  # expanding window
    assert len(folds[1][1]) > len(folds[0][1])


def test_folds_skip_years_with_too_little_training_data():
    idx = pd.bdate_range("2019-01-01", "2021-12-31")
    folds = make_folds(idx, first_test_year=2019, purge=10, min_train=250)
    assert [y for y, _, _ in folds] == [2020, 2021]                              # 2019 has no history


def test_wilson_interval():
    low, high = wilson_interval(85, 100)
    assert 0.76 < low < 0.85 < high < 0.91
    assert np.isnan(wilson_interval(0, 0)[0])


def test_evaluate_accuracy_and_confidence():
    preds = pd.DataFrame({
        "date": pd.bdate_range("2024-01-01", periods=10), "target": "Trend_Up", "model": "m", "fold_year": 2024,
        "y_true": [1, 1, 1, 0, 0, 0, 1, 0, 1, 0],
        "proba":  [0.9, 0.8, 0.2, 0.1, 0.4, 0.95, 0.6, 0.3, 0.75, 0.05],
    })
    preds["pred"] = (preds["proba"] >= 0.5).astype(int)
    base = preds.assign(model="always_up", proba=1.0, pred=1)
    table = evaluate(pd.concat([preds, base]), confidence=0.70).set_index("model")
    m = table.loc["m"]
    # predictions: 1 1 0 0 0 1 1 0 1 0  vs truth 1 1 1 0 0 0 1 0 1 0 -> 8 of 10 correct
    assert m["accuracy"] == pytest.approx(0.8)
    assert m["precision"] == pytest.approx(4 / 5) and m["recall"] == pytest.approx(4 / 5)
    # confident days (p >= 0.7 or <= 0.3): indices 0,1,2,3,5,7,8,9 -> wrong only at 2 and 5
    assert m["confident_share_of_days"] == pytest.approx(0.8)
    assert m["confident_accuracy"] == pytest.approx(6 / 8)
    assert table.loc["always_up", "accuracy"] == pytest.approx(0.5)
    assert m["edge_vs_always_up"] == pytest.approx(0.3)


@pytest.mark.parametrize("name", ["logistic", "random_forest", "adaboost", "bagging", "lightgbm"])
def test_every_model_trains_and_returns_probabilities(name):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.uniform(0, 1, (200, 5)), columns=list("abcde"))
    y = (X["a"] + rng.normal(0, 0.2, 200) > 0.5).astype(int)
    p = make_model(name, 0).fit(X, y).predict_proba(X)[:, 1]
    assert p.shape == (200,) and ((p >= 0) & (p <= 1)).all()
    assert np.corrcoef(p, y)[0, 1] > 0.3                                         # learns the obvious signal
