"""Tuning must never look at the year it is tested on, and must be time-ordered with a gap."""
import numpy as np
import pandas as pd
import pytest

from src import tune_models as tm
from src.normalize import FeatureNormalizer
from src.train_model import evaluate

FEATURES = ["f0", "f1", "f2"]


def make_df(n=1300, seed=0, signal=True):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2018-01-01", periods=n, name="Date")
    X = rng.normal(size=(n, 3))
    y = (2 * X[:, 0] + rng.normal(size=n) > 0) if signal else rng.integers(0, 2, n).astype(bool)
    df = pd.DataFrame(X, index=idx, columns=FEATURES)
    df["Direction_1d"] = y.astype(float)
    return df


@pytest.fixture
def small(cfg):
    """The real config with tiny grids and a test period of two years."""
    return {**cfg,
            "validation": {**cfg["validation"], "first_test_year": 2021},
            "tuning": {"inner_splits": 3, "grids": {"logistic": [{"C": 1e-4}, {"C": 10.0}]}}}


def test_inner_splits_are_in_time_order_with_a_gap():
    splits = tm.inner_splits(500, n_splits=3, gap=10)
    assert len(splits) == 3
    sizes = [len(a) for a, _ in splits]
    assert sizes == sorted(sizes) and len(set(sizes)) == 3                  # expanding windows
    for a, b in splits:
        assert b.min() > a.max() + 10                                        # validation starts after the purge gap
        assert (np.diff(a) == 1).all() and (np.diff(b) == 1).all()


def test_the_setting_that_can_learn_wins_and_scores_are_reported(small):
    df = make_df()
    train = df[df.index < "2021-01-01"]
    best, scores = tm.select_params("logistic", small["tuning"]["grids"]["logistic"], train[FEATURES],
                                    train["Direction_1d"].astype(int).to_numpy(), small)
    assert best == 1                                                         # C=10 beats C=0.0001, which stays near 0.693
    assert scores[1] < scores[0] and scores[0] == pytest.approx(0.693, abs=0.02)


def test_ties_go_to_the_first_setting(small):
    df = make_df()
    grid = [{"C": 1.0}, {"C": 1.0}, {"C": 1.0}]
    train = df[df.index < "2021-01-01"]
    best, scores = tm.select_params("logistic", grid, train[FEATURES], train["Direction_1d"].astype(int).to_numpy(), small)
    assert best == 0 and len(set(scores)) == 1


def test_the_test_year_cannot_change_the_chosen_setting(small):
    df = make_df()
    _, chosen = tm.tuned_walk_forward(df, FEATURES, "Direction_1d", ["logistic"], small)
    scrambled = df.copy()
    rng = np.random.default_rng(5)
    for year in (2021, 2022):                                               # destroy the labels of each test year in turn
        scrambled = df.copy()
        mask = scrambled.index.year == year
        scrambled.loc[mask, "Direction_1d"] = rng.integers(0, 2, int(mask.sum())).astype(float)
        _, other = tm.tuned_walk_forward(scrambled, FEATURES, "Direction_1d", ["logistic"], small)
        a = chosen[chosen["fold_year"] == year].iloc[0]
        b = other[other["fold_year"] == year].iloc[0]
        assert (a["setting_index"], a["inner_log_loss"]) == (b["setting_index"], b["inner_log_loss"])


def test_output_has_untuned_and_tuned_models_for_every_year(small):
    df = make_df()
    preds, chosen = tm.tuned_walk_forward(df, FEATURES, "Direction_1d", ["logistic"], small)
    assert set(preds["model"]) == {"logistic", "logistic_tuned"}
    assert sorted(preds["fold_year"].unique()) == [2021, 2022]
    assert preds["date"].min() >= pd.Timestamp("2021-01-01")                 # only out-of-sample days
    assert list(chosen["fold_year"]) == [2021, 2022] and (chosen["inner_log_loss"] <= chosen["inner_log_loss_worst"]).all()
    table = evaluate(preds, 0.70).set_index("model")
    assert table.loc["logistic_tuned", "accuracy"] > 0.6                     # the signal is real, so tuned C=10 finds it
    assert table.loc["logistic", "n_test_days"] == table.loc["logistic_tuned", "n_test_days"]
    # the chosen setting (C=10) differs from the default (C=1), so the tuned model must give other probabilities
    assert set(chosen["setting"]) == {"{'C': 10.0}"}
    untuned = preds[preds["model"] == "logistic"].set_index("date")["proba"]
    tuned = preds[preds["model"] == "logistic_tuned"].set_index("date")["proba"]
    assert not np.allclose(untuned.to_numpy(), tuned.reindex(untuned.index).to_numpy())


def test_the_scaler_is_fitted_on_the_inner_training_part_only(small, monkeypatch):
    seen = []

    class Recording(FeatureNormalizer):
        def fit(self, X):
            self.fit_last = X.index.max()
            return super().fit(X)

        def transform(self, X):
            seen.append((self.fit_last, X.index.min()))
            return super().transform(X)

    monkeypatch.setattr(tm, "from_config", lambda cfg: Recording(cfg["normalization"]["method"], cfg["normalization"]["clip"]))
    df = make_df()
    train = df[df.index < "2021-01-01"]
    tm.select_params("logistic", [{"C": 1.0}], train[FEATURES], train["Direction_1d"].astype(int).to_numpy(), small)
    validation_calls = [(fit_last, first) for fit_last, first in seen if first > fit_last]    # transforms of the held-out part
    assert len(validation_calls) == 3                                        # one validation part per inner split
    assert all(first > fit_last for fit_last, first in validation_calls)


def test_grids_in_the_config_build_valid_models(cfg):
    from src.train_model import make_model

    for name, grid in cfg["tuning"]["grids"].items():
        assert name in cfg["models"] and len(grid) >= 4
        for params in grid:
            make_model(name).set_params(**params)                            # an unknown parameter name raises here
