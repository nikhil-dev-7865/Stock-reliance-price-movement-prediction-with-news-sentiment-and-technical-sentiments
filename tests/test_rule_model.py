"""The calibrated rule: a probability version of "UP when dropout_gap > 0", used for Trend_Up only."""
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from src.build_features import add_targets, technical_features
from src.rule_model import GapRuleModel
from src.train_model import models_for, walk_forward
from tests.conftest import make_prices


def test_gap_z_is_gap_in_units_of_daily_movement(prices):
    f = technical_features(prices, 20, 10)
    ok = f[["dropout_gap", "volatility_20", "gap_z"]].dropna()
    np.testing.assert_allclose(ok["gap_z"], ok["dropout_gap"] / ok["volatility_20"])


def _xy(n=600, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    y = (z + rng.normal(scale=0.7, size=n) > 0).astype(int)
    return pd.DataFrame({"gap_z": z, "other": rng.normal(size=n)}), y


def test_probability_rises_with_the_gap_and_uses_only_that_column():
    X, y = _xy()
    m = GapRuleModel().fit(X, y)
    grid = pd.DataFrame({"gap_z": [-3, -1, 0, 1, 3], "other": 0.0})
    p = m.predict_proba(grid)[:, 1]
    assert (np.diff(p) > 0).all() and p[0] < 0.1 and p[-1] > 0.9 and abs(p[2] - 0.5) < 0.1
    changed = grid.assign(other=99.0)                                            # other columns must not matter
    np.testing.assert_allclose(m.predict_proba(changed), m.predict_proba(grid))


def test_model_needs_its_column_and_survives_pickle_and_clone():
    X, y = _xy()
    with pytest.raises(ValueError, match="gap_z"):
        GapRuleModel().fit(X.drop(columns="gap_z"), y)
    m = GapRuleModel().fit(X, y)
    m2 = pickle.loads(pickle.dumps(m))
    np.testing.assert_allclose(m.predict_proba(X), m2.predict_proba(X))
    assert clone(m).get_params() == m.get_params()


def test_calibrated_rule_belongs_to_trend_up_only():
    names = ["logistic", "calibrated_rule"]
    assert models_for("Trend_Up", names) == ["logistic", "calibrated_rule"]
    assert models_for("Direction_1d", names) == ["logistic"]


def test_walk_forward_scores_it_for_trend_up_not_direction(cfg):
    px = make_prices(1500, seed=4, start="2016-01-01")
    f = technical_features(px, 20, 10)
    df = pd.concat([px, f, add_targets(px, 20, 10)], axis=1).iloc[60:].dropna(subset=list(f.columns))
    feats = list(f.columns)
    up = walk_forward(df, feats, "Trend_Up", ["calibrated_rule"], cfg, shuffle_check=False)
    di = walk_forward(df, feats, "Direction_1d", ["calibrated_rule"], cfg, shuffle_check=False)
    assert {"calibrated_rule", "always_up", "simple_rule"} == set(up["model"])
    assert "calibrated_rule" not in set(di["model"])
    cal = up[up["model"] == "calibrated_rule"]
    assert cal["proba"].between(0, 1).all() and cal["fold_year"].min() == cfg["validation"]["first_test_year"]
