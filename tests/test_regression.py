"""Spread features and the walk-forward return regression: no look-ahead, honest baselines, correct metrics."""
import numpy as np
import pandas as pd
import pytest

from src.build_features import SPREAD_FEATURES, spread_features, technical_features
from src.regression import evaluate_regression, walk_forward_regression, winsorize, yearly_regression
from tests.conftest import make_prices


# ----------------------------------------------------------------------- spread features
def test_spread_features_values():
    px = pd.DataFrame({"Open": [100.0, 100.0, 50.0], "High": [110.0, 100.0, 60.0], "Low": [90.0, 100.0, 40.0],
                       "Close": [105.0, 100.0, 40.0], "Volume": [1000, 2000, 0]},
                      index=pd.bdate_range("2024-01-01", periods=3))
    f = spread_features(px)
    assert f["hl_range_pct"].tolist() == pytest.approx([20 / 105, 0.0, 20 / 40])
    assert f["oc_body_pct"].tolist() == pytest.approx([0.05, 0.0, -0.2])
    assert f["close_pos_in_range"].tolist() == pytest.approx([0.75, 0.5, 0.0])      # High == Low -> 0.5
    assert np.isnan(f["volume_chg_1d"].iloc[0])                                       # no previous day
    assert f["volume_chg_1d"].iloc[1] == pytest.approx(np.log(2.0))
    assert f["volume_chg_1d"].iloc[2] == 0.0                                          # zero volume -> 0, not -inf


def test_spread_features_are_in_technical_set_without_lookahead(prices):
    full = technical_features(prices, 20, 10)
    assert set(SPREAD_FEATURES) <= set(full.columns)
    part = technical_features(prices.iloc[:300], 20, 10)
    pd.testing.assert_frame_equal(full.iloc[:300], part, check_exact=False, rtol=1e-12, atol=1e-12)


def test_spread_features_do_not_drift_with_price_level():
    base = make_prices(300, seed=3)
    scaled = base.copy()
    scaled[["Open", "High", "Low", "Close"]] *= 7.0              # same market, 7x the price level
    pd.testing.assert_frame_equal(spread_features(base), spread_features(scaled), check_exact=False, rtol=1e-12)


# ----------------------------------------------------------------------- regression
def _dataset(n=1500, signal=0.0, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2017-01-02", periods=n)
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)}, index=idx)
    df["fwd_ret_1d"] = 0.01 * (signal * df["x1"] + rng.normal(size=n)) + 0.0004
    df["fwd_ret_10d"] = df["fwd_ret_1d"] * 3
    return df


def test_winsorize_uses_given_values_only():
    y = np.array([-10.0, 0.0, 1.0, 2.0, 100.0])
    clipped = winsorize(y, (0.2, 0.8))
    assert clipped.min() >= np.quantile(y, 0.2) and clipped.max() <= np.quantile(y, 0.8)
    assert clipped[2] == 1.0


def test_walk_forward_has_baselines_and_never_clips_test(cfg):
    df = _dataset(signal=0.5)
    preds = walk_forward_regression(df, ["x1", "x2"], "fwd_ret_1d", ["ridge"], cfg)
    assert {"ridge", "zero", "train_mean"} == set(preds["model"])
    zero = preds[preds["model"] == "zero"]
    assert (zero["pred"] == 0).all()
    # y_true is the raw, unclipped future return
    merged = zero.set_index("date")["y_true"]
    pd.testing.assert_series_equal(merged, df.loc[merged.index, "fwd_ret_1d"], check_names=False, check_freq=False)
    assert preds["fold_year"].min() == cfg["validation"]["first_test_year"]


def test_regression_finds_planted_signal_but_not_noise(cfg):
    real = evaluate_regression(walk_forward_regression(_dataset(signal=0.6), ["x1", "x2"], "fwd_ret_1d", ["ridge"], cfg))
    noise = evaluate_regression(walk_forward_regression(_dataset(signal=0.0), ["x1", "x2"], "fwd_ret_1d", ["ridge"], cfg))
    r, n = real.set_index("model").loc["ridge"], noise.set_index("model").loc["ridge"]
    assert r["corr"] > 0.3 and r["r2_oos"] > 0.05 and r["rmse_vs_zero"] < 1 and r["corr_p"] < 0.001
    assert abs(n["corr"]) < 0.12 and n["r2_oos"] < 0.02


def test_test_year_cannot_influence_training(cfg):
    df = _dataset(signal=0.0)
    base = walk_forward_regression(df, ["x1", "x2"], "fwd_ret_1d", ["ridge"], cfg)
    changed = df.copy()
    last_year = changed.index.year.max()
    changed.loc[changed.index.year == last_year, ["x1", "fwd_ret_1d"]] += 5.0     # wreck only the last test year
    after = walk_forward_regression(changed, ["x1", "x2"], "fwd_ret_1d", ["ridge"], cfg)
    earlier = base["fold_year"] < last_year
    pd.testing.assert_series_equal(base.loc[earlier, "pred"].reset_index(drop=True),
                                   after.loc[after["fold_year"] < last_year, "pred"].reset_index(drop=True))


def test_metrics_match_hand_calculation():
    idx = pd.bdate_range("2024-01-01", periods=4)
    y = np.array([0.01, -0.02, 0.03, -0.01])
    p = np.array([0.02, -0.01, -0.01, -0.02])
    def frame(model, pred):
        return pd.DataFrame({"date": idx, "target": "fwd_ret_1d", "model": model, "fold_year": 2024, "y_true": y, "pred": pred})
    preds = pd.concat([frame("m", p), frame("zero", np.zeros(4)), frame("train_mean", np.full(4, 0.0025))])
    m = evaluate_regression(preds).set_index("model")
    assert m.loc["m", "mae"] == pytest.approx(np.mean(np.abs(y - p)))
    assert m.loc["m", "rmse"] == pytest.approx(np.sqrt(np.mean((y - p) ** 2)))
    assert m.loc["zero", "r2_oos"] == pytest.approx(0.0)
    assert m.loc["m", "rmse_vs_zero"] == pytest.approx(np.sqrt(np.mean((y - p) ** 2)) / np.sqrt(np.mean(y ** 2)))
    assert m.loc["m", "hit_rate"] == pytest.approx(0.75)                    # signs: ++, --, +-, -- -> 3 of 4 right
    assert m.loc["m", "long_short_mean"] == pytest.approx(np.mean(np.sign(p) * y))
    assert m.loc["m", "up_share"] == pytest.approx(0.5)
    assert len(yearly_regression(preds)) == 3


def test_train_mean_baseline_is_the_mean_of_the_training_rows_only(cfg):
    from src.train_model import make_folds
    df = _dataset(signal=0.0)
    preds = walk_forward_regression(df, ["x1", "x2"], "fwd_ret_1d", ["ridge"], cfg)
    v = cfg["validation"]
    for year, tr, te in make_folds(df.index, v["first_test_year"], v["purge_days"], v["min_train_rows"]):
        got = preds[(preds["model"] == "train_mean") & (preds["fold_year"] == year)]["pred"]
        assert got.nunique() == 1
        assert got.iloc[0] == pytest.approx(df["fwd_ret_1d"].iloc[tr].mean())
        assert abs(got.iloc[0] - df["fwd_ret_1d"].iloc[te].mean()) > 0          # not the test mean
