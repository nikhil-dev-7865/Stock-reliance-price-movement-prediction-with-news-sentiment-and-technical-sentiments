"""Wilder's RSI at its edges: only gains, only losses, a series that never moved, a flat stretch after movement, and no
division by zero. The smoothing itself (alpha = 1/n, min_periods = n) is unchanged."""
import warnings

import numpy as np
import pandas as pd
import pytest

from src.build_features import rsi
from tests.conftest import make_prices

N = 14


def legacy_rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """The implementation before this change (both averages zero gave 100), kept as the reference for 'nothing else moved'."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    out = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    out[(loss == 0) & gain.notna()] = 100.0
    return out


def series(values):
    return pd.Series(values, index=pd.bdate_range("2024-01-01", periods=len(values)), dtype=float)


# ---- the five cases ---------------------------------------------------------------------------------
def test_1_only_gains_gives_100():
    r = rsi(series(np.arange(100.0, 160.0)), N)
    assert r.iloc[:N].isna().all()
    assert (r.iloc[N:] == 100.0).all()


def test_2_only_losses_gives_0():
    r = rsi(series(np.arange(160.0, 100.0, -1.0)), N)
    assert r.iloc[:N].isna().all()
    assert (r.iloc[N:] == 0.0).all()


def test_3_a_series_that_never_moved_gives_50():
    r = rsi(series([100.0] * 60), N)
    assert r.iloc[:N].isna().all()                              # still the warm-up: nothing is invented before n observations
    assert (r.iloc[N:] == 50.0).all()


def test_4_a_flat_stretch_after_movement_keeps_the_previous_rsi():
    rng = np.random.default_rng(5)
    moving = 100 + np.cumsum(rng.normal(0, 1, 80))
    r = rsi(series(np.r_[moving, np.full(40, moving[-1])]), N)
    last_move = r.iloc[79]
    assert 0 < last_move < 100
    assert r.iloc[80:].to_numpy() == pytest.approx(last_move, rel=1e-9)         # held: both averages shrink by the same factor
    assert not (r.iloc[80:] == 50.0).any() and not (r.iloc[80:] == 100.0).any()


def test_4b_a_flat_stretch_after_only_gains_stays_100_and_after_only_losses_stays_0():
    up = rsi(series(np.r_[np.arange(100.0, 140.0), np.full(30, 139.0)]), N)
    down = rsi(series(np.r_[np.arange(140.0, 100.0, -1.0), np.full(30, 101.0)]), N)
    assert (up.iloc[N:] == 100.0).all()
    assert (down.iloc[N:] == 0.0).all()


def test_5_division_by_zero_is_safe():
    cases = [np.arange(100.0, 140.0), np.arange(140.0, 100.0, -1.0), np.full(40, 100.0), np.r_[np.arange(100, 120.0), np.full(20, 119.0)]]
    for values in cases:
        with warnings.catch_warnings(), np.errstate(all="raise"):
            warnings.simplefilter("error")
            r = rsi(series(values), N)
        done = r.dropna()
        assert len(done) > 0 and np.isfinite(done).all() and done.between(0, 100).all()


def test_zero_gain_zero_loss_is_the_only_50_and_a_tiny_move_is_not():
    r = rsi(series([100.0] * 30 + [100.0001] + [100.0001] * 5), N)
    assert (r.iloc[N:30] == 50.0).all()
    assert r.iloc[30] == 100.0                                    # a single tiny rise, no fall: only gains, 100 again


def test_a_missing_close_is_a_missing_session_not_a_flat_one():
    values = np.arange(100.0, 160.0)
    s = series(values)
    s.iloc[30] = np.nan
    r = rsi(s, N)
    assert np.isfinite(r.iloc[40]) and (r.iloc[N:] <= 100).all()


# ---- nothing else changed ---------------------------------------------------------------------------
def test_identical_to_the_previous_implementation_wherever_averages_are_not_both_zero():
    for seed in range(5):
        close = make_prices(500, seed=seed)["Close"]
        pd.testing.assert_series_equal(rsi(close, N), legacy_rsi(close, N))
    for n in (5, 14, 21):
        close = make_prices(300, seed=9)["Close"]
        pd.testing.assert_series_equal(rsi(close, n), legacy_rsi(close, n))


def test_only_the_both_zero_rows_differ_from_the_previous_implementation():
    flat_start = series([100.0] * 20 + list(100 + np.cumsum(np.random.default_rng(1).normal(0, 1, 60))))
    new, old = rsi(flat_start, N), legacy_rsi(flat_start, N)
    differ = ~np.isclose(new, old, equal_nan=True)
    assert differ.sum() > 0
    assert (new[differ] == 50.0).all() and (old[differ] == 100.0).all()
    assert differ[:N].sum() == 0 and differ[20:].sum() == 0                    # only the warmed-up flat start (rows 14-19)


def test_the_ewm_smoothing_is_still_wilders():
    close = make_prices(200, seed=4)["Close"]
    d = close.diff()
    g, l = d.clip(lower=0), (-d.clip(upper=0))
    ag = g.ewm(alpha=1 / N, adjust=False, min_periods=N).mean()
    al = l.ewm(alpha=1 / N, adjust=False, min_periods=N).mean()
    assert rsi(close, N).dropna().to_numpy() == pytest.approx((100 - 100 / (1 + ag / al)).dropna().to_numpy())
