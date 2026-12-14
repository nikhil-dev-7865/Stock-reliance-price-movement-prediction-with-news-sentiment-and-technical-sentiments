"""Features must use only information up to the close of day t; targets must look forward correctly."""
import numpy as np
import pandas as pd
import pytest

from src.align_market_time import IST, TradingCalendar
from src.build_features import (add_targets, build_dataset, crude_features, relative_strength, rsi,
                                sentiment_features, technical_features)
from tests.conftest import make_prices

W, H = 20, 10


def test_technical_features_have_no_lookahead(prices):
    full = technical_features(prices, W, H)
    cut = 300
    part = technical_features(prices.iloc[:cut], W, H)
    pd.testing.assert_frame_equal(full.iloc[:cut], part, check_exact=False, rtol=1e-12, atol=1e-12)


def test_relative_strength_and_crude_have_no_lookahead(prices):
    bench, brent = make_prices(seed=1), make_prices(seed=2)
    cut = 300
    for fn, other in ((relative_strength, bench), (crude_features, brent)):
        full = fn(prices, other)
        part = fn(prices.iloc[:cut], other.iloc[:cut])
        pd.testing.assert_frame_equal(full.iloc[:cut], part, check_exact=False, rtol=1e-12, atol=1e-12)


def test_brent_is_lagged_one_day(prices):
    brent = make_prices(seed=2)
    f = crude_features(prices, brent)
    expected = brent["Close"].pct_change(5).shift(1)
    pd.testing.assert_series_equal(f["brent_ret_5d"].dropna(), expected.reindex(f.index).dropna(), check_names=False)


def test_dropout_gap_matches_brute_force(prices):
    f = technical_features(prices, W, H)
    close = prices["Close"].to_numpy()
    for t in (60, 150, 299):
        dropped = close[t - W + 1: t - W + H + 1].mean()          # C[t-19 .. t-10]
        assert f["dropout_gap"].iloc[t] == pytest.approx((close[t] - dropped) / close[t])


def test_targets_match_brute_force(prices):
    tg = add_targets(prices, W, H)
    close = prices["Close"].to_numpy()
    for t in (40, 100, 250):
        assert tg["Direction_1d"].iloc[t] == float(close[t + 1] > close[t])
        sma_now = close[t - W + 1: t + 1].mean()
        sma_future = close[t + H - W + 1: t + H + 1].mean()
        assert tg["Trend_Up"].iloc[t] == float(sma_future > sma_now)
    assert np.isnan(tg["Direction_1d"].iloc[-1])                    # tomorrow is unknown
    assert tg["Trend_Up"].iloc[-H:].isna().all()                    # 10 days ahead is unknown
    assert tg["Trend_Up"].iloc[-H - 1:-H].notna().all()


def test_rsi_is_bounded(prices):
    r = rsi(prices["Close"]).dropna()
    assert r.between(0, 100).all()
    up = pd.Series(np.arange(1, 60, dtype=float))
    assert rsi(up).iloc[-1] == 100.0                               # only gains


def _scored(cal, stamps, sentiment, topic="results"):
    ts = pd.Series(pd.to_datetime(stamps).tz_localize(IST))
    return pd.DataFrame({"published_at": ts, "trading_date": cal.map_series(ts), "sentiment": sentiment, "topic": topic})


def test_after_close_news_does_not_reach_the_same_day(cfg, prices):
    cal = TradingCalendar.from_config(cfg, prices.index)
    day = prices.index[100]
    scored = _scored(cal, [day.strftime("%Y-%m-%d") + " 16:00"], [0.9])         # after 15:30
    feats = sentiment_features(scored, prices.index, cfg)
    assert feats.loc[day, "sent_1d"] == 0.0 and feats.loc[day, "n_headlines"] == 0
    nxt = prices.index[101]
    assert feats.loc[nxt, "sent_1d"] == pytest.approx(0.9) and feats.loc[nxt, "n_headlines"] == 1


def test_sentiment_features_have_no_lookahead(cfg, prices):
    cal = TradingCalendar.from_config(cfg, prices.index)
    rng = np.random.default_rng(3)
    stamps = [d.strftime("%Y-%m-%d") + " 11:00" for d in prices.index[rng.integers(0, 380, 200)]]
    scored = _scored(cal, stamps, rng.uniform(-1, 1, 200))
    cut = 300
    full = sentiment_features(scored, prices.index, cfg)
    part = sentiment_features(scored, prices.index[:cut], cfg)
    pd.testing.assert_frame_equal(full.iloc[:cut], part, check_exact=False, rtol=1e-12, atol=1e-12)


def test_zscore_is_clipped_and_zero_without_news(cfg, prices):
    cal = TradingCalendar.from_config(cfg, prices.index)
    scored = _scored(cal, [prices.index[50].strftime("%Y-%m-%d") + " 11:00"], [0.5])
    feats = sentiment_features(scored, prices.index, cfg)
    assert (feats["sent_1d_z"].abs() <= cfg["sentiment"]["zscore_clip"]).all()
    assert feats["sent_1d_z"].iloc[200] == 0.0                      # no news that day


def test_build_dataset_without_optional_sources(cfg, prices):
    interim, final, spec = build_dataset(cfg, prices)               # no benchmark, no Brent, no news
    assert not any(c.startswith(("sent_", "nifty", "rel_", "brent")) for c in spec["features"])
    assert np.isfinite(final[spec["features"]].to_numpy()).all()
    assert set(spec["targets"]) <= set(final.columns)
    assert final[spec["features"]].shape[1] == len(spec["features"])
    assert len(final) == len(prices) - cfg["target"]["warmup_rows"]
    assert final[["Direction_1d", "Trend_Up"]].iloc[-1].isna().all()   # live row keeps features, no label


def test_build_dataset_with_all_sources(cfg, prices):
    cal = TradingCalendar.from_config(cfg, prices.index)
    scored = _scored(cal, [d.strftime("%Y-%m-%d") + " 11:00" for d in prices.index[::3]], 0.1)
    _, final, spec = build_dataset(cfg, prices, make_prices(seed=1), make_prices(seed=2), scored)
    assert {"rel_ret_5d", "brent_ret_5d", "sent_5d_z"} <= set(spec["features"])
    assert "n_headlines" not in spec["features"] and "n_headlines" in spec["meta"]   # counts are not a model input
    assert np.isfinite(final[spec["features"]].to_numpy()).all()
