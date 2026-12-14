import numpy as np
import pandas as pd
import pytest

from src.backtest import cohort_trade_returns, side_costs, simulate, simulate_cohorts, summarize, summarize_cohorts


@pytest.fixture
def bt(cfg):
    zero = {k: 0.0 for k in ("brokerage_pct", "exchange_txn_pct", "sebi_pct", "gst_pct", "stt_delivery_pct",
                             "stt_intraday_sell_pct", "stamp_delivery_buy_pct", "stamp_intraday_buy_pct", "slippage_bps")}
    return {**cfg["backtest"], **zero}


@pytest.fixture
def market():
    idx = pd.bdate_range("2024-01-01", periods=6)
    return pd.DataFrame({"Open": [100, 101, 103, 102, 105, 106.0], "Close": [100, 102, 101, 104, 103, 107.0]}, index=idx)


def test_next_open_four_cases(bt, market):
    # signals decided at the close of day t: 0 1 1 0 0 (last day has no next day)
    proba = pd.Series([0.1, 0.9, 0.9, 0.1, 0.1, 0.1], index=market.index)
    d = simulate(proba, market, bt, threshold=0.5, execution="next_open")
    o, c = market["Open"].to_numpy(), market["Close"].to_numpy()
    assert len(d) == 5
    assert d["gross_ret"].iloc[0] == pytest.approx(0.0)                         # flat -> flat
    assert d["gross_ret"].iloc[1] == pytest.approx(c[2] / o[2] - 1)             # enter at tomorrow's open, sell at its close
    assert d["gross_ret"].iloc[2] == pytest.approx(c[3] / c[2] - 1)             # keep holding: close to close
    assert d["gross_ret"].iloc[3] == pytest.approx(o[4] / c[3] - 1)             # exit at tomorrow's open
    assert d["gross_ret"].iloc[4] == pytest.approx(0.0)
    assert d["entry"].sum() == 1 and d["exit"].sum() == 1


def test_same_close_always_long_equals_buy_and_hold(bt, market):
    d = simulate(pd.Series(1.0, index=market.index), market, bt, execution="same_close")
    assert d["net_ret"].tolist() == pytest.approx(d["bh_ret"].tolist())
    assert summarize(d)["trades"] == 1


def test_costs_reduce_the_result(cfg, market):
    proba = pd.Series([0.9, 0.1, 0.9, 0.1, 0.9, 0.1], index=market.index)
    bt0 = {**cfg["backtest"], "brokerage_pct": 0.0, "exchange_txn_pct": 0.0, "sebi_pct": 0.0, "stt_delivery_pct": 0.0,
           "stamp_delivery_buy_pct": 0.0, "slippage_bps": 0.0}
    free = simulate(proba, market, bt0, threshold=0.5, execution="same_close")
    paid = simulate(proba, market, cfg["backtest"], threshold=0.5, execution="same_close")
    assert paid["equity"].iloc[-1] < free["equity"].iloc[-1]
    assert paid["cost"].sum() > 0 and free["cost"].sum() == 0


def test_side_costs(cfg):
    buy, sell = side_costs(cfg["backtest"], "delivery")
    assert 0.0015 < buy < 0.003 and 0.0015 < sell < 0.003                       # about 0.2 % per side
    assert buy > sell                                                           # stamp duty is on the buy side
    ibuy, isell = side_costs(cfg["backtest"], "intraday")
    assert isell > ibuy and ibuy < buy                                          # STT only on the sell side
    with pytest.raises(ValueError):
        side_costs(cfg["backtest"], "margin")


def test_never_long_has_zero_return(bt, market):
    d = simulate(pd.Series(0.0, index=market.index), market, bt)
    assert (d["net_ret"] == 0).all() and summarize(d)["trades"] == 0
    assert d["equity"].iloc[-1] == pytest.approx(bt["initial_capital"])


def test_summary_win_rate_counts_whole_trades(bt, market):
    proba = pd.Series([0.9, 0.9, 0.1, 0.9, 0.9, 0.1], index=market.index)
    s = summarize(simulate(proba, market, bt, execution="same_close"))
    assert s["trades"] == 2 and 0 <= s["win_rate"] <= 1
    assert s["exposure"] == pytest.approx(4 / 5)


# --------------------------------------------------------------------------- buy and hold after costs, end of data
def test_buy_and_hold_after_costs_pays_one_buy_and_one_sale(cfg, market):
    buy, sell = side_costs(cfg["backtest"], "delivery")
    d = simulate(pd.Series(0.0, index=market.index), market, cfg["backtest"])
    assert d["bh_net_ret"].iloc[0] == pytest.approx(d["bh_ret"].iloc[0] - buy)
    assert d["bh_net_ret"].iloc[-1] == pytest.approx(d["bh_ret"].iloc[-1] - sell)
    assert (d["bh_net_ret"].iloc[1:-1] == d["bh_ret"].iloc[1:-1]).all()
    assert (d["bh_ret"] - d["bh_net_ret"]).sum() == pytest.approx(buy + sell)
    assert d["bh_net_equity"].iloc[-1] < d["bh_equity"].iloc[-1]
    s = summarize(d)
    assert s["buy_hold_net_total_return"] < s["buy_hold_total_return"]


def test_buy_and_hold_after_costs_equals_gross_when_costs_are_zero(bt, market):
    d = simulate(pd.Series(1.0, index=market.index), market, bt)
    assert d["bh_net_ret"].tolist() == pytest.approx(d["bh_ret"].tolist())


def test_position_still_open_on_the_last_day_pays_its_sale(cfg, market):
    buy, sell = side_costs(cfg["backtest"], "delivery")
    long_end = simulate(pd.Series([0.1, 0.1, 0.1, 0.1, 0.9, 0.9], index=market.index), market, cfg["backtest"], execution="next_open")
    assert long_end["position"].iloc[-1] == 1
    assert long_end["cost"].sum() == pytest.approx(buy + sell)                  # one entry, closed at the end of the data
    assert long_end["exit"].sum() == 0                                          # not counted as a trade exit
    flat_end = simulate(pd.Series([0.9, 0.9, 0.1, 0.1, 0.1, 0.1], index=market.index), market, cfg["backtest"], execution="next_open")
    assert flat_end["cost"].sum() == pytest.approx(buy + sell)                  # entry + the real exit, nothing extra
    off = simulate(pd.Series(0.9, index=market.index), market, cfg["backtest"], liquidate_at_end=False)
    assert off["cost"].sum() == pytest.approx(buy)


# --------------------------------------------------------------------------- strategy B: 10-day cohorts
HOLD = 3


@pytest.fixture
def long_market():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2024-01-01", periods=40)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx))))
    open_ = close * (1 + rng.normal(0, 0.004, len(idx)))
    return pd.DataFrame({"Open": open_, "Close": close}, index=idx)


def _reference_cohorts(signal: pd.Series, market: pd.DataFrame, hold: int, buy: float, sell: float, netted: bool) -> pd.DataFrame:
    """Plain loop over cohorts: the slow, obvious version of simulate_cohorts."""
    o, c = market["Open"].to_numpy(), market["Close"].to_numpy()
    rows = []
    for t in range(len(market) - 1):                       # decision day t, return earned on day d = t + 1
        d = t + 1
        gross = bought = sold = held = 0.0
        for tau in range(t + 1):
            if signal.iloc[tau] != 1:
                continue
            w = 1.0 / hold
            if d == tau + 1:                               # bought at today's open
                gross += w * (c[d] / o[d] - 1); bought += w; held += w
            elif tau + 2 <= d <= tau + hold:               # held through today
                gross += w * (c[d] / c[d - 1] - 1); held += w
            elif d == tau + 1 + hold:                      # sold at today's open
                gross += w * (o[d] / c[d - 1] - 1); sold += w
        cost = (max(bought - sold, 0) * buy + max(sold - bought, 0) * sell) if netted else (bought * buy + sold * sell)
        rows.append({"gross": gross, "cost": cost, "position": held})
    out = pd.DataFrame(rows, index=market.index[:-1])
    out.iloc[-1, out.columns.get_loc("cost")] += out["position"].iloc[-1] * sell
    return out


@pytest.mark.parametrize("netted", [True, False])
def test_cohorts_match_a_plain_loop_over_cohorts(cfg, long_market, netted):
    rng = np.random.default_rng(5)
    proba = pd.Series(rng.uniform(0, 1, len(long_market)), index=long_market.index)
    buy, sell = side_costs(cfg["backtest"], "delivery")
    got = simulate_cohorts(proba, long_market, cfg["backtest"], HOLD, netted=netted)
    ref = _reference_cohorts((proba >= 0.5).astype(int), long_market, HOLD, buy, sell, netted)
    assert len(got) == len(long_market) - 1
    np.testing.assert_allclose(got["gross_ret"], ref["gross"], atol=1e-12)
    np.testing.assert_allclose(got["cost"], ref["cost"], atol=1e-12)
    np.testing.assert_allclose(got["position"], ref["position"], atol=1e-12)


def test_netting_changes_only_the_costs(cfg, long_market):
    rng = np.random.default_rng(6)
    proba = pd.Series(rng.uniform(0, 1, len(long_market)), index=long_market.index)
    a = simulate_cohorts(proba, long_market, cfg["backtest"], HOLD, netted=True)
    b = simulate_cohorts(proba, long_market, cfg["backtest"], HOLD, netted=False)
    np.testing.assert_allclose(a["gross_ret"], b["gross_ret"])
    assert (a["cost"] <= b["cost"] + 1e-15).all() and a["cost"].sum() < b["cost"].sum()
    assert a["equity"].iloc[-1] > b["equity"].iloc[-1]


def test_one_signal_is_held_exactly_hold_sessions(bt, long_market):
    """UP at the close of day 5: bought at the open of day 6, sold at the open of day 6 + hold, a third of the account."""
    proba = pd.Series(0.0, index=long_market.index)
    proba.iloc[5] = 0.9
    d = simulate_cohorts(proba, long_market, bt, HOLD)
    o, c = long_market["Open"].to_numpy(), long_market["Close"].to_numpy()
    assert d["position"].iloc[5:5 + HOLD].tolist() == pytest.approx([1 / HOLD] * HOLD)       # rows 5, 6, 7 = days 6, 7, 8 invested
    assert d["position"].drop(d.index[5:5 + HOLD]).abs().sum() == 0
    held = (1 + d["gross_ret"]).prod()
    assert held == pytest.approx(1 + (o[6 + HOLD] / o[6] - 1) / HOLD, abs=2e-3)               # open 6 -> open 9, 1/3 of the account
    assert d["gross_ret"].iloc[5] == pytest.approx((c[6] / o[6] - 1) / HOLD)
    assert d["gross_ret"].iloc[5 + HOLD] == pytest.approx((o[6 + HOLD] / c[5 + HOLD] - 1) / HOLD)
    assert d["gross_ret"].iloc[:5].abs().sum() == 0 and d["gross_ret"].iloc[6 + HOLD:].abs().sum() == 0


def test_exposure_is_the_share_of_recent_signals_that_were_up(bt, long_market):
    rng = np.random.default_rng(7)
    up = (rng.uniform(size=len(long_market)) > 0.5).astype(float)
    d = simulate_cohorts(pd.Series(up, index=long_market.index), long_market, bt, HOLD)
    expected = pd.Series(up, index=long_market.index).rolling(HOLD, min_periods=1).sum() / HOLD
    np.testing.assert_allclose(d["position"], expected.loc[d.index])


def test_always_up_cohorts_pay_one_buy_and_one_sale_when_netted(cfg, long_market):
    buy, sell = side_costs(cfg["backtest"], "delivery")
    proba = pd.Series(1.0, index=long_market.index)
    net = simulate_cohorts(proba, long_market, cfg["backtest"], HOLD, netted=True)
    assert net["cost"].sum() == pytest.approx(buy + sell)                                    # ramp-up buys + final sale only
    assert net["position"].iloc[HOLD - 1:].tolist() == pytest.approx([1.0] * (len(net) - HOLD + 1))
    each = simulate_cohorts(proba, long_market, cfg["backtest"], HOLD, netted=False)
    assert each["cost"].sum() > 5 * net["cost"].sum()


def test_never_long_cohorts_have_zero_return_and_no_trades(bt, long_market):
    d = simulate_cohorts(pd.Series(0.0, index=long_market.index), long_market, bt, HOLD)
    assert (d["net_ret"] == 0).all() and d["equity"].iloc[-1] == pytest.approx(bt["initial_capital"])
    trades = cohort_trade_returns(d, long_market, bt, HOLD)
    s = summarize_cohorts(d, trades)
    assert s["trades"] == 0 and np.isnan(s["win_rate"]) and s["exposure"] == 0


def test_a_later_signal_never_changes_an_earlier_row(cfg, long_market):
    rng = np.random.default_rng(8)
    proba = pd.Series(rng.uniform(0, 1, len(long_market)), index=long_market.index)
    flipped = proba.copy()
    flipped.iloc[20] = 0.9 if proba.iloc[20] < 0.5 else 0.1
    a = simulate_cohorts(proba, long_market, cfg["backtest"], HOLD)
    b = simulate_cohorts(flipped, long_market, cfg["backtest"], HOLD)
    cols = ["gross_ret", "cost", "net_ret", "position"]
    pd.testing.assert_frame_equal(a[cols].iloc[:20], b[cols].iloc[:20])                      # signal of day 20: rows 0-19 untouched
    assert not np.allclose(a["gross_ret"].iloc[20:], b["gross_ret"].iloc[20:])


def test_cohort_trade_returns_are_whole_ten_day_trades_after_round_trip_costs(cfg, long_market):
    buy, sell = side_costs(cfg["backtest"], "delivery")
    proba = pd.Series(0.0, index=long_market.index)
    proba.iloc[[3, 10, 37]] = 0.9                          # the last one is bought at the open of day 38 and still open at the final close (day 39)
    d = simulate_cohorts(proba, long_market, cfg["backtest"], HOLD)
    o, c = long_market["Open"].to_numpy(), long_market["Close"].to_numpy()
    got = cohort_trade_returns(d, long_market, cfg["backtest"], HOLD)
    want = [o[4 + HOLD] / o[4] - 1 - buy - sell, o[11 + HOLD] / o[11] - 1 - buy - sell, c[39] / o[38] - 1 - buy - sell]
    assert got.tolist() == pytest.approx(want)
    s = summarize_cohorts(d, got)
    assert s["trades"] == 3 and s["win_rate"] == pytest.approx(np.mean(np.array(want) > 0))
    assert "buy_hold_net_total_return" in s and s["buy_hold_net_total_return"] < s["buy_hold_total_return"]


# --------------------------------------------------------------------------- sessions without a prediction or without prices
def test_a_session_without_a_prediction_is_cash_and_no_day_is_skipped(bt, market):
    """Sessions whose features need a session with no valid prices have no prediction. They have no signal, the position is
    not carried over them, and the rows stay one per real session."""
    proba = pd.Series({market.index[0]: 0.1, market.index[1]: 0.9, market.index[4]: 0.9, market.index[5]: 0.9})
    d = simulate(proba, market, bt, threshold=0.5, execution="next_open")
    assert len(d) == len(market) - 1
    assert d["position"].tolist() == [0, 1, 0, 0, 1]
    assert d["entry"].sum() == 2 and d["exit"].sum() == 1
    explicit = simulate(proba.reindex(market.index).fillna(0.0), market, bt, threshold=0.5, execution="next_open")
    pd.testing.assert_frame_equal(d, explicit)


def test_cohorts_treat_a_missing_prediction_as_no_signal(bt, long_market):
    rng = np.random.default_rng(11)
    full = pd.Series(rng.uniform(size=len(long_market)), index=long_market.index)
    gappy = full.drop(long_market.index[12:20])
    a = simulate_cohorts(gappy, long_market, bt, HOLD)
    b = simulate_cohorts(gappy.reindex(long_market.index).fillna(0.0).loc[gappy.index.min():gappy.index.max()], long_market, bt, HOLD)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == len(long_market) - 1 and (a.loc[long_market.index[12]:long_market.index[19], "position"] > 0).any()   # cohorts bought earlier are still held
    assert (a["position"] <= 1 + 1e-12).all()


def test_a_session_with_no_valid_price_is_not_a_trading_day_but_returns_stay_real(bt):
    """The backtest cannot trade a session without prices. The market therefore skips it, and the return over that step is
    a real price ratio between two real closes, never a filled value."""
    idx = pd.bdate_range("2024-01-01", periods=7)
    full = pd.DataFrame({"Open": [100, 101, 102, 103, 104, 105, 106.0], "Close": [100, 101, 102, 103, 104, 105, 106.0]}, index=idx)
    market = full.drop(idx[3])
    d = simulate(pd.Series(0.9, index=idx), market, bt, execution="same_close", liquidate_at_end=False)
    assert len(d) == len(market) - 1 and d["bh_ret"].notna().all()
    assert d["bh_ret"].loc[idx[2]] == pytest.approx(full["Close"][idx[4]] / full["Close"][idx[2]] - 1)
