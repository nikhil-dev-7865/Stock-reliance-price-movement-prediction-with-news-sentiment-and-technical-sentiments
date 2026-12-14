"""Long-only strategy simulation on the walk-forward (out-of-sample) predictions, with NSE costs.

    python -m src.backtest
    python -m src.backtest --threshold 0.6 --execution same_close --trade-type intraday

The signal is known after the close of day t. Positions:

    execution = next_open  : buy / sell at the OPEN of day t+1 (realistic, default)
    execution = same_close : buy / sell at the CLOSE of day t  (optimistic: assumes you can act at 15:29)

Costs per side (all from configs/config.yaml): brokerage, exchange charge, SEBI fee, GST on those,
STT, stamp duty (buy side) and slippage. They are charged when a position is opened and closed.
There is no shorting (delivery equity cannot be sold short), so a DOWN signal means "stay in cash".

Strategies (column `strategy` in the output):

    A1_daily / A2_daily       the Direction_1d / Trend_Up signal read every day, position updated every day (next open)
    B_cohorts_netted          Trend_Up, 10-trading-day hold, overlapping signals handled as COHORTS (see simulate_cohorts),
                              orders that cancel on the same morning are netted: only the difference is traded
    B_cohorts_each_trade      the same cohorts, but every cohort's buy and sell is charged separately (conservative bound)

Buy and hold is shown twice: gross (no costs, the old column) and after costs (one buy at the start, one sale at the end).
Every strategy that still holds shares on the last day is valued as if sold at that day's close, with the sell cost charged,
so strategies and buy and hold are treated the same way.

Sessions without valid prices: the market table holds only the sessions that have an Open and a Close, so a session whose
prices were dropped by the validation (src/fetch_prices.py) cannot be traded and a "10-session" hold means 10 sessions WITH
prices (one real session longer when an empty session lies inside it). A return across such a step is a ratio of two real
prices, never a filled value. A session without a prediction (its features need an empty session) has no signal: it is cash
for strategy A, opens no cohort for strategy B, and no row of the market is skipped.
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from .config import load_config, path_of
from .fetch_prices import load_prices

log = logging.getLogger(__name__)
TRADING_DAYS = 252
STRATEGY_A = {"Direction_1d": "A1_daily", "Trend_Up": "A2_daily"}
STRATEGY_B = {"B_cohorts_netted": True, "B_cohorts_each_trade": False}     # name -> netted?


def side_costs(bt: dict, trade_type: str | None = None) -> tuple[float, float]:
    """(buy_cost, sell_cost) as a fraction of the traded value."""
    trade_type = trade_type or bt["trade_type"]
    gstable = bt["brokerage_pct"] + bt["exchange_txn_pct"] + bt["sebi_pct"]
    common = gstable + bt["gst_pct"] * gstable + bt["slippage_bps"] / 10_000
    if trade_type == "delivery":
        return common + bt["stt_delivery_pct"] + bt["stamp_delivery_buy_pct"], common + bt["stt_delivery_pct"]
    if trade_type == "intraday":
        return common + bt["stamp_intraday_buy_pct"], common + bt["stt_intraday_sell_pct"]
    raise ValueError("trade_type must be 'delivery' or 'intraday'")


def _bh_after_costs(bh_ret: pd.Series, buy_cost: float, sell_cost: float) -> pd.Series:
    """Buy and hold with costs: bought once at the start, sold once at the end (same subtraction as the strategies)."""
    out = bh_ret.astype(float).copy()
    if len(out):
        out.iloc[0] -= buy_cost
        out.iloc[-1] -= sell_cost
    return out


def session_span(proba: pd.Series, market: pd.DataFrame) -> pd.DatetimeIndex:
    """Every session of `market` from the first to the last prediction. A session without a prediction (for example the
    days whose features need a session with no valid prices) is part of the span and has NO signal, so a position is not
    carried over it and no day is skipped: row t is always followed by the next real session."""
    if len(proba) == 0:
        return market.index[:0]
    return market.index[(market.index >= proba.index.min()) & (market.index <= proba.index.max())]


def simulate(proba: pd.Series, market: pd.DataFrame, bt: dict, threshold: float | None = None,
             execution: str | None = None, trade_type: str | None = None, liquidate_at_end: bool = True) -> pd.DataFrame:
    """Strategy A: daily table for one signal series. Row t holds the decision made at the close of day t
    and the return earned on day t+1. With `liquidate_at_end` a position still open on the last day pays its sell cost."""
    threshold = bt["threshold"] if threshold is None else threshold
    execution = execution or bt["execution"]
    buy_cost, sell_cost = side_costs(bt, trade_type)

    idx = session_span(proba, market)
    close = market["Close"].loc[idx]
    close_next = market["Close"].shift(-1).loc[idx]
    open_next = market["Open"].shift(-1).loc[idx]
    pos = (proba.reindex(idx) >= threshold).astype(int)                    # no prediction = no signal = cash
    prev = pos.shift(1, fill_value=0)

    entry, exit_ = (pos == 1) & (prev == 0), (pos == 0) & (prev == 1)
    if execution == "same_close":
        gross = pos * (close_next / close - 1)
    elif execution == "next_open":
        gross = (np.where((prev == 1) & (pos == 1), close_next / close - 1, 0.0)
                 + np.where(exit_, open_next / close - 1, 0.0)
                 + np.where(entry, close_next / open_next - 1, 0.0))
        gross = pd.Series(gross, index=idx)
    else:
        raise ValueError("execution must be 'next_open' or 'same_close'")

    cost = entry * buy_cost + exit_ * sell_cost
    daily = pd.DataFrame({"position": pos, "entry": entry, "exit": exit_, "gross_ret": gross, "cost": cost,
                          "bh_ret": close_next / close - 1})
    daily = daily[close_next.notna()].copy()
    if liquidate_at_end and len(daily) and daily["position"].iloc[-1] == 1:
        daily.loc[daily.index[-1], "cost"] += sell_cost
    return _finish(daily, bt, buy_cost, sell_cost)


def _finish(daily: pd.DataFrame, bt: dict, buy_cost: float, sell_cost: float) -> pd.DataFrame:
    """Net return, equity curves and the buy-and-hold lines (gross and after costs) for a daily table."""
    daily["net_ret"] = daily["gross_ret"] - daily["cost"]
    daily["bh_net_ret"] = _bh_after_costs(daily["bh_ret"], buy_cost, sell_cost)
    cap = bt["initial_capital"]
    daily["equity"] = cap * (1 + daily["net_ret"]).cumprod()
    daily["bh_equity"] = cap * (1 + daily["bh_ret"]).cumprod()
    daily["bh_net_equity"] = cap * (1 + daily["bh_net_ret"]).cumprod()
    return daily


def simulate_cohorts(proba: pd.Series, market: pd.DataFrame, bt: dict, hold: int = 10, threshold: float | None = None,
                     trade_type: str | None = None, netted: bool = True) -> pd.DataFrame:
    """Strategy B: hold every UP signal for `hold` trading days, overlapping signals handled as cohorts.

    Each day's signal is its own cohort worth 1/hold of the account. A cohort decided at the close of day t buys at the
    open of t+1 and sells at the open of t+1+hold (exactly `hold` sessions), so at most `hold` cohorts are open and the
    account is invested in (number of UP signals among the last `hold`) / hold of its value. A DOWN signal opens nothing.
    Sizes are fractions of the current account value (a model: the small drift between cohorts is not traded).

    Row t holds the signal of day t and the return earned on day t+1, like `simulate`:
        n = cohort bought at the open of t+1             earns open -> close of t+1
        a = cohorts held through t+1                     earn close t -> close t+1
        x = cohort sold at the open of t+1               earns close t -> open t+1
    netted=True : a cohort leaving and a new one arriving on the same morning cancel, only the difference is traded.
    netted=False: every cohort's buy and sell is charged separately (conservative: it sells and re-buys the same shares).
    The gross return is the same either way; only the costs differ.
    """
    threshold = bt["threshold"] if threshold is None else threshold
    buy_cost, sell_cost = side_costs(bt, trade_type)
    idx = session_span(proba, market)
    close, open_ = market["Close"], market["Open"]
    close_next, open_next = close.shift(-1), open_.shift(-1)

    signal = (proba.reindex(market.index) >= threshold).astype(float)        # no prediction = no signal
    n = signal / hold
    x = signal.shift(hold).fillna(0.0) / hold
    a = sum(signal.shift(j).fillna(0.0) for j in range(1, hold)) / hold
    gross = a * (close_next / close - 1) + x * (open_next / close - 1) + n * (close_next / open_next - 1)
    if netted:
        cost = np.maximum(n - x, 0.0) * buy_cost + np.maximum(x - n, 0.0) * sell_cost
    else:
        cost = n * buy_cost + x * sell_cost

    daily = pd.DataFrame({"position": a + n, "entry": signal, "gross_ret": gross, "cost": cost, "bh_ret": close_next / close - 1})
    daily = daily.loc[idx][close_next.loc[idx].notna()].copy()
    if len(daily):
        daily.loc[daily.index[-1], "cost"] += daily["position"].iloc[-1] * sell_cost       # cohorts still open are sold at the last close
    return _finish(daily, bt, buy_cost, sell_cost)


def cohort_trade_returns(daily: pd.DataFrame, market: pd.DataFrame, bt: dict, hold: int = 10,
                         trade_type: str | None = None) -> np.ndarray:
    """Return of each cohort after a full round trip of costs (buy open t+1, sell open t+1+hold; a cohort still open when
    the data ends is sold at the last close). Independent of the netting choice: it answers "was this 10-day trade a win?"."""
    buy_cost, sell_cost = side_costs(bt, trade_type)
    cal = market.index
    open_, close = market["Open"].to_numpy(), market["Close"].to_numpy()
    last = cal.get_loc(daily.index[-1]) + 1                       # last trading day the strategy earned a return on
    out = []
    for i in cal.get_indexer(daily.index[daily["entry"] == 1]):
        enter, leave = i + 1, i + 1 + hold
        exit_price = open_[leave] if leave <= last else close[last]
        out.append(exit_price / open_[enter] - 1 - buy_cost - sell_cost)
    return np.asarray(out)


def _stats(returns: pd.Series) -> dict:
    eq = (1 + returns).cumprod()
    years = len(returns) / TRADING_DAYS
    std = returns.std()
    return {
        "total_return": float(eq.iloc[-1] - 1),
        "cagr": float(eq.iloc[-1] ** (1 / years) - 1) if years > 0 else np.nan,
        "sharpe": float(returns.mean() / std * np.sqrt(TRADING_DAYS)) if std and std > 0 else np.nan,
        "max_drawdown": float((eq / eq.cummax() - 1).min()),
    }


def _benchmark(daily: pd.DataFrame) -> dict:
    gross, net = _stats(daily["bh_ret"]), _stats(daily["bh_net_ret"])
    return {"buy_hold_total_return": gross["total_return"], "buy_hold_cagr": gross["cagr"],
            "buy_hold_sharpe": gross["sharpe"], "buy_hold_max_drawdown": gross["max_drawdown"],
            "buy_hold_net_total_return": net["total_return"], "buy_hold_net_cagr": net["cagr"],
            "buy_hold_net_sharpe": net["sharpe"], "buy_hold_net_max_drawdown": net["max_drawdown"]}


def summarize_cohorts(daily: pd.DataFrame, trade_returns: np.ndarray) -> dict:
    s = _stats(daily["net_ret"])
    return {
        "days": int(len(daily)),
        "total_return": s["total_return"], "cagr": s["cagr"], "sharpe": s["sharpe"], "max_drawdown": s["max_drawdown"],
        "trades": int(len(trade_returns)),
        "win_rate": float((trade_returns > 0).mean()) if len(trade_returns) else np.nan,
        "exposure": float(daily["position"].mean()),
        "cost_paid_pct_of_capital": float(daily["cost"].sum()),
        **_benchmark(daily),
    }


def summarize(daily: pd.DataFrame) -> dict:
    s = _stats(daily["net_ret"])
    in_trade = (daily["position"] == 1) | (daily["position"].shift(1, fill_value=0) == 1)
    trade_returns = (1 + daily.loc[in_trade, "net_ret"]).groupby((~in_trade).cumsum()[in_trade]).prod() - 1
    return {
        "days": int(len(daily)),
        "total_return": s["total_return"], "cagr": s["cagr"], "sharpe": s["sharpe"], "max_drawdown": s["max_drawdown"],
        "trades": int(daily["entry"].sum()),
        "win_rate": float((trade_returns > 0).mean()) if len(trade_returns) else np.nan,
        "exposure": float(daily["position"].mean()),
        "cost_paid_pct_of_capital": float(daily["cost"].sum()),
        **_benchmark(daily),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--execution", choices=["next_open", "same_close"], default=None,
                        help="applies to strategy A; strategy B always trades at the next open")
    parser.add_argument("--trade-type", choices=["delivery", "intraday"], default=None)
    parser.add_argument("--hold-days", type=int, default=None, help="holding period of strategy B (default: target.horizon_days)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config()
    bt = cfg["backtest"]
    hold = args.hold_days or cfg["target"]["horizon_days"]
    preds = pd.read_parquet(path_of(cfg, "walkforward_predictions"))
    # the market is the price file's real sessions (days without valid prices are not tradable and are left out), NOT the dataset:
    # the dataset has no rows where a feature needs a session without prices, and shifting over those rows would skip days
    market = load_prices(cfg, cfg["ticker"])[["Open", "Close"]].dropna()

    rows, curves = [], []

    def add(target, model, strategy, daily, summary_row):
        rows.append({"target": target, "model": model, "strategy": strategy, **summary_row})
        curves.append(daily[["equity", "bh_equity", "bh_net_equity"]].assign(target=target, model=model, strategy=strategy)
                      .reset_index(names="date"))

    for (target, model), g in preds.groupby(["target", "model"], sort=False):
        if model.endswith("_shuffled"):
            continue
        proba = g.set_index("date")["proba"]
        daily = simulate(proba, market, bt, args.threshold, args.execution, args.trade_type)
        add(target, model, STRATEGY_A.get(target, "A_daily"), daily, summarize(daily))
        if target == "Trend_Up":                      # the 10-day hold is built on the Trend_Up question
            for name, netted in STRATEGY_B.items():
                d = simulate_cohorts(proba, market, bt, hold, args.threshold, args.trade_type, netted)
                add(target, model, name, d, summarize_cohorts(d, cohort_trade_returns(d, market, bt, hold, args.trade_type)))
    summary = pd.DataFrame(rows)
    summary.to_csv(path_of(cfg, "backtest_summary", make_parent=True), index=False)
    pd.concat(curves).to_parquet(path_of(cfg, "backtest_equity", make_parent=True), index=False)

    buy, sell = side_costs(bt, args.trade_type)
    print(f"\nCost per side: buy {buy:.4%}, sell {sell:.4%}  | threshold {args.threshold or bt['threshold']}  "
          f"| A: {args.execution or bt['execution']}, B: next_open, {hold}-day cohorts  | {args.trade_type or bt['trade_type']}")
    show = ["target", "model", "strategy", "days", "total_return", "cagr", "sharpe", "max_drawdown", "trades", "win_rate",
            "exposure", "buy_hold_total_return", "buy_hold_net_total_return"]
    print(summary[show].round(3).to_string(index=False))
    print("\nbuy_hold_total_return = gross (no costs); buy_hold_net_total_return = after one buy and one sale. "
          "Every strategy that is still invested on the last day is sold at that close.")
    print("Out-of-sample only. Past results do not promise future returns; this is not investment advice.")


if __name__ == "__main__":
    main()
