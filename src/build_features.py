"""Build the model dataset: price indicators + Nifty relative strength + Brent + news sentiment.

    python -m src.build_features

Every feature in row t uses only information that existed at the close (15:30 IST) of day t.
The two targets look forward:

    Direction_1d : 1 if Close[t+1] > Close[t]                       (next-day UP / DOWN)
    Trend_Up     : 1 if SMA20[t+10] > SMA20[t]                      (2-week trend UP / DOWN)

The last rows have no target yet (the future is unknown). They stay in the file: the newest
row is the one `predict_next_day.py` predicts from.
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from .config import load_config, path_of
from .fetch_prices import load_prices, write_data_quality_log

log = logging.getLogger(__name__)

TARGETS = ["Direction_1d", "Trend_Up"]
PRICE_META = ["Open", "High", "Low", "Close", "Volume"]


# indicators

def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def pct(s: pd.Series, n: int = 1) -> pd.Series:
    """Change over n SESSIONS: s / s.shift(n) - 1. A missing value stays missing: nothing is filled forward (pandas' own
    pct_change forward-fills by default in some versions)."""
    return s / s.shift(n) - 1


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder's RSI (0-100), smoothing alpha = 1/n.

    average gain > 0, average loss = 0  -> 100   (only gains)
    average gain = 0, average loss > 0  -> 0     (only losses)
    average gain = 0, average loss = 0  -> 50    (nothing has ever moved: neutral; this happens only for a series that has been
                                                  flat since its start, because Wilder's averages do not reach exactly 0 after any movement)
    otherwise 100 - 100 / (1 + gain / loss). After earlier movement a flat stretch just keeps the last RSI (both averages
    shrink by the same factor). The division never divides by zero."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    out = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    known = gain.notna() & loss.notna()
    out[known & (loss == 0) & (gain > 0)] = 100.0
    out[known & (loss == 0) & (gain == 0)] = 50.0
    return out


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    line = ema(close, fast) - ema(close, slow)
    sig = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return line, sig, line - sig


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0):
    mid = sma(close, n)
    std = close.rolling(n).std(ddof=0)
    return mid, mid + k * std, mid - k * std


def atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    prev = close.shift(1)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


#  feature groups

SPREAD_FEATURES = ["hl_range_pct", "oc_body_pct", "close_pos_in_range", "volume_chg_1d"]


def spread_features(px: pd.DataFrame) -> pd.DataFrame:
    """Price-spread features of the day itself, all unit-free (ratios), so they have no price-level drift.

    hl_range_pct        (High - Low) / Close              how wide the day was
    oc_body_pct         (Close - Open) / Open             intraday move; its sign is the candle colour
    close_pos_in_range  (Close - Low) / (High - Low)      0 = closed at the low, 1 = at the high (0.5 when High == Low)
    volume_chg_1d       log(Volume / previous Volume)     change in activity (0 when either volume is 0)

    Only today's bar is used, so they are known at the close (no look-ahead).
    """
    o, h, l, c = px["Open"], px["High"], px["Low"], px["Close"]
    v = px["Volume"].astype(float)
    rng = (h - l).where(h > l)
    out = pd.DataFrame(index=px.index)
    out["hl_range_pct"] = (h - l) / c
    out["oc_body_pct"] = (c - o) / o
    out["close_pos_in_range"] = ((c - l) / rng).fillna(0.5).where(c.notna() & h.notna() & l.notna())   # 0.5 only for a real flat day
    ratio = (v / v.shift(1)).where((v > 0) & (v.shift(1) > 0))
    out["volume_chg_1d"] = np.log(ratio).fillna(0.0).where(v.shift(1).notna())
    return out


def technical_features(px: pd.DataFrame, trend_window: int, horizon: int) -> pd.DataFrame:
    close, high, low, vol = px["Close"], px["High"], px["Low"], px["Volume"].astype(float)
    f = pd.DataFrame(index=px.index)
    for n in (1, 5, 10, 20):
        f[f"ret_{n}d"] = pct(close, n)

    sma20, sma50 = sma(close, 20), sma(close, 50)
    f["close_vs_sma20"] = close / sma20 - 1
    f["close_vs_sma50"] = close / sma50 - 1
    f["sma20_vs_sma50"] = sma20 / sma50 - 1
    f["ema12_vs_ema26"] = ema(close, 12) / ema(close, 26) - 1
    f["rsi_14"] = rsi(close, 14)

    line, _, hist = macd(close)
    f["macd_pct"] = line / close
    f["macd_hist_pct"] = hist / close

    mid, upper, lower = bollinger(close, 20, 2.0)
    f["bb_pctb"] = (close - lower) / (upper - lower).replace(0, np.nan)
    f["bb_width"] = (upper - lower) / mid

    f["volatility_20"] = f["ret_1d"].rolling(20).std()
    f["atr_pct"] = atr(high, low, close, 14) / close
    vol_avg = vol.rolling(20).mean().replace(0, np.nan)
    f["volume_ratio_20"] = vol / vol_avg

    # Trend helpers for Trend_Up. When the 20-day average moves 10 days forward, the 10 oldest
    # prices drop out. If today's price is above them, the average tends to rise.
    sma_w = sma(close, trend_window)
    dropped = close.shift(trend_window - horizon).rolling(horizon).mean()   # C[t-W+1 .. t-W+H]
    f = pd.concat([f, spread_features(px)], axis=1)
    f["dropout_gap"] = (close - dropped) / close
    f["gap_z"] = f["dropout_gap"] / f["volatility_20"].replace(0, np.nan)      # the gap in units of normal daily movement
    f["sma20_slope_5d"] = sma_w / sma_w.shift(5) - 1
    return f


def relative_strength(px: pd.DataFrame, bench: pd.DataFrame) -> pd.DataFrame:
    """Reliance versus the Nifty 50 (same close time, 15:30 IST)."""
    nifty = bench["Close"].reindex(px.index).ffill(limit=3)
    f = pd.DataFrame(index=px.index)
    f["nifty_ret_5d"] = pct(nifty, 5)
    f["nifty_ret_20d"] = pct(nifty, 20)
    f["rel_ret_5d"] = pct(px["Close"], 5) - f["nifty_ret_5d"]
    f["rel_ret_20d"] = pct(px["Close"], 20) - f["nifty_ret_20d"]
    ratio = px["Close"] / nifty
    f["rs_ratio_vs_sma50"] = ratio / ratio.rolling(50).mean() - 1
    return f


def crude_features(px: pd.DataFrame, crude: pd.DataFrame) -> pd.DataFrame:
    """Brent settles after the NSE closes, so yesterday's Brent is used (one trading day lag)."""
    brent = crude["Close"].reindex(px.index).ffill(limit=5)
    f = pd.DataFrame(index=px.index)
    f["brent_ret_5d"] = pct(brent, 5).shift(1)
    f["brent_ret_20d"] = pct(brent, 20).shift(1)
    return f


def sentiment_features(scored: pd.DataFrame, dates: pd.DatetimeIndex, cfg: dict) -> pd.DataFrame:
    """Daily sentiment on the trading date the news is allowed to count for."""
    s = scored.copy()
    td = pd.to_datetime(s["trading_date"])
    if td.dt.tz is not None:
        td = td.dt.tz_localize(None)
    s["trading_date"] = td.dt.normalize()
    window = cfg["sentiment"]["zscore_window"]
    floor, clip = cfg["sentiment"]["zscore_floor"], cfg["sentiment"]["zscore_clip"]

    stray = (~s["trading_date"].isin(dates)) & (s["trading_date"] <= dates.max())
    if stray.any():
        log.warning("%d headlines are assigned to a date that is not a session of the price file (%s ...): the scored news was made "
                    "with an older price calendar. Run python -m src.sentiment_scorer so they move to the right session.",
                    int(stray.sum()), s.loc[stray, "trading_date"].min().date())
    daily = s.groupby("trading_date")["sentiment"].agg(["sum", "count"]).reindex(dates, fill_value=0)
    out = pd.DataFrame(index=dates)
    out["n_headlines"] = daily["count"].astype(float)          # kept for analysis, NOT a model feature

    sent_1d = (daily["sum"] / daily["count"].replace(0, np.nan))
    roll_sum, roll_cnt = daily["sum"].rolling(5, min_periods=1).sum(), daily["count"].rolling(5, min_periods=1).sum()
    sent_5d = roll_sum / roll_cnt.replace(0, np.nan)

    def zscore(series: pd.Series) -> pd.Series:
        base = series.shift(1)                                   # the series' own past only
        mean = base.rolling(window, min_periods=10).mean()
        std = base.rolling(window, min_periods=10).std().clip(lower=floor)
        return ((series - mean) / std).clip(-clip, clip).fillna(0.0)

    out["sent_1d"] = sent_1d.fillna(0.0)
    out["sent_5d"] = sent_5d.fillna(0.0)
    out["sent_1d_z"] = zscore(sent_1d)
    out["sent_5d_z"] = zscore(sent_5d)

    for topic in cfg["sentiment"]["topics"]:
        sub = s[s["topic"] == topic].groupby("trading_date")["sentiment"].agg(["sum", "count"]).reindex(dates, fill_value=0)
        num, den = sub["sum"].rolling(5, min_periods=1).sum(), sub["count"].rolling(5, min_periods=1).sum()
        out[f"sent_5d_{topic}"] = (num / den.replace(0, np.nan)).fillna(0.0)
    return out


def add_targets(df: pd.DataFrame, trend_window: int, horizon: int) -> pd.DataFrame:
    close = df["Close"]
    sma_w = sma(close, trend_window)
    out = pd.DataFrame(index=df.index)
    out["fwd_ret_1d"] = close.shift(-1) / close - 1
    out[f"fwd_ret_{horizon}d"] = close.shift(-horizon) / close - 1
    out["Direction_1d"] = (out["fwd_ret_1d"] > 0).astype(float).where(out["fwd_ret_1d"].notna())
    future_sma = sma_w.shift(-horizon)
    out["Trend_Up"] = (future_sma > sma_w).astype(float).where(future_sma.notna() & sma_w.notna())
    return out


# --------------------------------------------------------------------------- assembly
def build_dataset(cfg: dict, stock: pd.DataFrame, bench=None, crude=None, scored=None):
    """Return (interim_features, final_dataset, spec)."""
    W, H = cfg["target"]["trend_window"], cfg["target"]["horizon_days"]
    tech = technical_features(stock, W, H)
    parts = [tech]
    if bench is not None:
        parts.append(relative_strength(stock, bench))
    else:
        log.warning("no benchmark prices: Nifty relative-strength features are skipped")
    if crude is not None:
        parts.append(crude_features(stock, crude))
    else:
        log.warning("no Brent prices: crude features are skipped")
    market_features = pd.concat(parts, axis=1)

    if scored is not None and len(scored):
        sent = sentiment_features(scored, stock.index, cfg)
    else:
        log.warning("no scored news: sentiment features are skipped")
        sent = pd.DataFrame(index=stock.index)

    feature_cols = list(market_features.columns) + [c for c in sent.columns if c != "n_headlines"]
    full = pd.concat([stock[PRICE_META], market_features, sent, add_targets(stock, W, H)], axis=1)

    full = full.iloc[cfg["target"]["warmup_rows"]:]
    bad = full[feature_cols].replace([np.inf, -np.inf], np.nan).isna().any(axis=1)
    empty = stock["Close"].isna()
    if empty.any():
        log.warning("%d session(s) have no valid prices (%s): they stay in the calendar, so returns, indicators and the %d-session "
                    "targets count real sessions, and every feature or label that needs them is missing", int(empty.sum()),
                    ", ".join(str(d.date()) for d in stock.index[empty][:5]), H)
    if bad.any():
        log.warning("dropping %d rows with missing features", int(bad.sum()))
    full = full[~bad]

    meta_cols = PRICE_META + [c for c in ("n_headlines",) if c in full.columns] + ["fwd_ret_1d", f"fwd_ret_{H}d"]
    spec = {
        "features": feature_cols,
        "targets": TARGETS,
        "meta": meta_cols,
        "horizon_days": H,
        "trend_window": W,
        "rows": int(len(full)),
        "first_date": str(full.index[0].date()),
        "last_date": str(full.index[-1].date()),
        "has_sentiment": bool(len(sent.columns)),
    }
    interim = pd.concat([stock.loc[full.index, ["Close"]], market_features.loc[full.index]], axis=1)
    return interim, full, spec


def load_dataset(cfg: dict):
    df = pd.read_parquet(path_of(cfg, "final_dataset"))
    with open(path_of(cfg, "feature_spec"), "r", encoding="utf-8") as fh:
        spec = json.load(fh)
    return df, spec


def main(argv=None) -> None:
    import argparse
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    stock = load_prices(cfg, cfg["ticker"])
    write_data_quality_log(cfg)
    bench = load_prices(cfg, cfg["benchmark"], required=False)
    crude = load_prices(cfg, cfg["crude"], required=False)
    scored_path = path_of(cfg, "scored_news")
    scored = pd.read_parquet(scored_path) if scored_path.exists() else None

    interim, final, spec = build_dataset(cfg, stock, bench, crude, scored)
    interim.to_parquet(path_of(cfg, "features", make_parent=True))
    final.to_parquet(path_of(cfg, "final_dataset", make_parent=True))
    with open(path_of(cfg, "feature_spec", make_parent=True), "w", encoding="utf-8") as fh:
        json.dump(spec, fh, indent=2)

    labelled = final[TARGETS].notna().all(axis=1).sum()
    log.info("dataset: %d rows (%s -> %s), %d features, %d rows have both targets",
             len(final), spec["first_date"], spec["last_date"], len(spec["features"]), labelled)
    log.info("UP share: Direction_1d %.1f%%  Trend_Up %.1f%%",
             100 * final["Direction_1d"].mean(), 100 * final["Trend_Up"].mean())


if __name__ == "__main__":
    main()
