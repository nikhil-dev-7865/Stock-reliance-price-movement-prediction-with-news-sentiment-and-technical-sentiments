"""Everything the web page shows, collected from the project's own output files into one JSON-ready dict.

The page (frontend/) never computes anything; it only draws this. Missing files give `null` and a short note,
so the page still opens before the pipeline has been run.
"""
from __future__ import annotations

import json
import math
from datetime import datetime

import numpy as np
import pandas as pd

from . import prediction_log
from .build_features import load_dataset
from .config import load_config, path_of
from .fetch_prices import load_prices

PRICE_DAYS = 250
HEADLINES = 15


def clean(obj):
    """Make a structure JSON-safe: NaN / inf -> None, numpy and pandas types -> plain Python."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if (math.isnan(obj) or math.isinf(obj)) else float(obj)
    if obj is pd.NaT:                                   # NaT is a datetime subclass: test it first
        return None
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def label_rsi(v: float) -> str:
    return "Overbought" if v >= 70 else "Oversold" if v <= 30 else "Neutral"


def label_sentiment(v: float) -> str:
    return "Positive" if v > 0.2 else "Negative" if v < -0.2 else "Neutral"


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    except (OSError, ValueError):
        return None


def _read_csv(path) -> list[dict] | None:
    try:
        return pd.read_csv(path).to_dict("records") if path.exists() else None
    except (OSError, ValueError):
        return None


def price_block(cfg: dict) -> dict | None:
    try:
        px = load_prices(cfg, cfg["ticker"])
    except FileNotFoundError:
        return None
    px = px.dropna(subset=["Close"])                       # a session without valid prices is not drawn (display only)
    sma20 = px["Close"].rolling(20).mean()
    tail = px.tail(PRICE_DAYS)
    last, prev = px["Close"].iloc[-1], px["Close"].iloc[-2] if len(px) > 1 else float("nan")
    return {
        "last_date": str(px.index[-1].date()), "last_close": last, "previous_close": prev,
        "change_pct": last / prev - 1 if prev == prev else None,
        "series": [{"date": str(d.date()), "close": float(c), "sma20": s}
                   for d, c, s in zip(tail.index, tail["Close"], sma20.loc[tail.index])],
    }


def indicator_block(df: pd.DataFrame) -> list[dict]:
    r = df.iloc[-1]
    out = []

    def add(key, name, value, label, hint, fmt="{:+.2%}"):
        if value == value:
            out.append({"key": key, "name": name, "value": float(value), "text": fmt.format(value), "label": label, "hint": hint})

    add("rsi", "RSI (14)", r["rsi_14"], label_rsi(r["rsi_14"]), "Momentum, 0 to 100 (above 70 stretched up, below 30 stretched down)", "{:.1f}")
    add("macd", "MACD histogram", r["macd_hist_pct"], "Positive momentum" if r["macd_hist_pct"] > 0 else "Negative momentum",
        "MACD minus its signal line, as % of the price")
    add("sma20", "Close vs 20-day average", r["close_vs_sma20"], "Above average" if r["close_vs_sma20"] > 0 else "Below average",
        "Short-term trend")
    add("sma50", "Close vs 50-day average", r["close_vs_sma50"], "Above average" if r["close_vs_sma50"] > 0 else "Below average",
        "Medium-term trend")
    pb = r["bb_pctb"]
    add("bb", "Bollinger %B", pb, "Above upper band" if pb > 1 else "Below lower band" if pb < 0 else "Inside the bands",
        "0 = lower band, 1 = upper band", "{:.2f}")
    add("vol", "Volatility (20 days)", r["volatility_20"], "Daily standard deviation of returns", "How much the price moves in a normal day", "{:.2%}")
    add("volume", "Volume vs 20-day average", r["volume_ratio_20"], "Busier than usual" if r["volume_ratio_20"] > 1.2
        else "Quieter than usual" if r["volume_ratio_20"] < 0.8 else "Normal", "Today's volume divided by its 20-day average", "{:.2f}x")
    add("gap", "Gap to dropping-out prices", r["dropout_gap"], "Trend_Up leans UP" if r["dropout_gap"] > 0 else "Trend_Up leans DOWN",
        "Close vs the average of the 10 prices about to leave the 20-day average")
    return out


def sentiment_block(cfg: dict, df: pd.DataFrame) -> dict | None:
    path = path_of(cfg, "scored_news")
    if not path.exists():
        return None
    news = pd.read_parquet(path, columns=["published_at", "title", "source", "sentiment", "topic"])
    news["published_at"] = pd.to_datetime(news["published_at"], utc=True).dt.tz_convert("Asia/Kolkata")
    recent = news.sort_values("published_at", ascending=False).head(HEADLINES)
    last = df.iloc[-1]
    return {
        "sent_1d": last.get("sent_1d"), "sent_5d": last.get("sent_5d"),
        "label": label_sentiment(last.get("sent_5d", 0.0) or 0.0),
        "headlines_total": int(len(news)),
        "headlines": [{"time": r.published_at.strftime("%d %b %Y %H:%M"), "title": r.title, "source": r.source,
                       "score": float(r.sentiment), "label": label_sentiment(r.sentiment), "topic": r.topic}
                      for r in recent.itertuples()],
    }


def forward_block(cfg: dict) -> dict:
    try:
        scored, summary = prediction_log.score_log(cfg)
    except FileNotFoundError:
        return {"rows": [], "summary": [], "plain": []}
    rows = scored.sort_values("as_of_close", ascending=False).head(40)
    keep = ["as_of_close", "next_trading_day", "target", "model", "p_up", "signal", "status", "outcome_date", "actual_up",
            "move_pct", "trading_days_left", "call_correct", "lean_correct"]
    return {"rows": rows[keep].to_dict("records"), "summary": summary.to_dict("records"),
            "plain": prediction_log.plain_summary(summary)}


def model_block(cfg: dict) -> dict:
    return {
        "walk_forward": _read_csv(path_of(cfg, "model_metrics")),
        "yearly": _read_csv(path_of(cfg, "yearly_performance")),             # accuracy + 95% block-bootstrap range per test year
        "nonoverlap": _read_csv(path_of(cfg, "nonoverlap_robustness")),      # Trend_Up: every 10th day, all 10 start offsets
        "paired": _read_csv(path_of(cfg, "paired_comparisons")),             # accuracy difference vs the baselines, same days
        "backtest": _read_csv(path_of(cfg, "backtest_summary")),
        "regression": _read_csv(path_of(cfg, "regression_metrics")),
        "registry": (lambda r: None if r is None else {"created": r.get("created"), "features": len(r.get("features", [])),
                                                       "best": {t: v.get("best_model") for t, v in r.get("targets", {}).items()}})(
            _read_json(path_of(cfg, "model_registry"))),
    }


def build_summary(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    notes = []
    try:
        df, _ = load_dataset(cfg)
    except (FileNotFoundError, OSError):
        df = None
        notes.append("The dataset is missing: run python -m src.build_features and python -m src.train_model.")
    latest = _read_json(path_of(cfg, "latest_prediction"))
    if latest is None:
        notes.append("No prediction yet: run python -m src.predict_next_day.")
    out = {
        "ticker": cfg["ticker"], "name": "Reliance Industries", "exchange": "NSE",
        "generated_at": pd.Timestamp.now(tz="Asia/Kolkata").isoformat(timespec="seconds"),
        "notes": notes, "latest": latest, "price": price_block(cfg),
        "indicators": indicator_block(df) if df is not None else [],
        "sentiment": sentiment_block(cfg, df) if df is not None else None,
        "forward_test": forward_block(cfg), "models": model_block(cfg),
        "confidence_threshold": cfg["validation"]["confidence"],
    }
    return clean(out)
