"""Download daily OHLCV for RELIANCE.NS, the Nifty 50 (^NSEI) and Brent crude (BZ=F).

    python -m src.fetch_prices

Prices are adjusted for splits/bonuses/dividends (yfinance auto_adjust=True) so returns are
continuous. One CSV per symbol is written to data/raw/prices/ exactly as downloaded (only the layout is tidied: columns,
dates, duplicate dates, order). Nothing is forward-filled or repaired, and the file is never edited afterwards.

Validation happens when the file is LOADED (`load_prices` -> `clean_prices`), so the raw file stays the evidence:

* a row with a missing, non-finite or non-positive Open/High/Low/Close, or an impossible candle (High < Low,
  High < max(Open, Close), Low > min(Open, Close)), is dropped. Prices are NEVER forward-filled;
* a dropped session stays in the calendar as an empty row (all values missing) so that returns, indicators, the 10-session
  Trend_Up target, the news calendar and the holding periods keep counting real trading sessions. Rows that would
  be empty at the very start or end of the series are simply removed (nothing follows them, so no time is compressed);
* sessions that were checked by hand against the exchange calendar / independent market reports are listed in
  configs/config.yaml under `data_quality`: a day the exchange was closed is removed from the calendar, a real session
  with a placeholder candle is kept as an empty session. A zero-volume flat candle is only REPORTED unless it is listed;
* every dropped date and its reason is logged and written to data/processed/reliance_data_quality_log.csv.
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging

import numpy as np
import pandas as pd

from .align_market_time import IST, parse_hhmm
from .config import ROOT, load_config, path_of

log = logging.getLogger(__name__)
COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
OHLC = ["Open", "High", "Low", "Close"]
CANDLE_TOLERANCE = 1e-9          # relative; only float rounding. Adjusted prices keep High >= Close exactly, so real data never needs it


def price_path(cfg: dict, symbol: str):
    safe = symbol.replace("^", "").replace("=", "_")
    return ROOT / cfg["paths"]["prices_dir"] / f"{safe}.csv"


def standardize_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Layout only: flatten yfinance columns, keep OHLCV, one timezone-free date per row, sorted, duplicate dates removed
    (the last one wins). No value is changed and no row is dropped for its values: this is what is saved as the raw file."""
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"price data lacks columns {missing}")
    df = df[COLUMNS]
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index = df.index.normalize()
    df.index.name = "Date"
    return df[~df.index.duplicated(keep="last")].sort_index()


def candle_problems(df: pd.DataFrame) -> pd.Series:
    """The reason(s) a row's Open/High/Low/Close cannot be trusted, '' for a valid candle. Checks, in this order:
    missing value; non-finite or non-numeric value; zero or negative price; High < Low; High < max(Open, Close);
    Low > min(Open, Close). Nothing is repaired or guessed."""
    raw = df[OHLC]
    vals = raw.apply(pd.to_numeric, errors="coerce")
    missing = raw.isna().any(axis=1)
    finite = pd.DataFrame(np.isfinite(vals.to_numpy(dtype=float)), index=df.index, columns=OHLC)
    nonfinite = ~missing & ~finite.all(axis=1)
    complete = ~missing & ~nonfinite
    nonpositive = complete & (vals <= 0).any(axis=1)
    ok = complete & ~nonpositive
    o, h, l, c = (vals[k].astype(float) for k in OHLC)
    tol = CANDLE_TOLERANCE
    checks = [
        (missing, "missing Open/High/Low/Close value"),
        (nonfinite, "non-finite or non-numeric Open/High/Low/Close value"),
        (nonpositive, "zero or negative price"),
        (ok & (h < l * (1 - tol)), "High < Low"),
        (ok & (h < np.maximum(o, c) * (1 - tol)), "High < max(Open, Close)"),
        (ok & (l > np.minimum(o, c) * (1 + tol)), "Low > min(Open, Close)"),
    ]
    reasons = pd.Series("", index=df.index, dtype=object)
    for mask, text in checks:
        hit = mask.to_numpy()
        reasons[hit] = np.where(reasons[hit] == "", text, reasons[hit] + "; " + text)
    return reasons


def suspect_candles(df: pd.DataFrame) -> pd.Series:
    """Candles that look like a data-vendor placeholder: Open = High = Low = Close and Volume 0. They are only REPORTED:
    a flat zero-volume day can also be real (an index, an illiquid share), so a row is excluded only after it was checked and
    listed in `data_quality` in the config."""
    flat = (df["Open"] == df["High"]) & (df["High"] == df["Low"]) & (df["Low"] == df["Close"])
    return flat & (df["Volume"].fillna(0) == 0) & df[OHLC].notna().all(axis=1)


def validate_prices(df: pd.DataFrame, symbol: str = "", exclusions: dict | None = None,
                    log_issues: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the rules in the module docstring. Returns (prices, issues).

    `prices` keeps one row per real trading session: an invalid session is an all-NaN row (never forward-filled), a day on
    which the exchange was closed is gone, and an invalid row at the very start or end of the series is removed.
    `issues` has one row per affected date: symbol, date, action, reason, rule."""
    exclusions = exclusions or {}
    df = standardize_prices(df)
    issues: list[dict] = []

    def note(date, action, reason, rule):
        issues.append({"symbol": symbol, "date": pd.Timestamp(date).date().isoformat(), "action": action, "reason": reason, "rule": rule})

    closed = {pd.Timestamp(k): str(v) for k, v in (exclusions.get("non_trading_days") or {}).items()}
    for day in sorted(d for d in closed if d in df.index):
        note(day, "removed from the calendar (not a trading session)", closed[day], "verified non-trading day")
    df = df.drop(index=[d for d in closed if d in df.index])

    reasons = candle_problems(df)
    verified = {pd.Timestamp(k): str(v) for k, v in (exclusions.get("invalid_sessions") or {}).items() if pd.Timestamp(k) in df.index}
    for day, why in verified.items():
        reasons[day] = f"{reasons[day]}; {why}" if reasons[day] else why
    bad = reasons != ""
    rule = pd.Series(["verified invalid session" if d in verified else "candle validation" for d in df.index], index=df.index)

    suspects = suspect_candles(df) & ~bad
    for day in df.index[suspects]:
        note(day, "kept, but suspicious (not excluded)", "Open = High = Low = Close and Volume 0: a possible placeholder candle. "
             "Check it; if it is invalid add it to data_quality in the config", "suspect candle report")

    prices = df.copy()
    prices.loc[bad, COLUMNS] = np.nan                                  # empty session: the date stays, the values are gone
    valid = prices[OHLC].notna().all(axis=1)
    first, last = (valid.idxmax(), valid[::-1].idxmax()) if valid.any() else (None, None)
    for day, why, r in zip(df.index[bad], reasons[bad], rule[bad]):
        edge = first is None or day < first or day > last
        note(day, "removed (start or end of the series, nothing is compressed)" if edge else
             "dropped: the session stays in the calendar with no prices", why, r)
    if first is not None:
        prices = prices.loc[first:last]
    else:
        prices = prices.iloc[0:0]
    prices["Volume"] = prices["Volume"].where(~prices[OHLC].notna().all(axis=1), prices["Volume"].fillna(0))   # unknown volume = 0 on a valid candle
    report = pd.DataFrame(issues, columns=["symbol", "date", "action", "reason", "rule"]).sort_values(["date", "action"]).reset_index(drop=True)
    if log_issues:
        for r in report.itertuples():
            (log.info if r.rule == "suspect candle report" else log.warning)("%s %s: %s | %s", symbol or "prices", r.date, r.action, r.reason)
    return prices, report


def clean_prices(df: pd.DataFrame, exclusions: dict | None = None, symbol: str = "") -> pd.DataFrame:
    """Validated prices on the real trading-session calendar (see `validate_prices`). Never forward-fills a price."""
    out, report = validate_prices(df, symbol, exclusions)
    out.attrs["data_quality"] = report.to_dict("records")   # plain records: a DataFrame in attrs breaks pandas concat
    return out


def data_quality_exclusions(cfg: dict, symbol: str) -> dict:
    """The sessions of `symbol` that were verified by hand (config: data_quality)."""
    return (cfg.get("data_quality") or {}).get("verified_sessions", {}).get(symbol, {}) or {}


def drop_unfinished_day(df: pd.DataFrame, final_time: str = "16:00", now=None) -> pd.DataFrame:
    """Yahoo returns a live row for today while the NSE session is open (9:15 - 15:30 IST).
    Its 'Close' is just the last trade so far, so the row is removed until `final_time` IST."""
    now = pd.Timestamp.now(tz=IST) if now is None else pd.Timestamp(now).tz_convert(IST)
    if len(df) and df.index[-1].date() == now.date() and now.time() < parse_hhmm(final_time):
        log.info("dropped today's unfinished row (%s, it is %s IST; the close is final after %s)",
                 df.index[-1].date(), now.strftime("%H:%M"), final_time)
        return df.iloc[:-1]
    return df


def download(symbol: str, start: str, end: str | None, attempts: int = 3, pause: float = 2.0) -> pd.DataFrame:
    """Download with retries; the second and later attempts use yf.Ticker(...).history(), a different code path
    that sometimes works when yf.download() is blocked (cookie/crumb or SSL problems)."""
    import time

    import yfinance as yf  # imported here so the rest of the project works without it

    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            if attempt == 1:
                raw = yf.download(symbol, start=start, end=end, auto_adjust=True, progress=False, threads=False)
            else:
                raw = yf.Ticker(symbol).history(start=start, end=end, auto_adjust=True)
            if raw is not None and not raw.empty:
                return standardize_prices(raw)                       # the raw file keeps every row, validation happens on load
            last = RuntimeError(f"Yahoo Finance returned no data for {symbol}")
        except Exception as exc:                                   # network / SSL / parsing problems
            last = exc
        log.warning("%s: download attempt %d/%d failed (%s)", symbol, attempt, attempts, last)
        if attempt < attempts:
            time.sleep(pause)
    raise RuntimeError(f"Yahoo Finance returned no data for {symbol} after {attempts} attempts: {last}")


_REPORTED: set = set()          # (symbol, date, action) already logged by this process, so repeated loads do not repeat the warnings


def load_prices(cfg: dict, symbol: str, required: bool = True) -> pd.DataFrame | None:
    path = price_path(cfg, symbol)
    if not path.exists():
        if required:
            raise FileNotFoundError(f"{path} not found. Run: python -m src.fetch_prices")
        return None
    raw = pd.read_csv(path, index_col="Date", parse_dates=True)
    out, report = validate_prices(raw, symbol, data_quality_exclusions(cfg, symbol), log_issues=False)
    for r in report.itertuples():
        key = (symbol, r.date, r.action)
        if key not in _REPORTED:
            _REPORTED.add(key)
            (log.info if r.rule == "suspect candle report" else log.warning)("%s %s: %s | %s", symbol, r.date, r.action, r.reason)
    out.attrs["data_quality"] = report.to_dict("records")   # plain records: a DataFrame in attrs breaks pandas concat
    return out


def data_quality_report(cfg: dict) -> pd.DataFrame:
    """Every date the validation dropped, removed or flagged, for the three price files, with the reason."""
    parts = []
    for symbol in (cfg["ticker"], cfg["benchmark"], cfg["crude"]):
        path = price_path(cfg, symbol)
        if path.exists():
            raw = pd.read_csv(path, index_col="Date", parse_dates=True)
            parts.append(validate_prices(raw, symbol, data_quality_exclusions(cfg, symbol), log_issues=False)[1])
    cols = ["symbol", "date", "action", "reason", "rule"]
    return pd.concat(parts, ignore_index=True)[cols] if parts else pd.DataFrame(columns=cols)


def write_data_quality_log(cfg: dict) -> pd.DataFrame:
    report = data_quality_report(cfg)
    report.to_csv(path_of(cfg, "data_quality_log", make_parent=True), index=False)
    return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    start = args.start or cfg["start_date"]
    end = args.end or cfg.get("end_date")
    if end is None:
        end = (dt.date.today() + dt.timedelta(days=1)).isoformat()  # yfinance 'end' is exclusive

    failed = []
    for symbol in (cfg["ticker"], cfg["benchmark"], cfg["crude"]):
        out = price_path(cfg, symbol)
        try:
            df = download(symbol, start, end)
        except RuntimeError as exc:
            if not out.exists():
                raise                                              # nothing saved yet: cannot continue
            failed.append(symbol)
            last = pd.read_csv(out, index_col="Date", parse_dates=True).index[-1].date()
            log.warning("%s: %s\n  -> keeping the saved file (last row %s). Predictions will warn that the data is old.",
                        symbol, exc, last)
            continue
        if symbol != cfg["crude"]:                       # Brent trades around the clock and is lagged one day anyway
            df = drop_unfinished_day(df, cfg["market"]["data_final"])
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out)
        log.info("%-12s %5d rows  %s -> %s  saved %s", symbol, len(df), df.index[0].date(), df.index[-1].date(), out.name)
    report = write_data_quality_log(cfg)
    if len(report):
        log.warning("data quality: %d date(s) are dropped or flagged when the prices are loaded (the raw files are not edited); "
                    "see %s", len(report), path_of(cfg, "data_quality_log").name)
    if failed:
        log.warning("NOT updated (download failed): %s. See README > Troubleshooting > Yahoo download errors.", ", ".join(failed))


if __name__ == "__main__":
    main()
