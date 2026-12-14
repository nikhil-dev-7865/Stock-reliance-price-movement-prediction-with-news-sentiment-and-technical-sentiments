"""OHLC validation on load, and what a dropped session does to returns, indicators and labels.

Rules under test (src/fetch_prices.py): prices are never forward-filled; a row with a missing / non-finite / zero or
negative price or an impossible candle is dropped, but its session stays in the calendar (an empty row) so every
shift / rolling window / 10-session label keeps counting real trading sessions; a day the exchange was closed is removed;
the raw file is never edited."""
import logging

import numpy as np
import pandas as pd
import pytest

from src import fetch_prices as fp
from src.align_market_time import TradingCalendar
from src.build_features import add_targets, build_dataset, pct, technical_features
from src.fetch_prices import (OHLC, candle_problems, clean_prices, data_quality_report, load_prices, standardize_prices,
                              suspect_candles, validate_prices, write_data_quality_log)
from tests.conftest import make_prices

W, H = 20, 10


def frame(n=60, seed=3):
    return make_prices(n=n, seed=seed)


def break_row(df, pos, **values):
    out = df.copy()
    for col, v in values.items():
        out.iloc[pos, out.columns.get_loc(col)] = v
    return out


# --------------------------------------------------------------------------- valid data
def test_valid_candles_are_untouched():
    df = frame()
    out, issues = validate_prices(df)
    pd.testing.assert_frame_equal(out, standardize_prices(df), check_dtype=False)      # values identical (Volume int -> float only)
    assert issues.empty
    assert (candle_problems(df) == "").all()


def test_a_doji_and_a_full_range_candle_are_valid():
    df = frame(10)
    df.iloc[2, :4] = [100.0, 100.0, 100.0, 100.0]       # Open = High = Low = Close with traded volume: a real flat day
    df.iloc[3, :4] = [100.0, 110.0, 90.0, 100.0]        # High above and Low below both Open and Close
    df.iloc[4, :4] = [100.0, 105.0, 100.0, 105.0]       # Open = Low, Close = High
    assert (candle_problems(df) == "").all()


# --------------------------------------------------------------------------- invalid candles, one rule each
@pytest.mark.parametrize("col", OHLC)
def test_missing_value_in_any_ohlc_column_drops_the_row(col):
    df = break_row(frame(), 30, **{col: np.nan})
    out, issues = validate_prices(df)
    assert out.loc[df.index[30], OHLC].isna().all()                          # the whole session is empty, nothing is kept
    assert issues["reason"].iloc[0] == "missing Open/High/Low/Close value"
    assert issues["date"].iloc[0] == str(df.index[30].date())


@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_non_finite_value_drops_the_row(bad):
    df = break_row(frame(), 30, High=bad)
    reasons = candle_problems(df)
    assert reasons.iloc[30] == ("non-finite or non-numeric Open/High/Low/Close value")
    out, _ = validate_prices(df)
    assert out.loc[df.index[30], OHLC].isna().all()


def test_text_in_a_price_column_is_rejected():
    df = frame().astype({"Close": object})
    df.iloc[30, df.columns.get_loc("Close")] = "n/a"
    assert candle_problems(df).iloc[30] == "non-finite or non-numeric Open/High/Low/Close value"


@pytest.mark.parametrize("col", OHLC)
@pytest.mark.parametrize("bad", [0.0, -5.0])
def test_zero_or_negative_price_is_rejected(col, bad):
    df = break_row(frame(), 30, **{col: bad})
    assert candle_problems(df).iloc[30].startswith("zero or negative price")
    out, _ = validate_prices(df)
    assert out.loc[df.index[30], OHLC].isna().all()


def test_high_below_low_is_rejected():
    df = frame()
    df = break_row(df, 30, Open=100.0, Close=100.0, Low=100.0, High=99.0)          # High below Low, Open, Close
    assert candle_problems(df).iloc[30] == "High < Low; High < max(Open, Close)"      # an inverted range always breaks a second rule as well


def test_high_below_open_or_close_is_rejected():
    df = break_row(frame(), 30, Open=100.0, Close=101.0, High=100.5, Low=99.0)    # High < Close
    assert candle_problems(df).iloc[30] == "High < max(Open, Close)"
    df = break_row(frame(), 30, Open=101.0, Close=100.0, High=100.5, Low=99.0)    # High < Open
    assert candle_problems(df).iloc[30] == "High < max(Open, Close)"


def test_low_above_open_or_close_is_rejected():
    df = break_row(frame(), 30, Open=100.0, Close=101.0, High=102.0, Low=100.5)   # Low > Open
    assert candle_problems(df).iloc[30] == "Low > min(Open, Close)"
    df = break_row(frame(), 30, Open=101.0, Close=100.0, High=102.0, Low=100.5)   # Low > Close
    assert candle_problems(df).iloc[30] == "Low > min(Open, Close)"


def test_the_exact_candle_a_forward_fill_would_have_made_is_caught():
    """The case behind the change: Close missing, the old ffill copied yesterday's Close next to today's Open/High/Low,
    which can leave High < Close. Today the row is dropped instead."""
    df = frame()
    df.iloc[30, df.columns.get_loc("Close")] = np.nan
    old = df.ffill()
    assert old.loc[df.index[30], "Close"] == df.iloc[29]["Close"]                 # what the old code made: yesterday's close
    out, _ = validate_prices(df)
    assert np.isnan(out.loc[df.index[30], "Close"]) and out.loc[df.index[30], OHLC].isna().all()


# --------------------------------------------------------------------------- never forward-filled, calendar preserved
def test_a_dropped_session_stays_in_the_calendar_and_is_not_filled():
    df = break_row(frame(), 30, Open=np.nan, High=np.nan)
    out = clean_prices(df)
    assert list(out.index) == list(df.index)                                  # nothing is compressed
    assert out.iloc[30][OHLC].isna().all()
    pd.testing.assert_frame_equal(out.drop(out.index[30]), df.drop(df.index[30]), check_dtype=False)   # every other row is exactly as it was


def test_valid_neighbours_keep_their_own_values():
    df = break_row(frame(), 30, Low=-1.0)
    out = clean_prices(df)
    for pos in (29, 31):
        assert out.iloc[pos].tolist() == df.iloc[pos].tolist()


def test_invalid_rows_at_the_start_or_end_are_removed_not_kept_empty():
    df = frame()
    df = break_row(df, 0, Close=np.nan)
    df = break_row(df, 1, Close=0.0)
    df = break_row(df, len(df) - 1, High=np.nan)
    out, issues = validate_prices(df)
    assert out.index[0] == df.index[2] and out.index[-1] == df.index[-2]
    assert len(out) == len(df) - 3
    assert set(issues["action"]) == {"removed (start or end of the series, nothing is compressed)"}
    assert len(issues) == 3


def test_a_middle_row_is_dropped_but_kept_as_a_session():
    out, issues = validate_prices(break_row(frame(), 30, Close=np.nan))
    assert issues["action"].iloc[0] == "dropped: the session stays in the calendar with no prices"
    assert len(out) == 60


def test_missing_volume_on_a_valid_candle_is_zero_but_never_invents_a_candle():
    df = frame()
    df.iloc[10, df.columns.get_loc("Volume")] = np.nan
    out, issues = validate_prices(df)
    assert out["Volume"].iloc[10] == 0 and issues.empty
    df = break_row(df, 20, Close=np.nan)
    df.iloc[20, df.columns.get_loc("Volume")] = np.nan
    out, _ = validate_prices(df)
    assert out.iloc[20].isna().all()                                         # an empty session is empty in every column


def test_duplicate_dates_keep_the_last_row_and_the_order_is_by_date():
    df = frame(10)
    shuffled = pd.concat([df.iloc[5:], df.iloc[:5], df.iloc[[2]] * 1.0])
    out = standardize_prices(shuffled)
    assert out.index.is_monotonic_increasing and out.index.is_unique and len(out) == 10


# --------------------------------------------------------------------------- verified sessions (configuration)
def test_a_verified_non_trading_day_is_removed_from_the_calendar():
    df = frame()
    holiday = df.index[30]
    df.loc[holiday, OHLC] = df.iloc[29]["Close"]                             # the vendor placeholder: flat candle
    df.loc[holiday, "Volume"] = 0
    out, issues = validate_prices(df, "X", {"non_trading_days": {str(holiday.date()): "exchange closed"}})
    assert holiday not in out.index and len(out) == 59
    assert issues["rule"].tolist() == ["verified non-trading day"] and "exchange closed" in issues["reason"].iloc[0]


def test_a_verified_invalid_session_is_empty_but_stays_a_session():
    df = frame()
    day = df.index[30]
    df.loc[day, OHLC] = df.iloc[29]["Close"]
    df.loc[day, "Volume"] = 0
    out, issues = validate_prices(df, "X", {"invalid_sessions": {str(day.date()): "traded, vendor row is a placeholder"}})
    assert day in out.index and out.loc[day, OHLC].isna().all() and len(out) == 60
    assert issues["rule"].tolist() == ["verified invalid session"]


def test_a_flat_zero_volume_candle_is_reported_but_not_excluded():
    df = frame()
    day = df.index[30]
    df.loc[day, OHLC] = df.iloc[29]["Close"]
    df.loc[day, "Volume"] = 0
    assert suspect_candles(df).sum() == 1
    out, issues = validate_prices(df)
    assert out.loc[day, "Close"] == df.loc[day, "Close"]                       # still there, unchanged
    assert issues["action"].tolist() == ["kept, but suspicious (not excluded)"]


def test_the_shipped_configuration_lists_the_two_checked_dates(cfg):
    ex = cfg["data_quality"]["verified_sessions"]["RELIANCE.NS"]
    assert "2026-01-15" in ex["non_trading_days"] and "2025-03-18" in ex["invalid_sessions"]
    assert "NSE" in ex["non_trading_days"]["2026-01-15"] and "NSE" in ex["invalid_sessions"]["2025-03-18"]
    assert fp.data_quality_exclusions(cfg, "RELIANCE.NS") == ex
    assert fp.data_quality_exclusions(cfg, "^NSEI") == {}


# --------------------------------------------------------------------------- every dropped date is logged with its reason
def test_each_dropped_date_and_reason_is_logged(caplog):
    df = break_row(frame(), 30, Close=np.nan)
    df = break_row(df, 40, Low=-2.0)
    with caplog.at_level(logging.WARNING, logger="src.fetch_prices"):
        validate_prices(df, "RELIANCE.NS")
    text = caplog.text
    assert str(df.index[30].date()) in text and "missing Open/High/Low/Close value" in text
    assert str(df.index[40].date()) in text and "zero or negative price" in text
    assert "RELIANCE.NS" in text


def test_issues_table_columns_and_order():
    df = break_row(break_row(frame(), 40, Low=-2.0), 30, Close=np.nan)
    _, issues = validate_prices(df, "S")
    assert list(issues.columns) == ["symbol", "date", "action", "reason", "rule"]
    assert issues["date"].tolist() == sorted(issues["date"])
    assert set(issues["symbol"]) == {"S"}


# --------------------------------------------------------------------------- load_prices: the raw file stays as it is
@pytest.fixture
def raw_file(tmp_path, monkeypatch):
    df = break_row(frame(), 30, Close=np.nan)
    path = tmp_path / "X.csv"
    df.to_csv(path)
    monkeypatch.setattr(fp, "price_path", lambda cfg, symbol: path)
    monkeypatch.setattr(fp, "_REPORTED", set())
    return path, df


def test_load_prices_validates_but_never_edits_the_raw_file(cfg, raw_file):
    path, df = raw_file
    before = path.read_bytes()
    out = load_prices(cfg, "X")
    assert path.read_bytes() == before
    assert out.iloc[30][OHLC].isna().all() and len(out) == len(df)
    assert out.attrs["data_quality"][0]["date"] == str(df.index[30].date())


def test_load_prices_logs_each_problem_once_per_process(cfg, raw_file, caplog):
    with caplog.at_level(logging.WARNING, logger="src.fetch_prices"):
        load_prices(cfg, "X")
        load_prices(cfg, "X")
    assert caplog.text.count("missing Open/High/Low/Close value") == 1


def test_load_prices_missing_file(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(fp, "price_path", lambda cfg, symbol: tmp_path / "nope.csv")
    with pytest.raises(FileNotFoundError):
        load_prices(cfg, "X")
    assert load_prices(cfg, "X", required=False) is None


def test_the_data_quality_log_csv_is_written(cfg, raw_file, tmp_path, monkeypatch):
    log_path = tmp_path / "log.csv"
    monkeypatch.setattr(fp, "path_of", lambda cfg, key, make_parent=False: log_path)
    cfg = {**cfg, "ticker": "X", "benchmark": "X", "crude": "X"}
    report = write_data_quality_log(cfg)
    saved = pd.read_csv(log_path)
    assert len(saved) == len(report) >= 1
    assert list(saved.columns) == ["symbol", "date", "action", "reason", "rule"]
    assert "missing Open/High/Low/Close value" in saved["reason"].iloc[0]
    assert data_quality_report(cfg).shape[1] == 5


# --------------------------------------------------------------------------- sessions: returns, indicators and labels
def with_gap(pos=30, n=80):
    """n real sessions; session `pos` has no valid prices. Returns (clean_prices output, the untouched frame)."""
    raw = frame(n)
    return clean_prices(break_row(raw, pos, Close=np.nan)), raw


def test_returns_are_never_computed_across_a_missing_session():
    out, raw = with_gap()
    c = out["Close"]
    r1, r5 = pct(c, 1), pct(c, 5)
    assert np.isnan(r1.iloc[30]) and np.isnan(r1.iloc[31])                     # no 29 -> 31 'one day' return
    assert np.isnan(r5.iloc[30]) and np.isnan(r5.iloc[35])
    # five SESSIONS back from session 33 is session 28, and that counts the empty session in between
    assert r5.iloc[33] == pytest.approx(raw["Close"].iloc[33] / raw["Close"].iloc[28] - 1)
    assert r5.iloc[36] == pytest.approx(raw["Close"].iloc[36] / raw["Close"].iloc[31] - 1)


def test_pct_does_not_forward_fill():
    s = pd.Series([100.0, np.nan, 110.0, 121.0])
    r = pct(s, 1)
    assert np.isnan(r.iloc[1]) and np.isnan(r.iloc[2]) and r.iloc[3] == pytest.approx(0.1)


def test_technical_features_around_a_gap_use_real_sessions():
    out, raw = with_gap(pos=40, n=120)
    f = technical_features(out, W, H)
    ref = technical_features(raw, W, H)
    pd.testing.assert_frame_equal(f.iloc[:39], ref.iloc[:39], check_dtype=False)         # everything before the gap is untouched
    assert f["ret_1d"].iloc[[40, 41]].isna().all()
    # SMA windows that contain the empty session are missing, windows that do not are exactly the old values
    assert f["close_vs_sma20"].iloc[40:60].isna().all() and f["close_vs_sma20"].iloc[60:].notna().all()
    assert f["close_vs_sma50"].iloc[40:90].isna().all()
    pd.testing.assert_series_equal(f["close_vs_sma20"].iloc[60:], ref["close_vs_sma20"].iloc[60:], check_exact=False, rtol=1e-12)


def test_atr_and_spread_features_work_on_a_calendar_with_an_empty_session():
    """Regression: the validation report is kept in `attrs` as plain records. A DataFrame in attrs makes pandas.concat fail
    inside atr()."""
    out, _ = with_gap()
    f = technical_features(out, W, H)
    assert f["atr_pct"].notna().sum() > 40
    assert f["close_pos_in_range"].iloc[30] != 0.5 and np.isnan(f["close_pos_in_range"].iloc[30])


def test_labels_need_every_session_they_look_at():
    out, raw = with_gap(pos=40, n=120)
    t = add_targets(out, W, H)
    ref = add_targets(raw, W, H)
    assert np.isnan(t["Direction_1d"].iloc[39]) and np.isnan(t["Direction_1d"].iloc[40])      # tomorrow's / today's close missing
    assert t["Direction_1d"].iloc[38] == ref["Direction_1d"].iloc[38]
    assert t["Direction_1d"].iloc[41] == ref["Direction_1d"].iloc[41]
    # Trend_Up[t] compares SMA20[t+10] with SMA20[t]: missing whenever either window holds the empty session
    needs_gap = [t_ for t_ in range(len(out) - H) if (t_ - W + 1 <= 40 <= t_) or (t_ + H - W + 1 <= 40 <= t_ + H)]
    assert t["Trend_Up"].iloc[needs_gap].isna().all()
    ok = [t_ for t_ in range(W - 1, len(out) - H) if t_ not in needs_gap]          # the first W-1 rows have no SMA yet
    assert t["Trend_Up"].iloc[ok].notna().all()
    pd.testing.assert_series_equal(t["Trend_Up"].iloc[ok], ref["Trend_Up"].iloc[ok])


def test_the_trend_horizon_is_ten_trading_sessions_even_across_a_gap():
    """Trend_Up at session 20 looks at session 30 (10 sessions later). The empty session is at 25 and is not skipped, so the
    label is missing there rather than silently looking at session 31."""
    out, raw = with_gap(pos=25, n=100)
    t = add_targets(out, W, H)
    assert np.isnan(t["Trend_Up"].iloc[20])
    # a gap *outside* every window of a row leaves that row's label equal to the brute-force 10-session answer
    sma = raw["Close"].rolling(W).mean()
    for pos in (80, 85, 89):
        assert t["Trend_Up"].iloc[pos] == float(sma.iloc[pos + H] > sma.iloc[pos])
    # compressing the calendar (dropping the row) would give a different, wrong 10-day horizon
    squeezed = add_targets(raw.drop(raw.index[25]), W, H)
    assert squeezed["Trend_Up"].notna().sum() > t["Trend_Up"].notna().sum()


def test_dropped_session_never_enters_the_dataset(cfg):
    raw = frame(400)
    out = clean_prices(break_row(raw, 150, Close=np.nan))
    _, ds, _ = build_dataset(cfg, out)
    _, ref, _ = build_dataset(cfg, raw)
    gap_day = out.index[150]
    assert gap_day not in ds.index and out.index[151] not in ds.index            # its ret_1d needs the empty session
    assert ds.index[ds.index > gap_day].min() == out.index[200]                  # the SMA50 window holds the empty session until session 200
    assert len(ds) == len(ref) - 50                                               # exactly the rows whose windows contain it, none invented
    assert ds[["Direction_1d", "Trend_Up"]].isna().sum().tolist() == [2, 20]      # labels that need the empty session are missing too


def test_build_dataset_rows_that_exist_are_complete_and_unchanged(cfg):
    raw = frame(400)
    out = clean_prices(break_row(raw, 150, Close=np.nan))
    _, ds, _ = build_dataset(cfg, out)
    _, ref, _ = build_dataset(cfg, raw)
    feats = [c for c in ds.columns if c not in ("Direction_1d", "Trend_Up") and not c.startswith("fwd_")]
    assert not ds[feats].iloc[:-1].isna().any().any()
    before = ds.index[ds.index < out.index[150]]
    pd.testing.assert_frame_equal(ds.loc[before, feats], ref.loc[before, feats], check_exact=False, rtol=1e-9, atol=1e-12, check_dtype=False)


def test_news_after_a_dropped_session_maps_to_the_next_real_session(cfg):
    """The calendar comes from the price file's dates, so an empty session is still a session (a headline before its close is
    for that day) while a verified non-trading day is not."""
    raw = frame(80)
    out, _ = validate_prices(break_row(raw, 30, Close=np.nan))
    cal_keep = TradingCalendar.from_config(cfg, out.index)
    assert cal_keep.is_trading_day(raw.index[30])
    out2, _ = validate_prices(raw, "X", {"non_trading_days": {str(raw.index[30].date()): "closed"}})
    cal_closed = TradingCalendar.from_config(cfg, out2.index)
    assert not cal_closed.is_trading_day(raw.index[30])
    assert cal_closed.roll_forward(raw.index[30]) == raw.index[31].date()
