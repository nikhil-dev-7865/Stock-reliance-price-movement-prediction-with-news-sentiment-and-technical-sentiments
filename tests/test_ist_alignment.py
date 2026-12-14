"""News after 15:30 IST (and news on weekends / holidays) must map to the NEXT trading day."""
import datetime as dt

import pandas as pd
import pytest

from src.align_market_time import IST, TradingCalendar, to_ist


@pytest.fixture
def cal(cfg):
    """Rule-based calendar: Monday-Friday minus the fixed holidays in the config."""
    return TradingCalendar.from_config(cfg)


def at(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz=IST)


D = dt.date


@pytest.mark.parametrize("stamp, expected", [
    ("2025-03-05 08:00:00", D(2025, 3, 5)),    # Wednesday, before the open
    ("2025-03-05 10:00:00", D(2025, 3, 5)),    # during the session
    ("2025-03-05 15:29:59", D(2025, 3, 5)),    # one second before the close
    ("2025-03-05 15:30:00", D(2025, 3, 5)),    # exactly at the close still counts for today
    ("2025-03-05 15:30:01", D(2025, 3, 6)),    # one second after the close -> Thursday
    ("2025-03-05 21:00:00", D(2025, 3, 6)),    # evening news -> Thursday
    ("2025-03-07 16:00:00", D(2025, 3, 10)),   # Friday after close -> Monday
    ("2025-03-08 11:00:00", D(2025, 3, 10)),   # Saturday -> Monday
    ("2025-03-09 11:00:00", D(2025, 3, 10)),   # Sunday -> Monday
])
def test_cutoff_and_weekend(cal, stamp, expected):
    assert cal.map_timestamp(at(stamp)) == expected


def test_fixed_holiday_is_skipped(cal):
    # 15 August 2025 is a Friday and an NSE holiday (Independence Day)
    assert cal.map_timestamp(at("2025-08-15 10:00:00")) == D(2025, 8, 18)
    assert cal.map_timestamp(at("2025-08-14 16:00:00")) == D(2025, 8, 18)   # Thursday after close


def test_extra_holiday_from_config(cfg):
    cfg = {**cfg, "market": {**cfg["market"], "extra_holidays": ["2025-03-06"]}}
    cal = TradingCalendar.from_config(cfg)
    assert cal.map_timestamp(at("2025-03-05 16:00:00")) == D(2025, 3, 7)


def test_utc_input_is_converted_to_ist(cal):
    # 10:00 UTC is 15:30 IST
    assert cal.map_timestamp(pd.Timestamp("2025-03-05 10:00:00", tz="UTC")) == D(2025, 3, 5)
    assert cal.map_timestamp(pd.Timestamp("2025-03-05 10:00:01", tz="UTC")) == D(2025, 3, 6)
    # 21:00 UTC on Wednesday is already 02:30 IST on Thursday
    assert cal.map_timestamp(pd.Timestamp("2025-03-05 21:00:00", tz="UTC")) == D(2025, 3, 6)


def test_naive_timestamp_is_rejected(cal):
    with pytest.raises(ValueError):
        cal.map_timestamp(pd.Timestamp("2025-03-05 10:00:00"))


def test_price_file_days_override_the_rule(cfg):
    # The exchange was closed on Thursday 6 March (no price row), so Wednesday evening news -> Friday
    days = pd.DatetimeIndex(["2025-03-03", "2025-03-04", "2025-03-05", "2025-03-07", "2025-03-10"])
    cal = TradingCalendar.from_config(cfg, days)
    assert not cal.is_trading_day("2025-03-06")
    assert cal.map_timestamp(at("2025-03-05 16:00:00")) == D(2025, 3, 7)
    # dates after the last price row fall back to the rule
    assert cal.next_trading_day("2025-03-10") == D(2025, 3, 11)


def test_series_matches_single_mapping(cal):
    stamps = pd.Series([at("2025-03-05 10:00"), at("2025-03-05 16:00"), at("2025-03-07 20:00"),
                        at("2025-03-08 09:00"), at("2025-08-15 12:00")])
    mapped = cal.map_series(stamps)
    expected = [pd.Timestamp(cal.map_timestamp(t)) for t in stamps]
    assert list(mapped) == expected
    assert (mapped >= stamps.dt.tz_localize(None).dt.normalize()).all()   # never earlier than the publish day


def test_next_trading_day_skips_weekend(cal):
    assert cal.next_trading_day("2025-03-07") == D(2025, 3, 10)           # Friday -> Monday
    assert cal.next_trading_day("2025-03-05") == D(2025, 3, 6)


def test_to_ist_assumes_ist_for_naive_values():
    out = to_ist(pd.Series(["2025-03-05 10:00:00"]), "Asia/Kolkata")
    assert out.iloc[0] == at("2025-03-05 10:00:00")
    assert str(out.dt.tz) == "Asia/Kolkata"
