"""Map a news timestamp to the NSE trading day it can first influence.

Rules
-----
* Time is converted to IST (Asia/Kolkata).
* News published at or before 15:30:00 IST on a trading day counts for that day.
* News published after 15:30:00 IST counts for the NEXT trading day.
* News on a weekend or an NSE holiday counts for the next trading day.

The trading calendar comes from the price file itself (a day is a trading day if it has a
price row). Dates after the last price row fall back to "Monday-Friday, minus the fixed
holidays and the extra holidays in configs/config.yaml".
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from functools import lru_cache
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

IST = ZoneInfo("Asia/Kolkata")


def parse_hhmm(text: str) -> dt.time:
    hour, minute = text.split(":")
    return dt.time(int(hour), int(minute))


@dataclass
class TradingCalendar:
    known_days: np.ndarray = field(default_factory=lambda: np.array([], dtype="datetime64[D]"))
    fixed_holidays: frozenset = frozenset()          # {(month, day)}
    extra_holidays: frozenset = frozenset()          # {datetime.date}
    close_time: dt.time = dt.time(15, 30)

    # ---- construction -------------------------------------------------------
    @classmethod
    def from_config(cls, cfg: dict, price_dates=None) -> "TradingCalendar":
        market = cfg["market"]
        fixed = frozenset(
            (int(mm), int(dd)) for mm, dd in (s.split("-") for s in market.get("fixed_holidays", []))
        )
        extra = frozenset(pd.Timestamp(d).date() for d in market.get("extra_holidays", []))
        if price_dates is None:
            known = np.array([], dtype="datetime64[D]")
        else:
            known = np.unique(pd.DatetimeIndex(price_dates).normalize().values.astype("datetime64[D]"))
        return cls(known, fixed, extra, parse_hhmm(market["close"]))

    # ---- calendar logic -------------------------------------------------------
    def _rule_is_trading(self, day: dt.date) -> bool:
        if day.weekday() >= 5:
            return False
        if (day.month, day.day) in self.fixed_holidays:
            return False
        return day not in self.extra_holidays

    def _in_known_range(self, day: dt.date) -> bool:
        return len(self.known_days) > 0 and self.known_days[0] <= np.datetime64(day) <= self.known_days[-1]

    def is_trading_day(self, day) -> bool:
        day = pd.Timestamp(day).date()
        if self._in_known_range(day):
            return bool(np.isin(np.datetime64(day), self.known_days))
        return self._rule_is_trading(day)

    def roll_forward(self, day) -> dt.date:
        """First trading day on or after `day`."""
        day = pd.Timestamp(day).date()
        while not self.is_trading_day(day):
            day += dt.timedelta(days=1)
        return day

    def next_trading_day(self, day) -> dt.date:
        """First trading day strictly after `day`."""
        return self.roll_forward(pd.Timestamp(day).date() + dt.timedelta(days=1))

    # ---- mapping -----------------------------------------------------------------
    def map_timestamp(self, ts) -> dt.date:
        ts = pd.Timestamp(ts)
        if ts.tzinfo is None:
            raise ValueError("map_timestamp needs a timezone-aware timestamp")
        local = ts.tz_convert(IST)
        seconds = local.hour * 3600 + local.minute * 60 + local.second + local.microsecond / 1e6
        close_seconds = self.close_time.hour * 3600 + self.close_time.minute * 60
        day = local.date()
        if seconds > close_seconds:
            day += dt.timedelta(days=1)
        return self.roll_forward(day)

    def map_series(self, timestamps: pd.Series) -> pd.Series:
        """Vectorised version for a tz-aware datetime Series. Returns midnight Timestamps."""
        local = pd.to_datetime(timestamps, utc=True).dt.tz_convert(IST)
        seconds = local.dt.hour * 3600 + local.dt.minute * 60 + local.dt.second + local.dt.microsecond / 1e6
        close_seconds = self.close_time.hour * 3600 + self.close_time.minute * 60
        day = local.dt.tz_localize(None).dt.normalize()
        day = day + pd.to_timedelta((seconds > close_seconds).astype(int), unit="D")

        @lru_cache(maxsize=None)
        def roll(d: pd.Timestamp) -> pd.Timestamp:
            return pd.Timestamp(self.roll_forward(d))

        return day.map(roll)


def to_ist(timestamps: pd.Series, naive_tz: str = "Asia/Kolkata") -> pd.Series:
    """Parse timestamps to tz-aware IST. Naive values are assumed to be in `naive_tz`."""
    parsed = pd.to_datetime(timestamps, errors="coerce")
    if getattr(parsed.dt, "tz", None) is None:
        parsed = parsed.dt.tz_localize(ZoneInfo(naive_tz), ambiguous="NaT", nonexistent="NaT")
    return parsed.dt.tz_convert(IST)
