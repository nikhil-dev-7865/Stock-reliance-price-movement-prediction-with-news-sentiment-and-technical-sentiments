"""Parsing of price / news inputs and the topic tagger. No internet needed."""
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from src.align_market_time import IST, TradingCalendar
from src.fetch_news import _parse_times, _parse_times_raw, is_relevant, load_all_news, parse_google_rss
from src.fetch_prices import clean_prices
from src import sentiment_scorer
from src.sentiment_scorer import make_news_id, score_lexicon, tag_topics

RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>x</title>
<item><title>Reliance Industries shares jump after Q3 profit - Mint</title>
  <pubDate>Wed, 05 Mar 2025 09:59:00 GMT</pubDate><source url="https://livemint.com">Mint</source></item>
<item><title>Jio raises tariffs</title><pubDate>Wed, 05 Mar 2025 10:01:00 GMT</pubDate></item>
<item><title></title><pubDate>Wed, 05 Mar 2025 10:01:00 GMT</pubDate></item>
</channel></rss>"""


def test_parse_google_rss():
    rows = parse_google_rss(RSS)
    assert len(rows) == 2                                                       # the empty title is dropped
    assert rows[0]["title"] == "Reliance Industries shares jump after Q3 profit"   # source suffix removed
    assert rows[0]["source"] == "Mint" and rows[1]["source"] == "Google News"
    assert rows[0]["published_at"] == pd.Timestamp("2025-03-05 09:59:00", tz="UTC")
    # 09:59 UTC = 15:29 IST (same day), 10:01 UTC = 15:31 IST (next day)
    cal = TradingCalendar(close_time=dt.time(15, 30))
    assert cal.map_timestamp(rows[0]["published_at"]) == dt.date(2025, 3, 5)
    assert cal.map_timestamp(rows[1]["published_at"]) == dt.date(2025, 3, 6)


@pytest.mark.parametrize("title, expected", [
    ("Reliance Industries Q3 profit rises", True),
    ("RIL shares hit record high", True),
    ("Jio Platforms adds subscribers", True),
    ("Mukesh Ambani meets investors", True),
    ("Reliance Power shares jump 5%", False),             # different company
    ("Anil Ambani's Reliance Infra faces probe", False),
    ("India's reliance on imported oil grows", False),      # the English word
    ("Sensex ends higher on banking rally", False),
])
def test_relevance_filter(cfg, title, expected):
    assert is_relevant(title, cfg["relevance"]) is expected


def test_clean_prices_flattens_yfinance_columns():
    idx = pd.to_datetime(["2025-01-02", "2025-01-01", "2025-01-02"])
    cols = pd.MultiIndex.from_product([["Open", "High", "Low", "Close", "Volume"], ["RELIANCE.NS"]], names=["Price", "Ticker"])
    raw = pd.DataFrame(np.array([[10, 11, 9, 10.5, 1000], [10, 11, 9, 10.6, 1100], [10, 11, 9, 10.7, 1200]], dtype=float), index=idx, columns=cols)
    out = clean_prices(raw)
    assert list(out.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert out.index.is_monotonic_increasing and out.index.is_unique and out.index.name == "Date"
    assert out.loc["2025-01-02", "Close"] == 10.7                                # last duplicate kept


def test_parse_times_variants(cfg):
    s = pd.Series(["2025-03-05T10:00:00+00:00",     # UTC aware -> 15:30 IST
                   "2025-03-05 10:00:00",            # naive -> assumed IST
                   "2025-03-05",                     # date only
                   "20250305"])                      # compact date (Kaggle style)
    out = _parse_times(s, cfg)
    assert out.iloc[0] == pd.Timestamp("2025-03-05 15:30:00", tz=IST)
    assert out.iloc[1] == pd.Timestamp("2025-03-05 10:00:00", tz=IST)
    assert out.iloc[2] == pd.Timestamp("2025-03-05 23:59:00", tz=IST)           # after the close -> next trading day
    assert out.iloc[3] == pd.Timestamp("2025-03-05 23:59:00", tz=IST)
    cal = TradingCalendar.from_config(cfg)
    assert cal.map_timestamp(out.iloc[2]) == dt.date(2025, 3, 6)


def test_load_all_news_merges_files_and_deduplicates(cfg, tmp_path):
    pd.DataFrame({"headline": ["Reliance Industries buys stake in firm", "Sensex rises on global cues"],
                  "date": ["2025-03-05 11:00:00", "2025-03-05 11:00:00"]}).to_csv(tmp_path / "moneycontrol.csv", index=False)
    pd.DataFrame({"title": ["Reliance Industries buys stake in firm", "Jio Platforms launches new plan today"],
                  "published_at": ["2025-03-05 11:00:00", "2025-03-06T05:00:00+00:00"],
                  "source": ["ET", "ET"]}).to_csv(tmp_path / "economic_times.csv", index=False)
    pd.DataFrame({"title": ["Reliance Industries ignored"], "published_at": ["2025-03-05"]}).to_csv(tmp_path / "_log.csv", index=False)
    local = {**cfg, "paths": {**cfg["paths"], "news_dir": str(tmp_path)}}
    news = load_all_news(local)
    assert len(news) == 2                                                       # duplicate removed, irrelevant + _file dropped
    assert news["published_at"].is_monotonic_increasing
    assert str(news["published_at"].dt.tz) == "Asia/Kolkata"


def test_topic_tagging(cfg):
    topics = cfg["sentiment"]["topics"]
    titles = ["Jio raises tariff for 5G plans", "Reliance Retail opens 100 new stores", "Reliance Q2 profit beats estimates",
              "Reliance Industries ends flat", "Reliance to acquire stake, SEBI approval awaited"]
    assert tag_topics(titles, topics) == ["telecom_jio", "retail", "results", "general", "deals_regulatory"]


def test_lexicon_scorer_sign_and_news_id():
    s = score_lexicon(["Shares surge on record profit", "Shares plunge after probe and fine", "Reliance holds meeting"])
    assert s["sentiment"].iloc[0] > 0 > s["sentiment"].iloc[1] and s["sentiment"].iloc[2] == 0
    ts = pd.Timestamp("2025-03-05 11:00", tz=IST)
    assert make_news_id("Hello  World", ts) == make_news_id("hello world ", ts)
    assert make_news_id("Hello World", ts) != make_news_id("Hello World", ts + pd.Timedelta(minutes=1))


@pytest.mark.skip(reason="downloads the 440 MB FinBERT model; run by hand: pytest -k finbert --runxfail")
def test_finbert_sign(cfg):  # pragma: no cover
    from src.sentiment_scorer import score_finbert
    s = score_finbert(["Reliance profit jumps to record high", "Reliance shares crash on fraud probe"], cfg)
    assert s["sentiment"].iloc[0] > 0 > s["sentiment"].iloc[1]


# ---------------------------------------------------------------------------- Google News windows (no internet)
def _fake_rss(start: str, n: int) -> str:
    items = "".join(
        f"<item><title>Reliance Industries headline {start} {i} - Mint</title>"
        f"<pubDate>Wed, 05 Mar 2025 09:59:00 GMT</pubDate><source url='x'>Mint</source></item>" for i in range(n))
    return f"<rss><channel>{items}</channel></rss>"


def _window_of(url: str):
    import re
    from urllib.parse import unquote_plus
    q = unquote_plus(url)
    a, b = (re.search(rf"{k}:(\d{{4}}-\d{{2}}-\d{{2}})", q).group(1) for k in ("after", "before"))
    return a, (dt.date.fromisoformat(b) - dt.date.fromisoformat(a)).days


def test_google_window_is_split_when_a_page_is_full(cfg, monkeypatch):
    from src import fetch_news
    calls = []

    def fake_get(url, retries=3):
        start, days = _window_of(url)
        calls.append(days)
        return _fake_rss(start, 100 if days > 8 else 3)             # a full page means "maybe truncated"

    monkeypatch.setattr(fetch_news, "_get", fake_get)
    local = {**cfg, "news": {**cfg["news"], "sleep_seconds": 0}}
    rows = fetch_news.fetch_google_window("Reliance Industries", dt.date(2025, 3, 1), dt.date(2025, 3, 31), local)
    assert calls[0] == 30 and len(calls) > 1 and min(calls) <= 8     # the 30-day window was cut into smaller ones
    assert len(rows) == 3 * sum(1 for d in calls if d <= 8)          # only the small windows kept their 3 items


def test_google_fetch_is_incremental(cfg, monkeypatch, tmp_path):
    from src import fetch_news
    calls = []

    def fake_get(url, retries=3):
        start, _ = _window_of(url)
        calls.append(start)
        return _fake_rss(start, 3)

    monkeypatch.setattr(fetch_news, "_get", fake_get)
    local = {**cfg, "keywords": ["Reliance Industries"], "paths": {**cfg["paths"], "news_dir": str(tmp_path)},
             "news": {**cfg["news"], "sleep_seconds": 0}}
    first = fetch_news.fetch_google(local, dt.date(2025, 1, 1), dt.date(2025, 3, 1))
    n_calls = len(calls)
    assert n_calls == 2 and len(first) == 6
    second = fetch_news.fetch_google(local, dt.date(2025, 1, 1), dt.date(2025, 3, 1))
    assert len(calls) == n_calls                                     # finished windows are not requested again
    assert len(second) == 6                                          # and nothing is duplicated
    assert str(pd.to_datetime(second["published_at"]).dt.tz) == "UTC"


# ---------------------------------------------------------------------------- unfinished trading day
def _frame(last_day: str) -> pd.DataFrame:
    idx = pd.DatetimeIndex(["2026-11-19", "2026-11-20", last_day], name="Date")
    return pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": [10.0, 11.0, 12.0], "Volume": 1.0}, index=idx)


def test_today_row_is_dropped_while_the_market_is_open():
    from src.fetch_prices import drop_unfinished_day
    df = _frame("2026-11-23")
    for stamp in ("2026-11-23 09:20", "2026-11-23 10:54", "2026-11-23 15:45", "2026-11-23 15:59"):
        assert drop_unfinished_day(df, "16:00", now=pd.Timestamp(stamp, tz=IST)).index[-1] == pd.Timestamp("2026-11-20"), stamp


def test_today_row_is_kept_after_the_close_is_final():
    from src.fetch_prices import drop_unfinished_day
    df = _frame("2026-11-23")
    assert len(drop_unfinished_day(df, "16:00", now=pd.Timestamp("2026-11-23 16:00", tz=IST))) == 3
    assert len(drop_unfinished_day(df, "16:00", now=pd.Timestamp("2026-11-23 21:30", tz=IST))) == 3


def test_older_rows_are_never_dropped():
    from src.fetch_prices import drop_unfinished_day
    df = _frame("2026-11-23")
    assert len(drop_unfinished_day(df, "16:00", now=pd.Timestamp("2026-11-24 09:30", tz=IST))) == 3     # next morning
    assert len(drop_unfinished_day(_frame("2026-11-20"), "16:00", now=pd.Timestamp("2026-11-22 11:00", tz=IST))) == 3  # Sunday
    # a UTC clock is converted: 05:24 UTC is 10:54 IST
    assert len(drop_unfinished_day(df, "16:00", now=pd.Timestamp("2026-11-23 05:24", tz="UTC"))) == 2


# --------------------------------------------------------------------------- Google's placeholder times
def pacific_midnight(day: str) -> str:
    """How Google News RSS stamps a date-only item: midnight US Pacific, written in UTC."""
    return str(pd.Timestamp(f"{day} 00:00", tz="America/Los_Angeles").tz_convert("UTC"))


def test_google_placeholder_time_counts_as_date_only_not_as_a_midday_headline(cfg):
    summer, winter = pacific_midnight("2025-07-07"), pacific_midnight("2025-12-05")     # 07:00Z and 08:00Z
    assert summer.endswith("07:00:00+00:00") and winter.endswith("08:00:00+00:00")
    real = "2025-12-05T10:00:00+00:00"                                                  # 15:30 IST: a real clock time
    s = pd.Series([summer, winter, real])
    cal = TradingCalendar.from_config(cfg)

    raw = _parse_times_raw(s, cfg)
    assert raw.iloc[0] == pd.Timestamp("2025-07-07 12:30:00", tz=IST) and raw.iloc[1] == pd.Timestamp("2025-12-05 13:30:00", tz=IST)
    assert cal.map_timestamp(raw.iloc[1]) == dt.date(2025, 12, 5)        # taken at face value it would count for Friday itself

    out = _parse_times(s, cfg)
    assert out.iloc[0] == pd.Timestamp("2025-07-07 23:59:00", tz=IST)
    assert out.iloc[1] == pd.Timestamp("2025-12-05 23:59:00", tz=IST)
    assert out.iloc[2] == pd.Timestamp("2025-12-05 15:30:00", tz=IST)    # real times are left alone
    assert cal.map_timestamp(out.iloc[1]) == dt.date(2025, 12, 8)        # Friday evening -> Monday
    assert cal.map_timestamp(out.iloc[0]) == dt.date(2025, 7, 8)         # Monday evening -> Tuesday
    assert cal.map_timestamp(out.iloc[2]) == dt.date(2025, 12, 5)        # exactly 15:30:00 still counts for that day


def test_placeholder_rule_can_be_switched_off(cfg):
    off = {**cfg, "news": {**cfg["news"], "google_placeholder_tz": None}}
    s = pd.Series([pacific_midnight("2025-12-05")])
    assert _parse_times(s, off).iloc[0] == pd.Timestamp("2025-12-05 13:30:00", tz=IST)


def test_placeholder_times_keep_news_ids_and_scores_but_change_the_trading_day(cfg, tmp_path, monkeypatch):
    day = pacific_midnight("2025-12-05")
    news_dir = tmp_path / "news"
    news_dir.mkdir()
    pd.DataFrame({"title": ["Reliance Industries profit jumps on strong growth", "Jio Platforms adds subscribers, record growth"],
                  "published_at": [day, "2025-12-05T05:00:00+00:00"]}).to_csv(news_dir / "google_news.csv", index=False)
    paths = {**cfg["paths"], "news_dir": str(news_dir), "scored_news": str(tmp_path / "scored.parquet"),
             "prices_dir": str(tmp_path / "no_prices")}
    old_rule = {**cfg, "paths": paths, "news": {**cfg["news"], "google_placeholder_tz": None}}
    new_rule = {**cfg, "paths": paths}

    day_of = lambda frame, title: pd.Timestamp(frame.set_index("title").loc[title, "trading_date"]).date()   # parquet gives Timestamps
    first = "Reliance Industries profit jumps on strong growth"
    before = sentiment_scorer.score_news(old_rule, backend="lexicon")
    assert day_of(before, first) == dt.date(2025, 12, 5)                                  # at face value: same day

    def must_not_score(*args, **kwargs):
        raise AssertionError("headlines that were already scored must not be scored again")
    monkeypatch.setattr(sentiment_scorer, "score_titles", must_not_score)
    after = sentiment_scorer.score_news(new_rule, backend="lexicon")
    by_title = after.set_index("title")
    assert sorted(after["news_id"]) == sorted(before["news_id"])                          # same ids, so no re-scoring
    assert (by_title["sentiment"] == before.set_index("title")["sentiment"]).all()
    assert day_of(after, first) == dt.date(2025, 12, 8)                                   # Friday evening -> Monday
    assert by_title.loc[first, "published_at"] == pd.Timestamp("2025-12-05 23:59", tz=IST)
    assert day_of(after, "Jio Platforms adds subscribers, record growth") == dt.date(2025, 12, 5)   # 10:30 IST: real time, kept
