"""Collect Reliance and subsidiary headlines.

    python -m src.fetch_news                 # Google News RSS (default)
    python -m src.fetch_news --source newsapi
    python -m src.fetch_news --recent-days 7 # only refresh the last week (used by predict_next_day)

Headlines you export from Economic Times, Moneycontrol, Livemint or BSE filings can be put into
data/raw/news/ as CSV files. `load_all_news()` reads every CSV in that folder (columns may be
called title/headline and published_at/date/...), so all sources end up in one table.
"""
from __future__ import annotations

import argparse
import datetime as dt
import email.utils
import logging
import os
import re
import time
import xml.etree.ElementTree as ET
from urllib.parse import quote_plus

import pandas as pd
import requests

from .align_market_time import IST, to_ist
from .config import ROOT, load_config

log = logging.getLogger(__name__)

TITLE_COLUMNS = ["title", "headline", "headline_text", "text"]
TIME_COLUMNS = ["published_at", "published", "pubdate", "pub_date", "publish_date", "datetime", "date"]
SOURCE_COLUMNS = ["source", "publisher", "site"]
GOOGLE_FILE = "google_news.csv"
GOOGLE_LOG = "_google_fetch_log.csv"


# --------------------------------------------------------------------------- relevance
def is_relevant(title: str, relevance: dict) -> bool:
    text = str(title).lower()
    if any(re.search(p, text) for p in relevance.get("exclude", [])):
        return False
    return any(re.search(p, text) for p in relevance.get("include", []))


# --------------------------------------------------------------------------- Google News RSS
def google_rss_url(query: str, start: dt.date, end: dt.date) -> str:
    q = f'"{query}" after:{start.isoformat()} before:{end.isoformat()}'
    return f"https://news.google.com/rss/search?q={quote_plus(q)}&hl=en-IN&gl=IN&ceid=IN:en"


def parse_google_rss(xml_text: str) -> list[dict]:
    """Turn an RSS document into rows with a UTC timestamp."""
    root = ET.fromstring(xml_text)
    rows = []
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        pub = item.findtext("pubDate")
        if not title or not pub:
            continue
        source_el = item.find("source")
        source = (source_el.text or "").strip() if source_el is not None else ""
        if source and title.endswith(" - " + source):
            title = title[: -(len(source) + 3)].strip()
        published = pd.Timestamp(email.utils.parsedate_to_datetime(pub))
        if published.tzinfo is None:
            published = published.tz_localize("UTC")
        rows.append({"published_at": published.tz_convert("UTC"), "title": title, "source": source or "Google News"})
    return rows


def _get(url: str, retries: int = 3) -> str:
    headers = {"User-Agent": "Mozilla/5.0 (research project; reliance-sentiment-ml)"}
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=headers, timeout=30)
            resp.raise_for_status()
            return resp.text
        except requests.RequestException as exc:
            if attempt == retries - 1:
                raise
            log.warning("retry after error: %s", exc)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


def fetch_google_window(query: str, start: dt.date, end: dt.date, cfg: dict) -> list[dict]:
    """One query over [start, end). A full page may be truncated, so the window is split."""
    rows = parse_google_rss(_get(google_rss_url(query, start, end)))
    time.sleep(cfg["news"]["sleep_seconds"])
    if len(rows) >= cfg["news"]["max_items_per_request"] and (end - start).days > 1:
        mid = start + (end - start) / 2
        return fetch_google_window(query, start, mid, cfg) + fetch_google_window(query, mid, end, cfg)
    return rows


def fetch_google(cfg: dict, start: dt.date, end: dt.date) -> pd.DataFrame:
    news_dir = ROOT / cfg["paths"]["news_dir"]
    news_dir.mkdir(parents=True, exist_ok=True)
    log_path = news_dir / GOOGLE_LOG
    done = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame(columns=["query", "start", "end", "n"])
    done_keys = set(zip(done["query"], done["start"], done["end"]))
    recent_cutoff = dt.date.today() - dt.timedelta(days=3)

    step = dt.timedelta(days=cfg["news"]["window_days"])
    windows, cursor = [], start
    while cursor < end:
        windows.append((cursor, min(cursor + step, end)))
        cursor += step

    collected, log_rows = [], []
    for query in cfg["keywords"]:
        for w_start, w_end in windows:
            key = (query, w_start.isoformat(), w_end.isoformat())
            if key in done_keys and w_end < recent_cutoff:
                continue
            try:
                rows = fetch_google_window(query, w_start, w_end, cfg)
            except Exception as exc:  # keep going: one bad window must not lose the others
                log.warning("skipped %s %s..%s: %s", query, w_start, w_end, exc)
                continue
            for r in rows:
                r["query"] = query
            collected.extend(rows)
            log_rows.append({"query": query, "start": key[1], "end": key[2], "n": len(rows)})
            log.info("%-22s %s .. %s  %3d headlines", query, w_start, w_end, len(rows))

    new = pd.DataFrame(collected, columns=["published_at", "title", "source", "query"])
    out_path = news_dir / GOOGLE_FILE
    if out_path.exists():
        old = pd.read_csv(out_path)
        old["published_at"] = pd.to_datetime(old["published_at"], utc=True)
        new = pd.concat([old, new], ignore_index=True)
    new = new.drop_duplicates(subset=["title", "published_at"]).sort_values("published_at")
    new.to_csv(out_path, index=False)
    if log_rows:
        pd.concat([done, pd.DataFrame(log_rows)]).drop_duplicates(["query", "start", "end"], keep="last").to_csv(log_path, index=False)
    return new


# --------------------------------------------------------------------------- NewsAPI (optional)
def fetch_newsapi(cfg: dict, start: dt.date, end: dt.date) -> pd.DataFrame:
    """NewsAPI.org /v2/everything. Needs a key in the environment variable named in the config.
    The free plan only reaches back about a month."""
    key = os.environ.get(cfg["news"]["newsapi_env_key"])
    if not key:
        raise RuntimeError(f"Set the environment variable {cfg['news']['newsapi_env_key']} to use NewsAPI")
    rows = []
    for query in cfg["keywords"]:
        resp = requests.get(
            "https://newsapi.org/v2/everything",
            params={"q": f'"{query}"', "from": start.isoformat(), "to": end.isoformat(), "language": "en",
                    "sortBy": "publishedAt", "pageSize": 100, "apiKey": key},
            timeout=30,
        )
        resp.raise_for_status()
        for art in resp.json().get("articles", []):
            if art.get("title") and art.get("publishedAt"):
                rows.append({"published_at": pd.Timestamp(art["publishedAt"]).tz_convert("UTC"), "title": art["title"].strip(),
                             "source": (art.get("source") or {}).get("name", "NewsAPI"), "query": query})
        time.sleep(cfg["news"]["sleep_seconds"])
    df = pd.DataFrame(rows, columns=["published_at", "title", "source", "query"])
    out = ROOT / cfg["paths"]["news_dir"] / "newsapi_news.csv"
    if out.exists():
        old = pd.read_csv(out)
        old["published_at"] = pd.to_datetime(old["published_at"], utc=True)
        df = pd.concat([old, df], ignore_index=True)
    df = df.drop_duplicates(subset=["title", "published_at"]).sort_values("published_at")
    df.to_csv(out, index=False)
    return df


# --------------------------------------------------------------------------- loading every file
def _first_present(columns, candidates):
    lowered = {c.lower(): c for c in columns}
    for name in candidates:
        if name in lowered:
            return lowered[name]
    return None


def adjust_placeholder_times(ts: pd.Series, cfg: dict) -> pd.Series:
    """Give date-only Google News items the "late in the day" time, like every other date-only source.

    Google News RSS publishes most items with a date and nothing else: the time is a placeholder,
    midnight US Pacific (07:00 or 08:00 UTC = 12:30 or 13:30 IST). Taken at face value those headlines would
    look like they came out BEFORE the 15:30 close and would be counted for the same day, although the real
    time of day is unknown (about 40 % of real news comes after the close). They are therefore moved to
    news.date_only_time (23:59 IST) of the same date, which counts them for the NEXT trading day: a day late
    at worst, never early. Set news.google_placeholder_tz to null to switch this off.
    """
    tzname = cfg["news"].get("google_placeholder_tz")
    if not tzname or len(ts) == 0 or getattr(ts.dt, "tz", None) is None:
        return ts
    local = ts.dt.tz_convert(tzname)
    placeholder = (local.dt.hour == 0) & (local.dt.minute == 0) & (local.dt.second == 0)
    if not placeholder.any():
        return ts
    hh, mm = cfg["news"]["date_only_time"].split(":")
    late = ts.dt.tz_convert(IST).dt.normalize() + pd.Timedelta(hours=int(hh), minutes=int(mm))
    return ts.where(~placeholder, late)


def _parse_times(series: pd.Series, cfg: dict) -> pd.Series:
    """Timestamps -> tz-aware IST, with Google's placeholder times replaced (adjust_placeholder_times)."""
    return adjust_placeholder_times(_parse_times_raw(series, cfg), cfg)


def _parse_times_raw(series: pd.Series, cfg: dict) -> pd.Series:
    """Timestamps -> tz-aware IST, exactly as written in the file.

    * with a UTC offset ("...+00:00", "Z")  -> converted to IST
    * with a time but no offset             -> read as news.naive_tz (IST by default)
    * date only ("2018-01-31", 20180131)    -> news.date_only_time on that day (after the close,
                                               so the headline counts for the next trading day)
    """
    text = series.astype(str).str.strip()
    compact = text.str.fullmatch(r"\d{8}")
    has_tz = text.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True) & text.str.contains(":", regex=False)
    has_time = text.str.contains(":", regex=False)
    tz = cfg["news"]["naive_tz"]
    hh, mm = cfg["news"]["date_only_time"].split(":")
    parts = []

    sel = has_tz & ~compact
    if sel.any():
        parts.append(pd.to_datetime(text[sel], utc=True, format="mixed", errors="coerce").dt.tz_convert(IST))

    sel = has_time & ~has_tz & ~compact
    if sel.any():
        naive = pd.to_datetime(text[sel], format="mixed", errors="coerce")
        parts.append(to_ist(naive, tz))

    sel = compact | ~has_time
    if sel.any():
        day = pd.Series(pd.NaT, index=text.index[sel], dtype="datetime64[ns]")
        c = compact[sel]
        day[c] = pd.to_datetime(text[sel][c], format="%Y%m%d", errors="coerce")
        day[~c] = pd.to_datetime(text[sel][~c], format="mixed", errors="coerce")
        day = day.dt.normalize() + pd.Timedelta(hours=int(hh), minutes=int(mm))
        parts.append(to_ist(day, tz))

    if not parts:
        return pd.Series(pd.NaT, index=series.index, dtype=f"datetime64[ns, {IST.key}]")
    return pd.concat(parts).reindex(series.index)


def load_all_news(cfg: dict) -> pd.DataFrame:
    """Every CSV in data/raw/news -> one table: published_at (IST), title, source."""
    news_dir = ROOT / cfg["paths"]["news_dir"]
    frames = []
    for path in sorted(news_dir.glob("*.csv")):
        if path.name.startswith("_"):
            continue
        raw = pd.read_csv(path)
        title_col = _first_present(raw.columns, TITLE_COLUMNS)
        time_col = _first_present(raw.columns, TIME_COLUMNS)
        if title_col is None or time_col is None:
            log.warning("skipped %s: needs a title column %s and a time column %s", path.name, TITLE_COLUMNS, TIME_COLUMNS)
            continue
        source_col = _first_present(raw.columns, SOURCE_COLUMNS)
        stamped = _parse_times_raw(raw[time_col], cfg)
        frame = pd.DataFrame({
            "published_raw": stamped,                                           # as written: keeps the old news_id stable
            "published_at": adjust_placeholder_times(stamped, cfg),
            "title": raw[title_col].astype(str).str.strip(),
            "source": raw[source_col].astype(str) if source_col else path.stem,
        })
        frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=["published_at", "title", "source"])
    news = pd.concat(frames, ignore_index=True).dropna(subset=["published_at"])
    news = news[news["title"].str.len() > 8]
    keep = news["title"].map(lambda t: is_relevant(t, cfg["relevance"]))
    news = news[keep]
    news = news.drop_duplicates(subset=["title", "published_at"]).sort_values("published_at").reset_index(drop=True)
    return news


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", choices=["google", "newsapi"], default="google")
    parser.add_argument("--start", default=None, help="YYYY-MM-DD (default: start_date in the config)")
    parser.add_argument("--end", default=None, help="YYYY-MM-DD (default: tomorrow)")
    parser.add_argument("--recent-days", type=int, default=None, help="only fetch the last N days")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    end = dt.date.fromisoformat(args.end) if args.end else dt.date.today() + dt.timedelta(days=1)
    if args.recent_days:
        start = end - dt.timedelta(days=args.recent_days + 1)
    else:
        start = dt.date.fromisoformat(args.start or cfg["start_date"])

    df = fetch_google(cfg, start, end) if args.source == "google" else fetch_newsapi(cfg, start, end)
    log.info("saved %d headlines in total for this source", len(df))


if __name__ == "__main__":
    main()
