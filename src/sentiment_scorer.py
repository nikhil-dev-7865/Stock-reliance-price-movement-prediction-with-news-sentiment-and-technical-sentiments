"""Score headlines with FinBERT and tag them with a topic.

    python -m src.sentiment_scorer                  # FinBERT (downloads ~440 MB the first time)
    python -m src.sentiment_scorer --backend lexicon  # tiny word list, ONLY for offline testing

sentiment = P(positive) - P(negative), a number from -1 to +1.
Output: data/interim/reliance_scored_news.parquet with the IST market-aligned trading date.
Already scored headlines are kept, so a second run only scores the new ones.
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import re

import numpy as np
import pandas as pd

from .align_market_time import TradingCalendar
from .config import load_config, path_of
from .fetch_news import load_all_news
from .fetch_prices import load_prices

log = logging.getLogger(__name__)

SCORED_COLUMNS = ["news_id", "published_at", "trading_date", "title", "source",
                  "p_pos", "p_neg", "p_neu", "sentiment", "topic", "scorer"]

# Used only by --backend lexicon (offline smoke tests). It is much weaker than FinBERT.
LEXICON_POS = ["surge", "jump", "rise", "gain", "rally", "profit", "record", "beat", "growth", "upgrade",
               "soar", "boost", "wins", "expands", "dividend", "bonus", "approval", "strong", "higher", "buy"]
LEXICON_NEG = ["fall", "drop", "slump", "loss", "decline", "cut", "downgrade", "weak", "plunge", "probe",
               "fine", "penalty", "debt", "concern", "miss", "lower", "slide", "tumble", "crash", "fraud",
               "ban", "lawsuit", "sell"]


# --------------------------------------------------------------------------- helpers
def make_news_id(title: str, published_at) -> str:
    key = re.sub(r"\s+", " ", str(title).lower().strip()) + "|" + str(pd.Timestamp(published_at).tz_convert("UTC"))
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def tag_topics(titles, topics: dict) -> list[str]:
    """Topic with the most keyword hits ('general' when nothing matches)."""
    patterns = {t: [re.compile(r"(?<![a-z0-9])" + re.escape(k.lower())) for k in kws] for t, kws in topics.items()}
    tags = []
    for title in titles:
        text = str(title).lower()
        hits = {t: sum(1 for p in ps if p.search(text)) for t, ps in patterns.items()}
        best = max(hits.values()) if hits else 0
        tags.append(next(t for t, h in hits.items() if h == best) if best > 0 else "general")
    return tags


# --------------------------------------------------------------------------- scoring backends
def score_lexicon(titles) -> pd.DataFrame:
    rows = []
    for title in titles:
        words = re.findall(r"[a-z]+", str(title).lower())
        pos = sum(any(w.startswith(k) for k in LEXICON_POS) for w in words)
        neg = sum(any(w.startswith(k) for k in LEXICON_NEG) for w in words)
        total = pos + neg + 1.0
        rows.append((pos / total, neg / total, 1.0 / total))
    out = pd.DataFrame(rows, columns=["p_pos", "p_neg", "p_neu"])
    out["sentiment"] = out["p_pos"] - out["p_neg"]
    return out


def score_finbert(titles, cfg: dict) -> pd.DataFrame:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    name = cfg["sentiment"]["model"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
    labels = {int(i): str(l).lower() for i, l in model.config.id2label.items()}
    idx = {v: k for k, v in labels.items()}
    for needed in ("positive", "negative", "neutral"):
        if needed not in idx:
            raise RuntimeError(f"{name} has labels {labels}; expected positive/negative/neutral")

    titles = [str(t) for t in titles]
    batch = cfg["sentiment"]["batch_size"]
    probs = []
    with torch.no_grad():
        for i in range(0, len(titles), batch):
            enc = tokenizer(titles[i:i + batch], padding=True, truncation=True,
                            max_length=cfg["sentiment"]["max_length"], return_tensors="pt").to(device)
            probs.append(torch.softmax(model(**enc).logits, dim=-1).cpu().numpy())
            if (i // batch) % 20 == 0:
                log.info("scored %d / %d", min(i + batch, len(titles)), len(titles))
    p = np.vstack(probs) if probs else np.zeros((0, 3))
    out = pd.DataFrame({"p_pos": p[:, idx["positive"]], "p_neg": p[:, idx["negative"]], "p_neu": p[:, idx["neutral"]]})
    out["sentiment"] = out["p_pos"] - out["p_neg"]
    return out


def score_titles(titles, cfg: dict, backend: str = "finbert") -> pd.DataFrame:
    if backend == "finbert":
        return score_finbert(titles, cfg)
    if backend == "lexicon":
        return score_lexicon(titles)
    raise ValueError(f"unknown backend {backend!r}")


# --------------------------------------------------------------------------- main pipeline
def build_calendar(cfg: dict) -> TradingCalendar:
    prices = load_prices(cfg, cfg["ticker"], required=False)
    if prices is None:
        log.warning("no price file: using the weekday + holiday rule as the trading calendar")
        return TradingCalendar.from_config(cfg)
    return TradingCalendar.from_config(cfg, prices.index)


def score_news(cfg: dict, backend: str = "finbert", rescore: bool = False) -> pd.DataFrame:
    news = load_all_news(cfg)
    if news.empty:
        raise RuntimeError("no headlines found in data/raw/news. Run: python -m src.fetch_news")
    # the id comes from the time as written in the file, so headlines scored earlier keep their id (and their FinBERT
    # score) even when published_at is later adjusted, see fetch_news.adjust_placeholder_times
    stamp = news["published_raw"] if "published_raw" in news else news["published_at"]
    news["news_id"] = [make_news_id(t, p) for t, p in zip(news["title"], stamp)]
    news = news.drop_duplicates("news_id")

    out_path = path_of(cfg, "scored_news", make_parent=True)
    old = pd.DataFrame(columns=SCORED_COLUMNS)
    if out_path.exists() and not rescore:
        old = pd.read_parquet(out_path)
        if len(old) and old["scorer"].iloc[0] != backend:
            raise RuntimeError(f"{out_path.name} was scored with '{old['scorer'].iloc[0]}', not '{backend}'. "
                               "Use --rescore to score everything again with the new backend.")
    todo = news[~news["news_id"].isin(old["news_id"])].copy()
    log.info("%d headlines in total, %d new to score (%s)", len(news), len(todo), backend)

    if len(todo):
        scores = score_titles(todo["title"].tolist(), cfg, backend)
        todo = todo.reset_index(drop=True)
        todo = pd.concat([todo, scores], axis=1)
        todo["topic"] = tag_topics(todo["title"], cfg["sentiment"]["topics"])
        todo["scorer"] = backend

    kept = old[old["news_id"].isin(news["news_id"])] if len(old) else old
    scored = pd.concat([kept, todo], ignore_index=True) if len(todo) else kept.copy()
    calendar = build_calendar(cfg)
    scored["published_at"] = scored["news_id"].map(news.set_index("news_id")["published_at"])   # always the current time rule
    scored["trading_date"] = calendar.map_series(pd.to_datetime(scored["published_at"], utc=True))
    scored = scored.sort_values("published_at").reset_index(drop=True)[SCORED_COLUMNS]
    scored.to_parquet(out_path, index=False)
    log.info("saved %d scored headlines -> %s", len(scored), out_path)
    return scored


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backend", choices=["finbert", "lexicon"], default="finbert")
    parser.add_argument("--rescore", action="store_true", help="score every headline again")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    score_news(load_config(), args.backend, args.rescore)


if __name__ == "__main__":
    main()
