"""Tomorrow's signal from the latest close and the latest news.

    python -m src.predict_next_day            # use the data already on disk
    python -m src.predict_next_day --refresh  # download new prices + news first, score them, rebuild

The newest row of the dataset (today's close, news up to 15:30 IST) is normalized with
the scaler of each target (models/scaler_<target>.pkl, fitted on that target's training rows) and given to the saved classifiers. Two answers are produced:

    Direction_1d : will tomorrow's close be above today's close?
    Trend_Up     : will the 20-day average price be higher 10 trading days from now than today?

A signal is UP when P(up) >= validation.confidence (0.70), DOWN when P(up) <= 0.30, else NOT SURE.
News published after 15:30 IST counts for the next trading day, so it is not part of today's row.
Result: data/processed/reliance_latest_prediction.json. Not investment advice.

Every valid signal is also appended to logs/prediction_log.csv (the forward test, see src/prediction_log.py);
use --no-log to skip that. Signals made while the market is open, from old data, with --model, or after the
next session has opened are not logged.
"""
from __future__ import annotations

import argparse
import json
import logging

import joblib
import pandas as pd

from .align_market_time import IST, parse_hhmm
from .build_features import load_dataset
from .config import load_config, path_of
from .fetch_prices import load_prices
from .normalize import FeatureNormalizer
from .sentiment_scorer import build_calendar

log = logging.getLogger(__name__)

QUESTIONS = {
    "Direction_1d": "Will the next trading day's close be above today's close?",
    "Trend_Up": "Will the 20-day average price be higher 10 trading days from now than today?",
}
DISCLAIMER = "Research output, not investment advice. Past walk-forward accuracy does not promise future results."


def refresh_data(cfg: dict, backend: str | None = None) -> None:
    """Download new prices and news, score the new headlines and rebuild the dataset."""
    from . import build_features, fetch_news, fetch_prices, sentiment_scorer

    scored_path = path_of(cfg, "scored_news")
    if backend is None:
        backend = pd.read_parquet(scored_path, columns=["scorer"])["scorer"].iloc[0] if scored_path.exists() else "finbert"
    fetch_prices.main([])
    fetch_news.main(["--recent-days", "10"])
    sentiment_scorer.main(["--backend", backend])
    build_features.main([])


def signal_from(p_up: float, confidence: float) -> str:
    if p_up >= confidence:
        return "UP"
    if p_up <= 1 - confidence:
        return "DOWN"
    return "NOT SURE"


def scaler_for(cfg: dict, entry: dict) -> FeatureNormalizer:
    """The scaler fitted on the rows this target's models were trained on (registry entry "scaler").
    A registry written before the per-target scalers has one shared models/scaler.pkl instead."""
    file = entry.get("scaler")
    path = path_of(cfg, "models_dir") / file if file else path_of(cfg, "scaler")
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m src.train_model")
    return FeatureNormalizer.load(path)


def price_gap_warning(prices: pd.DataFrame | None, as_of: pd.Timestamp) -> str | None:
    """Warnings about the prices behind the live row, or None.

    * a session WITH valid prices is newer than the newest complete dataset row: a session without valid prices (see the
      data-quality log) leaves the indicators that need it missing, so the signal is for an older date;
    * the newest Yahoo row(s) after the live row were REJECTED by the price validation (missing, non-positive or impossible
      candle): the incomplete data is not used and the signal is for the last complete close."""
    if prices is None:
        return None
    messages = []
    valid = prices["Close"].dropna()
    if not valid.empty and as_of < valid.index[-1]:
        messages.append(f"the newest session with prices is {valid.index[-1].date()}, but the newest complete dataset row is {as_of.date()}: "
                        "a session without valid prices (see data/processed/reliance_data_quality_log.csv) leaves the indicators that need it "
                        "missing, so this signal is for the older date.")
    rejected = [r for r in (prices.attrs.get("data_quality") or [])
                if str(r.get("action", "")).startswith("removed (start or end") and str(r["date"]) > str(as_of.date())]
    if rejected:
        days = ", ".join(sorted(str(r["date"]) for r in rejected))
        why = "; ".join(dict.fromkeys(str(r["reason"]) for r in rejected))
        messages.append(f"the newest price row(s) ({days}) were rejected as incomplete or invalid ({why}) and are not used: this signal is "
                        f"for the last complete close, {as_of.date()}. Run `python -m src.fetch_prices` again once the exchange's final "
                        "candle is available.")
    return " | ".join(messages) or None


def predict(cfg: dict, model_override: str | None = None) -> dict:
    registry_path = path_of(cfg, "model_registry")
    if not registry_path.exists():
        raise FileNotFoundError("models/model_registry.json not found. Run: python -m src.train_model")
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    df, spec = load_dataset(cfg)
    if spec["features"] != registry["features"]:
        raise RuntimeError("the dataset features differ from the ones the models were trained on. "
                           "Run: python -m src.train_model")

    live = df.iloc[[-1]]
    as_of = live.index[0]
    calendar = build_calendar(cfg)
    next_day = calendar.next_trading_day(as_of)
    confidence = registry["confidence"]

    result = {
        "as_of_close": str(as_of.date()),
        "next_trading_day": str(next_day),
        "generated_at": pd.Timestamp.now(tz=IST).isoformat(timespec="seconds"),
        "model_trained_on": registry.get("created"),
        "data_age_days": (pd.Timestamp.now(tz=IST).date() - as_of.date()).days,
        "close_price": float(live["Close"].iloc[0]),
        "headlines_in_last_5_trading_days": int(df["n_headlines"].tail(5).sum()) if "n_headlines" in df else None,
        "normalization": registry["normalization"]["method"],
        "predictions": {},
        "disclaimer": DISCLAIMER,
    }
    now_ist = pd.Timestamp.now(tz=IST)
    if as_of.date() == now_ist.date() and now_ist.time() < parse_hhmm(cfg["market"]["data_final"]):
        result["warning"] = (f"the newest row is today ({as_of.date()}) and it is {now_ist:%H:%M} IST: the market is open, so this is "
                             f"not a closing price. Run `python -m src.fetch_prices` again after {cfg['market']['data_final']} IST.")
    elif result["data_age_days"] > 5:
        result["warning"] = f"the newest price is {result['data_age_days']} days old. Run with --refresh."
    gap = price_gap_warning(load_prices(cfg, cfg["ticker"], required=False), as_of)
    if gap:
        result["warning"] = f"{result['warning']} | {gap}" if "warning" in result else gap

    for target, entry in registry["targets"].items():
        name = model_override or entry["best_model"]
        X = scaler_for(cfg, entry).transform(live[registry["features"]])
        clf = joblib.load(path_of(cfg, "models_dir") / entry["models"][name]["file"])
        p_up = float(clf.predict_proba(X)[0, 1])
        wf = entry["models"][name].get("walk_forward", {})
        base = entry.get("baselines", {})
        nested = entry.get("nested_selection") or {}
        pred = {
            "question": QUESTIONS[target],
            "model": name,
            "p_up": round(p_up, 4),
            "signal": signal_from(p_up, confidence),
            "walk_forward_accuracy": wf.get("accuracy"),
            "walk_forward_roc_auc": wf.get("roc_auc"),
            "accuracy_when_confident": wf.get("confident_accuracy"),
            "share_of_days_confident": wf.get("confident_share_of_days"),
            "always_up_accuracy": base.get("always_up"),
            # the live model was chosen on the same test years it is scored on; this is the honest figure
            "nested_accuracy": nested.get("accuracy"),
            "nested_roc_auc": nested.get("roc_auc"),
        }
        if "simple_rule" in base:
            pred["simple_rule_accuracy"] = base["simple_rule"]
        edge = wf.get("edge_vs_always_up")
        if edge is not None and edge < 0.02:
            pred["note"] = "In the walk-forward test this model was not clearly better than always guessing UP. Treat it as weak evidence."
        result["predictions"][target] = pred
    return result


def write_prediction(cfg: dict, result: dict):
    out = path_of(cfg, "latest_prediction", make_parent=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh", action="store_true", help="fetch new prices and news first")
    parser.add_argument("--backend", choices=["finbert", "lexicon"], default=None, help="sentiment scorer used with --refresh")
    parser.add_argument("--model", default=None, help="use this model for both targets instead of the best one")
    parser.add_argument("--no-log", action="store_true", help="do not add this signal to logs/prediction_log.csv")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    if args.refresh:
        refresh_data(cfg, args.backend)

    result = predict(cfg, args.model)
    out = write_prediction(cfg, result)

    print(f"\nRELIANCE.NS  |  data up to the close of {result['as_of_close']}  |  signal for {result['next_trading_day']}")
    for target, p in result["predictions"].items():
        acc = "n/a" if p["walk_forward_accuracy"] is None else f"{p['walk_forward_accuracy']:.1%}"
        print(f"\n[{target}] {p['question']}")
        up = "n/a" if p["always_up_accuracy"] is None else f"{p['always_up_accuracy']:.1%}"
        print(f"  {p['signal']:9s} P(up) = {p['p_up']:.1%}   model: {p['model']}   walk-forward accuracy: {acc}"
              f"   always-UP: {up}")
        if p.get("nested_accuracy") is not None:
            print(f"  walk-forward accuracy above was chosen on the same test years; with the algorithm chosen on earlier "
                  f"years only (nested): {p['nested_accuracy']:.1%}")
        if "note" in p:
            print(f"  note: {p['note']}")
    if "warning" in result:
        print("\nWARNING:", result["warning"])
    if args.no_log:
        print("\nForward-test log: skipped (--no-log).")
    elif args.model:
        print("\nForward-test log: skipped (--model is an experiment, only the best model is logged).")
    else:
        from . import prediction_log

        outcome = prediction_log.log_result(cfg, result)
        for target in outcome["added"]:
            print(f"\nForward-test log: {target} recorded in {cfg['paths']['prediction_log']}")
        for target, reason in outcome["skipped"].items():
            print(f"\nForward-test log: {target} {reason}")
    print("\n" + DISCLAIMER)
    log.info("saved %s", out)


if __name__ == "__main__":
    main()
