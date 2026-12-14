"""Forward test: record every signal BEFORE the answer is known, then score it against real prices.

    python -m src.predict_next_day --refresh    # after 16:00 IST: makes the signal AND logs it
    python -m src.prediction_log                # scores every logged signal whose answer is known

Why this matters: the walk-forward results in the README are historical. This log is the evidence
that grows from today on: each row is written once, with the time it was written, and the
outcome is read later from the real price file. Nothing in the log is ever rewritten.

Rules that keep it honest
* One row per (as_of_close, target). The first row wins; a second run the same day adds nothing.
* A signal is only logged if it is written BEFORE the next session opens (09:15 IST on the next
  trading day) and not while the market is open. Late entries would be hindsight and are refused.
* Signals from `--model ...` experiments are not logged.
* Outcomes come from the price file, never from the model:
    Direction_1d : Close on the next trading day > Close on as_of_close
    Trend_Up     : SMA20 ten trading days later > SMA20 on as_of_close
* NOT SURE signals are kept in the log but are not counted as right or wrong.

Uncertainty of the forward-test accuracy
* Only answered signals count; pending ones are excluded from every accuracy and interval.
* The interval is a 95 % moving-block bootstrap (src/intervals.py): block 10 trading days for Trend_Up, whose answers
  overlap (each looks 10 days ahead), block 1 for Direction_1d. Fixed seed, so the same log gives the same interval.
* `independent_answers` = answered signals whose outcome window starts after the previous counted one has ended (for
  Trend_Up about one in ten days). No numerical Trend_Up interval is shown before about 30 of them exist
  (`intervals.forward_min_independent`); until then the status says "Too few independent signals ...".
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
from scipy import stats

from .align_market_time import IST, parse_hhmm
from . import intervals
from .config import load_config, path_of
from .fetch_prices import load_prices

log = logging.getLogger(__name__)

LOG_COLUMNS = ["logged_at", "as_of_close", "next_trading_day", "target", "model", "p_up", "signal",
               "close_price", "walk_forward_accuracy", "model_trained_on"]


def log_path(cfg: dict):
    return path_of(cfg, "prediction_log")


def scored_path(cfg: dict):
    return path_of(cfg, "prediction_scored")


def read_log(cfg: dict) -> pd.DataFrame:
    path = log_path(cfg)
    if not path.exists():
        return pd.DataFrame(columns=LOG_COLUMNS)
    return pd.read_csv(path, dtype={"as_of_close": str, "next_trading_day": str, "target": str, "signal": str, "model": str})


# --------------------------------------------------------------------------- writing
def log_result(cfg: dict, result: dict, now=None) -> dict:
    """Append the signals of one prediction result. Returns {'added': [...], 'skipped': {target: reason}}."""
    now = pd.Timestamp.now(tz=IST) if now is None else pd.Timestamp(now)
    now = now.tz_localize(IST) if now.tzinfo is None else now.tz_convert(IST)
    out = {"added": [], "skipped": {}}
    targets = list(result["predictions"])
    if "warning" in result:
        return {"added": [], "skipped": {t: f"not logged: {result['warning']}" for t in targets}}

    next_open = pd.Timestamp(result["next_trading_day"]).tz_localize(IST) + pd.Timedelta(
        hours=parse_hhmm(cfg["market"]["open"]).hour, minutes=parse_hhmm(cfg["market"]["open"]).minute)
    if now >= next_open:
        reason = (f"not logged: the next session ({result['next_trading_day']}) has already opened, so this would be a "
                  "hindsight entry. Run it after the close and before the next 09:15 IST.")
        return {"added": [], "skipped": {t: reason for t in targets}}

    existing = read_log(cfg)
    have = set(zip(existing["as_of_close"], existing["target"]))
    rows = []
    for target, p in result["predictions"].items():
        if (result["as_of_close"], target) in have:
            out["skipped"][target] = "already logged for this close"
            continue
        rows.append({"logged_at": now.isoformat(timespec="seconds"), "as_of_close": result["as_of_close"],
                     "next_trading_day": result["next_trading_day"], "target": target, "model": p["model"],
                     "p_up": p["p_up"], "signal": p["signal"], "close_price": result["close_price"],
                     "walk_forward_accuracy": p.get("walk_forward_accuracy"),
                     "model_trained_on": result.get("model_trained_on")})
        out["added"].append(target)
    if rows:
        path = log_path(cfg)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=LOG_COLUMNS).to_csv(path, mode="a", header=not path.exists(), index=False)
    return out


# --------------------------------------------------------------------------- scoring
def wilson(k: int, n: int):
    if n == 0:
        return (np.nan, np.nan)
    ci = stats.binomtest(k, n).proportion_ci(0.95, method="wilson")
    return (ci.low, ci.high)


def score_log(cfg: dict, close: pd.Series | None = None):
    """Return (scored rows, summary per target). `close` can be given for tests."""
    entries = read_log(cfg)
    if entries.empty:
        empty = pd.DataFrame(columns=LOG_COLUMNS + ["outcome_date", "actual_up", "move_pct", "status", "trading_days_left",
                                                    "lean_correct", "call_correct"])
        return empty, summarize(empty, cfg)
    if close is None:
        close = load_prices(cfg, cfg["ticker"])["Close"]
    W, H = cfg["target"]["trend_window"], cfg["target"]["horizon_days"]
    sma = close.rolling(W).mean()
    idx = close.index

    rows = []
    for r in entries.to_dict("records"):
        row = {**r, "outcome_date": None, "actual_up": np.nan, "move_pct": np.nan, "status": "pending", "trading_days_left": np.nan}
        asof = pd.Timestamp(r["as_of_close"])
        if asof in idx:
            pos = idx.get_loc(asof)
            out_pos = pos + (1 if r["target"] == "Direction_1d" else H)       # sessions of the price calendar, an empty session counts
            if out_pos >= len(idx):
                row["trading_days_left"] = out_pos - (len(idx) - 1)
            else:
                now_v, later_v = ((close.iloc[pos], close.iloc[out_pos]) if r["target"] == "Direction_1d"
                                  else (sma.iloc[pos], sma.iloc[out_pos]))
                if not (np.isnan(now_v) or np.isnan(later_v)):                  # a session it needs has no valid price: stays pending
                    row.update(outcome_date=str(idx[out_pos].date()), actual_up=float(later_v > now_v),
                               move_pct=float(later_v / now_v - 1), status="scored")
        rows.append(row)
    scored = pd.DataFrame(rows, columns=LOG_COLUMNS + ["outcome_date", "actual_up", "move_pct", "status", "trading_days_left"])
    lean_up = scored["p_up"].astype(float) >= 0.5
    scored["lean_correct"] = np.where(scored["status"] == "scored", lean_up == (scored["actual_up"] == 1.0), np.nan)
    called = scored["signal"].isin(["UP", "DOWN"]) & (scored["status"] == "scored")
    scored["call_correct"] = np.where(called, (scored["signal"] == "UP") == (scored["actual_up"] == 1.0), np.nan)
    return scored, summarize(scored, cfg)


NOT_ENOUGH = "Too few independent signals for a reliable confidence interval."


def non_overlapping(done: pd.DataFrame) -> pd.Series:
    """True for the answered signals that do not overlap: in date order, a signal is counted when it was made on or after
    the day the previously counted signal's outcome was decided. Direction_1d: all of them. Trend_Up: about one in ten."""
    keep = pd.Series(False, index=done.index)
    last_end = None
    for i, r in done.sort_values("as_of_close").iterrows():
        start, end = pd.Timestamp(r["as_of_close"]), pd.Timestamp(r["outcome_date"])
        if last_end is None or start >= last_end:
            keep[i], last_end = True, end
    return keep


def summarize(scored: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    st = intervals.settings(cfg)
    rows = []
    for target, g in scored.groupby("target", sort=False):
        done = g[g["status"] == "scored"].sort_values("as_of_close")
        calls = done.dropna(subset=["call_correct"])
        k_call, n_call = int(calls["call_correct"].sum()), len(calls)
        k_lean, n_lean = int(done["lean_correct"].sum()), len(done)
        n_indep = int(non_overlapping(done).sum()) if n_lean else 0
        block = int(st["block_days"].get(target, 1))
        wlo, whi = wilson(k_lean, n_lean)
        if n_lean == 0:
            lo, hi, status = np.nan, np.nan, "no answered signals yet"
        elif block > 1 and n_indep < st["forward_min_independent"]:        # overlapping answers: wait for ~30 independent ones
            lo, hi, status = np.nan, np.nan, NOT_ENOUGH
        else:
            lo, hi = intervals.bootstrap_interval(done["lean_correct"].astype(float), block, st["replications"], st["seed"],
                                                  st["level"], tag=str(target))
            status = f"95% block-bootstrap confidence interval, block {block} day(s)"
        rows.append({
            "target": target, "signals_logged": len(g), "answer_known": len(done), "independent_answers": n_indep,
            "waiting": int((g["status"] == "pending").sum()),
            "not_sure": int((done["signal"] == "NOT SURE").sum()),
            "confident_calls": n_call, "confident_correct": k_call,
            "confident_accuracy": k_call / n_call if n_call else np.nan,
            "lean_accuracy": k_lean / n_lean if n_lean else np.nan, "lean_ci_low": lo, "lean_ci_high": hi,
            "ci_block_days": block, "ci_status": status, "lean_wilson_low": wlo, "lean_wilson_high": whi,
            "always_up_accuracy": float((done["actual_up"] == 1.0).mean()) if n_lean else np.nan,
        })
    return pd.DataFrame(rows)


def plain_summary(summary: pd.DataFrame) -> list[str]:
    lines = []
    for r in summary.to_dict("records"):
        head = (f"[{r['target']}] {r['signals_logged']} logged, {r['answer_known']} answered "
                f"({r.get('independent_answers', r['answer_known'])} non-overlapping), {r['waiting']} waiting.")
        if r["answer_known"] == 0:
            lines.append(head)
            continue
        text = f"{head} Leaning UP when P(up) >= 50%: right {r['lean_accuracy']:.0%}"
        if not np.isnan(r["lean_ci_low"]):
            text += f" (95% block-bootstrap confidence interval {r['lean_ci_low']:.0%} to {r['lean_ci_high']:.0%})"
        text += f"; always guessing UP would have been right {r['always_up_accuracy']:.0%}."
        if r.get("ci_status") == NOT_ENOUGH:
            text += f" {NOT_ENOUGH}"
        if r["confident_calls"]:
            text += f" Confident UP/DOWN calls: {r['confident_correct']} of {r['confident_calls']} right."
        else:
            text += " No confident UP/DOWN call yet (all NOT SURE)."
        if r["answer_known"] < 30 and r.get("ci_status") != NOT_ENOUGH:
            text += " Too few answers to say anything about skill."
        lines.append(text)
    return lines


def main(argv=None) -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    scored, summary = score_log(cfg)
    if scored.empty:
        print("No signals logged yet. After 16:00 IST run: python -m src.predict_next_day --refresh")
        return
    out = scored_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(out, index=False)
    show = ["as_of_close", "target", "signal", "p_up", "outcome_date", "actual_up", "move_pct", "call_correct", "status", "trading_days_left"]
    print(scored[show].round(4).to_string(index=False))
    print()
    for line in plain_summary(summary):
        print(line)
    print("\nTrend_Up answers overlap (each looks 10 days ahead): the interval uses 10-day blocks and appears once about "
          f"{intervals.settings(cfg)['forward_min_independent']} non-overlapping answers exist.")
    print(f"Scored copy: {out}")


if __name__ == "__main__":
    main()
