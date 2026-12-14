"""The forward-test log must be append-only, honest about timing, and scored from real prices only."""
import numpy as np
import pandas as pd
import pytest

from src import prediction_log as pl
from src.align_market_time import IST
from src.predict_next_day import signal_from


@pytest.fixture
def local(cfg, tmp_path):
    return {**cfg, "paths": {**cfg["paths"], "prediction_log": str(tmp_path / "logs" / "log.csv"),
                             "prediction_scored": str(tmp_path / "logs" / "scored.csv")}}


def result(as_of="2026-11-20", nxt="2026-11-23", p_dir=0.559, p_trend=0.992, **extra):
    res = {"as_of_close": as_of, "next_trading_day": nxt, "close_price": 1500.5, "model_trained_on": "2026-11-22T10:00:00",
           "predictions": {
               "Direction_1d": {"model": "logistic", "p_up": p_dir, "signal": signal_from(p_dir, 0.70), "walk_forward_accuracy": 0.531},
               "Trend_Up": {"model": "random_forest", "p_up": p_trend, "signal": signal_from(p_trend, 0.70), "walk_forward_accuracy": 0.831},
           }}
    res.update(extra)
    return res


def at(text):
    return pd.Timestamp(text, tz=IST)


# --------------------------------------------------------------------------- writing
def test_logs_both_targets_with_a_timestamp_and_never_duplicates(local):
    out = pl.log_result(local, result(), now=at("2026-11-20 17:00"))
    assert out["added"] == ["Direction_1d", "Trend_Up"] and out["skipped"] == {}
    again = pl.log_result(local, result(p_dir=0.9), now=at("2026-11-20 18:30"))      # a second run the same evening
    assert again["added"] == [] and set(again["skipped"]) == {"Direction_1d", "Trend_Up"}

    log = pl.read_log(local)
    assert len(log) == 2
    row = log[log["target"] == "Direction_1d"].iloc[0]
    assert row["logged_at"].startswith("2026-11-20T17:00:00") and row["logged_at"].endswith("+05:30")
    assert row["p_up"] == pytest.approx(0.559)                                       # the FIRST value, not 0.9
    assert row["signal"] == "NOT SURE" and row["as_of_close"] == "2026-11-20" and row["next_trading_day"] == "2026-11-23"
    assert list(log.columns) == pl.LOG_COLUMNS
    assert open(pl.log_path(local), encoding="utf-8").read().count("logged_at") == 1   # one header only


def test_a_new_close_is_appended_after_the_old_rows(local):
    pl.log_result(local, result(), now=at("2026-11-20 17:00"))
    pl.log_result(local, result(as_of="2026-11-23", nxt="2026-11-24"), now=at("2026-11-23 16:30"))
    log = pl.read_log(local)
    assert log["as_of_close"].tolist() == ["2026-11-20", "2026-11-20", "2026-11-23", "2026-11-23"]


def test_nothing_is_logged_when_the_prediction_carries_a_warning(local):
    out = pl.log_result(local, result(warning="the market is open"), now=at("2026-11-20 17:00"))
    assert out["added"] == [] and "market is open" in out["skipped"]["Direction_1d"]
    assert not pl.log_path(local).exists()


def test_late_entries_are_refused_so_the_log_cannot_use_hindsight(local):
    # next session is Mon 23 Nov and opens 09:15 IST
    out = pl.log_result(local, result(), now=at("2026-11-23 09:15"))                 # exactly at the open: refused
    assert out["added"] == [] and "hindsight" in out["skipped"]["Trend_Up"]
    out = pl.log_result(local, result(), now=at("2026-11-23 14:00"))
    assert out["added"] == []
    assert not pl.log_path(local).exists()
    ok = pl.log_result(local, result(), now=at("2026-11-23 09:14"))                  # a minute before the open is fine
    assert len(ok["added"]) == 2


def test_weekend_entry_for_monday_is_accepted(local):
    out = pl.log_result(local, result(), now=at("2026-11-21 11:00"))                 # Saturday
    assert len(out["added"]) == 2


def test_naive_and_utc_clocks_are_read_as_ist(local):
    pl.log_result(local, result(), now=pd.Timestamp("2026-11-20 17:00"))             # naive = IST
    assert pl.read_log(local)["logged_at"].iloc[0].startswith("2026-11-20T17:00:00")
    out = pl.log_result(local, result(as_of="2026-11-23", nxt="2026-11-24"),
                        now=pd.Timestamp("2026-11-24 03:44", tz="UTC"))              # 09:14 IST on the 24th
    assert len(out["added"]) == 2


# --------------------------------------------------------------------------- scoring
def closes(values, start="2026-01-05"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values), name="Date"), dtype=float)


def log_dir_rows(local, close, picks):
    """picks = [(position, p_up_direction)]; logs Direction_1d only, always before the next open."""
    idx = close.index
    for pos, p in picks:
        res = result(as_of=str(idx[pos].date()), nxt=str((idx[pos] + pd.offsets.BDay(1)).date()), p_dir=p)
        del res["predictions"]["Trend_Up"]
        pl.log_result(local, res, now=pd.Timestamp(idx[pos]).tz_localize(IST) + pd.Timedelta(hours=17))


def test_direction_outcomes_summary_and_pending(local):
    close = closes([100, 102, 101, 103, 102, 104, 105])
    log_dir_rows(local, close, [(0, 0.80), (1, 0.60), (2, 0.20), (3, 0.10), (4, 0.50), (6, 0.90)])
    scored, summary = pl.score_log(local, close=close)

    assert scored["status"].tolist() == ["scored"] * 5 + ["pending"]
    assert scored["actual_up"].iloc[:5].tolist() == [1.0, 0.0, 1.0, 0.0, 1.0]       # 100->102 up, 102->101 down, ...
    assert scored["outcome_date"].iloc[0] == str(close.index[1].date())
    assert scored["move_pct"].iloc[0] == pytest.approx(0.02)
    assert scored["trading_days_left"].iloc[5] == 1                                  # needs one more close
    # calls: UP right, NOT SURE (skipped), DOWN wrong (it went up), DOWN right, NOT SURE (skipped)
    assert scored["call_correct"].iloc[:5].tolist()[0] == 1.0
    assert np.isnan(scored["call_correct"].iloc[1]) and np.isnan(scored["call_correct"].iloc[4])
    assert scored["call_correct"].iloc[2] == 0.0 and scored["call_correct"].iloc[3] == 1.0

    s = summary.iloc[0]
    assert (s["signals_logged"], s["answer_known"], s["waiting"], s["not_sure"]) == (6, 5, 1, 2)
    assert (s["confident_calls"], s["confident_correct"]) == (3, 2)
    assert s["confident_accuracy"] == pytest.approx(2 / 3)
    assert s["lean_accuracy"] == pytest.approx(3 / 5)                                # idx 0, 3, 4 lean the right way
    assert s["always_up_accuracy"] == pytest.approx(3 / 5)
    # 95 % block-bootstrap interval (block 1 for Direction_1d); with only five answers it is wide and may reach 1
    assert 0 < s["lean_ci_low"] < 0.6 < s["lean_ci_high"] <= 1
    assert s["ci_block_days"] == 1 and s["independent_answers"] == 5
    assert (s["lean_wilson_low"], s["lean_wilson_high"]) == pytest.approx(pl.wilson(3, 5))   # Wilson kept for comparison


def test_lean_uses_half_as_the_cut(local):
    close = closes([100, 101, 100])
    log_dir_rows(local, close, [(0, 0.50), (1, 0.4999)])
    scored, _ = pl.score_log(local, close=close)
    assert scored["lean_correct"].tolist() == [1.0, 1.0]       # 0.50 leans UP and it went up; 0.4999 leans DOWN and it went down


def test_trend_outcome_compares_sma20_ten_days_later(local):
    close = closes([100 + i for i in range(40)] + [140 - 2 * i for i in range(40)])   # rises, then falls
    idx = close.index
    for pos in (30, 55):
        res = result(as_of=str(idx[pos].date()), nxt=str(idx[pos + 1].date()))
        del res["predictions"]["Direction_1d"]
        pl.log_result(local, res, now=pd.Timestamp(idx[pos]).tz_localize(IST) + pd.Timedelta(hours=17))
    scored, _ = pl.score_log(local, close=close)
    for row, pos in zip(scored.to_dict("records"), (30, 55)):
        window_now = np.mean([close.iloc[i] for i in range(pos - 19, pos + 1)])
        window_later = np.mean([close.iloc[i] for i in range(pos - 9, pos + 11)])
        assert row["actual_up"] == float(window_later > window_now)
        assert row["move_pct"] == pytest.approx(window_later / window_now - 1)
        assert row["outcome_date"] == str(idx[pos + 10].date())
    assert scored["actual_up"].tolist() == [1.0, 0.0]


def test_trend_waits_until_ten_trading_days_have_passed(local):
    close = closes([100 + i for i in range(40)])
    pos = 34
    res = result(as_of=str(close.index[pos].date()), nxt=str(close.index[pos + 1].date()))
    pl.log_result(local, res, now=pd.Timestamp(close.index[pos]).tz_localize(IST) + pd.Timedelta(hours=17))
    scored, summary = pl.score_log(local, close=close)
    trend = scored[scored["target"] == "Trend_Up"].iloc[0]
    assert trend["status"] == "pending" and trend["trading_days_left"] == 5          # 34 + 10 = 44, last known 39
    assert np.isnan(trend["actual_up"])
    assert summary.set_index("target").loc["Trend_Up", "answer_known"] == 0


def test_an_as_of_date_missing_from_the_prices_stays_pending(local):
    close = closes([100, 101, 102])
    pl.log_result(local, result(as_of="2026-03-02", nxt="2026-03-03"), now=at("2026-03-02 17:00"))
    scored, _ = pl.score_log(local, close=close)
    assert (scored["status"] == "pending").all()


def test_wilson_interval_matches_known_values():
    lo, hi = pl.wilson(6, 10)
    z, n, p = 1.959964, 10, 0.6                                                      # textbook Wilson formula
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    assert (lo, hi) == pytest.approx((centre - half, centre + half), abs=1e-4)
    assert (lo, hi) == pytest.approx((0.3127, 0.8318), abs=1e-3)
    assert np.isnan(pl.wilson(0, 0)[0])


def test_plain_summary_warns_about_small_samples(local):
    close = closes([100, 102, 101, 103])
    log_dir_rows(local, close, [(0, 0.8), (1, 0.4)])
    _, summary = pl.score_log(local, close=close)
    text = " ".join(pl.plain_summary(summary))
    assert "Too few answers" in text and "right 100%" in text


def test_main_without_a_log_says_so_and_main_writes_the_scored_copy(local, monkeypatch, capsys):
    monkeypatch.setattr(pl, "load_config", lambda: local)
    pl.main([])
    assert "No signals logged yet" in capsys.readouterr().out

    close = closes([100, 102, 101])
    log_dir_rows(local, close, [(0, 0.8)])
    monkeypatch.setattr(pl, "load_prices", lambda cfg, ticker: pd.DataFrame({"Close": close}))
    pl.main([])
    out = capsys.readouterr().out
    assert "[Direction_1d] 1 logged, 1 answered" in out
    back = pd.read_csv(pl.scored_path(local))
    assert back["actual_up"].tolist() == [1.0] and back["call_correct"].tolist() == [1.0]


# --------------------------------------------------------------------------- block-bootstrap interval of the forward log
def scored_frame(target, n, horizon, hit, pending=0, start="2024-01-01"):
    """A scored log of `n` answered daily signals; each outcome is decided `horizon` trading days after its signal."""
    days = pd.bdate_range(start, periods=n + pending + horizon + 1)
    rows = []
    for i in range(n + pending):
        done = i < n
        ok = float(hit(i)) if done else np.nan
        rows.append({"target": target, "as_of_close": str(days[i].date()), "outcome_date": str(days[i + horizon].date()),
                     "status": "scored" if done else "pending", "signal": "UP", "lean_correct": ok, "call_correct": ok,
                     "actual_up": 1.0 if done else np.nan})
    return pd.DataFrame(rows)


def alternating(i):                                   # 2 of every 3 right
    return i % 3 != 0


def test_independent_answers_are_counted_greedily_and_overlap_follows_the_horizon():
    trend = scored_frame("Trend_Up", 100, 10, alternating)
    assert pl.non_overlapping(trend).sum() == 10                                      # days 0, 10, ..., 90
    assert trend.index[pl.non_overlapping(trend)].tolist() == list(range(0, 100, 10))
    daily = scored_frame("Direction_1d", 100, 1, alternating)
    assert pl.non_overlapping(daily).all()                                            # a 1-day outcome never overlaps the next one
    gap = scored_frame("Trend_Up", 20, 10, alternating).drop(index=range(1, 10))       # a long gap: the next signal starts later
    assert pl.non_overlapping(gap).sum() == 2                                         # day 0, then day 10 (outcome of 0 ended)


def test_trend_up_shows_no_numerical_interval_below_thirty_independent_signals(cfg):
    n = 290                                                                           # 29 independent signals
    summary = pl.summarize(scored_frame("Trend_Up", n, 10, alternating), cfg)
    r = summary.iloc[0]
    assert (r["answer_known"], r["independent_answers"]) == (n, 29)
    assert np.isnan(r["lean_ci_low"]) and np.isnan(r["lean_ci_high"])
    assert r["ci_status"] == pl.NOT_ENOUGH == "Too few independent signals for a reliable confidence interval."
    assert r["lean_accuracy"] == pytest.approx(np.mean([alternating(i) for i in range(n)]))   # accuracy itself is still shown
    text = " ".join(pl.plain_summary(summary))
    assert "290 answered (29 non-overlapping)" in text and pl.NOT_ENOUGH in text and "block-bootstrap" not in text


def test_the_interval_appears_when_the_thirtieth_independent_signal_arrives(cfg):
    just_below = pl.summarize(scored_frame("Trend_Up", 290, 10, alternating), cfg).iloc[0]
    at_threshold = pl.summarize(scored_frame("Trend_Up", 291, 10, alternating), cfg).iloc[0]
    assert just_below["independent_answers"] == 29 and np.isnan(just_below["lean_ci_low"])
    assert at_threshold["independent_answers"] == 30
    lo, hi, acc = at_threshold["lean_ci_low"], at_threshold["lean_ci_high"], at_threshold["lean_accuracy"]
    assert 0 <= lo <= acc <= hi <= 1 and lo < hi
    assert at_threshold["ci_block_days"] == 10 and "block-bootstrap" in at_threshold["ci_status"]
    assert "95% block-bootstrap confidence interval" in " ".join(pl.plain_summary(pl.summarize(scored_frame("Trend_Up", 291, 10, alternating), cfg)))


def test_threshold_comes_from_the_config_and_only_applies_to_overlapping_targets(cfg):
    low = {**cfg, "intervals": {**cfg["intervals"], "forward_min_independent": 5}}
    assert not np.isnan(pl.summarize(scored_frame("Trend_Up", 41, 10, alternating), low).iloc[0]["lean_ci_low"])   # 5 independent
    assert np.isnan(pl.summarize(scored_frame("Trend_Up", 31, 10, alternating), low).iloc[0]["lean_ci_low"])       # 4 independent
    few = pl.summarize(scored_frame("Direction_1d", 8, 1, alternating), cfg).iloc[0]    # block 1: every answer is independent
    assert few["independent_answers"] == 8 and not np.isnan(few["lean_ci_low"]) and few["ci_status"] != pl.NOT_ENOUGH


def test_forward_interval_is_reproducible_bounded_and_uses_the_target_block_length(cfg):
    hits = np.random.default_rng(5).random(400) < 0.6
    trend = scored_frame("Trend_Up", 400, 10, lambda i: hits[i])
    first, again = pl.summarize(trend, cfg).iloc[0], pl.summarize(trend.copy(), cfg).iloc[0]
    assert (first["lean_ci_low"], first["lean_ci_high"]) == (again["lean_ci_low"], again["lean_ci_high"])   # fixed seed
    other = pl.summarize(trend, {**cfg, "intervals": {**cfg["intervals"], "seed": 7}}).iloc[0]
    assert (other["lean_ci_low"], other["lean_ci_high"]) != (first["lean_ci_low"], first["lean_ci_high"])    # the seed is really used
    assert first["ci_block_days"] == cfg["intervals"]["block_days"]["Trend_Up"] == cfg["target"]["horizon_days"]
    # overlapping outcomes make correctness come in runs; treating those days as independent understates the uncertainty
    runs = np.repeat(np.random.default_rng(6).random(40) < 0.6, 10)                    # right/wrong in runs of ten days
    overlapping = scored_frame("Trend_Up", 400, 10, lambda i: runs[i])
    blocks = pl.summarize(overlapping, cfg).iloc[0]
    as_daily = pl.summarize(overlapping.assign(target="Direction_1d"), cfg).iloc[0]
    assert blocks["ci_block_days"] == 10 and as_daily["ci_block_days"] == 1
    assert (blocks["lean_ci_high"] - blocks["lean_ci_low"]) > 1.5 * (as_daily["lean_ci_high"] - as_daily["lean_ci_low"])


def test_direction_1d_forward_interval_is_close_to_wilson_for_independent_days(cfg):
    rng = np.random.default_rng(3)
    hits = rng.random(500) < 0.55
    r = pl.summarize(scored_frame("Direction_1d", 500, 1, lambda i: hits[i]), cfg).iloc[0]
    assert r["ci_block_days"] == 1 and r["independent_answers"] == 500
    assert r["lean_ci_low"] == pytest.approx(r["lean_wilson_low"], abs=0.012)
    assert r["lean_ci_high"] == pytest.approx(r["lean_wilson_high"], abs=0.012)
    assert 0 <= r["lean_ci_low"] <= r["lean_accuracy"] <= r["lean_ci_high"] <= 1


def test_pending_signals_never_count_towards_accuracy_or_the_interval(cfg):
    base = pl.summarize(scored_frame("Trend_Up", 400, 10, alternating), cfg).iloc[0]
    with_pending = pl.summarize(scored_frame("Trend_Up", 400, 10, alternating, pending=15), cfg).iloc[0]
    for col in ("answer_known", "independent_answers", "lean_accuracy", "lean_ci_low", "lean_ci_high", "confident_calls"):
        assert with_pending[col] == base[col]
    assert (base["waiting"], with_pending["waiting"], with_pending["signals_logged"]) == (0, 15, 415)


def test_both_targets_are_summarised_separately_and_old_columns_remain(cfg):
    both = pd.concat([scored_frame("Direction_1d", 60, 1, alternating), scored_frame("Trend_Up", 60, 10, alternating)], ignore_index=True)
    summary = pl.summarize(both, cfg).set_index("target")
    assert list(summary.index) == ["Direction_1d", "Trend_Up"]
    assert summary.loc["Direction_1d", "independent_answers"] == 60 and summary.loc["Trend_Up", "independent_answers"] == 6
    assert summary.loc["Trend_Up", "ci_status"] == pl.NOT_ENOUGH and not np.isnan(summary.loc["Direction_1d", "lean_ci_low"])
    for old in ("target", "signals_logged", "answer_known", "waiting", "not_sure", "confident_calls", "confident_correct",
                "confident_accuracy", "lean_accuracy", "lean_ci_low", "lean_ci_high", "always_up_accuracy"):
        assert old in summary.reset_index().columns                                  # existing column names are untouched


def test_log_files_keep_their_columns_and_summary_works_without_a_config(local):
    close = closes([100, 102, 101, 103])
    log_dir_rows(local, close, [(0, 0.8), (1, 0.4)])
    assert list(pl.read_log(local).columns) == pl.LOG_COLUMNS                         # nothing added to the append-only log
    scored, summary = pl.score_log(local, close=close)
    assert not summary.empty and len(scored) == 2
    assert not pl.summarize(scored).empty                                              # cfg is optional: defaults apply


def test_end_to_end_log_to_summary_counts_only_non_overlapping_trend_answers(local):
    close = closes([100 + (i % 7) + 0.5 * i for i in range(70)])
    idx = close.index
    for pos in range(20, 58):                                                          # 38 daily Trend_Up signals, all answered
        res = result(as_of=str(idx[pos].date()), nxt=str(idx[pos + 1].date()))
        del res["predictions"]["Direction_1d"]
        pl.log_result(local, res, now=pd.Timestamp(idx[pos]).tz_localize(IST) + pd.Timedelta(hours=17))
    _, summary = pl.score_log(local, close=close)
    r = summary.iloc[0]
    assert (r["answer_known"], r["independent_answers"]) == (38, 4)                    # positions 20, 30, 40, 50
    assert r["ci_status"] == pl.NOT_ENOUGH and np.isnan(r["lean_ci_low"])


# --------------------------------------------------------------------------- sessions without valid prices
def test_an_outcome_session_without_a_price_stays_pending_instead_of_being_filled(local):
    close = closes([100, 102, 101, 103, 102, 104, 105])
    close.iloc[1] = np.nan                                                        # tomorrow's close is missing
    log_dir_rows(local, close, [(0, 0.80), (2, 0.20)])
    scored, _ = pl.score_log(local, close=close)
    assert scored["status"].tolist() == ["pending", "scored"]
    assert np.isnan(scored["actual_up"].iloc[0])
    assert scored["actual_up"].iloc[1] == 1.0 and scored["move_pct"].iloc[1] == pytest.approx(103 / 101 - 1)


def test_the_ten_session_horizon_counts_an_empty_session(local):
    close = closes([100 + i for i in range(60)])
    close.iloc[35] = np.nan                                                       # inside the 10 sessions after the signal
    pos = 30
    res = result(as_of=str(close.index[pos].date()), nxt=str(close.index[pos + 1].date()))
    del res["predictions"]["Direction_1d"]
    pl.log_result(local, res, now=pd.Timestamp(close.index[pos]).tz_localize(IST) + pd.Timedelta(hours=17))
    scored, _ = pl.score_log(local, close=close)
    row = scored.iloc[0]
    # the window of SMA20 at session 40 contains the empty session (strict window): not answerable, still pending, not shifted by a day
    assert row["status"] == "pending" and row["outcome_date"] is None
    far = close.copy()
    far.iloc[35] = 135.0                                                          # a valid price: scored on session 40, as usual
    scored2, _ = pl.score_log(local, close=far)
    assert scored2.iloc[0]["status"] == "scored" and scored2.iloc[0]["outcome_date"] == str(close.index[40].date())
