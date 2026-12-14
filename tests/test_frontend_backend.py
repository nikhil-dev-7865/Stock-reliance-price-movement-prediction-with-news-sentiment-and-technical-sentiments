"""The data behind the web page and the small local server: safe JSON, safe file serving, read-only, no innerHTML."""
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import api_data, config, fetch_prices, serve
from tests.conftest import ROOT


# ----------------------------------------------------------------------------- JSON safety
def test_clean_makes_everything_json_safe():
    raw = {"a": np.nan, "b": np.inf, "c": np.float64(1.5), "d": np.int64(3), "e": [np.nan, {"f": np.bool_(True)}],
           "g": pd.Timestamp("2026-11-23"), "h": pd.NaT}
    out = api_data.clean(raw)
    assert out == {"a": None, "b": None, "c": 1.5, "d": 3, "e": [None, {"f": True}], "g": "2026-11-23T00:00:00", "h": None}
    json.dumps(out, allow_nan=False)                                          # must not raise


def test_labels():
    assert api_data.label_rsi(75) == "Overbought" and api_data.label_rsi(25) == "Oversold" and api_data.label_rsi(50) == "Neutral"
    assert api_data.label_sentiment(0.5) == "Positive" and api_data.label_sentiment(-0.5) == "Negative" and api_data.label_sentiment(0.0) == "Neutral"


@pytest.fixture
def empty_project(tmp_path, monkeypatch, cfg):
    """A project folder with no output files at all."""
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(fetch_prices, "ROOT", tmp_path)
    return cfg


def test_summary_without_any_output_files_still_works(empty_project):
    s = api_data.build_summary(empty_project)
    json.dumps(s, allow_nan=False)
    assert s["latest"] is None and s["price"] is None and s["sentiment"] is None and s["indicators"] == []
    assert any("dataset is missing" in n for n in s["notes"]) and any("No prediction yet" in n for n in s["notes"])
    assert s["forward_test"]["rows"] == [] and s["models"]["walk_forward"] is None


def test_indicator_block_reads_the_last_row():
    row = {"rsi_14": 72.0, "macd_hist_pct": -0.01, "close_vs_sma20": 0.03, "close_vs_sma50": -0.02, "bb_pctb": 1.2,
           "volatility_20": 0.02, "volume_ratio_20": 0.5, "dropout_gap": -0.05}
    df = pd.DataFrame([{k: 0.0 for k in row}, row])
    by = {i["key"]: i for i in api_data.indicator_block(df)}
    assert by["rsi"]["label"] == "Overbought" and by["macd"]["label"] == "Negative momentum"
    assert by["sma20"]["label"] == "Above average" and by["sma50"]["label"] == "Below average"
    assert by["bb"]["label"] == "Above upper band" and by["volume"]["label"] == "Quieter than usual"
    assert by["gap"]["label"] == "Trend_Up leans DOWN"


# ----------------------------------------------------------------------------- file serving
def test_static_files_cannot_escape_the_frontend_folder(tmp_path):
    base = tmp_path / "frontend"
    base.mkdir()
    (base / "index.html").write_text("hi")
    (tmp_path / "secret.txt").write_text("no")
    assert serve.resolve_static("/", base) == (base / "index.html").resolve()
    assert serve.resolve_static("/index.html?x=1", base) == (base / "index.html").resolve()
    for bad in ("/../secret.txt", "/..%2fsecret.txt", "/sub/../../secret.txt", "/missing.js", "/%2e%2e/secret.txt"):
        assert serve.resolve_static(bad, base) is None, bad
    (base / "dir").mkdir()
    assert serve.resolve_static("/dir", base) is None


@pytest.fixture
def running(tmp_path, cfg, monkeypatch):
    base = tmp_path / "frontend"
    base.mkdir()
    (base / "index.html").write_text("<h1>ok</h1>")
    (base / "app.js").write_text("1")
    (tmp_path / "secret.txt").write_text("no")
    monkeypatch.setattr(serve, "build_summary", lambda c: {"ticker": "X", "value": float("nan") if False else 1})
    server = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(cfg, base))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def get(url, method="GET"):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method=method)) as r:
            return r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


def test_server_serves_page_api_and_refuses_the_rest(running):
    status, headers, body = get(running + "/")
    assert status == 200 and b"<h1>ok</h1>" in body and headers["Content-Type"].startswith("text/html")
    assert get(running + "/app.js")[1]["Content-Type"].startswith(("text/javascript", "application/javascript"))
    status, headers, body = get(running + "/api/summary")
    assert status == 200 and json.loads(body) == {"ticker": "X", "value": 1} and headers["Cache-Control"] == "no-store"
    assert get(running + "/missing")[0] == 404
    assert get(running + "/..%2fsecret.txt")[0] == 404
    for m in ("POST", "PUT", "DELETE", "PATCH"):
        assert get(running + "/api/summary", method=m)[0] == 405, m


def test_server_reports_errors_as_json_and_keeps_running(tmp_path, cfg, monkeypatch):
    def boom(_):
        raise RuntimeError("no data")
    monkeypatch.setattr(serve, "build_summary", boom)
    base = tmp_path / "f"
    base.mkdir()
    server = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(cfg, base))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/api/summary"
        status, _, body = get(url)
        assert status == 500 and "RuntimeError: no data" in json.loads(body)["error"]
        assert get(url)[0] == 500                                             # still answering
    finally:
        server.shutdown()
        server.server_close()


def test_server_listens_on_localhost_only():
    text = Path(serve.__file__).read_text(encoding="utf-8")
    assert '("127.0.0.1", args.port)' in text and "0.0.0.0" not in text


# ----------------------------------------------------------------------------- the page itself
def test_page_never_builds_html_from_data():
    js = (ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
    assert "innerHTML" not in js and "insertAdjacentHTML" not in js and "document.write" not in js and "eval(" not in js
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    assert 'src="app.js"' in html and 'href="style.css"' in html
    for needle in ("page-overview", "page-technical", "page-fundamental", "page-sentiment", "page-prediction"):
        assert needle in html


def test_price_block_skips_a_session_without_prices(cfg, monkeypatch):
    idx = pd.bdate_range("2026-11-02", periods=30, name="Date")
    px = pd.DataFrame({"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": np.arange(100.0, 130.0), "Volume": 1.0}, index=idx)
    px.iloc[-2] = np.nan                                                          # the second to last session has no valid prices
    monkeypatch.setattr(api_data, "load_prices", lambda cfg_, symbol: px)
    block = api_data.price_block(cfg)
    assert block["last_close"] == 129.0 and block["previous_close"] == 127.0       # a real previous close, never NaN
    assert block["change_pct"] == pytest.approx(129 / 127 - 1)
    assert all(row["close"] == row["close"] for row in block["series"])
    json.dumps(api_data.clean(block), allow_nan=False)


def test_gap_warning_when_the_newest_session_has_no_complete_row():
    from src.predict_next_day import price_gap_warning
    idx = pd.bdate_range("2026-11-02", periods=10, name="Date")
    px = pd.DataFrame({"Close": np.arange(100.0, 110.0)}, index=idx)
    assert price_gap_warning(px, idx[-1]) is None                                  # the dataset is up to date
    msg = price_gap_warning(px, idx[-4])
    assert idx[-1].date().isoformat() in msg and idx[-4].date().isoformat() in msg and "data_quality_log" in msg
    px.iloc[-1] = np.nan                                                           # the newest session has no valid price: nothing newer to warn about
    assert price_gap_warning(px, idx[-2]) is None
    assert price_gap_warning(None, idx[-1]) is None


def _prices_with_last_row(**broken):
    from src.fetch_prices import clean_prices
    idx = pd.bdate_range("2026-11-02", periods=12, name="Date")
    close = np.arange(100.0, 112.0)
    px = pd.DataFrame({"Open": close, "High": close + 2, "Low": close - 2, "Close": close, "Volume": 1000.0}, index=idx)
    for col, value in broken.items():
        px.iloc[-1, px.columns.get_loc(col)] = value
    return idx, clean_prices(px)


def test_a_rejected_newest_candle_gives_a_warning_and_the_signal_stays_on_the_last_complete_close():
    from src.predict_next_day import price_gap_warning
    idx, prices = _prices_with_last_row(High=np.nan)                              # the newest candle arrives incomplete
    assert prices.index[-1] == idx[-2]                                             # it was rejected, nothing is filled
    msg = price_gap_warning(prices, idx[-2])
    assert idx[-1].date().isoformat() in msg and "rejected" in msg and "missing Open/High/Low/Close value" in msg
    assert idx[-2].date().isoformat() in msg and "not used" in msg


def test_each_kind_of_invalid_newest_candle_is_reported_with_its_own_reason():
    from src.predict_next_day import price_gap_warning
    for broken, reason in (({"Low": -3.0}, "zero or negative price"), ({"High": 90.0}, "High < max(Open, Close)")):
        idx, prices = _prices_with_last_row(**broken)
        assert reason in price_gap_warning(prices, idx[-2])


def test_a_complete_newest_candle_gives_no_rejection_warning():
    from src.predict_next_day import price_gap_warning
    idx, prices = _prices_with_last_row()
    assert price_gap_warning(prices, idx[-1]) is None


def test_old_rejected_rows_and_the_two_known_placeholders_do_not_warn_on_a_current_row(cfg):
    from src.fetch_prices import clean_prices
    from src.predict_next_day import price_gap_warning
    idx = pd.bdate_range("2026-11-02", periods=12, name="Date")
    close = np.arange(100.0, 112.0)
    px = pd.DataFrame({"Open": close, "High": close + 2, "Low": close - 2, "Close": close, "Volume": 1000.0}, index=idx)
    px.iloc[0, px.columns.get_loc("Close")] = np.nan                                # rejected, but BEFORE the live row
    assert price_gap_warning(clean_prices(px), idx[-1]) is None


def test_the_warning_blocks_the_forward_test_log(cfg, tmp_path):
    """The existing rule: a prediction that carries a warning is not logged, so a signal built on older data (its newest candle
    was rejected) never enters the forward-test log."""
    from src import prediction_log as pl
    from src.predict_next_day import price_gap_warning
    idx, prices = _prices_with_last_row(High=np.nan)
    result = {"as_of_close": "2026-11-13", "next_trading_day": "2026-11-16", "close_price": 110.0, "model_trained_on": "x",
              "predictions": {"Direction_1d": {"model": "logistic", "p_up": 0.6, "signal": "NOT SURE", "walk_forward_accuracy": 0.5}},
              "warning": price_gap_warning(prices, idx[-2])}
    local = {**cfg, "paths": {**cfg["paths"], "prediction_log": str(tmp_path / "log.csv"), "prediction_scored": str(tmp_path / "scored.csv")}}
    out = pl.log_result(local, result, now=pd.Timestamp("2026-11-13 17:00", tz="Asia/Kolkata"))
    assert out["added"] == [] and "not logged" in out["skipped"]["Direction_1d"]
