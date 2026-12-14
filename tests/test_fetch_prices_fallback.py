"""A blocked Yahoo download must not crash the refresh when saved prices exist."""
import sys
import types

import pandas as pd
import pytest

from src import fetch_prices
from tests.conftest import make_prices


def fake_yf(monkeypatch, download, history=None):
    mod = types.SimpleNamespace(
        download=download,
        Ticker=lambda s: types.SimpleNamespace(history=history or (lambda **k: pd.DataFrame())),
    )
    monkeypatch.setitem(sys.modules, "yfinance", mod)


def test_download_retries_then_uses_ticker_history(monkeypatch):
    px = make_prices(30)
    calls = {"dl": 0}

    def dl(*a, **k):
        calls["dl"] += 1
        return pd.DataFrame()                                      # Yahoo's "possibly delisted" empty answer

    fake_yf(monkeypatch, dl, history=lambda **k: px)
    out = fetch_prices.download("X", "2020-01-01", None, attempts=3, pause=0)
    assert calls["dl"] == 1 and len(out) == 30


def test_download_raises_after_all_attempts(monkeypatch):
    def boom(*a, **k):
        raise OSError("SSL: CERTIFICATE_VERIFY_FAILED")

    fake_yf(monkeypatch, boom, history=lambda **k: (_ for _ in ()).throw(OSError("ssl")))
    with pytest.raises(RuntimeError, match="after 2 attempts"):
        fetch_prices.download("X", "2020-01-01", None, attempts=2, pause=0)


def test_main_keeps_saved_files_when_download_fails(monkeypatch, tmp_path, cfg, caplog):
    cfg = dict(cfg, paths=dict(cfg["paths"], prices_dir=str(tmp_path)))
    monkeypatch.setattr(fetch_prices, "ROOT", tmp_path)
    cfg["paths"]["prices_dir"] = "prices"
    for sym in (cfg["ticker"], cfg["benchmark"], cfg["crude"]):
        path = fetch_prices.price_path(cfg, sym)
        path.parent.mkdir(parents=True, exist_ok=True)
        make_prices(50).to_csv(path)
    before = {p.name: p.read_bytes() for p in (tmp_path / "prices").iterdir()}
    monkeypatch.setattr(fetch_prices, "load_config", lambda: cfg)
    monkeypatch.setattr(fetch_prices, "download", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("ssl blocked")))
    with caplog.at_level("WARNING"):
        fetch_prices.main([])                                      # must not raise
    after = {p.name: p.read_bytes() for p in (tmp_path / "prices").iterdir()}
    assert before == after
    assert "NOT updated" in caplog.text and "keeping the saved file" in caplog.text


def test_main_still_raises_when_nothing_is_saved(monkeypatch, tmp_path, cfg):
    cfg = dict(cfg, paths=dict(cfg["paths"], prices_dir="prices"))
    monkeypatch.setattr(fetch_prices, "ROOT", tmp_path)
    monkeypatch.setattr(fetch_prices, "load_config", lambda: cfg)
    monkeypatch.setattr(fetch_prices, "download", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("ssl blocked")))
    with pytest.raises(RuntimeError, match="ssl blocked"):
        fetch_prices.main([])
