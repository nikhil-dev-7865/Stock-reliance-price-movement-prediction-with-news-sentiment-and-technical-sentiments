import pandas as pd

from src.align_market_time import IST
from src.export_csv import export_all, tidy


def test_tidy_moves_index_and_formats_dates():
    df = pd.DataFrame({"x": [0.123456789, 2.0], "d": pd.to_datetime(["2026-11-20", "2026-11-21"])},
                      index=pd.DatetimeIndex(["2026-11-19", "2026-11-20"], name="Date"))
    out = tidy(df)
    assert list(out.columns) == ["Date", "x", "d"]
    assert out["Date"].tolist() == ["2026-11-19", "2026-11-20"]           # plain dates, no 00:00:00
    assert out["d"].tolist() == ["2026-11-20", "2026-11-21"]
    assert out["x"].iloc[0] == 0.123457                                   # rounded to 6 decimals


def test_tidy_keeps_time_of_day_for_timestamps_with_timezone():
    df = pd.DataFrame({"published_at": [pd.Timestamp("2026-11-20 16:05:00", tz=IST)], "title": ["Reliance Industries ₹ news"]})
    out = tidy(df)
    assert "16:05:00" in str(out["published_at"].iloc[0]) and "+05:30" in str(out["published_at"].iloc[0])


def test_export_all_writes_excel_friendly_csv_and_skips_missing(cfg, tmp_path):
    local = {**cfg, "paths": {**cfg["paths"], "exports_dir": str(tmp_path / "exports"),
                              "final_dataset": str(tmp_path / "final.parquet"),
                              "scored_news": str(tmp_path / "news.parquet")}}
    pd.DataFrame({"Close": [1.0, 2.0], "Trend_Up": [1.0, None]},
                 index=pd.DatetimeIndex(["2026-11-19", "2026-11-20"], name="Date")).to_parquet(tmp_path / "final.parquet")
    pd.DataFrame({"title": ["Reliance Industries ₹ profit"], "sentiment": [0.5]}).to_parquet(tmp_path / "news.parquet")
    # normalized_dataset, features, ... do not exist: they must be skipped without an error
    local["paths"].update({k: str(tmp_path / f"{k}.parquet") for k in ("normalized_dataset", "features", "walkforward_predictions", "backtest_equity")})

    done = export_all(local)
    assert sorted(name for name, _, _ in done) == ["final.csv", "news.csv"]
    raw = (tmp_path / "exports" / "news.csv").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")                                # BOM so Excel reads UTF-8
    back = pd.read_csv(tmp_path / "exports" / "final.csv")
    assert back.columns.tolist() == ["Date", "Close", "Trend_Up"] and len(back) == 2
    assert "₹" in pd.read_csv(tmp_path / "exports" / "news.csv", encoding="utf-8-sig")["title"].iloc[0]


def test_export_all_reports_a_file_that_another_program_has_open_and_writes_the_rest(cfg, tmp_path, monkeypatch):
    local = {**cfg, "paths": {**cfg["paths"], "exports_dir": str(tmp_path / "exports"),
                              "final_dataset": str(tmp_path / "final.parquet"),
                              "scored_news": str(tmp_path / "news.parquet")}}
    pd.DataFrame({"Close": [1.0]}, index=pd.DatetimeIndex(["2026-11-19"], name="Date")).to_parquet(tmp_path / "final.parquet")
    pd.DataFrame({"title": ["x"]}).to_parquet(tmp_path / "news.parquet")
    local["paths"].update({k: str(tmp_path / f"{k}.parquet") for k in ("normalized_dataset", "features", "walkforward_predictions", "backtest_equity")})

    real_to_csv = pd.DataFrame.to_csv

    def locked(self, path_or_buf=None, *a, **k):              # Windows: Excel has final.csv open
        if str(path_or_buf).endswith("final.csv"):
            raise PermissionError(13, "Permission denied")
        return real_to_csv(self, path_or_buf, *a, **k)

    monkeypatch.setattr(pd.DataFrame, "to_csv", locked)
    blocked = []
    done = export_all(local, blocked)                          # must not raise
    assert blocked == ["final.csv"]
    assert [name for name, _, _ in done] == ["news.csv"]
    assert (tmp_path / "exports" / "news.csv").exists() and not (tmp_path / "exports" / "final.csv").exists()
