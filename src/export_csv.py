"""Write CSV copies of the parquet files so they open in Excel (for showing the data to someone).

    python -m src.export_csv

The parquet files stay the working files; the scripts never read these copies.
Copies go to data/exports/ (not data/raw/news, which the news loader scans).

Dates are written as YYYY-MM-DD, news times keep their IST offset, numbers are rounded to
6 decimals, and the files are saved as UTF-8 with a BOM so Excel shows headlines correctly.
"""
from __future__ import annotations

import argparse
import logging

import pandas as pd

from .config import ROOT, load_config, path_of

log = logging.getLogger(__name__)

# (config key, what the file is)
EXPORTS = [
    ("final_dataset", "model dataset: features, targets and prices, one row per trading day"),
    ("normalized_dataset", "VIEW ONLY: the same features after Min-Max normalization (fitted on the training years only, applied to every row)"),
    ("scored_news", "every headline with FinBERT sentiment, topic and its IST trading date"),
    ("features", "price indicators, Nifty relative strength and Brent features"),
    ("walkforward_predictions", "every out-of-sample prediction of every model"),
    ("backtest_equity", "equity curves of the backtest"),
]


def tidy(df: pd.DataFrame) -> pd.DataFrame:
    """Index to a column, midnight timestamps to plain dates, numbers rounded."""
    if not isinstance(df.index, pd.RangeIndex):
        df = df.reset_index(names=df.index.name or "Date")
    df = df.copy()
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_datetime64_any_dtype(s) and getattr(s.dt, "tz", None) is None:
            if (s.dropna() == s.dropna().dt.normalize()).all():
                df[col] = s.dt.strftime("%Y-%m-%d")
    floats = df.select_dtypes("float").columns
    df[floats] = df[floats].round(6)
    return df


def export_all(cfg: dict, blocked: list[str] | None = None) -> list[tuple[str, int, int]]:
    """Write every CSV copy. A file that cannot be written because another program has it open
    (Excel locks a CSV on Windows) is reported in `blocked` and the other files are still written."""
    out_dir = ROOT / cfg["paths"]["exports_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    done = []
    for key, _ in EXPORTS:
        source = path_of(cfg, key)
        if not source.exists():
            log.info("skipped %-26s (not built yet: %s)", key, source.name)
            continue
        df = tidy(pd.read_parquet(source))
        target = out_dir / f"{source.stem}.csv"
        try:
            df.to_csv(target, index=False, encoding="utf-8-sig")
        except PermissionError:
            log.warning("NOT WRITTEN %-35s it is open in another program (Excel?). Close it and run again.", target.name)
            if blocked is not None:
                blocked.append(target.name)
            continue
        done.append((target.name, len(df), df.shape[1]))
        log.info("%-48s %6d rows x %2d columns", target.name, len(df), df.shape[1])
    return done


def main(argv=None) -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    blocked: list[str] = []
    done = export_all(cfg, blocked)
    if not done and not blocked:
        log.info("nothing to export yet. Run the data steps first (see README).")
        return
    log.info("\nCSV copies are in %s", ROOT / cfg["paths"]["exports_dir"])
    log.info("Already CSV (in data/processed): model_metrics, yearly_accuracy, yearly_performance, paired_comparisons, nonoverlap_robustness, backtest_summary, normalization_table")
    if blocked:
        log.warning("\n%d file(s) were NOT updated because they are open in another program: %s\n"
                    "Close them (Excel keeps a lock on an open CSV) and run  python -m src.export_csv  again.",
                    len(blocked), ", ".join(blocked))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
