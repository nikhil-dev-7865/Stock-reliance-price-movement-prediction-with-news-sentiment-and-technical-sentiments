"""Feature normalization (applied BEFORE every classifier).

Why it matters
--------------
Features live on different scales (RSI is 0-100, returns are about 0.01, volume ratio is about 1).
Logistic Regression, AdaBoost's weak learners and any neural network are sensitive to scale, so all
features are brought to a common range first.

The one rule that matters: the scaler is FITTED ON TRAINING ROWS ONLY. Taking the min/max of the
whole dataset would let information from the test period leak into training. `train_model.py`
therefore builds a new FeatureNormalizer inside every walk-forward fold. `models/scaler_<target>.pkl` are the
scalers of the final models, one per target, each fitted on exactly the rows that target's models train on, and
are what `predict_next_day.py` uses.

    python -m src.normalize        # writes the normalized dataset for viewing (see below)

VIEW ONLY: the file `reliance_final_dataset_normalized.parquet` (and its CSV copy) is for looking at
the data and showing it to someone. Its scaler is fitted on the training years only (before
validation.first_test_year); every row, training and test, is then transformed with those numbers
(and clipped), exactly as a live prediction would be. So no later year influences the numbers. Test
rows far outside the training range (for example the March 2020 crash) therefore show exactly 0 or 1.
The models do not read this file: they use the per-fold scalers above, and no modelling code reads it
(`tests/test_normalization.py` checks that). `reliance_normalization_table.csv` lists the training
minimum and maximum used for this file.
"""
from __future__ import annotations

import argparse
import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from .build_features import TARGETS, load_dataset
from .config import load_config, path_of

log = logging.getLogger(__name__)

METHODS = {"minmax": MinMaxScaler, "standard": StandardScaler, "robust": RobustScaler}
STD_CLIP = 5.0


class FeatureNormalizer:
    """Fit on training rows, transform anything. Keeps column names and order."""

    def __init__(self, method: str = "minmax", clip: bool = True):
        if method not in METHODS:
            raise ValueError(f"method must be one of {list(METHODS)}")
        self.method = method
        self.clip = clip
        self.scaler_ = None
        self.columns_: list[str] = []
        self.fit_info_: dict = {}

    #  fit / transform 
    @staticmethod
    def _check(X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("pass a pandas DataFrame so column names can be checked")
        values = X.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            bad = X.columns[~np.isfinite(values).all(axis=0)].tolist()
            raise ValueError(f"NaN or infinite values in columns {bad}")

    def fit(self, X: pd.DataFrame) -> "FeatureNormalizer":
        self._check(X)
        self.columns_ = list(X.columns)
        self.scaler_ = METHODS[self.method]().fit(X.to_numpy(dtype=float))
        first = X.index[0] if len(X) else None
        last = X.index[-1] if len(X) else None
        self.fit_info_ = {"rows": int(len(X)), "first": str(first), "last": str(last)}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.scaler_ is None:
            raise RuntimeError("fit the normalizer first")
        if list(X.columns) != self.columns_:
            raise ValueError("columns differ from the ones the normalizer was fitted on "
                             f"(missing: {sorted(set(self.columns_) - set(X.columns))}, "
                             f"extra: {sorted(set(X.columns) - set(self.columns_))}, or a different order)")
        self._check(X)
        values = self.scaler_.transform(X.to_numpy(dtype=float))
        if self.clip:
            values = np.clip(values, 0.0, 1.0) if self.method == "minmax" else np.clip(values, -STD_CLIP, STD_CLIP)
        return pd.DataFrame(values, index=X.index, columns=self.columns_)

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X).transform(X)

    #  description 
    def table(self) -> pd.DataFrame:
        sc = self.scaler_
        if self.method == "minmax":
            return pd.DataFrame({"feature": self.columns_, "train_min": sc.data_min_, "train_max": sc.data_max_})
        if self.method == "standard":
            return pd.DataFrame({"feature": self.columns_, "train_mean": sc.mean_, "train_std": sc.scale_})
        return pd.DataFrame({"feature": self.columns_, "train_median": sc.center_, "train_iqr": sc.scale_})

    #  persistence 
    def save(self, path) -> None:
        joblib.dump({"scaler": self.scaler_, "columns": self.columns_, "method": self.method,
                     "clip": self.clip, "fit_info": self.fit_info_}, path)

    @classmethod
    def load(cls, path) -> "FeatureNormalizer":
        blob = joblib.load(path)
        obj = cls(blob["method"], blob["clip"])
        obj.scaler_, obj.columns_, obj.fit_info_ = blob["scaler"], blob["columns"], blob["fit_info"]
        return obj


def from_config(cfg: dict) -> FeatureNormalizer:
    return FeatureNormalizer(cfg["normalization"]["method"], cfg["normalization"]["clip"])


def build_view(df: pd.DataFrame, features: list[str], cfg: dict):
    """The VIEW-ONLY normalized copy: scaler fitted on the training years only, applied to every row.

    Returns (normalized frame with targets and a `split` column, table of the training min/max,
    the fitted normalizer, the training rows used).
    """
    cutoff = pd.Timestamp(f"{cfg['validation']['first_test_year']}-01-01")
    train = df[(df.index < cutoff) & df[TARGETS].notna().all(axis=1)]
    if len(train) < cfg["validation"]["min_train_rows"]:
        raise RuntimeError(f"only {len(train)} training rows before {cutoff.date()}")
    norm = from_config(cfg).fit(train[features])
    out = norm.transform(df[features])
    out[TARGETS] = df[TARGETS]
    out["split"] = np.where(df.index < cutoff, "train", "test")
    return out, norm.table(), norm, train


def main(argv=None) -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    df, spec = load_dataset(cfg)
    features = spec["features"]

    out, table, norm, train = build_view(df, features, cfg)
    out.to_parquet(path_of(cfg, "normalized_dataset", make_parent=True))
    table.to_csv(path_of(cfg, "normalization_table", make_parent=True), index=False)

    log.info("VIEW ONLY: %s normalization fitted on %d training rows (%s -> %s); the models do not use this file",
             norm.method, len(train), train.index[0].date(), train.index[-1].date())
    test = out.index[out["split"] == "test"]
    if norm.method == "minmax":
        outside = ((df.loc[test, features] > train[features].max()) | (df.loc[test, features] < train[features].min())).to_numpy().mean()
        log.info("share of test values outside the training range (clipped to 0/1): %.2f%%", 100 * outside)
    log.info("saved %s and %s", path_of(cfg, "normalized_dataset").name, path_of(cfg, "normalization_table").name)


if __name__ == "__main__":
    main()
