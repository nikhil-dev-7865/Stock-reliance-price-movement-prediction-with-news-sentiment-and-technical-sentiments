"""The no-learning rule turned into a model that gives a probability.

The rule "UP when dropout_gap > 0" says only UP or DOWN. `GapRuleModel` fits a one-feature logistic regression on
`gap_z` (the gap divided by the normal daily movement, see build_features.technical_features), so the answer is a probability:
close to 0 or 1 when the gap is large (the outcome is almost fixed) and close to 0.5 when the gap is small (a coin flip).
It sits next to the machine-learning models in the walk-forward test and is used for Trend_Up only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression


class GapRuleModel(BaseEstimator, ClassifierMixin):
    def __init__(self, column: str = "gap_z", C: float = 10.0, fit_intercept: bool = True):
        self.column = column
        self.C = C
        self.fit_intercept = fit_intercept

    def _col(self, X) -> np.ndarray:
        if not isinstance(X, pd.DataFrame) or self.column not in X.columns:
            raise ValueError(f"GapRuleModel needs a DataFrame with the column {self.column!r}")
        return X[[self.column]].to_numpy(dtype=float)

    def fit(self, X, y):
        self.lr_ = LogisticRegression(C=self.C, fit_intercept=self.fit_intercept, max_iter=1000).fit(self._col(X), np.asarray(y))
        self.classes_ = self.lr_.classes_
        return self

    def predict_proba(self, X):
        return self.lr_.predict_proba(self._col(X))

    def predict(self, X):
        return self.lr_.predict(self._col(X))
