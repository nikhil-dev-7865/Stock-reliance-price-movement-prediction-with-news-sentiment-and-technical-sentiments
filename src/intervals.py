"""Uncertainty of the out-of-sample results: moving-block bootstrap, paired differences, non-overlapping samples.

Why: a Trend_Up answer looks 10 trading days ahead, so the answers of neighbouring days share most of their outcome
window and are not independent (a right call is followed by another right call far more often than chance; the
effective sample is roughly a quarter of the days). A Wilson interval that counts every day as an independent trial is
too narrow for Trend_Up. Direction_1d looks one day ahead; its outcomes do not overlap and Wilson is fine there (the
block bootstrap with block length 1 gives the same answer).

Method (everything is read from `intervals` in configs/config.yaml)
* 95 % MOVING-BLOCK BOOTSTRAP of accuracy. Each evaluation year (walk-forward fold) is resampled on its own: blocks of
  `block` consecutive days (10 for Trend_Up, 1 for Direction_1d) whose start is drawn uniformly among the positions
  where the whole block fits inside that year, so a block never crosses a fold or year boundary. ceil(n / block) blocks
  are glued together and cut to the year's length, so every replication has exactly the real number of days per year.
  Resampling picks ROWS: the prediction and the real label of a day always stay together, and the same rows are
  used for every model of a target (fixed seed), so differences between models are paired.
* It is a confidence interval for the accuracy that this procedure would have had, NOT a prediction interval for a
  future day or year.
* PAIRED difference of two models on the same rows, same blocks (e.g. model minus the no-learning rule).
* NON-OVERLAPPING samples: every `step`-th day, for each of the `step` possible start days. The mean over the start days
  is the estimate, the lowest and highest are an OFFSET SENSITIVITY (not a confidence interval), and the interval is a
  Wilson interval on the mean with n = the number of observations of ONE offset (about 170), never the 10 offsets
  pooled as if they were independent.
"""
from __future__ import annotations

import zlib

import numpy as np
from scipy import stats

DEFAULTS = {
    "level": 0.95,
    "replications": 5000,
    "seed": 42,
    "block_days": {"Direction_1d": 1, "Trend_Up": 10},
    "nonoverlap_step_days": 10,
    "forward_min_independent": 30,
}


def settings(cfg: dict | None = None) -> dict:
    """The `intervals` section of the config on top of the defaults."""
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    given = (cfg or {}).get("intervals", {}) or {}
    for key, value in given.items():
        if key == "block_days":
            out["block_days"].update(value)
        else:
            out[key] = value
    return out


# --------------------------------------------------------------------------- Wilson (kept for comparison)
def wilson_interval(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    """Wilson interval of a proportion k / n, treating every one of the n trials as independent."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


# --------------------------------------------------------------------------- block bootstrap
def strata_sizes(strata) -> list[int]:
    """Lengths of the runs of equal values in `strata` (the fold year of each row, in date order)."""
    strata = np.asarray(strata)
    if len(strata) == 0:
        return []
    cut = np.flatnonzero(np.r_[True, strata[1:] != strata[:-1], True])
    return np.diff(cut).tolist()


def block_indices(sizes, block: int, reps: int, rng: np.random.Generator) -> np.ndarray:
    """Row positions of `reps` bootstrap samples, shape (reps, sum(sizes)).

    `sizes` are the lengths of consecutive strata (evaluation years). Each stratum is resampled on its own with moving
    blocks of `block` consecutive rows (a stratum shorter than `block` uses one block of its own length); a block never
    crosses a stratum boundary and every replication has exactly `size` rows per stratum.
    """
    parts, offset = [], 0
    for n in sizes:
        if n == 0:
            continue
        length = max(1, min(int(block), n))
        n_blocks = -(-n // length)
        starts = rng.integers(0, n - length + 1, size=(reps, n_blocks))
        idx = (starts[:, :, None] + np.arange(length)[None, None, :]).reshape(reps, n_blocks * length)[:, :n]
        parts.append((idx + offset).astype(np.int32))
        offset += n
    return np.concatenate(parts, axis=1) if parts else np.empty((reps, 0), dtype=np.int32)


class IntervalEngine:
    """Block-bootstrap intervals with a fixed seed. The row draws are made once per target and set of strata and
    reused, so every model of a target is resampled with the same rows (paired) and the result never changes between runs."""

    def __init__(self, cfg: dict | None = None):
        s = settings(cfg)
        self.level, self.reps, self.seed = float(s["level"]), int(s["replications"]), int(s["seed"])
        self.block_days = s["block_days"]
        self._cache: dict = {}

    def block(self, target: str) -> int:
        return int(self.block_days.get(target, 1))

    def indices(self, target: str, sizes, tag: tuple = ()) -> np.ndarray:
        key = (target, tuple(int(x) for x in sizes), tuple(tag))
        if key not in self._cache:
            rng = np.random.default_rng([self.seed, zlib.crc32(target.encode()), *[int(t) for t in tag]])
            self._cache[key] = block_indices(sizes, self.block(target), self.reps, rng)
        return self._cache[key]

    def _percentiles(self, draws: np.ndarray) -> tuple[float, float]:
        tail = 100 * (1 - self.level) / 2
        low, high = np.percentile(draws, [tail, 100 - tail])
        return float(low), float(high)

    def accuracy(self, target: str, correct, strata) -> tuple[float, float]:
        """Interval of the pooled accuracy; `strata` = fold year of every row (rows in date order)."""
        correct = np.asarray(correct, dtype=float)
        if len(correct) == 0:
            return (np.nan, np.nan)
        idx = self.indices(target, strata_sizes(strata))
        return self._percentiles(correct[idx].mean(axis=1))

    def year_accuracy(self, target: str, year: int, correct) -> tuple[float, float]:
        """Interval of the accuracy of one evaluation year (rows in date order)."""
        correct = np.asarray(correct, dtype=float)
        if len(correct) == 0:
            return (np.nan, np.nan)
        idx = self.indices(target, [len(correct)], tag=(int(year),))
        return self._percentiles(correct[idx].mean(axis=1))

    def difference(self, target: str, a, b, strata) -> tuple[float, float]:
        """Interval of mean(a) - mean(b) for two correctness series on the same rows, resampled together."""
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        if len(a) == 0:
            return (np.nan, np.nan)
        idx = self.indices(target, strata_sizes(strata))
        return self._percentiles((a[idx] - b[idx]).mean(axis=1))


def bootstrap_interval(correct, block: int, reps: int = 5000, seed: int = 42, level: float = 0.95, tag: str = "") -> tuple[float, float]:
    """One chronological series (no strata), e.g. the forward-test log. Fixed seed: the same input gives the same interval."""
    correct = np.asarray(correct, dtype=float)
    if len(correct) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng([int(seed), zlib.crc32(tag.encode())])
    idx = block_indices([len(correct)], block, reps, rng)
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(correct[idx].mean(axis=1), [tail, 100 - tail])
    return float(low), float(high)


# --------------------------------------------------------------------------- non-overlapping samples
def nonoverlap_accuracy(correct, step: int = 10, level: float = 0.95) -> dict:
    """Accuracy on every `step`-th day for each of the `step` start days (offsets).

    mean / min / max are over the offsets; min-max is an offset SENSITIVITY, not an interval. The interval is a Wilson
    interval on the mean with n = observations of one offset; the offsets are never pooled as independent data."""
    correct = np.asarray(correct, dtype=float)
    parts = [correct[o::step] for o in range(step)]
    parts = [p for p in parts if len(p)]
    if not parts:
        return {"offsets": 0, "n_min": 0, "n_max": 0, "acc_mean": np.nan, "acc_min": np.nan, "acc_max": np.nan, "ci_low": np.nan, "ci_high": np.nan}
    accs = np.array([p.mean() for p in parts])
    ns = np.array([len(p) for p in parts])
    n_one = float(ns.mean())
    low, high = wilson_interval(accs.mean() * n_one, n_one, z=float(stats.norm.ppf(0.5 + level / 2)))
    return {"offsets": len(parts), "n_min": int(ns.min()), "n_max": int(ns.max()), "acc_mean": float(accs.mean()),
            "acc_min": float(accs.min()), "acc_max": float(accs.max()), "ci_low": float(low), "ci_high": float(high)}
