"""95 % block-bootstrap intervals, paired differences, non-overlapping samples: construction, reproducibility, both targets."""
import numpy as np
import pandas as pd
import pytest

from src import intervals
from src.intervals import IntervalEngine, block_indices, bootstrap_interval, nonoverlap_accuracy, strata_sizes, wilson_interval
from src import train_model as tm


# --------------------------------------------------------------------------- block construction
def test_strata_sizes_are_the_runs_of_the_fold_year():
    assert strata_sizes([2020] * 3 + [2021] * 2 + [2022]) == [3, 2, 1]
    assert strata_sizes([2020]) == [1] and strata_sizes([]) == []


def test_blocks_are_contiguous_and_cut_to_the_real_length():
    rng = np.random.default_rng(0)
    idx = block_indices([25], block=10, reps=200, rng=rng)
    assert idx.shape == (200, 25)                                          # exactly the real number of days
    for row in idx[:50]:
        for a, b in ((0, 10), (10, 20), (20, 25)):                         # blocks of 10, 10 and the last one cut to 5
            assert (np.diff(row[a:b]) == 1).all()


def test_a_block_never_crosses_a_year_boundary():
    sizes = [30, 25, 40]
    idx = block_indices(sizes, block=10, reps=500, rng=np.random.default_rng(1))
    assert idx.shape == (500, 95)
    edges = np.cumsum([0] + sizes)
    for k in range(3):
        part = idx[:, edges[k]:edges[k + 1]]
        assert part.min() >= edges[k] and part.max() < edges[k + 1]      # every draw for year k comes from year k
        assert part.shape[1] == sizes[k]                                  # and each year keeps its own size
    # the last block of year 0 starts at most at position 20 (30 - 10), so it cannot spill into year 1
    assert block_indices([30], 10, 2000, np.random.default_rng(2)).max() == 29


def test_every_start_position_is_reachable_and_block_one_is_iid_rows():
    idx = block_indices([40], block=10, reps=3000, rng=np.random.default_rng(3))
    first_starts = np.unique(idx[:, 0])
    assert first_starts.min() == 0 and first_starts.max() == 30           # 0 .. n - block
    single = block_indices([60], block=1, reps=500, rng=np.random.default_rng(4))
    assert single.shape == (500, 60) and single.min() == 0 and single.max() == 59
    assert len(np.unique(single[0])) < 60                                  # sampling with replacement, not a shuffle


def test_a_year_shorter_than_the_block_uses_one_block_of_its_own_length():
    idx = block_indices([4, 30], block=10, reps=50, rng=np.random.default_rng(5))
    assert (idx[:, :4] == np.arange(4)).all()                              # the whole short year, in order
    assert idx[:, 4:].min() >= 4


def test_same_seed_gives_the_same_draws_and_other_seeds_do_not():
    a = block_indices([50, 50], 10, 100, np.random.default_rng(7))
    b = block_indices([50, 50], 10, 100, np.random.default_rng(7))
    c = block_indices([50, 50], 10, 100, np.random.default_rng(8))
    assert (a == b).all() and not (a == c).all()


# --------------------------------------------------------------------------- engine: reproducible, bounded, paired
def years_and_correct(n_per_year=250, years=(2023, 2024), seed=0, run=1, p=0.7):
    rng = np.random.default_rng(seed)
    draws = rng.random(len(years) * n_per_year // run + 1) < p
    correct = np.repeat(draws, run)[: len(years) * n_per_year].astype(float)
    return np.repeat(years, n_per_year), correct


def test_interval_is_reproducible_and_the_seed_is_used(cfg):
    strata, correct = years_and_correct(run=10)
    first = IntervalEngine(cfg).accuracy("Trend_Up", correct, strata)
    again = IntervalEngine(cfg).accuracy("Trend_Up", correct.copy(), strata.copy())
    assert first == again
    other = IntervalEngine({**cfg, "intervals": {**cfg["intervals"], "seed": 99}}).accuracy("Trend_Up", correct, strata)
    assert other != first


def test_interval_bounds_and_edge_cases(cfg):
    eng = IntervalEngine(cfg)
    for target in ("Direction_1d", "Trend_Up"):
        strata, correct = years_and_correct(run=10 if target == "Trend_Up" else 1, seed=3)
        lo, hi = eng.accuracy(target, correct, strata)
        assert 0 <= lo <= correct.mean() <= hi <= 1 and lo < hi
        assert eng.accuracy(target, np.ones(300), np.repeat([2023, 2024, 2025], 100)) == (1.0, 1.0)
        assert eng.accuracy(target, np.zeros(300), np.repeat([2023, 2024, 2025], 100)) == (0.0, 0.0)
    assert np.isnan(eng.accuracy("Trend_Up", [], [])[0])


def test_block_length_follows_the_config_for_both_targets(cfg):
    eng = IntervalEngine(cfg)
    assert eng.block("Direction_1d") == 1 and eng.block("Trend_Up") == 10
    assert eng.block("Trend_Up") == cfg["target"]["horizon_days"]           # block = the horizon of the overlapping target
    assert (eng.level, eng.reps) == (0.95, 5000) and eng.seed == 42
    defaults = intervals.settings(None)                                      # no config at all: the same documented defaults
    assert defaults["block_days"] == {"Direction_1d": 1, "Trend_Up": 10} and defaults["replications"] == 5000
    assert (defaults["level"], defaults["seed"], defaults["nonoverlap_step_days"], defaults["forward_min_independent"]) == (0.95, 42, 10, 30)
    assert cfg["intervals"]["nonoverlap_step_days"] == cfg["target"]["horizon_days"] == 10    # one offset per day of the window
    assert intervals.settings({"intervals": {"block_days": {"Trend_Up": 5}}})["block_days"] == {"Direction_1d": 1, "Trend_Up": 5}


def test_blocks_widen_the_interval_only_when_neighbouring_days_are_dependent(cfg):
    strata, runs = years_and_correct(run=10, seed=11)                       # right/wrong in runs of ten days
    wide = IntervalEngine(cfg).accuracy("Trend_Up", runs, strata)
    naive = IntervalEngine({**cfg, "intervals": {**cfg["intervals"], "block_days": {"Trend_Up": 1}}}).accuracy("Trend_Up", runs, strata)
    assert (wide[1] - wide[0]) > 1.5 * (naive[1] - naive[0])
    strata, iid = years_and_correct(run=1, seed=12)                         # independent days: block length does not matter
    a = IntervalEngine(cfg).accuracy("Trend_Up", iid, strata)
    b = IntervalEngine({**cfg, "intervals": {**cfg["intervals"], "block_days": {"Trend_Up": 1}}}).accuracy("Trend_Up", iid, strata)
    assert (a[1] - a[0]) == pytest.approx(b[1] - b[0], rel=0.2)


def test_direction_1d_block_one_matches_wilson_for_independent_days(cfg):
    strata, correct = years_and_correct(n_per_year=800, years=(2022, 2023, 2024), seed=21, p=0.52)
    lo, hi = IntervalEngine(cfg).accuracy("Direction_1d", correct, strata)
    wlo, whi = wilson_interval(correct.sum(), len(correct))
    assert lo == pytest.approx(wlo, abs=0.01) and hi == pytest.approx(whi, abs=0.01)


def test_models_share_the_same_resampled_rows_so_differences_are_paired(cfg):
    eng = IntervalEngine(cfg)
    strata, a = years_and_correct(run=10, seed=31)
    _, b = years_and_correct(run=10, seed=32)
    sizes = strata_sizes(strata)
    assert eng.indices("Trend_Up", sizes) is eng.indices("Trend_Up", sizes)       # one set of draws per target
    assert eng.difference("Trend_Up", a, a, strata) == (0.0, 0.0)                 # same rows for both: no noise at all
    lo, hi = eng.difference("Trend_Up", a, b, strata)
    assert lo <= a.mean() - b.mean() <= hi
    assert eng.difference("Trend_Up", np.ones(500), np.zeros(500), strata) == (1.0, 1.0)
    # pairing makes the difference of two highly similar models far tighter than the gap of their separate intervals
    near = a.copy(); near[::25] = 1 - near[::25]
    plo, phi = eng.difference("Trend_Up", a, near, strata)
    alo, ahi = eng.accuracy("Trend_Up", a, strata)
    assert (phi - plo) < 0.5 * (ahi - alo)


def test_year_interval_uses_only_that_year_and_is_reproducible(cfg):
    eng = IntervalEngine(cfg)
    _, correct = years_and_correct(n_per_year=250, years=(2024,), run=10, seed=41)
    lo, hi = eng.year_accuracy("Trend_Up", 2024, correct)
    assert 0 <= lo <= correct.mean() <= hi <= 1
    assert (lo, hi) == IntervalEngine(cfg).year_accuracy("Trend_Up", 2024, correct)
    pooled = eng.accuracy("Trend_Up", np.concatenate([correct, correct]), np.repeat([2023, 2024], 250))
    assert (hi - lo) > (pooled[1] - pooled[0])                                    # one year is less certain than two


def test_bootstrap_interval_for_one_series(cfg):
    correct = (np.random.default_rng(51).random(600) < 0.6).astype(float)
    a = bootstrap_interval(correct, 10, 2000, 42, 0.95, tag="Trend_Up")
    assert a == bootstrap_interval(correct, 10, 2000, 42, 0.95, tag="Trend_Up")
    assert a != bootstrap_interval(correct, 10, 2000, 43, 0.95, tag="Trend_Up")
    assert 0 <= a[0] <= correct.mean() <= a[1] <= 1
    narrower = bootstrap_interval(correct, 10, 2000, 42, 0.80, tag="Trend_Up")
    assert a[0] < narrower[0] and narrower[1] < a[1]                              # the level is used
    assert np.isnan(bootstrap_interval([], 10)[0])


# --------------------------------------------------------------------------- non-overlapping samples (all start offsets)
def test_non_overlapping_samples_use_every_offset_and_do_not_pool_them():
    correct = np.array([1.0 if i % 10 < 3 else 0.0 for i in range(100)])            # offsets 0-2 always right, 3-9 never
    r = nonoverlap_accuracy(correct, step=10)
    assert (r["offsets"], r["n_min"], r["n_max"]) == (10, 10, 10)
    assert r["acc_mean"] == pytest.approx(0.3) and (r["acc_min"], r["acc_max"]) == (0.0, 1.0)   # offset sensitivity
    # the interval uses n = observations of ONE offset (10), not the 100 pooled days
    assert (r["ci_low"], r["ci_high"]) == pytest.approx(wilson_interval(3.0, 10, z=1.959964), abs=1e-4)
    assert (r["ci_high"] - r["ci_low"]) > 2 * (wilson_interval(30, 100)[1] - wilson_interval(30, 100)[0])


def test_non_overlapping_counts_with_a_series_that_does_not_divide_evenly():
    r = nonoverlap_accuracy(np.ones(95), step=10)                                  # offsets 0-4 have 10 rows, 5-9 have 9
    assert (r["offsets"], r["n_min"], r["n_max"]) == (10, 9, 10) and r["acc_mean"] == 1.0
    short = nonoverlap_accuracy(np.ones(7), step=10)
    assert short["offsets"] == 7 and short["n_min"] == short["n_max"] == 1
    assert np.isnan(nonoverlap_accuracy([], 10)["acc_mean"])


# --------------------------------------------------------------------------- the metric tables
def synthetic_predictions(seed=0):
    """Two test years, both targets; Trend_Up correctness comes in runs (overlapping windows)."""
    rng = np.random.default_rng(seed)
    parts = []
    for target, run in (("Direction_1d", 1), ("Trend_Up", 10)):
        dates = pd.bdate_range("2023-01-02", "2024-12-31")
        year = dates.year.to_numpy()
        y = (rng.random(len(dates)) < 0.55).astype(int)
        right = {"m": np.repeat(rng.random(len(dates) // run + 1) < 0.75, run)[: len(dates)],
                 "n": np.repeat(rng.random(len(dates) // run + 1) < 0.65, run)[: len(dates)]}
        for model, ok in right.items():
            pred = np.where(ok, y, 1 - y)
            proba = np.clip(np.where(pred == 1, 0.8, 0.2) + rng.normal(0, 0.05, len(dates)), 0.01, 0.99)
            parts.append(pd.DataFrame({"date": dates, "target": target, "model": model, "fold_year": year, "y_true": y, "proba": proba, "pred": pred}))
        parts.append(pd.DataFrame({"date": dates, "target": target, "model": "always_up", "fold_year": year, "y_true": y, "proba": 1.0, "pred": 1}))
        if target == "Trend_Up":
            parts.append(pd.DataFrame({"date": dates, "target": target, "model": "simple_rule", "fold_year": year, "y_true": y,
                                       "proba": np.where(right["m"], y, 1 - y).astype(float), "pred": np.where(right["m"], y, 1 - y)}))
        parts.append(pd.DataFrame({"date": dates, "target": target, "model": "logistic_shuffled", "fold_year": year, "y_true": y,
                                   "proba": rng.random(len(dates)), "pred": rng.integers(0, 2, len(dates))}))
    return pd.concat(parts, ignore_index=True)


def test_metrics_table_has_block_bootstrap_and_wilson_columns_and_unchanged_accuracy(cfg):
    preds = synthetic_predictions()
    table = tm.evaluate(preds, 0.7, cfg).set_index(["target", "model"])
    for col in ("acc_ci_low", "acc_ci_high", "acc_wilson_low", "acc_wilson_high", "ci_block_days"):
        assert col in table.columns
    for (target, model), r in table.iterrows():
        g = preds[(preds["target"] == target) & (preds["model"] == model)]
        assert r["accuracy"] == pytest.approx((g["y_true"] == g["pred"]).mean())             # the accuracy itself is untouched
        assert 0 <= r["acc_ci_low"] <= r["accuracy"] <= r["acc_ci_high"] <= 1
        assert (r["acc_wilson_low"], r["acc_wilson_high"]) == pytest.approx(wilson_interval((g["y_true"] == g["pred"]).sum(), len(g)))
        assert r["ci_block_days"] == (10 if target == "Trend_Up" else 1)
    m = table.loc[("Trend_Up", "m")]
    assert (m["acc_ci_high"] - m["acc_ci_low"]) > 1.3 * (m["acc_wilson_high"] - m["acc_wilson_low"])    # overlap: Wilson too narrow
    d = table.loc[("Direction_1d", "m")]
    assert d["acc_ci_low"] == pytest.approx(d["acc_wilson_low"], abs=0.02)                              # no overlap: both agree


def test_metrics_do_not_depend_on_the_row_order_of_the_predictions(cfg):
    preds = synthetic_predictions()
    shuffled = preds.sample(frac=1, random_state=1).reset_index(drop=True)
    a, b = tm.evaluate(preds, 0.7, cfg), tm.evaluate(shuffled, 0.7, cfg)
    pd.testing.assert_frame_equal(a.sort_values(["target", "model"]).reset_index(drop=True),
                                  b.sort_values(["target", "model"]).reset_index(drop=True))


def test_yearly_performance_table(cfg):
    preds = synthetic_predictions()
    table = tm.yearly_performance(preds, cfg)
    assert {"target", "model", "fold_year", "n_days", "accuracy", "acc_ci_low", "acc_ci_high", "ci_block_days"} <= set(table.columns)
    assert set(table["fold_year"]) == {2023, 2024}
    row = table[(table["target"] == "Trend_Up") & (table["model"] == "m") & (table["fold_year"] == 2024)].iloc[0]
    g = preds[(preds["target"] == "Trend_Up") & (preds["model"] == "m") & (preds["fold_year"] == 2024)]
    assert row["n_days"] == len(g) and row["accuracy"] == pytest.approx((g["y_true"] == g["pred"]).mean())
    assert 0 <= row["acc_ci_low"] <= row["accuracy"] <= row["acc_ci_high"] <= 1
    pooled = tm.evaluate(preds, 0.7, cfg).set_index(["target", "model"]).loc[("Trend_Up", "m")]
    assert (row["acc_ci_high"] - row["acc_ci_low"]) > (pooled["acc_ci_high"] - pooled["acc_ci_low"])    # one year is less certain
    assert table.equals(tm.yearly_performance(preds, cfg))                                              # reproducible


def test_paired_comparisons_table(cfg):
    preds = synthetic_predictions()
    table = tm.paired_comparisons(preds, cfg)
    assert set(table.loc[table["target"] == "Direction_1d", "baseline"]) == {"always_up"}
    assert set(table.loc[table["target"] == "Trend_Up", "baseline"]) == {"always_up", "simple_rule"}
    assert not table["model"].str.endswith("_shuffled").any() and not (table["model"] == table["baseline"]).any()
    r = table[(table["target"] == "Trend_Up") & (table["model"] == "m") & (table["baseline"] == "simple_rule")].iloc[0]
    assert r["diff"] == pytest.approx(r["accuracy_model"] - r["accuracy_baseline"])
    assert r["diff_ci_low"] <= r["diff"] <= r["diff_ci_high"]
    assert r["excludes_zero"] == bool(r["diff_ci_low"] > 0 or r["diff_ci_high"] < 0)
    a = table[(table["target"] == "Trend_Up") & (table["model"] == "m") & (table["baseline"] == "always_up")].iloc[0]
    assert a["excludes_zero"] and a["diff"] > 0.1                                                      # 75 % vs 55 %: clearly different
    assert table.equals(tm.paired_comparisons(preds, cfg))


def test_nonoverlap_table_is_only_for_the_overlapping_target(cfg):
    preds = synthetic_predictions()
    metrics = tm.evaluate(preds, 0.7, cfg)
    table = tm.nonoverlap_robustness(preds, metrics, cfg)
    assert set(table["target"]) == {"Trend_Up"}                                                        # Direction_1d does not overlap
    assert not table["model"].str.endswith("_shuffled").any()
    r = table[table["model"] == "m"].iloc[0]
    n = (preds["target"] == "Trend_Up").sum() // preds[preds["target"] == "Trend_Up"]["model"].nunique()
    assert (r["step_days"], r["offsets"]) == (10, 10) and r["n_per_offset_min"] in (n // 10, n // 10 + 1)
    assert r["offset_acc_min"] <= r["nonoverlap_accuracy_mean"] <= r["offset_acc_max"]
    assert r["nonoverlap_ci_low"] <= r["nonoverlap_accuracy_mean"] <= r["nonoverlap_ci_high"]
    daily = metrics.set_index(["target", "model"]).loc[("Trend_Up", "m")]
    assert r["daily_accuracy"] == pytest.approx(daily["accuracy"]) and r["daily_ci_low"] == pytest.approx(daily["acc_ci_low"])
    # the mean over the 10 start days equals the daily accuracy up to the few rows that do not divide evenly
    assert r["nonoverlap_accuracy_mean"] == pytest.approx(r["daily_accuracy"], abs=0.01)


def test_result_tables_are_written_and_metrics_only_rebuilds_them_from_saved_predictions(cfg, tmp_path, monkeypatch):
    names = ("walkforward_predictions", "model_metrics", "yearly_accuracy", "yearly_performance", "paired_comparisons", "nonoverlap_robustness")
    local = {**cfg, "validation": dict(cfg["validation"]), "paths": {**cfg["paths"], **{n: str(tmp_path / f"{n}.csv") for n in names}}}
    local["paths"]["walkforward_predictions"] = str(tmp_path / "preds.parquet")
    synthetic_predictions().to_parquet(local["paths"]["walkforward_predictions"], index=False)
    monkeypatch.setattr(tm, "load_config", lambda: local)
    tm.main(["--metrics-only"])
    for name in names[1:]:
        assert (tmp_path / f"{name}.csv").exists()
    metrics = pd.read_csv(tmp_path / "model_metrics.csv")
    assert {"acc_ci_low", "acc_wilson_low", "ci_block_days"} <= set(metrics.columns)
    assert set(pd.read_csv(tmp_path / "nonoverlap_robustness.csv")["target"]) == {"Trend_Up"}
    first = (tmp_path / "model_metrics.csv").read_bytes()
    tm.main(["--metrics-only"])
    assert (tmp_path / "model_metrics.csv").read_bytes() == first                                      # fixed seed: identical file


def test_the_saved_tables_and_pages_name_the_new_columns(cfg):
    from src import api_data
    blocks = api_data.model_block(cfg)
    assert {"walk_forward", "yearly", "nonoverlap", "paired"} <= set(blocks)
    for key in ("yearly_performance", "paired_comparisons", "nonoverlap_robustness"):
        assert key in cfg["paths"]
