"""Normalization is fitted on training rows only, and never changes between folds' test data."""
import numpy as np
import pandas as pd
import pytest

from pathlib import Path

from src.build_features import TARGETS
from src.normalize import FeatureNormalizer, build_view
from src.train_model import walk_forward


def frame(n=100, seed=0, scale=1.0, shift=0.0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"a": rng.normal(0, 1, n) * scale + shift,
                         "b": rng.uniform(50, 100, n) * scale,
                         "c": rng.normal(0, 0.01, n)},
                        index=pd.bdate_range("2020-01-01", periods=n))


def test_minmax_uses_training_range_only():
    train, test = frame(100, 1), frame(40, 2, scale=3.0, shift=10.0)     # test is far outside the training range
    norm = FeatureNormalizer("minmax", clip=True).fit(train)
    assert norm.scaler_.data_min_.tolist() == pytest.approx(train.min().tolist())
    assert norm.scaler_.data_max_.tolist() == pytest.approx(train.max().tolist())
    tr, te = norm.transform(train), norm.transform(test)
    assert tr.min().tolist() == pytest.approx([0, 0, 0]) and tr.max().tolist() == pytest.approx([1, 1, 1])
    assert te.min().min() >= 0 and te.max().max() <= 1                    # clipped, nothing outside [0, 1]
    assert (te["a"] == 1.0).all()                                         # shifted far above the training max


def test_without_clip_unseen_values_go_outside_range():
    train, test = frame(100, 1), frame(40, 2, scale=3.0, shift=10.0)
    te = FeatureNormalizer("minmax", clip=False).fit(train).transform(test)
    assert te["a"].max() > 1


def test_standard_scaler_has_zero_mean_unit_std_on_train():
    train = frame(200, 3)
    out = FeatureNormalizer("standard", clip=False).fit_transform(train)
    assert out.mean().abs().max() < 1e-9
    assert out.std(ddof=0).tolist() == pytest.approx([1, 1, 1])


def test_constant_column_does_not_create_nan():
    train = frame(50)
    train["flat"] = 0.0
    out = FeatureNormalizer("minmax").fit_transform(train)
    assert np.isfinite(out.to_numpy()).all()


def test_rejects_nan_and_wrong_columns():
    train = frame(50)
    norm = FeatureNormalizer("minmax").fit(train)
    bad = train.copy()
    bad.iloc[3, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        norm.transform(bad)
    with pytest.raises(ValueError, match="columns differ"):
        norm.transform(train[["b", "a", "c"]])                            # same names, different order
    with pytest.raises(RuntimeError):
        FeatureNormalizer("minmax").transform(train)                      # not fitted


def test_save_and_load_round_trip(tmp_path):
    train, test = frame(100, 1), frame(30, 5)
    norm = FeatureNormalizer("minmax", clip=True).fit(train)
    norm.save(tmp_path / "scaler.pkl")
    loaded = FeatureNormalizer.load(tmp_path / "scaler.pkl")
    pd.testing.assert_frame_equal(norm.transform(test), loaded.transform(test))
    assert loaded.columns_ == norm.columns_ and loaded.method == "minmax"


def test_walk_forward_scaler_never_sees_later_years(cfg):
    """Changing the features and labels of the LAST year must not change any earlier fold's predictions.
    If the scaler (or model) were fitted on all data, earlier predictions would change."""
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2019-01-01", "2022-12-30")
    X = pd.DataFrame(rng.normal(size=(len(idx), 4)), index=idx, columns=list("wxyz"))
    X["dropout_gap"] = rng.normal(size=len(idx))
    y = (X["w"] + 0.5 * rng.normal(size=len(idx)) > 0).astype(float)
    df = X.assign(Trend_Up=y)

    config = {**cfg, "validation": {**cfg["validation"], "first_test_year": 2021}}
    feats = list(X.columns)
    base = walk_forward(df, feats, "Trend_Up", ["logistic"], config, shuffle_check=False)

    changed = df.copy()
    last = changed.index.year == 2022
    changed.loc[last, feats] = changed.loc[last, feats] * 1000 + 50
    changed.loc[last, "Trend_Up"] = 1 - changed.loc[last, "Trend_Up"]
    after = walk_forward(changed, feats, "Trend_Up", ["logistic"], config, shuffle_check=False)

    for frame_ in (base, after):
        assert set(frame_["fold_year"]) == {2021, 2022}
    f21 = lambda d: d[(d["fold_year"] == 2021) & (d["model"] == "logistic")].sort_values("date")["proba"].to_numpy()
    np.testing.assert_allclose(f21(base), f21(after))
    f22 = lambda d: d[(d["fold_year"] == 2022) & (d["model"] == "logistic")].sort_values("date")["proba"].to_numpy()
    assert not np.allclose(f22(base), f22(after))                         # the changed year does change


def _view_frame():
    idx = pd.bdate_range("2018-01-01", "2023-12-29")
    rng = np.random.default_rng(3)
    f = pd.DataFrame({"a": rng.normal(0, 1, len(idx)), "b": rng.uniform(50, 100, len(idx))}, index=idx)
    f.loc["2020-03-16":"2020-03-20", "a"] = [-25.0, -24.0, -23.0, -22.0, -21.0]                     # a crash far outside the 2018-2019 range
    f["Direction_1d"], f["Trend_Up"] = 1.0, 0.0
    return f


def test_view_copy_is_fitted_on_training_years_only_and_applied_to_every_row(cfg):
    df = _view_frame()
    out, table, norm, train = build_view(df, ["a", "b"], cfg)
    assert train.index.max() < pd.Timestamp("2020-01-01")                  # only the years before the first test year
    assert np.allclose(out.loc[:"2019-12-31", ["a", "b"]].min(), 0.0, atol=1e-12)
    assert np.allclose(out.loc[:"2019-12-31", ["a", "b"]].max(), 1.0, atol=1e-12)
    crash = out.loc["2020-03-16":"2020-03-20", "a"]                        # far below the 2018-2019 range: clipped, as in a live prediction
    assert (crash == 0.0).all()
    assert ((out[["a", "b"]] >= 0) & (out[["a", "b"]] <= 1)).all().all()   # clipped: nothing leaves 0..1
    assert out.loc[:"2019-12-31", "split"].eq("train").all() and out.loc["2020-01-01":, "split"].eq("test").all()
    assert (out[TARGETS] == df[TARGETS]).all().all()                       # targets are never scaled


def test_view_copy_does_not_change_when_later_years_change(cfg):
    df = _view_frame()
    out, table, *_ = build_view(df, ["a", "b"], cfg)
    later = df.copy()
    later.loc["2021-01-01":, ["a", "b"]] = later.loc["2021-01-01":, ["a", "b"]] * 10 + 500    # change only the future
    out2, table2, *_ = build_view(later, ["a", "b"], cfg)
    pd.testing.assert_frame_equal(table, table2)                           # the scaler did not move
    pd.testing.assert_frame_equal(out.loc[:"2020-12-31"], out2.loc[:"2020-12-31"])


def test_modelling_code_never_reads_the_view_only_files():
    src = Path(__file__).resolve().parents[1] / "src"
    allowed = {"normalize.py", "export_csv.py"}                         # write the view / copy it to CSV
    for path in src.glob("*.py"):
        if path.name in allowed:
            continue
        text = path.read_text(encoding="utf-8")
        assert "normalized_dataset" not in text and "normalization_table" not in text, path.name
