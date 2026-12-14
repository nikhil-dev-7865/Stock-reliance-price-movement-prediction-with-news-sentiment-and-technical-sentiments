"""The final scaler of each target is fitted on exactly the rows that target's models train on."""
import copy
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

import src.train_model as tm
from src.normalize import FeatureNormalizer
from src.predict_next_day import scaler_for

FEATURES = list("abcd")
MODELS = ["good", "bad"]
EXTRA = 9                       # Trend_Up looks 10 days ahead: it has 9 fewer labelled rows than Direction_1d


@pytest.fixture(autouse=True)
def fast_models(monkeypatch):
    monkeypatch.setattr(tm, "make_model", lambda name, seed=42: LogisticRegression(max_iter=500) if name == "good"
                        else DummyClassifier(strategy="prior"))


@pytest.fixture
def frame():
    """Direction_1d is labelled except the newest row; Trend_Up is missing its last 10 labels. The 9 rows only
    Direction_1d can use carry an extreme feature value (100), and the newest row an even larger one (500)."""
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2023-01-02", periods=120, name="Date")
    df = pd.DataFrame(rng.uniform(0, 1, (len(idx), len(FEATURES))), index=idx, columns=FEATURES)
    df["Direction_1d"] = (rng.uniform(size=len(idx)) > 0.5).astype(float)
    df["Trend_Up"] = (rng.uniform(size=len(idx)) > 0.5).astype(float)
    df.iloc[-1, df.columns.get_loc("Direction_1d")] = np.nan
    df.iloc[-10:, df.columns.get_loc("Trend_Up")] = np.nan
    df.iloc[-1 - EXTRA:-1, :len(FEATURES)] = 100.0
    df.iloc[-1, :len(FEATURES)] = 500.0
    return df


@pytest.fixture
def paths_cfg(cfg, tmp_path):
    cfg = copy.deepcopy(cfg)
    cfg["paths"].update({"models_dir": str(tmp_path / "models"), "scaler": str(tmp_path / "models" / "scaler.pkl"),
                         "model_registry": str(tmp_path / "models" / "registry.json")})
    return cfg


def _train(frame, cfg):
    return tm.train_final(frame, FEATURES, ["Direction_1d", "Trend_Up"], MODELS, cfg, None)


def test_each_target_has_its_own_scaler_fitted_on_its_own_training_rows(frame, paths_cfg, tmp_path):
    reg = _train(frame, paths_cfg)
    for target in ("Direction_1d", "Trend_Up"):
        entry = reg["targets"][target]
        rows = frame.dropna(subset=[target])
        norm = FeatureNormalizer.load(tmp_path / "models" / entry["scaler"])
        np.testing.assert_allclose(norm.scaler_.data_min_, rows[FEATURES].min().to_numpy())
        np.testing.assert_allclose(norm.scaler_.data_max_, rows[FEATURES].max().to_numpy())
        assert entry["normalization"]["rows"] == entry["train_rows"] == len(rows)
        assert entry["normalization"]["last"].startswith(entry["last_train_date"])
    # the 9 extra rows (value 100) are in Direction_1d's scaler and NOT in Trend_Up's; the newest row (500) is in neither
    d = FeatureNormalizer.load(tmp_path / "models" / reg["targets"]["Direction_1d"]["scaler"])
    t = FeatureNormalizer.load(tmp_path / "models" / reg["targets"]["Trend_Up"]["scaler"])
    assert d.scaler_.data_max_.tolist() == pytest.approx([100.0] * len(FEATURES))
    assert (t.scaler_.data_max_ < 1.0001).all()
    assert reg["targets"]["Direction_1d"]["train_rows"] - reg["targets"]["Trend_Up"]["train_rows"] == EXTRA


def test_no_shared_scaler_file_is_written_any_more(frame, paths_cfg, tmp_path):
    reg = _train(frame, paths_cfg)
    files = sorted(p.name for p in (tmp_path / "models").glob("*.pkl"))
    assert files == ["scaler_direction_1d.pkl", "scaler_trend_up.pkl"]
    saved = json.loads((tmp_path / "models" / "registry.json").read_text(encoding="utf-8"))
    assert saved["normalization"] == {"method": paths_cfg["normalization"]["method"], "clip": paths_cfg["normalization"]["clip"]}
    assert saved["targets"]["Trend_Up"]["scaler"] == reg["targets"]["Trend_Up"]["scaler"]


def test_the_two_targets_scale_the_same_live_row_differently_when_their_training_rows_differ(frame, paths_cfg, tmp_path):
    reg = _train(frame, paths_cfg)
    live = frame.iloc[[0]][FEATURES]
    xd = scaler_for(paths_cfg, reg["targets"]["Direction_1d"]).transform(live)
    xt = scaler_for(paths_cfg, reg["targets"]["Trend_Up"]).transform(live)
    assert not np.allclose(xd.to_numpy(), xt.to_numpy())             # 0-1 scale of Direction_1d is stretched by the value 100


def test_predict_loads_the_scaler_named_in_the_registry_entry(frame, paths_cfg, tmp_path):
    reg = _train(frame, paths_cfg)
    entry = reg["targets"]["Trend_Up"]
    got = scaler_for(paths_cfg, entry)
    want = FeatureNormalizer.load(tmp_path / "models" / "scaler_trend_up.pkl")
    np.testing.assert_allclose(got.scaler_.data_max_, want.scaler_.data_max_)


def test_an_old_registry_without_per_target_scalers_falls_back_to_the_shared_file(frame, paths_cfg, tmp_path):
    (tmp_path / "models").mkdir()
    shared = FeatureNormalizer("minmax", True).fit(frame.dropna(subset=["Direction_1d"])[FEATURES])
    shared.save(tmp_path / "models" / "scaler.pkl")
    got = scaler_for(paths_cfg, {"slug": "trend_up", "models": {}})              # no "scaler" key = registry from before this change
    np.testing.assert_allclose(got.scaler_.data_max_, shared.scaler_.data_max_)


def test_a_missing_scaler_file_gives_a_clear_message(paths_cfg, tmp_path):
    (tmp_path / "models").mkdir()
    with pytest.raises(FileNotFoundError, match="python -m src.train_model"):
        scaler_for(paths_cfg, {"scaler": "scaler_trend_up.pkl"})
