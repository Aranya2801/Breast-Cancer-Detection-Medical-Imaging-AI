import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from bcd.conformal import MondrianConformal
from bcd.data import FEATURES, feature_group, load_wdbc
from bcd.metrics import (
    bootstrap_ci,
    delong_test,
    expected_calibration_error,
    net_benefit,
    threshold_for_sensitivity,
    threshold_metrics,
)


@pytest.fixture(scope="module")
def data():
    return load_wdbc()


def test_data_shape_and_labels(data):
    X, y = data
    assert X.shape == (569, 30)
    assert list(X.columns) == FEATURES
    assert y.sum() == 212  # malignant count from the original paper


def test_feature_group():
    assert len(feature_group("worst")) == 10
    with pytest.raises(ValueError):
        feature_group("median")


def test_loader_rejects_bad_file(tmp_path, data):
    X, y = data
    df = X.copy()
    df["diagnosis"] = y
    df.drop(columns=["radius_mean"]).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="missing columns"):
        load_wdbc(tmp_path / "bad.csv")


def test_loader_accepts_mb_labels(tmp_path, data):
    X, y = data
    df = X.copy()
    df["diagnosis"] = y.map({1: "M", 0: "B"})
    df.to_csv(tmp_path / "mb.csv", index=False)
    _, y2 = load_wdbc(tmp_path / "mb.csv")
    assert (y2 == y).all()


def test_threshold_metrics_counts():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.2, 0.6, 0.1])
    m = threshold_metrics(y, p, 0.5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 1)
    assert m["sensitivity"] == 0.5


def test_threshold_for_sensitivity_hits_target():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    p = np.clip(y * 0.4 + rng.normal(0.3, 0.2, 400), 0, 1)
    t = threshold_for_sensitivity(y, p, 0.95)
    assert threshold_metrics(y, p, t)["sensitivity"] >= 0.95


def test_delong_matches_sklearn_and_is_symmetric():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    p1 = y + rng.normal(0, 1.0, 300)
    p2 = y + rng.normal(0, 1.5, 300)
    d, pval = delong_test(y, p1, p2)
    assert d == pytest.approx(roc_auc_score(y, p1) - roc_auc_score(y, p2))
    d2, pval2 = delong_test(y, p2, p1)
    assert d2 == pytest.approx(-d) and pval2 == pytest.approx(pval)
    _, same = delong_test(y, p1, p1)
    assert same == 1.0


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 200)
    p = y * 0.5 + rng.uniform(0, 0.5, 200)
    est, lo, hi = bootstrap_ci(y, p, roc_auc_score, n_boot=200)
    assert lo <= est <= hi


def test_ece_zero_for_perfect_calibration():
    p = np.repeat([0.2, 0.8], 50)
    y = np.concatenate([np.r_[np.ones(10), np.zeros(40)], np.r_[np.ones(40), np.zeros(10)]])
    assert expected_calibration_error(y, p) == pytest.approx(0.0)


def test_net_benefit_treat_none_is_zero():
    y = np.array([1, 0, 1, 0])
    assert np.allclose(net_benefit(y, np.zeros(4), [0.1, 0.5]), 0)


def test_conformal_coverage_on_synthetic():
    # with a well-specified model, per-class coverage should be close to 1 - alpha
    rng = np.random.default_rng(3)
    n = 4000
    y = rng.integers(0, 2, n)
    p = 1 / (1 + np.exp(-(2 * y - 1) * 1.5 - rng.normal(0, 1, n)))
    cp = MondrianConformal(alpha=0.1).fit(p[:2000], y[:2000])
    stats = cp.describe(cp.predict_sets(p[2000:]), y[2000:])
    assert stats["coverage_benign"] > 0.87
    assert stats["coverage_malignant"] > 0.87


def test_saved_bundle_predicts(data):
    from bcd.predict import DEFAULT_BUNDLE, Predictor
    if not DEFAULT_BUNDLE.exists():
        pytest.skip("run scripts/run_experiments.py first")
    X, _ = data
    out = Predictor().predict(X.head(20))
    assert out["p_malignant"].between(0, 1).all()
    assert set(out["suggestion"]) <= {"benign", "malignant", "refer to pathologist"}
    with pytest.raises(ValueError):
        Predictor().predict(X.drop(columns=["radius_mean"]).head(2))
