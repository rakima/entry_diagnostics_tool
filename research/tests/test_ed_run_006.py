import numpy as np
import pytest
from sklearn.isotonic import isotonic_regression

from research.ed_run_001.analysis import year_start
from research.ed_run_005.statistics import holm, period
from research.ed_run_006.analysis import Tables, bracket, quant_metrics
from research.ed_run_006.core import (
    bounds,
    decreasing,
    load,
    risk_bounds,
    sample_keys,
    support,
    threshold_fit,
    violations,
)


def test_pava_matches_isotonic_on_predictions_only():
    rng = np.random.default_rng(104729)
    raw = rng.random((200, 5))
    want = np.stack([isotonic_regression(p, increasing=False) for p in raw])
    p = decreasing(raw)
    np.testing.assert_allclose(p, want, atol=1e-14)
    assert np.all(np.diff(p, axis=1) <= 1e-12)
    assert np.array_equal(raw, raw.copy())
    np.testing.assert_allclose(decreasing(p), p, atol=1e-14)


def test_period_audit_and_oos():
    arr = np.array([[0.4, 0.2, 0.6], [0.3, 0.5, 0.6]])
    assert violations(arr)[0] == pytest.approx((0, 1, 1, 0.2))
    end = year_start(2024)
    assert period(
        np.array([end - 7200, end - 3600]), year_start(2023), end, 120
    ).tolist() == [True, False]
    with pytest.raises(ValueError, match="sealed"):
        load("US100", 0, [2026])


def test_regularization_and_missing_class():
    x = {"at": np.arange(20), "F15": np.arange(20, dtype=float), "F16": np.ones(20)}
    train = x["at"] < 16
    y = np.r_[np.zeros(8), np.ones(12) * 2]
    p, models, logs = threshold_fit(x, y, train, ~train, "V1")
    assert p.shape == (4, 5)
    assert models[0].model.C == pytest.approx(1 / (16 * 0.01))
    assert logs[-1]["reason"] == "missing_classes"
    assert p[-1, -1] == pytest.approx(1 / 18)


def test_sample_keys_and_scope_are_training_only():
    at = np.arange(30000) * 300
    r = np.arange(len(at), dtype=float)
    tr = at < at[-2]
    t = sample_keys(at, tr, r)
    assert len(t) == 20000 and t[0] == 0 and t[-1] == len(at) - 3
    np.testing.assert_array_equal(t, sample_keys(at, tr, r + 500))
    x = {"F15": r, "F16": r, "F01": r, "F02": r}
    s, b = support(x, tr, ~tr, "V2")
    s2, b2 = support({**x, "F15": np.where(tr, r, 1e99)}, tr, ~tr, "V2")
    assert b == b2 and np.all(s == s2) and np.all(s == 2)


def test_bounds_account_for_all_candidates():
    low, high = bounds(100, 60, 18), bounds(100, 90, 54)
    np.testing.assert_allclose(low, [0.18, 0.58])
    np.testing.assert_allclose(high, [0.54, 0.64])
    np.testing.assert_allclose(risk_bounds(low, high), [-0.04, 0.46])
    assert risk_bounds((None, None), high) == (None, None)
    with pytest.raises(ValueError):
        bounds(10, 11, 5)
    assert len(holm([0.002, 1, 0.7, 0.3, 0.001, 1])) == 6


def test_quantile_crossing_negative_and_atom_at_threshold():
    q = np.array([[1.0, 1.5, 3.0], [-1.0, 2.0, 1.0]])
    p = np.array([[0.8, 0.8, 0.3, 0.15, 0.1], [0.9, 0.7, 0.5, 0.2, 0.1]])
    err, equal = bracket(q, p)
    assert equal[0, 0] and err[0, 0] == 0
    t = Tables()
    quant_metrics(
        t, {}, np.array([0, 300]), {"F15": np.ones(2)}, np.array([1.0, np.nan]), q, q, p
    )
    assert (
        t["quantile_shape"][0]["crossings"] == 1
        and t["quantile_shape"][0]["negative"] == 1
    )
    assert t["quantile"][0]["observed"] == 1
