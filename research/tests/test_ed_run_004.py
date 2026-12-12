import joblib
import numpy as np
import pytest

from research.ed_run_001.__main__ import mark, reusable
from research.ed_run_001.analysis import year_start
from research.ed_run_001.data import OOS
from research.ed_run_001.detail_stats import IDX, Population
from research.ed_run_004.evaluate import paired_errors, week_sum
from research.ed_run_004.models import (
    Transform,
    choose,
    fit,
    folds,
    period,
    ridge_alpha,
    top,
)


def test_purge_and_oos():
    end = year_start(2023)
    at = np.array([end - 3600, end - 3599, end])
    assert period(at, year_start(2021), end).tolist() == [True, False, False]
    with pytest.raises(ValueError, match="OOS"):
        period(np.array([OOS]), end, OOS)


def test_fold_chronology_keeps_same_time_on_one_side():
    at = np.repeat(np.arange(year_start(2021), year_start(2024), 3600), 2)
    for train, test in folds(at, 2023):
        assert at[train].max() + 3600 <= at[test].min()
        assert not (train & test).any()


def test_preprocessing_and_label_isolation(tmp_path):
    x = {"F02": np.array([1.0, 2.0, 3.0, 4.0, np.nan, 1000.0]), "at": np.arange(6)}
    tr = np.arange(6) < 4
    y = np.array([1.0, 2.0, 1.0, 3.0, 4.0, 5.0])
    first = fit(x, y, tr, ("F02",), ("ridge", 0.01))
    future = {**x, "F02": x["F02"].copy()}
    future["F02"][-1] = -1000
    y[-2:] = 9999.0
    second = fit(future, y, tr, ("F02",), ("ridge", 0.01))
    assert first.transform.specs == second.transform.specs
    np.testing.assert_allclose(first.predict(x)[:5], second.predict(future)[:5])
    file = tmp_path / "model.joblib"
    joblib.dump(first, file)
    np.testing.assert_allclose(first.predict(x), joblib.load(file).predict(x))
    with pytest.raises(ValueError, match="prohibited"):
        Transform.fit({**x, "realized_r": y}, tr, ("realized_r",))


def test_ridge_scaling_ties_and_unknown_is_not_zero():
    assert ridge_alpha(400, 0.01) == 4
    assert choose([1 + 1e-13, 1]) == 0
    assert choose([1.001, 1]) == 1
    assert top(np.array([0.1, 0.2, 0.2, np.nan]), 0.2).tolist() == [
        False,
        True,
        True,
        False,
    ]
    w = paired_errors(np.arange(3), np.array([1, np.nan, 3]), np.arange(3), np.zeros(3))
    assert w.sum(axis=0).tolist() == [2, 2, 10]
    assert week_sum(np.array([], dtype=int), np.array([])).shape == (0, 1)


def test_resume_rejects_corrupt_predictions(tmp_path):
    output = tmp_path / "predictions.parquet"
    marker = tmp_path / "complete.json"
    output.write_bytes(b"verified prediction")
    key = {"code": "v1", "fold": 1}
    mark(marker, key, (output,))
    assert reusable(marker, key, (output,))
    assert not reusable(marker, {**key, "fold": 2}, (output,))
    output.write_bytes(b"partial")
    assert not reusable(marker, key, (output,))


def test_selection_is_fixed_across_costs_and_counts_unknown():
    pred = np.array([0.05, 0.21, 0.38, -0.5])
    keep = top(pred, 0.15)
    trade = np.zeros((4, len(IDX)))
    trade[1, IDX["d3_valid"]] = 1
    trade[1, IDX["realized_r"]] = 2
    trade[1, IDX["exit_reason"]] = 1
    trade[2, IDX["outcome_unknown"]] = 1
    base = Population(np.arange(4), trade).summary(keep)
    trade[1, IDX["realized_r"]] = -1
    other = Population(np.arange(4), trade).summary(keep)
    assert base["candidates"] == other["candidates"] == 2
    assert base["observed_rate"] == other["observed_rate"] == 0.5
    assert base["mean_r"] == 2 and other["mean_r"] == -1


def test_m3_falls_back_for_inadequate_strategy():
    x = {"F02": np.arange(12, dtype=float), "at": np.arange(12) * 300}
    x.update({k: np.ones(12) for k in ("B3", "B3-no-position", "K2", "R2")})
    y = np.arange(12, dtype=float)
    m = fit(x, y, np.ones(12, dtype=bool), ("F02",), ("strategy",))
    assert all(v is None for v in m.extra.values())
    np.testing.assert_allclose(m.predict(x), m.model.predict(m.transform.apply(x)))
