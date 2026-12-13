import numpy as np
import pytest

from research.ed_run_007.evidence import identification
from research.ed_run_009.labels import Paths
from research.ed_run_010.annual import candidate_indices
from research.ed_run_011.__main__ import month_bounds, months, utc_year
from research.ed_run_011.report import stratified_ci


@pytest.mark.parametrize("year", [2022, 2026, 2027])
def test_reject_unapproved_before_file_lookup(year):
    with pytest.raises(ValueError, match="Unapproved"):
        months(year)
    with pytest.raises(ValueError, match="Unapproved"):
        month_bounds(f"{year}-01")


def test_utc_year_and_jst_ownership_preserve_fold():
    year = utc_year(2024)
    assert month_bounds("2024-01")[0] == year[0] - 32400000
    assert month_bounds("2024-12")[1] == year[1] - 32400000
    t = np.array(
        [
            year[0] // 1000 - 300,
            year[0] // 1000,
            year[1] // 1000 - 3600,
            year[1] // 1000,
        ]
    )
    kwargs = {"months": months(2024), "year_bounds": year, "month_bounds": month_bounds}
    assert candidate_indices(t, "2024-01", **kwargs).tolist() == [1]
    assert candidate_indices(t, "2024-12", **kwargs).tolist() == [2]


def test_2025_archive_cutoff_has_no_synthetic_maturity():
    end = month_bounds("2025-12")[1]
    t = np.array([end - 3600000, end - 1])
    paths = Paths(t, np.array([1000, 1000]), np.array([1001, 1001]))
    assert paths.window(end // 1000 - 3600, end)[3] == 1
    assert paths.window(end // 1000 - 3599, end) is None


def test_year_stratified_bootstrap_pools_observation_weights():
    counts = np.r_[np.full(20, 2), np.full(20, 3)]
    year = np.repeat(np.repeat([2024, 2025], 20), counts)
    timestamps = np.repeat(np.arange(40) * 7 * 86400, counts)
    loss = np.repeat(np.repeat([-0.05, 0.02], 20), counts)
    weeks, lo, hi = stratified_ci(year, timestamps, loss)
    assert weeks == {"2024": 20, "2025": 20}
    assert lo == pytest.approx(-0.008) and hi == pytest.approx(-0.008)
    assert stratified_ci(year[:-3], timestamps[:-3], loss[:-3])[1:] == (None, None)


def test_pooled_missing_bounds_weight_by_candidates():
    y = np.array([1.0, np.nan, 0.0, 1.0, 1.0])
    p = np.array([0.2, 0.3, 0.6, 0.7, 0.8])
    q = np.repeat(0.5, 5)
    first, last = (
        identification(y[:2], p[:2], q[:2]),
        identification(y[2:], p[2:], q[2:]),
    )
    assert identification(y, p, q) == pytest.approx(
        (2 * np.array(first) + 3 * np.array(last)) / 5
    )


def test_evidence_group_losses_reconcile_and_unknown_has_no_metric():
    from research.ed_run_011.report import collect

    y = np.tile([0.0, 1.0, 1.0, np.nan], 60)
    n = len(y)
    year = np.repeat([2023, 2024, 2025], n // 3)
    t = np.repeat(np.arange(n // 4) * 604800, 4)
    p = np.tile([0.4, 0.8, 0.3, 0.6], 60)
    data = {
        "year": year,
        "decision_time": t,
        "side": np.zeros(n),
        "month": year.astype(str),
        "D_hit": y,
        "max_gap_ms": np.tile([0, 0, 90000, 90000], 60),
        "v0": np.full(n, 0.6),
        "p_old": p,
        "p": p,
        "D_entry_flip_possible": np.zeros(n),
        "F15": np.ones(n),
        "F16": np.ones(n),
        "atr": np.ones(n),
        "outside": np.zeros(n),
    }
    fixed = {
        k: [{"lo": 0.4, "hi": 0.7, "edges": [0.4, 0.6, 0.7]}]
        for k in (2023, 2024, 2025)
    }
    tables = collect(data, fixed, 0, None)
    r = next(
        x
        for x in tables["cohort_calibration"]
        if x["cohort"] == "unknown" and x["group"] == "all"
    )
    assert r["brier"] is None and r["bias"] is None and r["n"] == 60
    a, b, c = [
        next(
            x
            for x in tables["cohort_contributions"]
            if (x["cohort"], x["axis"], x["model"]) == (cohort, "all", "V1_official")
        )
        for cohort in ("strict", "additional", "combined")
    ]
    assert a["difference_sum"] + b["difference_sum"] == pytest.approx(
        c["difference_sum"]
    )


def test_resume_key_normalizes_json_and_rejects_changed_input():
    from research.ed_run_011.__main__ import same_provenance

    key = {"code": {"research/ed_run_011/__main__.py": "same"}, "bounds": (1, 2)}
    saved = {
        "code": {"D:/checkout/research/ed_run_011/__main__.py": "same"},
        "bounds": [1, 2],
    }
    assert same_provenance(saved, key)
    assert not same_provenance(saved, key | {"bounds": (1, 3)})
