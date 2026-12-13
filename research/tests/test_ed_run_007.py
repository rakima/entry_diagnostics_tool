import numpy as np
import pytest

from research.ed_run_007.evidence import OOS, coordinates, evaluate, identification
from research.ed_run_007.review import standardize
from research.ed_run_007.run import exclusive, unit


def test_partial_evidence_and_exact_threshold():
    t = np.arange(60) * 60
    h = np.full(60, 1000)
    l = h.copy()
    l[20] = 991
    keep = t != 600
    args = (t[keep], h[keep], l[keep], 0, 1000, 1.0)
    assert evaluate(*args, 0.1, False).reason == "suffix"
    assert evaluate(*args, 0.099, False).reason == "missing_minute"
    l[9] = 991
    assert (
        evaluate(t[keep], h[keep], l[keep], 0, 1000, 1, 0.1, False).reason == "prefix"
    )
    assert evaluate(t, h, l, 0, 1000, 1, 0.1, False).reason == "full"
    assert evaluate(t, h, l, 0, 1000, 1, 0.099, False).reason == "nonhit"
    h[20] = 1009
    assert evaluate(t[keep], h[keep], l[keep], 0, 1000, 1, 0.1, True).reason == "suffix"
    assert evaluate(t, h, l, 0, None, 1, 0.1, True).reason == "missing_next_open"


def test_m5_entire_bar_must_be_inside_and_cannot_certify_nonhit():
    t = np.array([0, 300, 3600])
    h = np.array([1012, 1000, 1012])
    assert evaluate(t, h, h, 60, 1000, 1, 0.1, True, bar=300).reason == "missing_minute"
    h[1] = 1009
    assert evaluate(t, h, h, 60, 1000, 1, 0.1, True, bar=300).quote_time == 300


def test_identification_and_paired_brier():
    old = np.array([0.0, 1.0, np.nan])
    new = np.array([0.0, 1.0, 1.0])
    p = np.array([0.2, 0.8, 0.3])
    q = np.array([0.5, 0.5, 0.5])
    assert identification(old) == (1 / 3, 2 / 3)
    assert identification(new) == (2 / 3, 2 / 3)
    differences = [
        np.mean((p - y) ** 2 - (q - y) ** 2) for y in (new, np.array([0, 1, 0]))
    ]
    assert identification(old, p, q) == pytest.approx(
        (min(differences), max(differences))
    )
    assert identification(old, p, p) == (0, 0)


def test_invalid_tick_and_oos():
    assert coordinates([100.1]).tolist() == [1001]
    with pytest.raises(ValueError, match="off verified grid"):
        coordinates([100.11])
    with pytest.raises(ValueError, match="OOS"):
        evaluate(
            np.array([]), np.array([]), np.array([]), OOS - 60, 1000, 1, 0.1, False
        )


def test_exclusive_resume_and_output_hash(tmp_path):
    with exclusive(tmp_path), pytest.raises(FileExistsError), exclusive(tmp_path):
        pytest.fail("second owner")
    key = {"version": "test"}

    def fail(pending):
        (pending / "output").write_text("incomplete")
        raise ValueError("interrupted")

    with pytest.raises(ValueError, match="interrupted"):
        unit(tmp_path, key, fail)
    marker = unit(tmp_path, key, lambda p: (p / "output").write_text("done"))
    assert unit(tmp_path, key, fail) == marker
    with pytest.raises(ValueError, match="changed inputs"):
        unit(tmp_path, {}, fail)
    (tmp_path / "output").write_text("corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        unit(tmp_path, key, fail)


def test_composition_requires_common_support():
    records = [
        {
            "model": "V1",
            "axis": "hour",
            "band": band,
            "group": group,
            "count": count,
            "path_observed": observed,
        }
        for band, group, count, observed in (
            ("0", "low", 4, 2),
            ("0", "high", 2, 2),
            ("1", "low", 2, 0),
            ("1", "high", 4, 2),
            ("2", "high", 1, 0),
        )
    ]
    row, unsupported = standardize(records, "hour")
    assert row["shared_high"] == 6 and row["all_high"] == 7
    assert row["composition_pp"] == pytest.approx(-100 / 6)
    assert row["within_pp"] == pytest.approx(50)
    assert unsupported["within_pp"] is None
