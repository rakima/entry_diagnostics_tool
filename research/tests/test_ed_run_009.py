import numpy as np
import pytest

from research.ed_run_009.data import OOS_MS, make_bars, month_bounds, segment
from research.ed_run_009.evaluation import outcome
from research.ed_run_009.labels import HORIZON_MS, Paths, minute_label


def path(times, bid, ask=None):
    return Paths(np.array(times), np.array(bid), np.array(bid if ask is None else ask))


def test_half_open_bars_no_empty_bars():
    bars, gaps = make_bars(
        np.array([0, 59_999, 60_000, 180_001]), np.array([4, 3, 8, 5]), 60
    )
    assert bars["open_time"].tolist() == [0, 60, 180]
    assert bars["open"].tolist() == [4, 8, 5]
    assert bars["low"].tolist() == [3, 8, 5]
    assert bars["max_internal_gap_ms"].tolist() == [59999, 0, 0]
    assert gaps["empty_between_first_last"] == 1


def test_quote_boundaries_and_fixed_maturity():
    p = path([-1, 500, 60000, 3599999, 3600000, 3600001], [1, 100, 100, 100, 101, 1000])
    details, c, d = p.labels(0, 1, False, HORIZON_MS)
    assert details["entry_ms"] == 500
    assert details["entry_delay_ms"] == 500
    assert details["last_ms"] == HORIZON_MS
    assert details["path_ms"] == HORIZON_MS - 500
    assert d["mfe_atr"] == 0.1
    assert c["mfe_atr"] == 0.05
    assert p.window(0, HORIZON_MS - 1) is None
    assert path([60_000], [100]).window(0, HORIZON_MS) is None
    assert path([0], [100]).window(0, HORIZON_MS)[2] == 0


@pytest.mark.parametrize("gap", [15000, 60000, 300000])
def test_inclusive_gap_threshold(gap):
    times = np.r_[np.arange(0, HORIZON_MS, gap), HORIZON_MS]
    p = path(times, np.full(len(times), 100))
    assert p.window(0, HORIZON_MS)[-1] == gap
    assert (
        path(np.delete(times, 1), np.full(len(times) - 1, 100)).window(0, HORIZON_MS)[
            -1
        ]
        > gap
    )


def test_sell_uses_future_ask_and_exact_inclusive_threshold():
    p = path([0, 1000, 3600000], [1000, 1005, 1003], [1001, 1010, 1005])
    details, c, d = p.labels(0, 1, True, HORIZON_MS)
    assert details["entry_ms"] == 0
    assert c["mae_atr"] == 0.55
    assert d["mae_atr"] == 1
    assert d["hit"] and not c["hit"]


def test_same_millisecond_tp_sl_ambiguity_and_no_direction_bias_without_spread():
    p = path([0, 99, 99, 3600000], [1000, 990, 1020, 1010])
    _, _, d = p.labels(0, 1, False, HORIZON_MS)
    assert d["first_observed_threshold"] == "ambiguous_same_ms"
    mirror = path([0, 99, 99, 3600000], [1000, 1010, 980, 990])
    _, _, s = mirror.labels(0, 1, True, HORIZON_MS)
    assert (s["mae_atr"], s["mfe_atr"]) == (d["mae_atr"], d["mfe_atr"])


def test_full_m1_only():
    t = np.arange(60) * 60000
    p = np.full(60, 1000)
    bars, _ = make_bars(t, p, 60)
    assert minute_label(bars, 0, 1, False, HORIZON_MS)["hit"] is False
    bars, _ = make_bars(t[1:], p[1:], 60)
    assert minute_label(bars, 0, 1, False, HORIZON_MS) == {}


def test_unknown_retained_and_evidence_one_way():
    data = {
        "C_hit": np.array([0.0, 1.0, 0.0, 1.0, np.nan]),
        "max_gap_ms": np.array([60_000, 60_001, 60_001, 15_000, 100]),
    }
    np.testing.assert_equal(outcome(data, "C", 60), [0, np.nan, np.nan, 1, np.nan])
    np.testing.assert_equal(outcome(data, "C", "evidence"), [0, 1, np.nan, 1, np.nan])


def test_source_and_oos_are_fail_closed(tmp_path):
    with pytest.raises(ValueError, match="non-adjacent"):
        segment(("2023-01", "2023-11"), tmp_path)
    with pytest.raises(ValueError, match="outside"):
        month_bounds("2026-01")
    with pytest.raises(ValueError, match="2026"):
        path([OOS_MS], [100])
    assert month_bounds("2023-11")[1] == month_bounds("2023-12")[0]
