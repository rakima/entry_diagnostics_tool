"""Price-basis contract and selective correction regressions."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from research.ed_run_001.analysis import FOLDS
from research.ed_run_001.correct import batch_geometry, update_batch
from research.ed_run_001.data import OOS, Minute
from research.ed_run_001.full import FEATURE_V2, LABEL_V2, dual_labels, quality_role
from research.ed_run_001.labels import structure_geometry, trade_stats

TIME = 1693806900


def minute(at, opened, high=None, low=None):
    return Minute(
        at,
        opened,
        opened if high is None else high,
        opened if low is None else low,
        opened,
    )


def feature(side, bid, stop, target, spread, *, at=TIME):
    return {
        "candidate_id": f"US100:{at}",
        "symbol": "US100",
        "direction": side,
        "decision_time": at,
        "population": "P",
        "scenario": "C2",
        "decision_bid": bid,
        "sl": stop,
        "tp": target,
        "spread": spread,
        "atr": 1.0,
    }


@pytest.mark.parametrize(
    ("side", "bid", "spread", "sl", "tp", "valid"),
    [
        ("SELL", 15515.3, 0.16958376568233346, 155153 * 0.1, 15510.8, False),
        ("BUY", 12694.3, 0, 12669.1, 126943 * 0.1, False),
        ("SELL", 100.0, 0.05, 99.9, 99.8, False),
        ("BUY", 100.0, 0.05, 100.1, 100.2, False),
        ("SELL", 100.0, 0.05, 100.1, 100.0, False),
        ("BUY", 100.0, 0.1, 100.0, 100.1, False),
        ("BUY", 100.0, 0.10000000000000002, 100.1, 100.2, True),
        ("BUY", 100.0, 0.09999999999999998, 100.0, 100.1, True),
        ("SELL", 100.0, 0.0, 100.1, 99.9, True),
    ],
)
def test_tick_geometry(side, bid, spread, sl, tp, valid):
    sign = side == "BUY"
    r, p = structure_geometry(side, bid, spread, sl, tp, 0.1)
    a, b = batch_geometry(
        np.array([0 if sign else 1]),
        *(np.array([x]) for x in (bid, spread, sl, tp)),
        0.1,
    )
    assert (a[0], b[0]) == (r, p)
    result = trade_stats(
        [minute(TIME, bid)],
        side,
        bid + (spread if sign else 0),
        spread,
        sl,
        tp,
        0,
        0,
        tick_size=0.1,
    )
    assert result["label_valid"] is valid
    if valid:
        assert result["initial_risk"] == r


def test_off_grid_is_not_silently_rounded():
    with pytest.raises(ValueError, match="off verified"):
        structure_geometry("BUY", 100.05, 0.0, 99.9, 100.1, 0.1)
    with pytest.raises(ValueError, match="off verified"):
        batch_geometry(
            np.array([1]),
            np.array([100.05]),
            np.array([0.0]),
            np.array([100.1]),
            np.array([99.9]),
            0.1,
        )


def test_genuine_extreme_and_subtick_gap_preserved():
    normal = trade_stats(
        [minute(TIME, 29817.8, 29847.8)],
        "BUY",
        29817.8,
        0.0,
        29817.4,
        29829.0,
        0,
        0,
        tick_size=0.1,
    )
    assert normal["initial_risk"] == 0.4 and normal["realized_r"] == pytest.approx(28)
    spread = 0.668232009379437
    special = trade_stats(
        [minute(TIME, 37086.7)],
        "BUY",
        37086.7 + spread,
        spread,
        37087.3,
        37099.3,
        0,
        0,
        tick_size=0.1,
    )
    assert special["initial_risk"] == pytest.approx(0.068232009379437)
    assert special["gap_exit"] and special["exit_reason"] == "sl"
    assert special["realized_r"] == pytest.approx(-9.793526754634)


def test_stop_first_keeps_alternative_r_and_cost():
    row = trade_stats(
        [minute(TIME, 100, 101, 99)], "BUY", 100, 0, 99, 101, 0.1, 0.05, tick_size=0.1
    )
    assert row["both_hit"] and row["exit_reason"] == "sl"
    assert row["initial_risk"] == 1.2
    assert row["realized_r"] == pytest.approx(-1.0)
    assert row["tp_first_realized_r"] == pytest.approx(0.8 / 1.2)


@pytest.mark.parametrize("minutes_count", [1, 120])
def test_selective_equals_ordinary_roundtrip_and_unchanged_keys(
    tmp_path, minutes_count
):
    row = feature("SELL", 15515.3, 155153 * 0.1, 15510.8, 0.16958376568233346)
    minutes = {
        TIME + i * 60: minute(TIME + i * 60, 15515.3) for i in range(minutes_count)
    }
    f = pa.RecordBatch.from_pylist([row], schema=FEATURE_V2)
    old = pa.Table.from_pylist(
        list(dual_labels(row, minutes, OOS, ())), schema=LABEL_V2
    )
    new, _, history, counts, _ = update_batch(f, old, 0.1, (), lambda at: minutes)
    expected = pa.Table.from_pylist(
        list(dual_labels(row, minutes, OOS, (), tick_size=0.1)), schema=LABEL_V2
    )
    assert new.equals(expected) and counts["d3_lost"] == 4
    assert counts["d2_lost"] == (0 if minutes_count == 1 else 4)
    assert len(history) == 4
    assert new.filter(
        np.array([m != "structure" for m in new["method"].to_pylist()])
    ).equals(
        old.filter(np.array([m != "structure" for m in old["method"].to_pylist()]))
    )
    path = tmp_path / "corrected.parquet"
    pq.write_table(new, path)
    assert pq.read_table(path).equals(expected)
    assert quality_role(FOLDS[-1], OOS - 60, OOS + 3600, OOS) is None
    f0 = FOLDS[0]
    assert quality_role(f0, f0.split - 60, f0.split + 3600, OOS) == "purged"


def test_normalized_risk_selective_path_is_ordinary_output():
    row = feature("BUY", 29817.8, 29817.4, 29829.0, 0.0)
    minutes = {
        TIME + i * 60: minute(TIME + i * 60, 29817.8, 29847.8) for i in range(120)
    }
    f = pa.RecordBatch.from_pylist([row], schema=FEATURE_V2)
    old = pa.Table.from_pylist(
        list(dual_labels(row, minutes, OOS, ())), schema=LABEL_V2
    )
    new, _, history, counts, _ = update_batch(f, old, 0.1, (), lambda at: minutes)
    expected = pa.Table.from_pylist(
        list(dual_labels(row, minutes, OOS, (), tick_size=0.1)), schema=LABEL_V2
    )
    assert new.equals(expected)
    assert set(history["correction_reason"].to_pylist()) == {"normalized_risk"}
    assert counts["d3_lost"] == counts["d3_gained"] == 0


def test_selective_recovers_genuinely_positive_subtick_without_float_geometry():
    spread = 0.10000000000000002
    row = feature("BUY", 100.0, 100.1, 100.2, spread)
    minutes = {TIME + i * 60: minute(TIME + i * 60, 100.0) for i in range(120)}
    f = pa.RecordBatch.from_pylist([row], schema=FEATURE_V2)
    old = pa.Table.from_pylist(
        list(dual_labels(row, minutes, OOS, ())), schema=LABEL_V2
    )
    new, _, history, counts, _ = update_batch(f, old, 0.1, (), lambda at: minutes)
    expected = pa.Table.from_pylist(
        list(dual_labels(row, minutes, OOS, (), tick_size=0.1)), schema=LABEL_V2
    )
    assert new.equals(expected)
    assert counts["d2_gained"] == counts["d3_gained"] == 4
    assert set(history["correction_reason"].to_pylist()) == {"old_invalid_new_valid"}
    assert min(history["new_initial_risk"].to_pylist()) > 0


def test_vectorized_a_score_matches_reference_cell():
    from research.ed_run_001.correct import accumulate_cell
    from research.ed_run_001.full import ScoreCell

    at = np.array([TIME, TIME + 300, TIME + 7 * 86400])
    values = np.array([0.4, -0.7, np.nan])
    d3 = np.array([True, True, False])
    d2 = np.array([True, False, False])
    rows = {
        "at": at,
        "score": np.array([53.0, 57.0, np.nan]),
        "realized_r": values[:, None],
        "d3_valid": d3[:, None],
        "d2_valid": d2[:, None],
        "valid_sl_tp": np.array([True, True, False])[:, None],
        "outcome_unknown": np.array([False, False, False])[:, None],
        "post_exit_missing": np.array([False, True, False])[:, None],
    }
    p_s = np.array([True, False, False])[:, None]
    result = ScoreCell()
    visible = np.array([True, True, False])
    accumulate_cell(result, np.ones(3, bool), visible, visible, rows, p_s, 0)
    expected = ScoreCell()
    for i in range(3):
        expected.add(
            {"exclusion": None if i < 2 else "insufficient_bars"},
            {
                "sl": 99 if i < 2 else None,
                "tp": 101 if i < 2 else None,
                "d3_reason": None,
                "d2_valid": bool(d2[i]),
                "d3_valid": bool(d3[i]),
                "outcome_unknown": False,
                "post_exit_missing": i == 1,
                "realized_r": float(values[i]) if i < 2 else None,
                "decision_time": int(at[i]),
            },
            {"d3_valid": bool(p_s[i, 0])},
            "validation" if i < 2 else "purged",
        )
    config = {"bootstrap_draws": 2000, "minimum_blocks": 20, "seed": 104729}
    assert result.export(config) == expected.export(config)
