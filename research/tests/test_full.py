from datetime import UTC, datetime

import pyarrow.parquet as pq
import pytest

from entry_diagnostics_tool.config import load_settings
from research.ed_run_001.__main__ import mark, parquet_rows
from research.ed_run_001.analysis import FOLDS
from research.ed_run_001.data import OOS, PERIODS, Candle, Minute
from research.ed_run_001.full import (
    FEATURE_V2,
    LABEL_V2,
    CheckedWriter,
    ScoreCell,
    cache_hit,
    compatible_labels,
    dual_labels,
    features_for,
    native_slice,
    partitions,
    quality_role,
    reset_times,
)
from research.ed_run_001.labels import LABEL_SCHEMA, label_rows

BOUNDARY = int(datetime(2023, 1, 1, tzinfo=UTC).timestamp())


def feature(at=BOUNDARY - 60):
    return {
        "candidate_id": f"US100:{at}",
        "symbol": "US100",
        "decision_time": at,
        "population": "P",
        "direction": "BUY",
        "scenario": "C0",
        "decision_bid": 100.0,
        "atr": 1.0,
        "spread": 0.0,
        "sl": 99.0,
        "tp": 101.0,
    }


def test_v2_persists_trade_state_and_legacy_null(tmp_path):
    f = feature()
    at = f["decision_time"]
    minutes = {at: Minute(at, 100, 102, 99.5, 100)}
    expected = list(dual_labels(f, minutes, at + 7200, ()))
    path = tmp_path / "v2.parquet"
    with CheckedWriter(path, LABEL_V2) as writer:
        for row in expected:
            writer.append(row)
    actual = list(compatible_labels(path))
    assert actual == [{key: row.get(key) for key in LABEL_V2.names} for row in expected]
    assert pq.read_schema(path).metadata[b"schema_version"] == b"2"
    trade = next(row for row in actual if row["method"] == "structure")
    assert (trade["d2_valid"], trade["d3_valid"], trade["post_exit_missing"]) == (
        False,
        True,
        True,
    )
    assert trade["d2_reason"] == "missing_minute" and trade["d3_reason"] is None
    assert not trade["outcome_unknown"]
    legacy = tmp_path / "old.parquet"
    with CheckedWriter(legacy, LABEL_SCHEMA) as writer:
        writer.append(next(label_rows(f, minutes, 0, 0, at + 7200)))
    restored = next(compatible_labels(legacy))
    assert restored["post_exit_missing"] is restored["d2_valid"] is None


def test_no_silent_fields_or_partial_cache(tmp_path):
    path = tmp_path / "features.parquet"
    marker = tmp_path / "features.json"
    key = {"clock": 1, "schema": "v2"}
    with (
        pytest.raises(ValueError, match="Unregistered"),
        CheckedWriter(path, FEATURE_V2) as writer,
    ):
        writer.append({"typo": True})
    assert not path.exists() and not cache_hit(marker, key, (path,))
    with CheckedWriter(path, FEATURE_V2) as writer:
        writer.append(feature())
    assert not cache_hit(marker, key, (path,))
    mark(marker, key, (path,))
    first = list(parquet_rows(path))
    assert cache_hit(marker, key, (path,)) and list(parquet_rows(path)) == first
    assert not cache_hit(marker, {**key, "clock": 2}, (path,))
    marker.write_text("{", encoding="utf-8")
    assert not cache_hit(marker, key, (path,))
    mark(marker, key, (path,))
    with path.open("ab") as append:
        append.write(b"bad")
    assert not cache_hit(marker, key, (path,))


def test_year_boundary_reads_120_minutes_and_purge_is_nominal():
    at = BOUNDARY - 60
    f = feature(at)
    minutes = {
        at + 60 * i: Minute(at + 60 * i, 100, 100.4, 99.6, 100) for i in range(120)
    }
    whole = list(dual_labels(f, minutes, BOUNDARY + 7200, ()))
    path = next(
        row for row in whole if row["method"] == "forward" and row["horizon"] == 120
    )
    assert path["d2_valid"] and path["d3_valid"]
    assert quality_role(FOLDS[0], at, path["label_end"], BOUNDARY + 7200) == "purged"
    assert quality_role(FOLDS[0], BOUNDARY, BOUNDARY + 7200, BOUNDARY + 60) == "purged"
    assert all(
        row["d3_reason"] == "period_boundary"
        for row in dual_labels(f, minutes, BOUNDARY, ())
    )


def test_known_closure_and_unknown_outcome_are_distinct():
    f = feature()
    at = f["decision_time"]
    minutes = {at: Minute(at, 100, 100.4, 99.6, 100)}
    rows = list(dual_labels(f, minutes, at + 7200, ()))
    selected = next(row for row in rows if row["method"] == "structure")
    assert selected["d3_reason"] == "missing_before_exit"
    assert selected["pre_exit_missing"] and selected["outcome_unknown"]
    closed = tuple(dual_labels(f, minutes, at + 7200, ((at + 60, at + 120),)))
    selected = next(row for row in closed if row["method"] == "structure")
    assert selected["d3_reason"] == "verified_closure"
    assert not selected["outcome_unknown"]


def market():
    return {
        frame: tuple(
            Candle(
                at,
                at + width,
                100 + i * 0.02,
                101 + i * 0.02,
                99 + i * 0.02,
                100.2 + i * 0.02,
                width // 60,
                0,
                1.0,
                0,
                False,
            )
            for i in range(410)
            for at in (BOUNDARY + (i - 405) * width,)
        )
        for frame, width in PERIODS.items()
    }


def test_shared_reference_and_split_equal_with_400_prior_bars():
    settings = load_settings()
    args = ({}, market(), (BOUNDARY - 3600,), "US100", settings, 0.1)
    start, end = BOUNDARY - 300, BOUNDARY + 600
    whole = list(features_for(*args, start, end))
    assert whole == list(features_for(*args, start, end, share=False))
    split = [
        row
        for _, left, right in partitions(start, end)
        for row in features_for(*args, left, right)
    ]
    assert whole == split
    p, s = whole[:2]
    assert p["unknown_long_gap"] and s["unknown_long_gap"]
    assert p.get("atr") and s["exclusion"] == "warmup_or_gap"
    assert reset_times([(at := BOUNDARY - 300000, BOUNDARY)], [(at, BOUNDARY)]) == ()
    assert reset_times([(at, BOUNDARY)], [(at + 60, BOUNDARY)]) == (BOUNDARY,)


def test_direct_quality_and_oos_guard(tmp_path):
    import pyarrow as pa

    for frame, width in PERIODS.items():
        path = tmp_path / f"US100-{frame}.parquet"
        table = pa.Table.from_pylist(
            [
                {
                    "open_time": BOUNDARY - width,
                    "close_time": BOUNDARY,
                    "open": 100.0,
                    "high": 101.0,
                    "low": 99.0,
                    "close": 100.0,
                },
                {
                    "open_time": BOUNDARY,
                    "close_time": BOUNDARY + width,
                    "open": 100.0,
                    "high": 98.0,
                    "low": 99.0,
                    "close": 100.0,
                },
            ]
        )
        pq.write_table(table, path)
    candles = native_slice(tmp_path, "US100", BOUNDARY, BOUNDARY, 400)
    assert all(len(bars) == 1 for bars in candles.values())
    with pytest.raises(ValueError, match="Invalid native bar"):
        native_slice(tmp_path, "US100", BOUNDARY, BOUNDARY + 300, 400)
    with pytest.raises(ValueError, match="OOS"):
        native_slice(tmp_path, "US100", OOS - 60, OOS + 60, 400)
    with pytest.raises(ValueError, match="OOS"):
        list(partitions(BOUNDARY, OOS + 60))


def test_observation_denominators():
    cell = ScoreCell()
    row = {
        "sl": 99,
        "tp": 101,
        "d3_reason": None,
        "d2_valid": True,
        "d3_valid": True,
        "outcome_unknown": False,
        "post_exit_missing": False,
        "realized_r": 2,
        "decision_time": BOUNDARY,
    }
    cell.add({"exclusion": None}, row, row, "train")
    cell.add({"exclusion": None}, row, row, "purged")
    missing = {
        **row,
        "d2_valid": False,
        "d3_valid": False,
        "realized_r": None,
        "outcome_unknown": True,
    }
    cell.add({"exclusion": None}, missing, missing, "train")
    values = cell.export({"bootstrap_draws": 2000, "minimum_blocks": 20, "seed": 1})
    assert (
        values["candidates"],
        values["eligible_denominator"],
        values["outcome_unknown"],
    ) == (3, 2, 1)
    assert values["observed_rate"] == 0.5
    assert (
        values["mean_r_observed"]
        == values["mean_r_d2_d3_common"]
        == values["mean_r_p_s_common"]
        == 2
    )
    assert values["ci_status"] == "insufficient_week_blocks"
