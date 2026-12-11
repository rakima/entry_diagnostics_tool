from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest

from entry_diagnostics_tool import engine
from entry_diagnostics_tool.config import load_settings
from entry_diagnostics_tool.market_structure import Pivot, Zone
from entry_diagnostics_tool.model import Quote
from entry_diagnostics_tool.trade_levels import stop_candidate, target_candidates
from research.ed_run_001.__main__ import mark
from research.ed_run_001.full import (
    CheckedWriter,
    cache_hit,
    features_for,
    partitions,
)
from research.ed_run_001.structure_trace import (
    KEYS,
    TRACE_SCHEMA,
    describe_structure,
    stop_trace,
    target_trace,
    validate_trace,
)
from research.tests.test_full import BOUNDARY, market

NOW = datetime(2023, 1, 1, tzinfo=UTC)
RULES = load_settings().rules


def test_sl_absence_broken_distance_and_rounding():
    absent = stop_trace(1, 100, 2, 0.2, 0, 0.1, (), (), RULES)
    assert absent["status"] == "absent" and absent["reason"] == "no_confirmed_pivot"
    broken = stop_trace(1, 100, 2, 0.2, 0, 0.1, (Pivot(101, 2, NOW, False),), (), RULES)
    assert broken["reason"] == "structure_broken" and broken["pivot_price"] == 101
    old = Pivot(87.11, 4, NOW, False)
    band = Zone(86.97, 88, 0.4)
    trace = stop_trace(1, 100, 2, 0.2, 0, 0.1, (old,), (band,), RULES)
    assert trace["reason"] == "risk_above_max"
    assert trace["anchor"] == band.low and trace["zone_high"] == band.high
    assert trace["before_tick"] == pytest.approx(band.low - 2 * RULES.stop_buffer_atr)
    assert trace["price"] < trace["before_tick"]
    assert trace["distance"] > trace["distance_before_tick"]
    assert trace["atr_ratio"] == pytest.approx(trace["distance"] / 2)
    assert stop_candidate(1, 100, 0.2, 0, 0.1, 2, (old,), (band,), RULES)[0] is None


@pytest.mark.parametrize("sign", [1, -1])
def test_tp_matches_engine_with_duplicates_obstacles_and_limit(sign):
    rules = replace(RULES, target_count=1)
    if sign == 1:
        zones = (
            Zone(101, 101.01, 0.8),
            Zone(101.01, 101.03, 0.2),
            Zone(102, 102.1, 0.4),
            Zone(130, 131, 0.4),
            Zone(95, 96, 0.4),
        )
    else:
        zones = (
            Zone(98.95, 98.99, 0.8),
            Zone(98.94, 98.98, 0.2),
            Zone(97.9, 98, 0.4),
            Zone(69, 70, 0.4),
            Zone(104, 105, 0.4),
        )
    result = target_trace(
        sign, 100, 2, 0.17, 0.1, 0.1, {"adopted": True, "distance": 2}, zones, rules
    )
    reasons = {row["reason"] for row in result}
    assert {
        "duplicate_price",
        "candidate_limit",
        "distance_above_max",
        "wrong_side",
    } <= reasons
    assert any(row["strong_obstacle"] for row in result)
    records = [row for row in result if row["adopted"]]
    assert len(records) == 1 and records[0]["selected_rank"] == 1
    found = target_candidates(sign, 100, 0.17, 0.1, 0.1, 2, 2.1, zones, rules)
    assert [
        (r["price"], r["rr_after_cost"], r["obstacle_strength"]) for r in records
    ] == [(t.price, t.rr, t.obstacle_strength) for t in found]


def test_tp_without_sl_is_research_only_and_rr_null():
    result = target_trace(
        1, 100, 2, 0.1, 0, 0.1, {"adopted": False}, (Zone(102, 103, 0.4),), RULES
    )
    (record,) = result
    assert record["origin"] == "research_only_no_sl"
    assert record["reason"] == "engine_not_evaluated_no_sl"
    assert record["price"] and record["distance"] and not record["adopted"]
    assert all(
        record[key] is None
        for key in (
            "rr_before_cost",
            "rr_after_cost",
            "rr_without_spread_or_extra_cost",
        )
    )


def test_rejects_future_pivot_before_trace():
    quote = Quote(NOW, 100, 100.1)
    snapshot = SimpleNamespace(quote=quote, at=NOW, tick_size=0.1)
    with pytest.raises(ValueError, match="Unconfirmed pivot"):
        describe_structure(
            SimpleNamespace(score=10, side="BUY"),
            snapshot,
            SimpleNamespace(extra_cost=0),
            2,
            (Pivot(98, 5, NOW + timedelta(minutes=5), False),),
            (),
            RULES,
        )


def test_feature_parity_year_partition_and_oos(monkeypatch):
    settings = load_settings()
    args = ({}, market(), (), "US100", settings, 0.1)
    start, end = BOUNDARY - 300, BOUNDARY + 600
    captured = []
    original = engine.diagnose

    def remember(*args, **kwargs):
        out = original(*args, **kwargs)
        captured.append(out)
        return out

    monkeypatch.setattr(engine, "diagnose", remember)
    rows = list(features_for(*args, start, end, trace_structure=True))
    with_trace = captured.copy()
    captured.clear()
    original_rows = list(features_for(*args, start, end))
    assert with_trace == captured and with_trace
    stripped = [
        {k: v for k, v in row.items() if k != "_structure_trace"} for row in rows
    ]
    assert stripped == original_rows
    assert any(row.get("_structure_trace") for row in rows)
    assert rows == [
        row
        for _, a, b in partitions(start, end)
        for row in features_for(*args, a, b, trace_structure=True)
    ]
    assert rows == list(
        features_for(*args, start, end, share=False, trace_structure=True)
    )
    with pytest.raises(ValueError, match="OOS"):
        list(features_for(*args, start, 1767225601, trace_structure=True))


def test_nested_parquet_cache_and_join(tmp_path):
    args = ({}, market(), (), "US100", load_settings(), 0.1)
    feature = next(
        row
        for row in features_for(
            *args, BOUNDARY - 300, BOUNDARY + 600, trace_structure=True
        )
        if row.get("_structure_trace")
    )
    record = {**{k: feature[k] for k in KEYS}, **feature["_structure_trace"]}
    path = tmp_path / "structure_candidates.parquet"
    marker = tmp_path / "features.json"
    validate_trace(record)
    with pytest.raises(ValueError, match="Unregistered structure profile"):
        validate_trace({**record, "tp_trace": [{"misplaced": 1}]})
    with CheckedWriter(path, TRACE_SCHEMA) as writer:
        writer.append(record)
    (read,) = pq.read_table(path).to_pylist()
    assert pq.read_schema(path).metadata[b"schema_version"] == b"1"
    assert all(read[key] == feature[key] for key in KEYS)
    for name in ("sl_trace", "tp_trace"):
        values = record[name] if name == "tp_trace" else [record[name]]
        actual = read[name] if name == "tp_trace" else [read[name]]
        assert [
            {key: value for key, value in row.items() if value is not None}
            for row in actual
        ] == [
            {key: value for key, value in row.items() if value is not None}
            for row in values
        ]
    assert not cache_hit(marker, {}, (path,))
    mark(marker, {"trace": "1"}, (path,))
    assert cache_hit(marker, {"trace": "1"}, (path,))
    assert not cache_hit(marker, {"trace": "2"}, (path,))
    assert not cache_hit(marker, {"trace": "1"}, (path, tmp_path / "features.parquet"))
