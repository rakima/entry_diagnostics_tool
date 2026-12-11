from dataclasses import replace

import pytest

from research.ed_run_001.data import Minute, aggregate, audit, normalize, read_minutes


def test_ohlc_coverage_and_close_times():
    values = [Minute(i * 60, i + 10, i + 12, i + 9, i + 11) for i in (0, 1, 3, 4, 5)]
    first, second = aggregate(values, 300)
    assert (first.bar_open_time, first.bar_close_time) == (0, 300)
    assert (first.open, first.high, first.low, first.close) == (10, 16, 9, 15)
    assert (first.actual_m1_count, first.coverage_ratio, first.max_internal_gap) == (
        4,
        0.8,
        1,
    )
    assert not first.is_complete
    assert second.bar_close_time == 600


def test_audit_and_unconfirmed_timestamp_rejection(tmp_path):
    path = tmp_path / "sample.csv"
    path.write_text(
        "timestamp,open,high,low,close,tick_volume,volume\n"
        "2025-01-01 00:00,10,11,9,10,2,0\n"
        "2025-01-01 00:02,10,11,9,10,2,0\n"
        "2025-01-01 00:02,10,11,9,10,2,0\n",
        encoding="utf-8",
    )
    row, coverage = audit(path, 4000)
    assert row["duplicates"] == row["gap_over_1m"] == 1
    assert coverage[0]["complete"] == 0
    with pytest.raises(ValueError, match="explicitly"):
        list(read_minutes(path, "unconfirmed", (), 2**31))
    with pytest.raises(ValueError, match="duplicate"):
        list(read_minutes(path, "utc", (), 2**31))


def test_explicit_server_period_and_ambiguous_fold():
    value = Minute(7500, 1, 2, 1, 2)
    assert normalize(value, "server_intervals", ((0, 2000, 7200),)) == replace(
        value, time=300
    )
    with pytest.raises(ValueError, match="ambiguous"):
        normalize(value, "server_intervals", ((0, 400, 7200), (400, 2000, 6600)))
