from dataclasses import replace
from datetime import UTC, datetime

import pytest

from entry_diagnostics_tool.config import load_settings
from entry_diagnostics_tool.engine import diagnose
from entry_diagnostics_tool.model import FRAMES, Bar, Quote, Snapshot
from research.ed_run_001.data import OOS, Minute
from research.ed_run_001.features import BarBook, feature_rows


def sample_minutes(end, count=24_100):
    return [
        Minute(
            end - (count - index) * 60,
            center,
            center + 0.2,
            center - 0.2,
            center + 0.01,
        )
        for index in range(count)
        for center in (100 + index * 0.001 + (index % 47) * 0.01,)
    ]


def test_features_equal_direct_engine_and_ignore_future():
    settings = load_settings()
    at = int(datetime(2023, 6, 1, tzinfo=UTC).timestamp())
    minutes = sample_minutes(at)
    future = [replace(minutes[-1], time=at, high=10_000)]
    book = BarBook(minutes, 72 * 3600)
    modified = BarBook([*minutes, *future], 72 * 3600)
    first = list(feature_rows(book, "US100", settings, 1, [0], 0.01, at, at + 1))
    changed = list(feature_rows(modified, "US100", settings, 1, [0], 0.01, at, at + 1))
    assert first == changed
    t = datetime.fromtimestamp(at, UTC)
    history = {
        frame: tuple(
            Bar(
                datetime.fromtimestamp(c.bar_open_time, UTC),
                c.open,
                c.high,
                c.low,
                c.close,
            )
            for c in book.candles[frame][-400:]
        )
        for frame in FRAMES
    }
    bid = minutes[-1].close
    result = diagnose(
        Snapshot("USTEC", "US100", "research", t, Quote(t, bid, bid), history, 0.01),
        settings,
    )
    assert len(first) == 2
    for row, direction in zip(first, (result.buy, result.sell), strict=True):
        time_points = next(
            e.points
            for part in direction.components
            for e in part.evidence
            if e.code == "time_window"
        )
        assert row["engine_score"] == direction.score
        assert row["m0_partial_score_raw"] == pytest.approx(
            sum(c.points for c in direction.components) - time_points
        )
        assert row["m0_partial_score_normalized"] == pytest.approx(
            row["m0_partial_score_raw"] / 96 * 100
        )
        assert row["F18"] is None


def test_h1_is_causal_and_gap_resets_warmup():
    settings = load_settings()
    at = int(datetime(2024, 6, 1, 0, 5, tzinfo=UTC).timestamp())
    book = BarBook(sample_minutes(at), 72 * 3600)
    recent = book.history(at, "H1", book.windows(1), 400)
    assert int(recent[-1].opened.timestamp()) + 3600 <= at
    start = at + 96 * 3600
    shifted = [*sample_minutes(at), *sample_minutes(start + 300, 5)]
    book = BarBook(shifted, 72 * 3600)
    rows = list(feature_rows(book, "US100", settings, 1, [0], 0.01, start, start + 301))
    assert rows[-1]["exclusion"] == "warmup_or_gap"
    with pytest.raises(ValueError, match="OOS"):
        list(feature_rows(book, "US100", settings, 1, [0], 0.01, OOS, OOS + 1))
