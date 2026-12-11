from datetime import UTC, datetime

import pytest

from research.ed_run_001.data import OOS, Minute
from research.ed_run_001.labels import exit_fill, label_rows, trade_stats


@pytest.mark.parametrize(
    ("bars", "reason", "price", "both", "gap"),
    [
        ([(100, 102, 99.5, 101)], "tp", 102, False, False),
        ([(100, 101, 98, 99)], "sl", 99, False, False),
        ([(100, 103, 98, 99)], "sl", 99, True, False),
        ([(98, 100, 97, 99)], "sl", 98, False, True),
        ([(103, 104, 101, 102)], "tp", 102, False, True),
        ([(100, 101, 99.5, 100.25)], "timeout", 100.25, False, False),
    ],
)
def test_exit_models(bars, reason, price, both, gap):
    fill = exit_fill(
        [Minute(i * 60, *values) for i, values in enumerate(bars)], 1, 0, 99, 102
    )
    assert (fill.exit_reason, fill.exit_price, fill.both_hit, fill.gap_exit) == (
        reason,
        price,
        both,
        gap,
    )
    assert fill.tp_first_price == (102 if both else None)


@pytest.mark.parametrize(
    ("side", "entry", "stop", "tp", "exit_price"),
    [
        ("BUY", 101, 90, 110, 100),
        ("SELL", 100, 112, 90, 101),
    ],
)
def test_spread_in_prices_is_charged_once(side, entry, stop, tp, exit_price):
    row = trade_stats(
        [Minute(0, 100, 100, 100, 100)], side, entry, 1, stop, tp, 0.25, 0.10
    )
    assert row["gross_pnl"] == -1
    assert row["net_pnl"] == pytest.approx(-1.45)
    assert row["exit_price"] == exit_price
    assert row["initial_risk"] == pytest.approx(abs(entry - stop) + 0.45)


def test_future_open_is_separate_and_gaps_bound_labels():
    at = int(datetime(2024, 1, 2, tzinfo=UTC).timestamp())
    feature = {
        "candidate_id": "US100:1",
        "symbol": "US100",
        "direction": "BUY",
        "decision_time": at,
        "population": "coverage_1",
        "scenario": "C1",
        "decision_bid": 100,
        "atr": 2,
        "spread": 1,
        "sl": 106,
        "tp": 110,
    }
    minutes = {
        at + i * 60: Minute(at + i * 60, 103, 103.5, 102, 103) for i in range(120)
    }
    results = list(label_rows(feature, minutes, 0, 0, at + 120 * 60))
    fixed = next(row for row in results if row["method"] == "fixed_atr")
    assert fixed["entry_price"] == 104 and fixed["entry_price_difference"] == 4
    structure = next(row for row in results if row["method"] == "structure")
    assert structure["invalid_reason"] == "structure_invalid_at_open"
    forward = results[0]
    assert forward["mae"] >= 0 and forward["mfe"] >= 0
    missing = dict(minutes)
    del missing[at + 60]
    assert all(
        row["invalid_reason"] == "missing_minute"
        for row in label_rows(feature, missing, 0, 0, OOS)
    )
    del missing[at]
    assert (
        next(label_rows(feature, missing, 0, 0, OOS))["invalid_reason"]
        == "missing_next_open"
    )
    assert (
        next(label_rows(feature, minutes, 0, 0, at + 60))["invalid_reason"]
        == "period_boundary"
    )
    with pytest.raises(ValueError, match="OOS"):
        list(label_rows(feature, minutes, 0, 0, OOS + 1))
