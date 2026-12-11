import pytest

from research.ed_run_001.data import Candle, Minute
from research.ed_run_001.features import BarBook
from research.ed_run_001.labels import label_rows
from research.ed_run_001.pilot02 import END, OBSERVED, START, agreement, eligible


def test_only_full_verified_or_exact_observed_gap_preserves_history():
    first, resume = OBSERVED[0]
    minutes = [
        Minute(at, 100, 101, 99, 100)
        for at in (first - 300, first - 60, resume, resume + 240)
    ]
    unknown = BarBook(minutes, 4320 * 60)
    partial = BarBook(minutes, 4320 * 60, verified_closures=((first + 60, resume),))
    verified = BarBook(minutes, 4320 * 60, verified_closures=((first, resume),))
    observed = BarBook(minutes, 4320 * 60, observed_gaps=OBSERVED)
    nearby = BarBook(minutes, 4320 * 60, observed_gaps=((first - 60, resume),))
    for book in (unknown, partial, nearby):
        assert book.gaps == {resume: "unknown_long_gap"}
        assert not book.history(resume + 300, "M5", book.windows(0.1), 2)
    for book, state in (
        (verified, "verified_closure"),
        (observed, "observed_market_gap"),
    ):
        assert book.gaps == {resume: state}
        assert len(book.history(resume + 300, "M5", book.windows(0.1), 2)) == 2
    earlier = [
        Minute(at - 730 * 86400, 100, 101, 99, 100) for at in (first - 60, resume)
    ]
    assert len(BarBook(earlier, 4320 * 60, observed_gaps=OBSERVED).segments) == 1


def test_direct_close_is_causal_and_comparison_identifies_unmatched_ohlc():
    candle = Candle(START, START + 300, 100, 102, 99, 101, 5, 4, 0.8, 1, False)
    direct = {"M5": (candle,), "M15": (), "H1": ()}
    book = BarBook([], 4320 * 60, direct_candles=direct)
    assert not book.history(START + 299, "M5", book.windows(0.8), 1)
    assert len(book.history(START + 300, "M5", book.windows(0.8), 1)) == 1
    actual = agreement(direct, direct, 0.1)
    assert any(
        row["outcome"] == "match" and row["m1_coverage"] == 0.8 for row in actual
    )
    wrong = Candle(START, START + 300, 100, 103, 99, 101, 5, 4, 0.8, 1, False)
    comparison = agreement(direct, {**direct, "M5": (wrong,)}, 0.1)
    assert any(row["outcome"] == "ohlc_mismatch" for row in comparison)


def feature(at):
    return {
        "candidate_id": f"US100:{at}",
        "symbol": "US100",
        "direction": "BUY",
        "decision_time": at,
        "population": "coverage_1.000",
        "scenario": "C2",
        "decision_bid": 100,
        "atr": 1,
        "spread": 0,
        "sl": 99,
        "tp": 101,
    }


@pytest.mark.parametrize(
    ("high", "low", "outcome"),
    [
        (102, 99.5, "tp"),
        (100.5, 98, "sl"),
        (102, 98, "sl"),
        (100.5, 99.5, None),
    ],
)
def test_d3_requires_continuity_through_decisive_exit(high, low, outcome):
    at = START
    minutes = {at: Minute(at, 100, high, low, 100)}
    # This later bar cannot determine an exit after a missing intervening minute.
    minutes[at + 120] = Minute(at + 120, 100, 111, 89, 100)
    strict = list(label_rows(feature(at), minutes, 0, 0, END))
    assert all(row["invalid_reason"] == "missing_minute" for row in strict)
    adaptive = list(label_rows(feature(at), minutes, 0, 0, END, until_exit=True))
    assert not any(row["label_valid"] for row in adaptive if row["method"] == "forward")
    trade = next(row for row in adaptive if row["method"] == "structure")
    assert trade.get("exit_reason") == outcome
    if outcome:
        assert trade["post_exit_missing"]
        assert trade["both_hit"] == (high >= 101 and low <= 99)
        assert trade["holding_minutes"] == 1
    else:
        assert trade["invalid_reason"] == "missing_before_exit"
    blocked = list(
        label_rows(
            feature(at),
            minutes,
            0,
            0,
            END,
            until_exit=True,
            blocked_gaps=((at + 60, at + 120),),
        )
    )
    assert blocked == strict


def test_complete_path_equals_d0_and_purge_uses_planned_end():
    fold = END - 31 * 86400
    at = fold - 60
    minutes = {
        at + i * 60: Minute(at + i * 60, 100, 102, 99.5, 100) for i in range(120)
    }
    baseline = list(label_rows(feature(at), minutes, 0, 0, END))
    assert baseline == list(
        label_rows(feature(at), minutes, 0, 0, END, until_exit=True)
    )
    assert all(not eligible(row) for row in baseline)
    assert any(row["label_valid"] and row.get("exit_time") == fold for row in baseline)
    assert not eligible({"decision_time": END - 60, "label_end": END + 60})
