from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from entry_diagnostics_tool.engine import diagnose
from entry_diagnostics_tool.model import FRAMES

WINTER = datetime(2026, 12, 10, 23, tzinfo=UTC)
SUMMER = datetime(2026, 7, 8, 22, tzinfo=UTC)


def reopened_snapshot(sample, at, closes, symbol="USTEC"):
    bars = {}
    for frame, rows in sample.bars.items():
        current_end = rows[-1].opened + timedelta(seconds=FRAMES[frame])
        shift = closes[frame] - current_end
        bars[frame] = tuple(replace(bar, opened=bar.opened + shift) for bar in rows)
    return replace(
        sample,
        symbol=symbol,
        broker_symbol="US100" if symbol == "USTEC" else "JP225",
        at=at,
        quote=replace(sample.quote, time=at),
        bars=bars,
        source="mt5",
        oanda_japan_daily_break=True,
    )


@pytest.mark.parametrize(
    ("day", "symbol", "close_jst"),
    [
        (WINTER, "USTEC", "2026-12-11 07:00"),
        (WINTER, "JP225", "2026-12-11 07:00"),
        (SUMMER, "USTEC", "2026-07-09 06:00"),
    ],
)
def test_post_break_diagnosis_uses_pre_break_h1(
    market, settings, day, symbol, close_jst
):
    sample = reopened_snapshot(
        market(),
        day + timedelta(minutes=42),
        {
            "M5": day + timedelta(minutes=40),
            "M15": day + timedelta(minutes=30),
            "H1": day - timedelta(hours=1),
        },
        symbol,
    )
    result = diagnose(sample, settings)
    warning = next(item for item in result.warnings if "休場前の確定足" in item)
    assert f"H1 {close_jst} JST" in warning
    assert result.status == "warning"
    assert result.buy.score is not None and result.sell.score is not None
    assert result.closed_at["H1"] == day - timedelta(hours=1)
    assert "M5 " not in warning and "M15 " not in warning

    unrecognized = diagnose(replace(sample, oanda_japan_daily_break=False), settings)
    assert unrecognized.status == "unavailable"
    assert "H1の最新確定足" in unrecognized.warnings[0]


def test_bridge_expires_after_first_expected_close_and_grace(market, settings):
    previous_end = WINTER - timedelta(hours=1)
    first = reopened_snapshot(
        market(), WINTER + timedelta(minutes=2), dict.fromkeys(FRAMES, previous_end)
    )
    warning = next(
        item for item in diagnose(first, settings).warnings if "休場前の確定足" in item
    )
    assert all(frame in warning for frame in FRAMES)

    new_end = WINTER + timedelta(hours=1)
    later = new_end + timedelta(seconds=settings.rules.bar_delay_seconds)
    closes = {"M5": new_end, "M15": new_end, "H1": previous_end}
    still_missing = diagnose(reopened_snapshot(market(), later, closes), settings)
    assert still_missing.status == "unavailable"
    assert "H1の最新確定足" in still_missing.warnings[0]
    recovered = diagnose(
        reopened_snapshot(market(), later, {**closes, "H1": new_end}), settings
    )
    assert recovered.buy.score is not None
    assert not any("休場前の確定足" in item for item in recovered.warnings)


@pytest.mark.parametrize("case", ["older_bar", "weekend", "reference", "before_reopen"])
def test_daily_break_does_not_hide_other_missing_bars(market, settings, case):
    restart = WINTER + timedelta(days=case == "weekend")
    last = restart - timedelta(hours=2 if case in {"older_bar", "before_reopen"} else 1)
    at = (
        restart + timedelta(seconds=30)
        if case == "before_reopen"
        else restart + timedelta(minutes=42)
    )
    sample = reopened_snapshot(
        market(),
        at,
        {
            "M5": restart
            if case == "before_reopen"
            else restart + timedelta(minutes=40),
            "M15": restart
            if case == "before_reopen"
            else restart + timedelta(minutes=30),
            "H1": last,
        },
    )
    result = diagnose(replace(sample, reference=case == "reference"), settings)
    assert result.status == "unavailable"
    assert "H1の最新確定足" in result.warnings[0]
