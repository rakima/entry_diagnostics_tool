from dataclasses import replace
from datetime import timedelta

import pytest

from entry_diagnostics_tool.engine import diagnose, grade
from entry_diagnostics_tool.market_structure import Pivot, Zone, pivots
from entry_diagnostics_tool.scoring import reward
from entry_diagnostics_tool.trade_levels import stop_candidate, target_candidates


def finding(side, code):
    return next(
        item
        for group in side.components
        for item in group.evidence
        if item.code == code
    )


@pytest.mark.parametrize(
    ("sign", "favored", "opposed"), [(1, "buy", "sell"), (-1, "sell", "buy")]
)
def test_pullback_and_countertrend(market, settings, sign, favored, opposed):
    sample = market(sign, phase=0)
    last = sample.bars["M5"][-1]
    previous = sample.bars["M5"][-2]
    rebound = previous.high + 0.05 if sign == 1 else previous.low - 0.05
    bar = replace(
        last,
        close=rebound,
        open=previous.close,
        high=max(last.high, rebound, previous.close),
        low=min(last.low, rebound, previous.close),
    )
    sample = replace(
        sample,
        quote=replace(sample.quote, bid=rebound - 0.05, ask=rebound + 0.05),
        bars={**sample.bars, "M5": (*sample.bars["M5"][:-1], bar)},
    )
    result = diagnose(sample, settings)
    aligned, counter = getattr(result, favored), getattr(result, opposed)
    assert aligned.score is not None
    assert aligned.score == round(
        sum(component.points for component in aligned.components)
    )
    assert aligned.score > (counter.score if counter.score is not None else -1)
    assert finding(aligned, "closed_reversal").points > 0
    assert finding(aligned, "retracement").points > 0
    assert finding(counter, "closed_reversal").points == 0
    assert finding(counter, "trend_H1").points == 0
    assert "M5の順方向トレンドが未確認" in counter.warnings
    assert aligned.stop is not None
    assert aligned.targets
    primary = aligned.targets[0]
    assert primary.break_even == pytest.approx(1 / (1 + primary.rr))


def test_high_rr_cannot_use_unreasonably_close_stop(settings, market):
    now = market().at
    stop, risk, explanation = stop_candidate(
        1,
        100,
        0.05,
        0,
        0.01,
        1,
        (Pivot(99.94, 0, now, False),),
        (),
        settings.rules,
    )
    assert stop is None and risk is None
    assert "0.31 ATR" in explanation


@pytest.mark.parametrize("sign", [1, -1])
def test_strong_obstacle_penalizes_far_target_even_with_high_rr(settings, sign):
    near = Zone(100.7, 100.8, 0.9) if sign == 1 else Zone(99.2, 99.3, 0.9)
    far = Zone(103.3, 103.5, 0.4) if sign == 1 else Zone(96.5, 96.7, 0.4)
    primary, alternative = target_candidates(
        sign,
        100,
        0.05,
        0,
        0.01,
        1,
        0.80,
        (near, far),
        settings.rules,
    )
    assert not primary.obstacles
    assert alternative.obstacles and alternative.rr > 3
    penalized = reward((alternative,), 100, 1, settings.rules)
    assert penalized.points == pytest.approx(
        settings.rules.weights[3] * settings.rules.obstructed_cap
    )
    assert any(item.code == "strong_obstacle_cap" for item in penalized.evidence)
    assert (
        penalized.points
        < reward(
            (replace(alternative, obstacles=(), obstacle_strength=0),),
            100,
            1,
            settings.rules,
        ).points
    )


def test_range_and_volatility_shock(market, settings):
    oscillating = diagnose(market(0), settings)
    assert finding(oscillating.buy, "trend_H1").points == 0
    assert finding(oscillating.sell, "trend_H1").points == 0
    shocked = diagnose(market(shock=True), settings)
    assert finding(shocked.buy, "shock_and_range").points == 0
    assert finding(shocked.buy, "atr_regime").points == 0
    assert "直近の確定足で急変を検出" in shocked.warnings


@pytest.mark.parametrize(
    "failure", ["insufficient", "spread", "stale", "duplicate", "price_basis"]
)
def test_invalid_market_returns_reasons_without_scores(market, settings, failure):
    snapshot = market()
    m5 = snapshot.bars["M5"]
    if failure == "insufficient":
        snapshot = replace(snapshot, bars={"M5": m5[:-1]})
        reason = "確定足不足"
    elif failure == "spread":
        snapshot = replace(
            snapshot, quote=replace(snapshot.quote, ask=snapshot.quote.ask + 40)
        )
        reason = "スプレッド"
    elif failure == "stale":
        snapshot = replace(
            snapshot,
            quote=replace(snapshot.quote, time=snapshot.at - timedelta(minutes=5)),
        )
        reason = "気配値が古い"
    elif failure == "duplicate":
        snapshot = replace(snapshot, bars={**snapshot.bars, "M5": (*m5[:-1], m5[-2])})
        reason = "重複足"
    else:
        snapshot = replace(snapshot, price_basis="last")
        reason = "価格基準"
    result = diagnose(snapshot, settings)
    assert result.status == "unavailable"
    assert result.buy.score is result.sell.score is None
    assert reason in result.warnings[0]


def test_future_bars_and_forming_bars_do_not_change_result(market, settings):
    sample = market()
    data = {}
    for frame, values in sample.bars.items():
        span = values[-1].opened - values[-2].opened
        forming = replace(values[-1], opened=values[-1].opened + span, high=1e8)
        future = replace(forming, opened=forming.opened + 2 * span, low=-1e8)
        data[frame] = (*values, forming, future)
    result = diagnose(sample, settings)
    assert result == diagnose(replace(sample, bars=data), settings)
    assert "経済イベント未確認" in result.warnings


def test_pivot_becomes_available_only_after_right_bar_close(market):
    rows = market().bars["M5"]
    candidate = next(pivot for pivot in pivots(rows, 2, 300) if pivot.index > 15)
    cutoff = candidate.index + 2
    assert not any(
        pivot.index == candidate.index for pivot in pivots(rows[:cutoff], 2, 300)
    )
    found = next(
        pivot
        for pivot in pivots(rows[: cutoff + 1], 2, 300)
        if pivot.index == candidate.index
    )
    assert found.confirmed == rows[cutoff].opened + timedelta(minutes=5)


def test_score_bins():
    assert [grade(i) for i in (39, 40, 50, 55, 65, 75)] == [
        "根拠が弱い",
        "見送り優勢",
        "境界領域",
        "条件付き候補",
        "比較的良好",
        "強い条件一致",
    ]


def test_missing_valid_stop_still_scores_without_stop_or_rr(market, settings):
    strict = replace(
        settings, rules=replace(settings.rules, stop_min_atr=100, stop_max_atr=101)
    )
    result = diagnose(market(), strict)
    for side in (result.buy, result.sell):
        assert side.status == "warning"
        assert side.score == round(sum(item.points for item in side.components))
        assert side.stop is None and not side.targets
        assert side.components[2].points == side.components[3].points == 0
        assert any("有効なSLなし" in warning for warning in side.warnings)


def test_gaps_are_grouped_across_timeframes(market, settings):
    sample = market()
    bars = {
        frame: (replace(rows[0], opened=rows[0].opened - timedelta(days=1)), *rows[1:])
        for frame, rows in sample.bars.items()
    }
    result = diagnose(replace(sample, bars=bars), settings)
    (gap,) = [warning for warning in result.warnings if "足間隔" in warning]
    assert all(frame in gap for frame in ("M5", "M15", "H1"))


def test_mt5_quote_clock_tolerance_does_not_advance_bar_cutoff(market, settings):
    sample = market()
    m5 = sample.bars["M5"]
    close_at = m5[-1].opened + timedelta(minutes=5)
    sample = replace(
        sample,
        source="mt5",
        at=close_at - timedelta(milliseconds=100),
        quote=replace(sample.quote, time=close_at + timedelta(milliseconds=100)),
        bars={
            frame: (
                replace(
                    rows[0], opened=rows[0].opened - (rows[1].opened - rows[0].opened)
                ),
                *rows,
            )
            for frame, rows in sample.bars.items()
        },
    )
    result = diagnose(sample, settings)
    assert result.buy.score is not None
    assert result.closed_at["M5"] == m5[-1].opened
    assert diagnose(replace(sample, source="csv"), settings).buy.score is None
