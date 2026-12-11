import json
from bisect import bisect_left, bisect_right
from dataclasses import asdict
from datetime import UTC, datetime
from itertools import pairwise

import pyarrow as pa

from entry_diagnostics_tool import engine
from entry_diagnostics_tool.indicators import calculate
from entry_diagnostics_tool.market_structure import pivots, progression, zones
from entry_diagnostics_tool.model import Bar, Quote, Snapshot

from .data import MINUTE, OOS, PERIODS, aggregate
from .structure_trace import describe_structure

FEATURE_IDS = tuple(f"F{index:02d}" for index in range(1, 24))
FEATURE_SCHEMA = pa.schema(
    [
        ("candidate_id", pa.string()),
        ("symbol", pa.string()),
        ("direction", pa.string()),
        ("decision_time", pa.int64()),
        ("population", pa.string()),
        ("scenario", pa.string()),
        ("exclusion", pa.string()),
        ("decision_bid", pa.float64()),
        ("spread", pa.float64()),
        ("atr", pa.float64()),
        ("sl", pa.float64()),
        ("tp", pa.float64()),
        ("candidate_reason", pa.string()),
        ("sl_rejected_atr_reported", pa.float64()),
        ("m0_partial_score_raw", pa.float64()),
        ("m0_partial_score_normalized", pa.float64()),
        ("engine_score", pa.int16()),
        ("m0_component_scores", pa.string()),
        ("m0_evidence", pa.string()),
        *((key, pa.float64()) for key in FEATURE_IDS),
    ]
)


def utc(epoch):
    return datetime.fromtimestamp(epoch, UTC)


def stable_id(symbol, at):
    return f"{symbol}:{at}"


class BarBook:
    def __init__(
        self,
        minutes,
        long_gap,
        *,
        verified_closures=(),
        observed_gaps=(),
        direct_candles=None,
    ):
        self.minutes = {minute.time: minute for minute in minutes}
        self.gaps = {}
        for left, right in pairwise(minutes):
            if right.time - left.time < long_gap:
                continue
            first = left.time + MINUTE
            if any(
                start <= first < right.time <= end for start, end in verified_closures
            ):
                self.gaps[right.time] = "verified_closure"
            elif (first, right.time) in observed_gaps:
                self.gaps[right.time] = "observed_market_gap"
            else:
                self.gaps[right.time] = "unknown_long_gap"
        self.segments = [
            end for end, status in self.gaps.items() if status == "unknown_long_gap"
        ]
        self.candles = (
            direct_candles
            if direct_candles is not None
            else {
                frame: tuple(aggregate(minutes, duration))
                for frame, duration in PERIODS.items()
            }
        )

    def windows(self, coverage):
        return {
            frame: (tuple(c.bar_close_time for c in candles), candles)
            for frame, rows in self.candles.items()
            if (candles := tuple(row for row in rows if row.coverage_ratio >= coverage))
        }

    def history(self, at, frame, windows, warmup):
        ends, rows = windows.get(frame, ((), ()))
        end = bisect_right(ends, at)
        segment = bisect_left(self.segments, at)
        lower = self.segments[segment - 1] if segment else 0
        selected = rows[max(0, end - warmup) : end]
        if len(selected) < warmup or selected[0].bar_open_time < lower:
            return ()
        return tuple(
            Bar(utc(c.bar_open_time), c.open, c.high, c.low, c.close) for c in selected
        )


def reversal(sign, last, previous):
    return sign * (last.close - last.open) > 0 and (
        last.close > previous.high if sign > 0 else last.close < previous.low
    )


def pullback_values(sign, bars, points, bands, averages, atr):
    ends = [point for point in points if point.high == (sign > 0)]
    end = ends[-1] if ends else None
    starts = [
        point
        for point in points
        if end and point.high != end.high and point.index < end.index
    ]
    latest = bars[-1]
    touch = latest.low if sign > 0 else latest.high
    retracement = None
    if starts:
        wave = sign * (end.price - starts[-1].price)
        if wave > 0:
            rest = bars[end.index + 1 :]
            touch = min(b.low for b in rest) if sign > 0 else max(b.high for b in rest)
            retracement = sign * (end.price - touch) / wave
    aligned = [
        band
        for band in bands
        if (band.high <= latest.close if sign > 0 else band.low >= latest.close)
    ]
    distances = [abs(touch - level) for level in averages[:2]]
    distances.extend(max(band.low - touch, touch - band.high, 0) for band in aligned)
    return retracement, min(distances) / atr


def raw_features(book, at, bars, indicators, structures, active_zones, rules, sign):
    info = indicators["M5"]
    m5 = bars["M5"]
    lookback = m5[-rules.structure_bars :]
    price = m5[-1].close
    atr = info.atr
    fast, medium, slow = info.averages
    ordered = 1 if fast > medium > slow else -1 if fast < medium < slow else 0
    retracement, distance = pullback_values(
        sign, lookback, structures["M5"], active_zones, info.averages, atr
    )
    latest_reversal = next(
        (
            last
            for previous, last in reversed(tuple(pairwise(lookback)))
            if reversal(sign, last, previous)
        ),
        None,
    )
    move = sign * (price - latest_reversal.close) / atr if latest_reversal else None
    momentum = {}
    for length in (1, 3, 5):
        window = [
            book.minutes.get(at - offset * MINUTE) for offset in range(1, length + 1)
        ]
        momentum[f"{length}m"] = (
            sign * (price - window[-1].open) / atr if all(window) else None
        )
    points = structures["M5"]
    high = next((point.price for point in reversed(points) if point.high), None)
    low = next((point.price for point in reversed(points) if not point.high), None)
    reference = high if sign > 0 else low
    slopes = {
        name: sign * value.slope / value.atr if value.atr > 0 else None
        for name, value in indicators.items()
    }
    return {
        "F01": ordered * sign,
        "F02": slopes["M5"],
        "F03": slopes["M15"],
        "F04": slopes["H1"],
        "F05": progression(points, sign),
        "F06": retracement,
        "F07": distance,
        "F08": int(reversal(sign, m5[-1], m5[-2])),
        "F09": max(0, move) if move is not None else None,
        "F14": info.rsi,
        "F15": info.atr_ratio if info.atr_ratio != float("inf") else None,
        "F16": info.shock if info.shock != float("inf") else None,
        "F18": None,
        "F19": sign * (price - fast) / atr,
        "F20": sign * (price - medium) / atr,
        "F21": sign * (price - reference) if reference is not None else None,
        "F22": momentum["5m"],
        "F23": max(0, -move) if move is not None else None,
        **{f"F22_{name}": value for name, value in momentum.items()},
        "F21_high": price - high if high is not None else None,
        "F21_low": price - low if low is not None else None,
    }


FEATURE_SCHEMA = FEATURE_SCHEMA.append(pa.field("f12_before_cost", pa.float64()))
for _extra in ("F22_1m", "F22_3m", "F22_5m", "F21_high", "F21_low"):
    FEATURE_SCHEMA = FEATURE_SCHEMA.append(pa.field(_extra, pa.float64()))


def score_fields(direction, rules, atr, spread):
    evidence = [asdict(item) for part in direction.components for item in part.evidence]
    components = {part.name: part.points for part in direction.components}
    time_window = next(item for item in evidence if item["code"] == "time_window")
    components["市場環境"] -= time_window["points"]
    time_window.update(points=None, observed="unassessed")
    total = sum(components.values())
    maximum = 100 - rules.weights[4] / 5
    target = direction.targets[0] if direction.targets else None
    sign = 1 if direction.side == "BUY" else -1
    stop = direction.stop
    risk = sign * (direction.entry - stop) if stop is not None else None
    distance = sign * (target.price - direction.entry) if target else None
    stop_reason = next(
        item["observed"] for item in evidence if item["code"] == "structural_stop"
    )
    reported = None
    if stop is None and stop_reason.startswith("構造SLの損失幅 "):
        reported = float(stop_reason.split()[-2])
    reason = (
        stop_reason if stop is None else ("no_valid_target" if target is None else None)
    )
    return {
        "engine_score": direction.score,
        "m0_partial_score_raw": total,
        "m0_partial_score_normalized": total / maximum * 100,
        "m0_component_scores": json.dumps(
            components, ensure_ascii=False, sort_keys=True
        ),
        "m0_evidence": json.dumps(evidence, ensure_ascii=False, sort_keys=True),
        "candidate_reason": reason,
        "sl_rejected_atr_reported": reported,
        "sl": stop,
        "tp": target.price if target else None,
        "F10": risk / atr if risk is not None else None,
        "F11": distance / atr if distance is not None else None,
        "F12": target.rr if target else None,
        "f12_before_cost": (
            (distance + spread) / (risk - spread) if target and risk > spread else None
        ),
        "F13": target.obstacle_strength if target else None,
        "F17": spread / atr,
    }


def feature_rows(
    book,
    symbol,
    settings,
    coverage,
    spreads,
    tick_size,
    start,
    end,
    *,
    candidate_times=None,
    production_clock=False,
    trace_structure=False,
):
    if not 0 < coverage <= 1 or end > OOS:
        raise ValueError("Invalid coverage or final OOS access")
    rules = settings.rules
    production_symbol = "USTEC" if symbol == "US100" else symbol
    broker = settings.symbols[production_symbol].broker_symbol
    windows = book.windows(coverage)
    population = f"coverage_{coverage:.3f}"
    for candle in book.candles["M5"]:
        at = candle.bar_close_time
        if not start <= at < end:
            continue
        if candidate_times is not None and at not in candidate_times:
            continue
        history = {
            frame: book.history(at, frame, windows, rules.warmup) for frame in PERIODS
        }
        viable = candle.coverage_ratio >= coverage and all(history.values())
        base = {
            "candidate_id": stable_id(symbol, at),
            "symbol": symbol,
            "decision_time": at,
            "population": population,
            "decision_bid": candle.close,
        }
        if not viable:
            reason = (
                "m5_coverage" if candle.coverage_ratio < coverage else "warmup_or_gap"
            )
            for scenario in range(len(spreads)):
                for side in ("BUY", "SELL"):
                    yield {
                        **base,
                        "direction": side,
                        "scenario": f"C{scenario}",
                        "exclusion": reason,
                    }
            continue
        indicators = {frame: calculate(rows, rules) for frame, rows in history.items()}
        atr = indicators["M5"].atr
        if atr <= 0:
            for scenario in range(len(spreads)):
                for side in ("BUY", "SELL"):
                    yield {
                        **base,
                        "direction": side,
                        "scenario": f"C{scenario}",
                        "exclusion": "invalid_atr",
                    }
            continue
        point_sets = {
            frame: pivots(
                rows[-rules.structure_bars :], rules.pivot_radius, PERIODS[frame]
            )
            for frame, rows in history.items()
        }
        active_zones = zones(
            [
                (frame, point)
                for frame, points in point_sets.items()
                for point in points
            ],
            rules.zone_atr * atr,
            utc(at),
        )
        raw = {
            side: raw_features(
                book, at, history, indicators, point_sets, active_zones, rules, sign
            )
            for side, sign in (("BUY", 1), ("SELL", -1))
        }
        for scenario, multiple in enumerate(spreads):
            spread = atr * multiple
            snapshot = Snapshot(
                production_symbol,
                broker,
                "mt5" if production_clock else "research",
                utc(at),
                Quote(utc(at), candle.close, candle.close + spread),
                history,
                tick_size,
                oanda_japan_daily_break=production_clock,
            )
            result = engine.diagnose(snapshot, settings)
            for direction in (result.buy, result.sell):
                common = {
                    **base,
                    **raw[direction.side],
                    "direction": direction.side,
                    "scenario": f"C{scenario}",
                    "spread": spread,
                    "atr": atr,
                }
                if direction.score is None:
                    yield {
                        **common,
                        "F17": multiple,
                        "exclusion": " / ".join(direction.warnings),
                    }
                else:
                    if trace_structure:
                        common["_structure_trace"] = describe_structure(
                            direction,
                            snapshot,
                            settings.symbols[production_symbol],
                            atr,
                            point_sets["M5"],
                            active_zones,
                            rules,
                        )
                    yield {**common, **score_fields(direction, rules, atr, spread)}
