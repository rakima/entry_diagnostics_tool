from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from math import isfinite

from .market_structure import Zone
from .model import Side


@dataclass(frozen=True)
class Payoff:
    loss: float | None
    reward: float | None
    rr: float | None
    break_even: float | None
    reason: str | None


def directed_distances(side: Side, entry: Decimal, stop: Decimal, target: Decimal):
    sign = 1 if side == "BUY" else -1
    return sign * (entry - stop), sign * (target - entry)


def payoff(
    side: Side,
    entry: float | Decimal,
    stop: float | Decimal,
    target: float | Decimal,
    cost: float | Decimal,
) -> Payoff:
    if (
        side not in ("BUY", "SELL")
        or not all(isfinite(value) and value > 0 for value in (entry, stop, target))
        or not isfinite(cost)
        or cost < 0
    ):
        return Payoff(None, None, None, None, "invalid_input")
    e, sl, tp, c = (Decimal(str(value)) for value in (entry, stop, target, cost))
    raw_loss, raw_reward = directed_distances(side, e, sl, tp)
    if raw_loss <= 0 or raw_reward <= 0:
        return Payoff(None, None, None, None, "invalid_price_order")
    loss, reward = raw_loss + c, raw_reward - c
    if not all(isfinite(float(value)) for value in (loss, reward)):
        return Payoff(None, None, None, None, "nonfinite_payoff")
    if reward <= 0:
        return Payoff(float(loss), float(reward), None, None, "nonpositive_reward")
    rr = float(reward / loss)
    if not isfinite(rr):
        return Payoff(float(loss), float(reward), None, None, "nonfinite_payoff")
    return Payoff(float(loss), float(reward), rr, float(loss / (loss + reward)), None)


@dataclass(frozen=True)
class ReferenceLevel:
    id: str
    structure_price: float
    buffered_price: float
    unrounded_exit: float
    exit_price: float
    buffer: float
    distance: float
    origin: str
    reason: str | None


@dataclass(frozen=True)
class ReferencePair:
    stop_id: str
    target_id: str
    payoff: Payoff


@dataclass(frozen=True)
class DirectionReference:
    side: Side
    entry_side: str
    exit_side: str
    entry: float | None
    assumed_exit_spread: float | None
    stops: tuple[ReferenceLevel, ...]
    targets: tuple[ReferenceLevel, ...]
    pairs: tuple[ReferencePair, ...]
    reasons: tuple[str, ...]


def reference_level(
    side: Side,
    kind: str,
    index: int,
    price: float,
    origin: str,
    entry: float,
    bid: float,
    ask: float,
    tick: float,
    atr: float,
    buffer_atr: float,
) -> ReferenceLevel:
    base, entry_decimal, bid_decimal, ask_decimal, step, volatility, factor = (
        Decimal(str(value)) for value in (price, entry, bid, ask, tick, atr, buffer_atr)
    )
    direction = 1 if side == "BUY" else -1
    buffer = volatility * factor
    buffered = base - direction * buffer
    converted = buffered + (ask_decimal - bid_decimal if side == "SELL" else 0)
    rounding = ROUND_FLOOR if side == "BUY" else ROUND_CEILING
    rounded = (converted / step).to_integral_value(rounding=rounding) * step
    distance = direction * (rounded - entry_decimal) * (-1 if kind == "SL" else 1)
    structure_distance = direction * (base - bid_decimal) * (-1 if kind == "SL" else 1)
    values = tuple(
        float(value) for value in (base, buffered, converted, rounded, buffer, distance)
    )
    if not all(map(isfinite, values)):
        raise ValueError("reference calculation exceeded finite price range")
    if structure_distance <= 0:
        reason = "structure_on_wrong_side"
    elif rounded <= 0 or distance <= 0:
        reason = "invalid_exit_position"
    else:
        reason = None
    return ReferenceLevel(f"{kind}-{index}", *values, origin, reason)


def direction_reference(
    side: Side, quote, tick, atr, pivots, zones: tuple[Zone, ...], settings, reasons
):
    buy = side == "BUY"
    entry = (quote.ask if buy else quote.bid) if quote else None
    entry_side, exit_side = ("Ask", "Bid") if buy else ("Bid", "Ask")
    if reasons:
        return DirectionReference(
            side, entry_side, exit_side, entry, None, (), (), (), reasons
        )
    stops, targets = [], []
    try:
        for index, pivot in enumerate(pivots):
            if pivot.high == buy:
                continue
            band = next(
                (zone for zone in zones if zone.low <= pivot.price <= zone.high), None
            )
            base = (band.low if buy else band.high) if band else pivot.price
            origin = f"M5:{pivot.confirmed.isoformat()}" + (
                f":zone-{zones.index(band)}" if band else ""
            )
            stops.append(
                reference_level(
                    side,
                    "SL",
                    index,
                    base,
                    origin,
                    entry,
                    quote.bid,
                    quote.ask,
                    tick,
                    atr,
                    settings.stop_buffer_atr,
                )
            )
        for index, band in enumerate(zones):
            base = band.low if buy else band.high
            targets.append(
                reference_level(
                    side,
                    "TP",
                    index,
                    base,
                    f"zone-{index}",
                    entry,
                    quote.bid,
                    quote.ask,
                    tick,
                    atr,
                    settings.target_buffer_atr,
                )
            )
    except (ArithmeticError, ValueError):
        return DirectionReference(
            side,
            entry_side,
            exit_side,
            entry,
            None,
            (),
            (),
            (),
            ("invalid_reference_arithmetic",),
        )
    stops.sort(key=lambda level: (level.reason is not None, abs(level.distance)))
    targets.sort(key=lambda level: (level.reason is not None, abs(level.distance)))
    valid_stops = [level for level in stops if level.reason is None]
    valid_targets = [level for level in targets if level.reason is None]
    pairs = tuple(
        ReferencePair(
            stop.id,
            target.id,
            payoff(
                side, entry, stop.exit_price, target.exit_price, settings.extra_cost
            ),
        )
        for stop in valid_stops
        for target in valid_targets
    )
    unavailable = tuple(
        code
        for levels, code in (
            (valid_stops, "no_valid_stop"),
            (valid_targets, "no_valid_target"),
        )
        if not levels
    )
    return DirectionReference(
        side,
        entry_side,
        exit_side,
        entry,
        None if buy else quote.ask - quote.bid,
        tuple(stops),
        tuple(targets),
        pairs,
        unavailable,
    )
