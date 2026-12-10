import math

from .config import Rules
from .market_structure import Pivot, Zone
from .model import Target


def round_price(price: float, tick: float, upward: bool) -> float:
    units = price / tick
    rounded = math.ceil(units - 1e-9) if upward else math.floor(units + 1e-9)
    return rounded * tick


def stop_candidate(
    sign: int,
    entry: float,
    spread: float,
    cost: float,
    tick: float,
    atr: float,
    pivots: tuple[Pivot, ...],
    zones: tuple[Zone, ...],
    rules: Rules,
) -> tuple[float | None, float | None, str]:
    chart_entry = entry - spread if sign == 1 else entry
    structural = [pivot.price for pivot in pivots if pivot.high == (sign == -1)]
    if not structural:
        return None, None, "有効な確定スイングなし"
    anchor = structural[-1]
    for zone in zones:
        if zone.low <= anchor <= zone.high:
            anchor = zone.low if sign == 1 else zone.high
            break
    if sign * (chart_entry - anchor) <= 0:
        return None, None, "現在価格が直近のSL支持・抵抗構造を突破"
    trigger = anchor - sign * atr * rules.stop_buffer_atr
    if sign == -1:
        trigger += spread
    stop = round_price(trigger, tick, upward=sign == -1)
    risk = sign * (entry - stop) + cost
    risk_atr = risk / atr
    if (
        stop <= 0
        or sign * (entry - stop) <= 0
        or not rules.stop_min_atr <= risk_atr <= rules.stop_max_atr
    ):
        return None, None, f"構造SLの損失幅 {risk_atr:.2f} ATR"
    return stop, risk, f"構造SLの損失幅 {risk_atr:.2f} ATR"


def target_candidates(
    sign: int,
    entry: float,
    spread: float,
    cost: float,
    tick: float,
    atr: float,
    risk: float,
    zones: tuple[Zone, ...],
    rules: Rules,
) -> tuple[Target, ...]:
    exit_shift = spread if sign == -1 else 0.0
    options = []
    for zone in zones:
        edge = zone.low if sign == 1 else zone.high
        price = round_price(
            edge + exit_shift - sign * atr * rules.target_buffer_atr,
            tick,
            upward=sign == -1,
        )
        distance = sign * (price - entry)
        if (
            price <= 0
            or not 0 < distance <= rules.target_max_atr * atr
            or distance <= cost
        ):
            continue
        path = []
        for other in zones:
            if other is zone:
                continue
            near = other.low + exit_shift if sign == 1 else other.high + exit_shift
            far = other.high + exit_shift if sign == 1 else other.low + exit_shift
            if sign * (far - entry) >= 0 and sign * (price - near) >= 0:
                path.append((near, other.strength))
        path.sort(key=lambda pair: sign * (pair[0] - entry))
        rr = (distance - cost) / risk
        target = Target(
            price,
            rr,
            1 / (1 + rr),
            tuple(level for level, _ in path),
            max((strength for _, strength in path), default=0.0),
        )
        options.append(target)
    options.sort(
        key=lambda target: (
            target.obstacle_strength >= rules.strong_obstacle,
            sign * (target.price - entry),
        )
    )
    unique = {}
    for target in options:
        unique.setdefault(target.price, target)
    return tuple(unique.values())[: rules.target_count]
