from dataclasses import dataclass
from datetime import datetime, timedelta
from statistics import mean

from .model import Bar


@dataclass(frozen=True)
class Pivot:
    price: float
    index: int
    confirmed: datetime
    high: bool


@dataclass(frozen=True)
class Zone:
    low: float
    high: float
    strength: float


def pivots(bars: tuple[Bar, ...], radius: int, seconds: int) -> tuple[Pivot, ...]:
    result = []
    for index in range(radius, len(bars) - radius):
        center = bars[index]
        left = bars[index - radius : index]
        right = bars[index + 1 : index + radius + 1]
        confirmed = bars[index + radius].opened + timedelta(seconds=seconds)
        if all(center.high > bar.high for bar in left) and all(
            center.high >= bar.high for bar in right
        ):
            result.append(Pivot(center.high, index, confirmed, True))
        if all(center.low < bar.low for bar in left) and all(
            center.low <= bar.low for bar in right
        ):
            result.append(Pivot(center.low, index, confirmed, False))
    return tuple(result)


def progression(values: tuple[Pivot, ...], sign: int) -> float:
    matches = 0
    for high in (False, True):
        points = [pivot.price for pivot in values if pivot.high == high]
        matches += len(points) >= 2 and sign * (points[-1] - points[-2]) > 0
    return matches / 2


def zone_groups(tagged: list[tuple[str, Pivot]], tolerance: float):
    groups: list[list[tuple[str, Pivot]]] = []
    for item in sorted(tagged, key=lambda pair: pair[1].price):
        if not groups or item[1].price - groups[-1][0][1].price > tolerance:
            groups.append([])
        groups[-1].append(item)
    return groups


def zones(
    tagged: list[tuple[str, Pivot]],
    tolerance: float,
    at: datetime,
) -> tuple[Zone, ...]:
    groups = zone_groups(tagged, tolerance)
    result = []
    for group in groups:
        prices = [pivot.price for _, pivot in group]
        frame_bonus = max(
            {"M5": 0, "M15": 0.15, "H1": 0.30}[frame] for frame, _ in group
        )
        recent = max(pivot.confirmed for _, pivot in group)
        recency = 0.15 / (1 + (at - recent).total_seconds() / 3600)
        strength = min(1.0, 0.20 * len(group) + frame_bonus + recency)
        center = mean(prices)
        result.append(
            Zone(
                min(min(prices), center - tolerance / 4),
                max(max(prices), center + tolerance / 4),
                strength,
            )
        )
    return tuple(result)
