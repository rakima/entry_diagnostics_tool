from dataclasses import dataclass
from math import isfinite

from .reference_display import numbered_levels
from .reference_levels import ReferenceLevel, ReferencePair


@dataclass(frozen=True)
class ComparisonRow:
    stop_name: str
    target_name: str
    stop: ReferenceLevel
    target: ReferenceLevel
    pair: ReferencePair
    stop_atr: float | None
    target_atr: float | None
    loss_atr: float | None
    reward_atr: float | None

    @property
    def identity(self):
        return self.pair.stop_id, self.pair.target_id

    def value(self, key):
        if key in ("loss", "reward", "rr", "break_even"):
            return getattr(self.pair.payoff, key)
        return getattr(self, key)


def comparison_rows(direction, atr):
    stops = {
        level.id: (name, level) for name, level in numbered_levels(direction, "SL")
    }
    targets = {
        level.id: (name, level) for name, level in numbered_levels(direction, "TP")
    }
    atr = atr if atr is not None and isfinite(atr) and atr > 0 else None
    rows = []
    rejected = 0
    for pair in direction.pairs:
        if (
            pair.payoff.reason is not None
            or pair.stop_id not in stops
            or pair.target_id not in targets
        ):
            rejected += 1
            continue
        sl, stop = stops[pair.stop_id]
        tp, target = targets[pair.target_id]
        ratios = (
            tuple(
                value / atr
                for value in (
                    stop.distance,
                    target.distance,
                    pair.payoff.loss,
                    pair.payoff.reward,
                )
            )
            if atr
            else (None,) * 4
        )
        rows.append(ComparisonRow(sl, tp, stop, target, pair, *ratios))
    return tuple(rows), rejected


def filter_sort(rows, limits, key, descending):
    selected = [
        row
        for row in rows
        if all(
            (value := row.value(field)) is not None
            and (value <= limit if maximum else value >= limit)
            for field, maximum, limit in limits
        )
    ]
    if key is None:
        return selected
    available = [row for row in selected if row.value(key) is not None]
    missing = [row for row in selected if row.value(key) is None]
    return (
        sorted(available, key=lambda row: row.value(key), reverse=descending) + missing
    )
