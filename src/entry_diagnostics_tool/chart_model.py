import itertools
from dataclasses import dataclass
from datetime import timedelta

from .model import FRAMES, Bar


@dataclass(frozen=True)
class FrameSeries:
    bars: tuple[Bar, ...]
    ema: tuple[tuple[float, ...], ...]


def gap_indices(bars: tuple[Bar, ...], frame: str) -> tuple[int, ...]:
    span = timedelta(seconds=FRAMES[frame])
    return tuple(
        index
        for index, (previous, current) in enumerate(itertools.pairwise(bars), start=1)
        if current.opened - previous.opened > span
    )


def reference_lines(direction, selected):
    if direction is None:
        return ()
    lines = []
    if direction.entry is not None:
        lines.append(
            (f"{direction.side} 入口 {direction.entry_side}", direction.entry, "entry")
        )
    for kind, level in selected.items():
        lines.extend(
            (
                (f"{kind} 構造 Bid", level.structure_price, "structure"),
                (f"{kind} 出口 {direction.exit_side}参考", level.exit_price, kind),
            )
        )
    return tuple(lines)


def plot_geometry(bars, ema):
    values = (*ema, tuple(bar.low for bar in bars), tuple(bar.high for bar in bars))
    return min(map(min, values)), max(map(max, values))
