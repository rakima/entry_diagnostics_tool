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


def place_labels(labels, top, bottom, spacing):
    """Return (index, true y, label y), keeping lower priority numbers first."""
    capacity = max(0, int((bottom - top) // spacing) + 1) if bottom >= top else 0
    winners = sorted(enumerate(labels), key=lambda item: (item[1][1], item[0]))[
        :capacity
    ]
    ordered = sorted(winners, key=lambda item: (item[1][0], item[1][1], item[0]))
    placed = []
    for index, (y, _) in ordered:
        position = max(top, min(bottom, y), placed[-1][2] + spacing if placed else top)
        placed.append((index, y, position))
    next_position = bottom + spacing
    for offset in range(len(placed) - 1, -1, -1):
        index, y, position = placed[offset]
        next_position = min(position, next_position - spacing)
        placed[offset] = (index, y, next_position)
    return tuple(placed)
