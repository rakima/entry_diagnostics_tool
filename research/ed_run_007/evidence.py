"""Price-path evidence for a fixed-horizon adverse excursion."""

from dataclasses import dataclass
from decimal import Decimal

import numpy as np

from research.ed_run_001.labels import tick_coordinate

HORIZON = 3600
OOS = 1767225600
TICK = 0.1


@dataclass(frozen=True)
class Evidence:
    reason: str
    observed_minutes: int = 0
    quote_time: int | None = None
    adverse: Decimal | None = None


def coordinates(prices):
    return np.fromiter(
        (tick_coordinate(float(p), TICK) for p in prices), dtype=np.int64
    )


def evaluate(times, highs, lows, at, entry, atr, spread, sell, *, bar=60):
    """Use contiguous or partial observed prices and return a one-way witness."""
    end = at + HORIZON
    if at >= OOS or end > OOS:
        raise ValueError("2026 final OOS is sealed")
    starts = np.searchsorted(times, at)
    stops = np.searchsorted(times, end - bar, side="right")
    n = stops - starts
    if entry is None:
        return Evidence("missing_next_open", n)
    if not np.isfinite(atr) or atr <= 0 or not np.isfinite(spread) or spread < 0:
        return Evidence("missing_causal_atr", n)
    if n == 0:
        return Evidence("missing_minute")
    values = highs[starts:stops] - entry if sell else entry - lows[starts:stops]
    peak = Decimal(int(values.max())) * Decimal("0.1") + Decimal(str(spread))
    full = bar == 60 and n == HORIZON // 60
    if peak < Decimal(str(atr)):
        return Evidence("nonhit" if full else "missing_minute", n, adverse=peak)
    hits = np.flatnonzero(values >= int(values.max()))
    # Retain a witness in the complete prefix whenever one exists.
    window = times[starts:stops]
    complete_prefix = window == at + np.arange(n) * bar
    threshold = (Decimal(str(atr)) - Decimal(str(spread))) / Decimal("0.1")
    ceiling = int(threshold.to_integral_value(rounding="ROUND_CEILING"))
    prefix_hits = np.flatnonzero(complete_prefix & (values >= ceiling))
    witness = prefix_hits[0] if len(prefix_hits) else hits[0]
    reason = (
        "m5"
        if bar == 300
        else ("full" if full else "prefix" if len(prefix_hits) else "suffix")
    )
    return Evidence(reason, n, int(window[witness]), peak)


def identification(y, p=None, reference=None):
    """Sharp bounds, using the same binary outcome for paired losses."""
    known = np.isfinite(y)
    if not len(y):
        return None, None
    if p is None:
        positives = int((y == 1).sum())
        return positives / len(y), (positives + int((~known).sum())) / len(y)
    loss0, loss1 = p**2, (1 - p) ** 2
    if reference is not None:
        loss0 -= reference**2
        loss1 -= (1 - reference) ** 2
    fixed = np.where(y[known] == 1, loss1[known], loss0[known]).sum()
    a, b = loss0[~known], loss1[~known]
    return (fixed + np.minimum(a, b).sum()) / len(y), (
        fixed + np.maximum(a, b).sum()
    ) / len(y)
