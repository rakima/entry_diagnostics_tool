from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import pairwise
from zoneinfo import ZoneInfo

from .config import number
from .model import FRAMES, MT5_QUOTE_CLOCK_TOLERANCE, Bar, Snapshot


@dataclass(frozen=True)
class FrameInput:
    bars: tuple[Bar, ...]
    closed_at: datetime | None
    gaps: int
    carried: bool
    reason: str | None


def is_utc(value):
    return value.utcoffset() == timedelta(0)


def quote_reason(snapshot: Snapshot, broker_symbol: str, max_age: int):
    quote = snapshot.quote
    if snapshot.broker_symbol != broker_symbol:
        return "symbol_mismatch"
    if not is_utc(snapshot.at) or not is_utc(quote.time):
        return "non_utc_time"
    if not all(number(value) and value > 0 for value in (quote.bid, quote.ask)):
        return "invalid_quote"
    if quote.ask < quote.bid:
        return "crossed_quote"
    age = snapshot.at - quote.time
    tolerance = MT5_QUOTE_CLOCK_TOLERANCE if snapshot.source == "mt5" else timedelta()
    if age < -tolerance:
        return "future_quote"
    if age > timedelta(seconds=max_age):
        return "stale_quote"
    return None


def daily_break(snapshot: Snapshot, at: datetime):
    if (
        snapshot.source != "mt5"
        or not snapshot.oanda_japan_daily_break
        or snapshot.reference
        or snapshot.broker_symbol not in {"US100", "USTEC", "JP225"}
    ):
        return None
    eastern = at.astimezone(ZoneInfo("America/New_York"))
    if eastern.weekday() >= 4:
        return None
    close = eastern.replace(hour=16, minute=59, second=0, microsecond=0)
    reopen = eastern.replace(hour=18, minute=1, second=0, microsecond=0)
    if eastern < reopen or snapshot.quote.time < reopen:
        return None
    return close, reopen


def next_bar_end(at: datetime, span: timedelta):
    hour = at.replace(minute=0, second=0, microsecond=0)
    return hour + ((at - hour) // span + 1) * span


def frame_input(
    snapshot: Snapshot, frame: str, at: datetime, warmup: int, grace: int, break_bounds
):
    span = timedelta(seconds=FRAMES[frame])
    data = snapshot.bars.get(frame, ())
    if any(not is_utc(bar.opened) for bar in data):
        return FrameInput((), None, 0, False, "non_utc_bar")
    bars = tuple(
        sorted(
            (bar for bar in data if bar.opened + span <= at), key=lambda bar: bar.opened
        )[-warmup:]
    )
    end = bars[-1].opened + span if bars else None
    gaps = sum(b.opened - a.opened > span for a, b in pairwise(bars))
    reason = None
    carried = False
    if any(b.opened - a.opened < span for a, b in pairwise(bars)):
        reason = "overlapping_bars"
    elif any(
        not all(
            number(value) and value > 0
            for value in (bar.open, bar.high, bar.low, bar.close)
        )
        or not bar.low
        <= min(bar.open, bar.close)
        <= max(bar.open, bar.close)
        <= bar.high
        for bar in bars
    ):
        reason = "invalid_ohlc"
    elif len(bars) < warmup:
        reason = "insufficient_bars"
    else:
        delay = timedelta(seconds=grace)
        if break_bounds:
            close, reopen = break_bounds
            carried = (
                end == next_bar_end(close, span)
                and at < next_bar_end(reopen, span) + delay
            )
        if not carried and at - end >= span + delay:
            reason = "stale_bars"
    return FrameInput(bars if reason is None else (), end, gaps, carried, reason)
