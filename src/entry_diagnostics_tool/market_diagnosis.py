from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache
from math import isfinite

from .chart_model import FrameSeries
from .config import Settings, number
from .indicators import series, summarize
from .market_structure import pivots, zone_groups, zones
from .market_validation import daily_break, frame_input, quote_reason
from .model import FRAMES, Quote, Snapshot
from .reference_levels import DirectionReference, direction_reference

VERSION = "1.0.0"
RULES_VERSION = "1"


@dataclass(frozen=True)
class MarketSettings:
    symbol: str
    broker_symbol: str
    ema_periods: tuple[int, ...]
    warmup: int
    atr_period: int
    rsi_period: int
    slope_bars: int
    pivot_radius: int
    structure_bars: int
    zone_atr: float
    stop_buffer_atr: float
    target_buffer_atr: float
    quote_age_seconds: int
    bar_delay_seconds: int
    spread_max_atr: float
    spread_max_price: float | None
    extra_cost: float

    def __post_init__(self):
        if not self.symbol or not self.broker_symbol:
            raise ValueError("symbol identifiers required")
        counts = (
            *self.ema_periods,
            self.warmup,
            self.atr_period,
            self.rsi_period,
            self.slope_bars,
            self.pivot_radius,
            self.structure_bars,
            self.quote_age_seconds,
            self.bar_delay_seconds,
        )
        if any(type(value) is not int or value <= 0 for value in counts):
            raise ValueError("invalid period or lookback")
        if (
            len(self.ema_periods) != 3
            or not self.ema_periods[0] < self.ema_periods[1] < self.ema_periods[2]
        ):
            raise ValueError("EMA periods must be ascending")
        minimum = max(
            self.ema_periods[-1] + self.slope_bars,
            self.atr_period + 31,
            self.rsi_period + 1,
            self.structure_bars,
            6,
        )
        if self.warmup < minimum or self.structure_bars < 4 * self.pivot_radius + 3:
            raise ValueError("insufficient warmup or structure window")
        positive = (
            self.zone_atr,
            self.stop_buffer_atr,
            self.target_buffer_atr,
            self.spread_max_atr,
        )
        if self.spread_max_price is not None:
            positive += (self.spread_max_price,)
        if (
            any(not number(value) or value <= 0 for value in positive)
            or not number(self.extra_cost)
            or self.extra_cost < 0
        ):
            raise ValueError("invalid price or ATR setting")

    @classmethod
    def from_settings(cls, settings: Settings, symbol: str):
        rules = settings.rules
        session = settings.symbols[symbol]
        return cls(
            symbol,
            session.broker_symbol,
            tuple(rules.ema_periods),
            rules.warmup,
            rules.atr_period,
            rules.rsi_period,
            rules.slope_bars,
            rules.pivot_radius,
            rules.structure_bars,
            rules.zone_atr,
            rules.stop_buffer_atr,
            rules.target_buffer_atr,
            rules.quote_age_seconds,
            rules.bar_delay_seconds,
            rules.spread_max_atr,
            session.spread_max_price,
            session.extra_cost,
        )


@dataclass(frozen=True)
class Availability:
    state: str
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class Swing:
    frame: str
    high: bool
    price: float
    opened: datetime
    confirmed: datetime
    bid_distance: float | None
    atr_distance: float | None


@dataclass(frozen=True)
class StructureBand:
    low: float
    high: float
    members: tuple[Swing, ...]
    bid_distance: float | None
    atr_distance: float | None


@dataclass(frozen=True)
class FrameAnalysis:
    frame: str
    closed_at: datetime | None
    gaps: int
    carried: bool
    availability: Availability
    ema: tuple[float, ...] = ()
    arrangement: str | None = None
    ema_change: tuple[float, ...] = ()
    bid_minus_ema: tuple[float, ...] = ()
    rsi: float | None = None
    atr: float | None = None
    high: float | None = None
    low: float | None = None
    atr_ratio: float | None = None
    tr_ratio: float | None = None
    atr_history: tuple[tuple[datetime, float], ...] = ()
    close_changes: tuple[float, ...] = ()
    swings: tuple[Swing, ...] = ()
    high_update: str | None = None
    low_update: str | None = None


@dataclass(frozen=True)
class TradingCosts:
    availability: Availability
    spread: float | None
    spread_atr: float | None
    tick_size: float | None
    extra_cost: float


@dataclass(frozen=True)
class MarketDiagnosis:
    symbol: str
    broker_symbol: str
    source: str
    evaluated_at: datetime
    as_of: datetime
    quote: Quote | None
    quote_age_seconds: float | None
    quote_state: Availability
    price_basis: str
    reference: bool
    availability: Availability
    frames: tuple[FrameAnalysis, ...]
    structure_state: Availability
    bands: tuple[StructureBand, ...]
    costs: TradingCosts
    directions: tuple[DirectionReference, ...]
    settings: MarketSettings
    version: str = VERSION
    rules_version: str = RULES_VERSION


def finite(value):
    return value if isfinite(value) else None


def arrangement(values):
    fast, medium, slow = values
    if fast > medium > slow:
        return "ascending"
    if fast < medium < slow:
        return "descending"
    return "mixed"


def swing_update(swings, high):
    values = [swing.price for swing in swings if swing.high == high]
    if len(values) < 2:
        return None
    previous, latest = values[-2:]
    return "higher" if latest > previous else "lower" if latest < previous else "equal"


@lru_cache(maxsize=12)
def frame_indicators(bars, settings):
    values = series(bars, settings)
    return (
        summarize(values, settings),
        FrameSeries(bars, tuple(tuple(line) for line in values[0])),
        tuple(values[3]),
    )


def analyze_frame(frame, data, settings, bid, chart_frames):
    if data.reason:
        return FrameAnalysis(
            frame,
            data.closed_at,
            data.gaps,
            data.carried,
            Availability("unavailable", (data.reason,)),
        ), ()
    bars = data.bars
    indicators, chart, atr_history = frame_indicators(bars, settings)
    ema = chart.ema
    atr = indicators.atr
    ema_change = tuple(line[-1] - line[-1 - settings.slope_bars] for line in ema)
    last = bars[-1].close
    changes = tuple(last - bars[-1 - count].close for count in (1, 3, 5))
    if not all(
        isfinite(value)
        for value in (
            *indicators.averages,
            *ema_change,
            atr,
            indicators.rsi,
            *atr_history,
            *changes,
        )
    ):
        return FrameAnalysis(
            frame,
            data.closed_at,
            data.gaps,
            data.carried,
            Availability("unavailable", ("nonfinite_indicator",)),
        ), ()
    if chart_frames is not None:
        chart_frames[frame] = chart
    structure = bars[-settings.structure_bars :]
    raw = pivots(structure, settings.pivot_radius, FRAMES[frame])
    swings = []
    for pivot in raw:
        distance = bid - pivot.price if bid is not None else None
        swings.append(
            Swing(
                frame,
                pivot.high,
                pivot.price,
                structure[pivot.index].opened,
                pivot.confirmed,
                distance,
                finite(distance / atr) if distance is not None and atr > 0 else None,
            )
        )
    notes = []
    if data.gaps:
        notes.append("bar_gaps")
    if data.carried:
        notes.append("daily_break_carry")
    if not isfinite(indicators.atr_ratio) or not isfinite(indicators.shock):
        notes.append("zero_or_invalid_atr_baseline")
    if len(swings) == 0 or any(
        swing_update(swings, high) is None for high in (True, False)
    ):
        notes.append("insufficient_swings_for_update")
    return FrameAnalysis(
        frame,
        data.closed_at,
        data.gaps,
        data.carried,
        Availability(
            "reference" if data.carried else "partial" if notes else "available",
            tuple(notes),
        ),
        indicators.averages,
        arrangement(indicators.averages),
        ema_change,
        tuple(bid - value for value in indicators.averages) if bid is not None else (),
        indicators.rsi,
        atr,
        max(bar.high for bar in structure),
        min(bar.low for bar in structure),
        finite(indicators.atr_ratio),
        finite(indicators.shock),
        tuple(
            zip(
                (
                    bar.opened + timedelta(seconds=FRAMES[frame])
                    for bar in bars[-len(atr_history) :]
                ),
                atr_history,
            )
        ),
        changes,
        tuple(swings),
        swing_update(swings, True),
        swing_update(swings, False),
    ), tuple(zip(raw, swings))


def diagnose_market(
    snapshot: Snapshot,
    settings: MarketSettings,
    *,
    chart_frames: dict[str, FrameSeries] | None = None,
) -> MarketDiagnosis:
    if chart_frames is not None:
        chart_frames.clear()
    reason = quote_reason(snapshot, settings.broker_symbol, settings.quote_age_seconds)
    if snapshot.symbol != settings.symbol:
        reason = "symbol_mismatch"
    reference = snapshot.reference or reason == "stale_quote"
    quote = snapshot.quote if reason in (None, "stale_quote") else None
    at = min(snapshot.at, quote.time) if reference and quote else snapshot.at
    price_reason = reason if quote is None else None
    if snapshot.event_risk not in ("unknown", "clear", "risk"):
        price_reason = price_reason or "invalid_event_risk"
    if snapshot.price_basis != "bid":
        price_reason = price_reason or "unverified_bid_basis"
    break_bounds = daily_break(snapshot, at) if not price_reason else None
    frames, tagged, swing_map = [], [], {}
    bid = quote.bid if quote else None
    for frame in FRAMES:
        if price_reason:
            analysis = FrameAnalysis(
                frame, None, 0, False, Availability("unavailable", (price_reason,))
            )
            links = ()
        else:
            data = frame_input(
                snapshot,
                frame,
                at,
                settings.warmup,
                settings.bar_delay_seconds,
                break_bounds,
            )
            analysis, links = analyze_frame(frame, data, settings, bid, chart_frames)
        frames.append(analysis)
        for pivot, swing in links:
            tagged.append((frame, pivot))
            swing_map[frame, pivot] = swing
    m5 = frames[0]
    atr = m5.atr if m5.atr and m5.atr > 0 else None
    tick = (
        snapshot.tick_size
        if number(snapshot.tick_size) and snapshot.tick_size > 0
        else None
    )
    spread = quote.ask - quote.bid if quote else None
    spread_atr = finite(spread / atr) if spread is not None and atr else None
    raw_bands, bands = (), []
    structure_reason = price_reason or ("m5_atr_unavailable" if not atr else None)
    if not structure_reason:
        tolerance = settings.zone_atr * atr
        raw_bands = zones(tagged, tolerance, at)
        for band, group in zip(raw_bands, zone_groups(tagged, tolerance)):
            distance = bid - min(max(bid, band.low), band.high)
            bands.append(
                StructureBand(
                    band.low,
                    band.high,
                    tuple(swing_map[item] for item in group),
                    distance,
                    finite(distance / atr),
                )
            )
        if not bands:
            structure_reason = "no_confirmed_structure"
    cost_reasons = [
        item for item in (reason, "invalid_tick_size" if tick is None else None) if item
    ]
    if spread is not None:
        if (
            settings.spread_max_price is not None and spread > settings.spread_max_price
        ) or (atr and spread > settings.spread_max_atr * atr):
            cost_reasons.append("excessive_spread")
        if spread_atr is None:
            cost_reasons.append("spread_atr_unavailable")
    blocking = tuple(
        dict.fromkeys(
            [r for r in cost_reasons if r != "stale_quote"]
            + ([price_reason] if price_reason else [])
            + (["m5_atr_unavailable"] if atr is None else [])
        )
    )
    directions = tuple(
        direction_reference(
            side,
            quote,
            tick,
            atr,
            tuple(pivot for frame, pivot in tagged if frame == "M5"),
            raw_bands,
            settings,
            blocking,
        )
        for side in ("BUY", "SELL")
    )
    other_notes = []
    if snapshot.event_risk != "clear":
        other_notes.append(
            "event_risk_" + snapshot.event_risk
            if snapshot.event_risk in ("risk", "unknown")
            else "invalid_event_risk"
        )
    notes = tuple(
        dict.fromkeys(
            (
                *cost_reasons,
                *other_notes,
                *(r for frame in frames for r in frame.availability.reasons),
                *(r for direction in directions for r in direction.reasons),
            )
        )
    )
    unavailable = quote is None
    market_unavailable = unavailable or price_reason is not None
    status = (
        "unavailable"
        if market_unavailable
        else "reference"
        if reference
        else "partial"
        if notes
        else "available"
    )
    return MarketDiagnosis(
        snapshot.symbol,
        snapshot.broker_symbol,
        snapshot.source,
        snapshot.at,
        at,
        quote,
        (snapshot.at - quote.time).total_seconds() if quote else None,
        Availability(
            "unavailable" if unavailable else "reference" if reference else "available",
            (reason,) if reason else (),
        ),
        snapshot.price_basis,
        reference,
        Availability(status, notes),
        tuple(frames),
        Availability(
            "unavailable"
            if structure_reason
            else "partial"
            if any(frame.atr is None for frame in frames)
            else "available",
            (structure_reason,) if structure_reason else (),
        ),
        tuple(bands),
        TradingCosts(
            Availability(
                "unavailable"
                if unavailable
                else "reference"
                if reference
                else "partial"
                if cost_reasons
                else "available",
                tuple(cost_reasons),
            ),
            spread,
            spread_atr,
            tick,
            settings.extra_cost,
        ),
        directions,
        settings,
    )
