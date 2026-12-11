from dataclasses import dataclass
from datetime import datetime, timedelta
from math import isfinite
from typing import Literal

FRAMES = {"M5": 300, "M15": 900, "H1": 3600}
MT5_QUOTE_CLOCK_TOLERANCE = timedelta(seconds=1)
Side = Literal["BUY", "SELL"]


@dataclass(frozen=True)
class Bar:
    opened: datetime
    open: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class Quote:
    time: datetime
    bid: float
    ask: float


@dataclass(frozen=True)
class Snapshot:
    symbol: str
    broker_symbol: str
    source: str
    at: datetime
    quote: Quote
    bars: dict[str, tuple[Bar, ...]]
    tick_size: float
    price_basis: str = "bid"
    event_risk: Literal["unknown", "clear", "risk"] = "unknown"
    reference: bool = False
    oanda_japan_daily_break: bool = False


@dataclass(frozen=True)
class Evidence:
    code: str
    points: float
    maximum: float
    observed: str
    criterion: str


@dataclass(frozen=True)
class Component:
    name: str
    points: float
    maximum: float
    evidence: tuple[Evidence, ...]


@dataclass(frozen=True)
class Target:
    price: float
    rr: float | None
    break_even: float | None
    obstacles: tuple[float, ...]
    obstacle_strength: float


@dataclass(frozen=True)
class Direction:
    side: Side
    status: str
    score: int | None
    grade: str | None
    components: tuple[Component, ...]
    entry: float | None
    stop: float | None
    targets: tuple[Target, ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class Diagnosis:
    symbol: str
    broker_symbol: str
    source: str
    at: datetime
    status: str
    quote: Quote | None
    closed_at: dict[str, datetime]
    buy: Direction
    sell: Direction
    warnings: tuple[str, ...]
    version: str
    reference: bool = False


class DataError(ValueError):
    """A market data failure safe to present to the operator."""

    dedupe_key: str | None = None


def finite_price(raw: object) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError) as error:
        raise DataError("価格を数値として取得できません") from error
    if isinstance(raw, bool) or not isfinite(value):
        raise DataError("価格に非有限値または無効な値があります")
    return value
