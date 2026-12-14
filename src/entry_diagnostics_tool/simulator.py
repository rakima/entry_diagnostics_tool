import re
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, localcontext
from math import isfinite

from .market_diagnosis import MarketDiagnosis
from .model import Side
from .reference_levels import Payoff, directed_distances, payoff

FIELDS = ("entry", "stop", "target", "cost")
DECIMAL_INPUT = re.compile(
    r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,4})?"
)


@dataclass(frozen=True)
class InputScope:
    symbol: str
    connection: int


@dataclass(frozen=True)
class Provenance:
    scope: InputScope
    broker_symbol: str
    source: str
    quote_time: datetime
    evaluated_at: datetime
    as_of: datetime
    reference: bool
    tick: float | None
    atr: float | None
    atr_at: datetime | None

    @classmethod
    def from_result(cls, scope: InputScope, result: MarketDiagnosis):
        m5 = next(frame for frame in result.frames if frame.frame == "M5")
        return cls(
            scope,
            result.broker_symbol,
            result.source,
            result.quote.time,
            result.evaluated_at,
            result.as_of,
            result.reference,
            result.costs.tick_size,
            m5.atr,
            m5.closed_at,
        )


def import_mode(result: MarketDiagnosis | None, now: datetime):
    if (
        result is None
        or result.quote is None
        or result.availability.state == "unavailable"
    ):
        return None
    if (
        result.source == "mt5"
        and not result.reference
        and -1
        <= (now - result.quote.time).total_seconds()
        <= result.settings.quote_age_seconds
    ):
        return "live"
    return "historical"


@dataclass(frozen=True)
class Simulation:
    payoff: Payoff | None = None
    cost: Decimal | None = None
    atr_distances: tuple[Decimal, ...] | None = None
    errors: tuple[tuple[str, str], ...] = ()
    off_tick: tuple[str, ...] = ()
    tick_known: bool = False


def parse_price(text: str, *, cost: bool):
    source = text.strip()
    if not source:
        return None, "empty"
    if len(source) > 128:
        return None, "out_of_range"
    if not DECIMAL_INPUT.fullmatch(source):
        return None, "invalid_number"
    value = Decimal(source)
    if value < 0 or (not cost and value == 0):
        return None, "negative_cost" if cost else "nonpositive_price"
    if value.is_zero():
        return Decimal(0), None
    if not -308 <= value.adjusted() <= 308 or not isfinite(float(value)):
        return None, "out_of_range"
    return value, None


def simulate(
    side: Side,
    values: dict[str, str],
    *,
    tick: float | None = None,
    atr: float | None = None,
) -> Simulation:
    parsed = {name: parse_price(values[name], cost=name == "cost") for name in FIELDS}
    errors = tuple((field, reason) for field, (_, reason) in parsed.items() if reason)
    entry, stop, target, cost = (value for value, _ in parsed.values())
    tick_known = tick is not None and isfinite(tick) and tick > 0
    if errors:
        return Simulation(cost=cost, errors=errors, tick_known=tick_known)
    with localcontext() as context:
        # Price magnitudes can span more than 600 decimal places. Preserve the
        # typed price ordering and tick remainder before converting outputs.
        context.prec = 768
        step = Decimal(str(tick)) if tick_known else None
        off_tick = tuple(
            field for field in FIELDS[:-1] if step and parsed[field][0] % step != 0
        )
        raw_loss, raw_reward = directed_distances(side, entry, stop, target)
        if (raw_loss > 0 and not float(raw_loss)) or (
            raw_reward > 0 and not float(raw_reward)
        ):
            result = Payoff(None, None, None, None, "nonfinite_payoff")
        else:
            result = payoff(side, entry, stop, target, cost)
        distances = None
        if (
            atr is not None
            and isfinite(atr)
            and atr > 0
            and result.loss is not None
            and result.reward is not None
        ):
            atr_decimal = Decimal(str(atr))
            distances = tuple(
                value / atr_decimal
                for value in (raw_loss, raw_reward, raw_loss + cost, raw_reward - cost)
            )
    return Simulation(result, cost, distances, off_tick=off_tick, tick_known=tick_known)
