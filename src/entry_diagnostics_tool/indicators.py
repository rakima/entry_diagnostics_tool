import itertools
from dataclasses import dataclass
from statistics import median

from .config import Rules
from .model import Bar


def ema(values: list[float], period: int) -> list[float]:
    alpha = 2 / (period + 1)
    output = [values[0]]
    for value in values[1:]:
        output.append(output[-1] + alpha * (value - output[-1]))
    return output


def wilder(values: list[float], period: int) -> list[float]:
    output = [sum(values[:period]) / period]
    for value in values[period:]:
        output.append(output[-1] + (value - output[-1]) / period)
    return output


@dataclass(frozen=True)
class Indicators:
    averages: tuple[float, ...]
    slope: float
    atr: float
    atr_ratio: float
    shock: float
    rsi: float


def series(bars: tuple[Bar, ...], rules: Rules):
    closes = [bar.close for bar in bars]
    averages = [ema(closes, period) for period in rules.ema_periods]
    changes = [bar.close - previous.close for previous, bar in itertools.pairwise(bars)]
    ranges = [
        max(
            bar.high - bar.low,
            abs(bar.high - previous.close),
            abs(bar.low - previous.close),
        )
        for previous, bar in itertools.pairwise(bars)
    ]
    atrs = wilder(ranges, rules.atr_period)
    return averages, changes, ranges, atrs


def calculate(bars: tuple[Bar, ...], rules: Rules) -> Indicators:
    return summarize(series(bars, rules), rules)


def summarize(values, rules) -> Indicators:
    averages, changes, ranges, atrs = values
    baseline = median(atrs[-31:-1])
    gain = wilder([max(change, 0) for change in changes], rules.rsi_period)[-1]
    loss = wilder([max(-change, 0) for change in changes], rules.rsi_period)[-1]
    rsi = 100 * gain / (gain + loss) if gain + loss else 50
    return Indicators(
        tuple(series[-1] for series in averages),
        averages[0][-1] - averages[0][-1 - rules.slope_bars],
        atrs[-1],
        atrs[-1] / baseline if baseline else float("inf"),
        ranges[-1] / atrs[-2] if atrs[-2] else float("inf"),
        rsi,
    )
