import math
import tomllib
from dataclasses import dataclass, fields
from datetime import time
from importlib.resources import files
from pathlib import Path
from zoneinfo import ZoneInfo


@dataclass(frozen=True)
class Rules:
    weights: tuple[int, ...]
    ema_periods: tuple[int, ...]
    warmup: int
    atr_period: int
    rsi_period: int
    slope_bars: int
    slope_atr: float
    pivot_radius: int
    structure_bars: int
    zone_atr: float
    pullback_min: float
    pullback_max: float
    touch_atr: float
    chase_atr: float
    stop_buffer_atr: float
    stop_min_atr: float
    stop_max_atr: float
    target_max_atr: float
    target_buffer_atr: float
    target_count: int
    rr_full: float
    strong_obstacle: float
    obstructed_cap: float
    spread_max_atr: float
    volatility_min_ratio: float
    volatility_max_ratio: float
    shock_atr: float
    rsi_buy: tuple[int, ...]
    rsi_sell: tuple[int, ...]
    quote_age_seconds: int
    bar_delay_seconds: int

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if field.type == tuple[int, ...]:
                valid = isinstance(value, (tuple, list)) and all(
                    type(item) is int and item >= 0 for item in value
                )
                if valid:
                    object.__setattr__(self, field.name, tuple(value))
            elif field.type is int:
                valid = type(value) is int and value > 0
            else:
                valid = number(value) and value > 0
            if not valid:
                raise ValueError(f"無効な採点設定 {field.name}")
        if len(self.weights) != 5 or sum(self.weights) != 100:
            raise ValueError("配点は5項目で合計100点にしてください")
        if (
            len(self.ema_periods) != 3
            or not 1 <= self.ema_periods[0] < self.ema_periods[1] < self.ema_periods[2]
        ):
            raise ValueError("EMA期間は正の昇順3値が必要です")
        minimum = max(
            self.ema_periods[-1] + self.slope_bars,
            self.atr_period + 31,
            self.rsi_period + 1,
            self.structure_bars,
        )
        if self.warmup < minimum or self.structure_bars < 4 * self.pivot_radius + 3:
            raise ValueError("ウォームアップまたは構造分析期間が不足しています")
        if not (
            self.stop_min_atr < self.stop_max_atr
            and self.target_buffer_atr < self.target_max_atr
            and self.pullback_min < self.pullback_max <= 1
            and self.volatility_min_ratio < 1 < self.volatility_max_ratio
            and self.strong_obstacle <= 1
            and self.obstructed_cap <= 1
        ):
            raise ValueError("採点閾値の範囲または大小関係が不正です")
        for limits in (self.rsi_buy, self.rsi_sell):
            if len(limits) != 2 or not 0 <= limits[0] < limits[1] <= 100:
                raise ValueError("RSI範囲は0〜100の昇順2値が必要です")


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


@dataclass(frozen=True)
class SymbolConfig:
    broker_symbol: str
    timezone: str
    preferred_start: str
    preferred_end: str
    extra_cost: float
    spread_max_price: float | None = None

    def __post_init__(self):
        if not isinstance(self.broker_symbol, str) or not self.broker_symbol.strip():
            raise ValueError("MT5シンボル名が必要です")
        ZoneInfo(self.timezone)
        start, end = (
            time.fromisoformat(value)
            for value in (self.preferred_start, self.preferred_end)
        )
        if start == end or start.tzinfo or end.tzinfo:
            raise ValueError("優先時間帯には異なるローカル開始・終了時刻が必要です")
        if not number(self.extra_cost) or self.extra_cost < 0:
            raise ValueError("追加コストは0以上の価格幅です")
        if self.spread_max_price is not None and (
            not number(self.spread_max_price) or self.spread_max_price <= 0
        ):
            raise ValueError("最大スプレッドは正の価格幅です")

    def preferred(self, at):
        local = at.astimezone(ZoneInfo(self.timezone))
        start, end = map(time.fromisoformat, (self.preferred_start, self.preferred_end))
        if start < end:
            return local.weekday() < 5 and start <= local.time() < end
        if local.time() >= start:
            return local.weekday() < 5
        return local.time() < end and (local.weekday() - 1) % 7 < 5


@dataclass(frozen=True)
class Settings:
    rules: Rules
    symbols: dict[str, SymbolConfig]


def load_settings(path: Path | None = None) -> Settings:
    base = tomllib.loads(
        files(__package__).joinpath("default.toml").read_text(encoding="utf-8")
    )
    if path is not None:
        override = tomllib.loads(path.read_text(encoding="utf-8"))
        if override.keys() - {"scoring", "symbols"}:
            raise ValueError("設定のトップレベルキーが不正です")
        scoring = override.get("scoring", {})
        symbols = override.get("symbols", {})
        if not isinstance(scoring, dict) or not isinstance(symbols, dict):
            raise ValueError("scoringとsymbolsはTOMLテーブルで指定してください")
        base["scoring"].update(scoring)
        for symbol, values in symbols.items():
            if symbol not in base["symbols"] or not isinstance(values, dict):
                raise ValueError("銘柄設定の名前または形式が不正です")
            base["symbols"][symbol].update(values)
    return Settings(
        Rules(**base["scoring"]),
        {name: SymbolConfig(**values) for name, values in base["symbols"].items()},
    )
