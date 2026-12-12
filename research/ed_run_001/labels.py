from dataclasses import asdict, dataclass
from decimal import Decimal
from math import isfinite

import pyarrow as pa

from .data import MINUTE, OOS

FORWARD_HORIZONS = (5, 15, 30, 60, 120)
TRADE_HORIZONS = (15, 30, 60, 120)
ATR_TARGETS = (1, 2, 3)
KEYS = (
    "candidate_id",
    "symbol",
    "direction",
    "decision_time",
    "population",
    "scenario",
)
LABEL_SCHEMA = pa.schema(
    [
        *((key, pa.int64() if key == "decision_time" else pa.string()) for key in KEYS),
        ("method", pa.string()),
        ("horizon", pa.int16()),
        ("target_atr", pa.int16()),
        ("label_end", pa.int64()),
        ("label_valid", pa.bool_()),
        ("invalid_reason", pa.string()),
        ("data_discontinuity", pa.bool_()),
        ("entry_time", pa.int64()),
        ("exit_time", pa.int64()),
        ("exit_reason", pa.string()),
        ("holding_minutes", pa.float64()),
        ("both_hit", pa.bool_()),
        ("gap_exit", pa.bool_()),
        *(
            (key, pa.float64())
            for key in (
                "decision_bid",
                "entry_bid",
                "entry_price",
                "entry_price_difference",
                "sl",
                "tp",
                "exit_price",
                "gross_pnl",
                "net_pnl",
                "price_risk",
                "initial_risk",
                "realized_r",
                "tp_first_realized_r",
                "future_return",
                "directional_return",
                "mfe",
                "mae",
                "mfe_atr",
                "mae_atr",
                "final_price",
            )
        ),
    ]
)


@dataclass(frozen=True)
class Fill:
    exit_time: int
    exit_price: float
    exit_reason: str
    both_hit: bool = False
    gap_exit: bool = False
    tp_first_price: float | None = None


def exit_fill(rows, sign, spread, stop, target):
    """Evaluate exits in executable prices at M1 precision, with SL-first ties."""
    shift = spread if sign < 0 else 0
    for bar in rows:
        opened = bar.open + shift
        low, high = bar.low + shift, bar.high + shift
        if sign * (opened - stop) <= 0:
            return Fill(bar.time, opened, "sl", gap_exit=opened != stop)
        if sign * (opened - target) >= 0:
            return Fill(bar.time, target, "tp", gap_exit=opened != target)
        hit_stop = low <= stop if sign > 0 else high >= stop
        hit_target = high >= target if sign > 0 else low <= target
        if hit_stop:
            return Fill(
                bar.time + MINUTE,
                stop,
                "sl",
                hit_target,
                tp_first_price=target if hit_target else None,
            )
        if hit_target:
            return Fill(bar.time + MINUTE, target, "tp")
    end = rows[-1]
    return Fill(end.time + MINUTE, end.close + shift, "timeout")


def forward_stats(rows, sign, atr, spread):
    start = rows[0].open
    final = rows[-1].close
    entry = start + (spread if sign > 0 else 0)
    shift = spread if sign < 0 else 0
    favorable = (
        max(row.high for row in rows) + shift
        if sign > 0
        else min(row.low for row in rows) + shift
    )
    adverse = (
        min(row.low for row in rows) + shift
        if sign > 0
        else max(row.high for row in rows) + shift
    )
    mfe = max(0, sign * (favorable - entry))
    mae = max(0, -sign * (adverse - entry))
    return {
        "future_return": (final - start) / start,
        "directional_return": sign * (final + shift - entry) / entry,
        "mfe": mfe,
        "mae": mae,
        "mfe_atr": mfe / atr,
        "mae_atr": mae / atr,
        "final_price": final,
    }


def tick_coordinate(price, tick_size):
    """Accept the raw tick value and the engine's binary integer-times-tick value."""
    if not isfinite(price) or not isfinite(tick_size) or tick_size <= 0:
        raise ValueError("Invalid structural price/tick size")
    quotient = round(price / tick_size)
    if price not in (
        quotient * tick_size,
        float(Decimal(quotient) * Decimal(str(tick_size))),
    ):
        raise ValueError(
            f"Structural price off verified grid: {price} tick={tick_size}"
        )
    return quotient


def structure_geometry(side, entry_bid, spread, stop, target, tick_size):
    """Return signed risk and reward on the verified quote/level price basis."""
    if not isfinite(spread) or spread < 0:
        raise ValueError("Invalid synthetic spread")
    tick = Decimal(str(tick_size))
    bid = tick_coordinate(entry_bid, tick_size)
    sl = tick_coordinate(stop, tick_size)
    tp = tick_coordinate(target, tick_size)
    sign = 1 if side == "BUY" else -1
    ask_shift = Decimal(str(spread)) if sign == 1 else Decimal(0)
    return float(sign * ((bid - sl) * tick + ask_shift)), float(
        sign * ((tp - bid) * tick - ask_shift)
    )


def trade_stats(
    rows, side, entry, spread, stop, target, commission, slippage, *, tick_size=None
):
    sign = 1 if side == "BUY" else -1
    if tick_size is None:
        price_risk, reward = sign * (entry - stop), sign * (target - entry)
    else:
        price_risk, reward = structure_geometry(
            side, rows[0].open, spread, stop, target, tick_size
        )
    if price_risk <= 0 or reward <= 0:
        return {"label_valid": False, "invalid_reason": "structure_invalid_at_open"}
    costs = commission + 2 * slippage
    initial_risk = price_risk + costs
    fill = exit_fill(rows, sign, spread, stop, target)
    gross = sign * (fill.exit_price - entry)
    net = gross - costs
    primary = asdict(fill)
    primary.pop("tp_first_price")
    return {
        **primary,
        "label_valid": True,
        "price_risk": price_risk,
        "initial_risk": initial_risk,
        "gross_pnl": gross,
        "net_pnl": net,
        "realized_r": net / initial_risk,
        "tp_first_realized_r": (
            (sign * (fill.tp_first_price - entry) - costs) / initial_risk
            if fill.both_hit
            else net / initial_risk
        ),
        "holding_minutes": (fill.exit_time - rows[0].time) / MINUTE,
    }


def label_rows(
    feature,
    minutes,
    commission,
    slippage,
    end,
    *,
    until_exit=False,
    blocked_gaps=(),
    tick_size=None,
):
    if end > OOS:
        raise ValueError("Final OOS access is forbidden")
    at = feature["decision_time"]
    if at >= end:
        raise ValueError("Candidate outside the evaluation period")
    base = {key: feature[key] for key in KEYS}
    base["decision_bid"] = feature["decision_bid"]
    atr, spread = feature.get("atr"), feature.get("spread")
    side = feature["direction"]
    sign = 1 if side == "BUY" else -1
    entry_bar = minutes.get(at)
    entry = (
        entry_bar.open + (spread if side == "BUY" else 0)
        if entry_bar and spread is not None
        else None
    )
    if entry is not None:
        base.update(
            entry_time=at,
            entry_bid=entry_bar.open,
            entry_price=entry,
            entry_price_difference=entry - base["decision_bid"],
        )
    paths = []
    if entry_bar is not None:
        for minute in range(at, min(at + max(FORWARD_HORIZONS) * MINUTE, end), MINUTE):
            item = minutes.get(minute)
            if item is None:
                break
            paths.append(item)
    for horizon in FORWARD_HORIZONS:
        boundary = at + horizon * MINUTE
        quality = {
            "label_end": boundary,
            "horizon": horizon,
            "data_discontinuity": boundary <= end and len(paths) < horizon,
        }
        reason = None
        if boundary > end:
            reason = "period_boundary"
        elif entry_bar is None:
            reason = "missing_next_open"
        elif len(paths) < horizon:
            reason = "missing_minute"
        elif not atr or entry is None:
            reason = "missing_causal_atr"
        row = {**base, **quality}
        if reason:
            yield {
                **row,
                "method": "forward",
                "label_valid": False,
                "invalid_reason": reason,
            }
        else:
            yield {
                **row,
                "method": "forward",
                "label_valid": True,
                **forward_stats(paths[:horizon], sign, atr, spread),
            }
        if horizon not in TRADE_HORIZONS:
            continue
        for multiple in (*ATR_TARGETS, None):
            method = "fixed_atr" if multiple is not None else "structure"
            model = {**row, "method": method, "target_atr": multiple}
            prefix_only = (
                until_exit
                and reason == "missing_minute"
                and atr
                and entry is not None
                and not any(
                    at < right and left < boundary for left, right in blocked_gaps
                )
            )
            if reason and not prefix_only:
                yield {**model, "label_valid": False, "invalid_reason": reason}
                continue
            stop = entry - sign * atr if multiple is not None else feature.get("sl")
            target = (
                entry + sign * atr * multiple
                if multiple is not None
                else feature.get("tp")
            )
            model.update(sl=stop, tp=target)
            if stop is None or target is None:
                yield {
                    **model,
                    "label_valid": False,
                    "invalid_reason": "structure_unavailable",
                }
                continue
            outcome = trade_stats(
                paths[:horizon],
                side,
                entry,
                spread,
                stop,
                target,
                commission,
                slippage,
                tick_size=tick_size if method == "structure" else None,
            )
            if prefix_only:
                if not outcome.get("label_valid"):
                    yield {**model, **outcome}
                    continue
                if outcome["exit_reason"] not in {"sl", "tp"}:
                    yield {
                        **model,
                        "label_valid": False,
                        "invalid_reason": "missing_before_exit",
                    }
                    continue
                outcome["post_exit_missing"] = True
            yield {**model, **outcome}
