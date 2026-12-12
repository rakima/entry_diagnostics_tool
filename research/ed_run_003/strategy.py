"""Confirmed M5 geometry and decision-time strategy predicates."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from research.ed_run_001.data import OOS
from research.ed_run_002.strategy import (
    PASS,
    UNKNOWN,
    conjunction,
    predicate,
    stages,
)


def ticks(values):
    grid = np.rint(values * 10)
    if np.any(~np.isfinite(values) | ((values != grid / 10) & (values != grid * 0.1))):
        raise ValueError("Direct M5 price outside the registered 0.1 tick grid")
    return grid.astype(np.int64)


def geometry(at, opened, high, low, close, side):
    if np.any(at > OOS) or np.any(np.diff(at) <= 0):
        raise ValueError("Direct M5 is unordered or enters OOS")
    sign = 1 if side == 0 else -1
    o, h, l, c = map(ticks, (opened, high, low, close))
    extreme = h if side == 0 else l
    values = {
        key: np.full(len(at), np.nan)
        for key in (
            "level",
            "previous_level",
            "swing",
            "prior_close",
            "distance",
            "body",
            "wick",
            "prior_distance",
            "adverse",
            "close",
            "swing_confirmed",
            "structure",
        )
    }
    values["close"][:] = sign * c
    values["adverse"][:] = l if side == 0 else -h
    values["previous_level"][1:] = sign * extreme[:-1]
    values["prior_close"][1:] = sign * c[:-1]
    windows = sliding_window_view(at, 13) if len(at) >= 13 else np.empty((0, 13))
    if len(windows):
        valid = np.all(np.diff(windows, axis=1) == 300, axis=1)
        levels = sliding_window_view(sign * extreme, 12)[:-1].max(axis=1)
        values["level"][12:] = np.where(valid, levels, np.nan)
    gap = np.r_[True, np.diff(at) != 300]
    for name in ("prior_close", "previous_level"):
        values[name][gap] = np.nan
    np.divide(sign * (c - o), h - l, out=values["body"], where=h > l)
    wick = h - np.maximum(o, c) if side == 0 else np.minimum(o, c) - l
    np.divide(wick, h - l, out=values["wick"], where=h > l)
    values["distance"] = (sign * c - values["level"]) / 10
    values["prior_distance"] = (values["level"] - values["prior_close"]) / 10
    points = ([], [])
    segment = 0
    for i in range(len(at)):
        if gap[i]:
            points = ([], [])
            segment = i
        chosen = points[side]
        if chosen and i - chosen[-1][0] <= 62:
            values["swing"][i] = sign * chosen[-1][1]
            values["swing_confirmed"][i] = at[chosen[-1][0] + 2]
        j = i - 2
        if i - segment >= 4:
            if h[j] > max(h[j - 2 : j]) and h[j] >= max(h[j + 1 : i + 1]):
                points[0].append((j, h[j]))
            if l[j] < min(l[j - 2 : j]) and l[j] <= min(l[j + 1 : i + 1]):
                points[1].append((j, l[j]))
        if all(len(p) >= 2 and i - p[-2][0] <= 62 for p in points):
            values["structure"][i] = int(
                all(sign * (p[-1][1] - p[-2][1]) > 0 for p in points)
            )
    return values


def lag(at, values):
    out = np.full(len(at), np.nan)
    out[1:] = np.where(np.diff(at) == 300, values[:-1], np.nan)
    return out


def breakout(close, previous, level):
    return conjunction(
        predicate(close - level, lambda v: v > 0),
        predicate(previous - level, lambda v: v <= 0),
    )


def strategy(x, g, side, prior):
    def condition(name, test):
        return predicate(x[name], test)

    def lagged(name, test):
        return predicate(prior[name], test)

    against = conjunction(
        lagged("F01", lambda v: v == -1), lagged("F02", lambda v: v < 0)
    )
    with_trend = conjunction(
        lagged("F01", lambda v: v == 1), lagged("F02", lambda v: v > 0)
    )
    k1 = np.where(against == UNKNOWN, UNKNOWN, 1 - against)
    raw = breakout(g["close"], g["prior_close"], g["level"])
    close_distance = predicate(
        g["distance"] / prior["atr"], lambda v: (v > 0) & (v <= 0.5)
    )
    body = predicate(g["body"], lambda v: v >= 0.5)
    k2 = conjunction(k1, raw)
    k3 = conjunction(k2, close_distance, body)
    rev = condition("F08", lambda v: v == 1)
    r1 = conjunction(against, lagged("F19", lambda v: v <= -1))
    r2 = conjunction(r1, rev)
    momentum = condition("F22_3m", lambda v: v > 0)
    ema = condition("F19", lambda v: v <= 0)
    r3 = conjunction(r2, momentum, ema)
    old = stages(x, side)
    returns = {
        "K0": old["B0"],
        "K1": k1,
        "K2": k2,
        "K3": k3,
        "K4": conjunction(k3, old["feasible"]),
        "R0": old["B0"],
        "R1": r1,
        "R2": r2,
        "R3": r3,
        "R4": conjunction(r3, old["feasible"]),
        "K2-no-market": raw,
        "K2-previous": conjunction(
            k1, breakout(g["close"], g["prior_close"], g["previous_level"])
        ),
        "K2-swing": conjunction(k1, breakout(g["close"], g["prior_close"], g["swing"])),
        "K3-no-distance": conjunction(k2, body),
        "K3-no-body": conjunction(k2, close_distance),
        "R2-no-distance": conjunction(against, rev),
        "R3-no-momentum": conjunction(r2, ema),
        "R3-no-position": conjunction(r2, momentum),
        "B3": old["B3"],
        "B3-no-position": old["B3-no-position"],
    }
    regime = np.select(
        [
            against == PASS,
            with_trend == PASS,
            (against == UNKNOWN) | (with_trend == UNKNOWN),
        ],
        ["against", "aligned", "unknown"],
        default="neutral",
    )
    return returns, regime


PARENTS = {
    "K1": "K0",
    "K2": "K1",
    "K3": "K2",
    "K4": "K3",
    "R1": "R0",
    "R2": "R1",
    "R3": "R2",
    "R4": "R3",
    "K2-no-market": "K0",
    "K2-previous": "K1",
    "K2-swing": "K1",
    "K3-no-distance": "K2",
    "K3-no-body": "K2",
    "R2-no-distance": "R0",
    "R3-no-momentum": "R2",
    "R3-no-position": "R2",
}
