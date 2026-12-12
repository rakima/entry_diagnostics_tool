"""Decision-time predicates with explicit three-valued logic."""

import numpy as np

UNKNOWN, FAIL, PASS = -1, 0, 1


def predicate(values, test):
    return np.where(np.isfinite(values), test(values), UNKNOWN).astype(np.int8)


def conjunction(*conditions):
    stack = np.stack(conditions)
    return np.where((stack == FAIL).any(axis=0), FAIL, stack.min(axis=0))


def stages(features, side):
    def condition(name, test):
        return predicate(features[name], test)

    b1 = conjunction(
        condition("F01", lambda v: v == 1), condition("F02", lambda v: v > 0)
    )
    retracement = condition("F06", lambda v: (v >= 0.25) & (v <= 0.75))
    touch = condition("F07", lambda v: v <= 0.5)
    reversal = condition("F08", lambda v: v == 1)
    upper = conjunction(*(condition(name, lambda v: v > 0) for name in ("F03", "F04")))
    b2 = conjunction(b1, retracement, touch)
    b3 = conjunction(b2, reversal)
    sign = np.where(side == 0, 1, -1)
    bid, stop, target = (features[name] for name in ("decision_bid", "sl", "tp"))
    # Research inputs use the registered 0.1 tick for both symbols.
    # Integer differences divided by ten keep 0.3 equal to a 0.3 synthetic spread.
    bid_tick, stop_tick, target_tick = (np.rint(v * 10) for v in (bid, stop, target))
    for values, ticks in ((bid, bid_tick), (stop, stop_tick), (target, target_tick)):
        if np.any(
            np.isfinite(values) & (values != ticks / 10) & (values != ticks * 0.1)
        ):
            raise ValueError("Decision-time price outside the registered tick grid")
    ask_shift = np.where(side == 0, features["spread"], 0)
    levels = conjunction(
        predicate(sign * ((bid_tick - stop_tick) / 10 + ask_shift), lambda v: v > 0),
        predicate(sign * ((target_tick - bid_tick) / 10 - ask_shift), lambda v: v > 0),
        condition("F12", lambda v: v > 0),
        condition("F17", lambda v: v <= 0.25),
    )
    available = np.isfinite(features.get("score", features["atr"]))
    has_levels = np.isfinite(stop) & np.isfinite(target)
    feasible = np.where(available & ~has_levels, FAIL, levels)
    return {
        "B0": np.ones_like(b1),
        "B1": b1,
        "B2-R": conjunction(b1, retracement),
        "B2-T": conjunction(b1, touch),
        "B2": b2,
        "B3": b3,
        "B4": conjunction(b3, feasible),
        "B1-upper": conjunction(b1, upper),
        "B3-upper": conjunction(b3, upper),
        "B1-structure": conjunction(b1, condition("F05", lambda v: v == 1)),
        "B1-slope": conjunction(b1, condition("F02", lambda v: v >= 0.25)),
        "B3-no-position": conjunction(b1, reversal),
        "feasible": feasible,
    }


PARENTS = {
    "B1": "B0",
    "B2-R": "B1",
    "B2-T": "B1",
    "B2": "B1",
    "B3": "B2",
    "B4": "B3",
    "B1-upper": "B1",
    "B3-upper": "B3",
    "B1-structure": "B1",
    "B1-slope": "B1",
    "B3-no-position": "B1",
}
