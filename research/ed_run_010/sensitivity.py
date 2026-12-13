"""Audit entry quote ordering and exact scheduled expiry."""

from decimal import Decimal

import numpy as np

from research.ed_run_009.labels import C2, HORIZON_MS


def sensitivity(paths, at, atr, sell, end_bound, c, d):
    result = {}
    if not d:
        return result
    i, j, *_ = paths.window(at, end_bound)
    last_entry = np.searchsorted(paths.t, paths.t[i], side="right")
    entry_bid, entry_ask = paths.bid[i:last_entry], paths.ask[i:last_entry]
    result.update(
        entry_millisecond_quotes=int(last_entry - i),
        entry_millisecond_distinct=len(
            np.unique(np.column_stack((entry_bid, entry_ask)), axis=0)
        ),
        entry_bid_last_delta_ticks=int(entry_bid[-1] - entry_bid[0]),
        entry_ask_last_delta_ticks=int(entry_ask[-1] - entry_ask[0]),
        entry_bid_min_tick=int(entry_bid.min()),
        entry_bid_max_tick=int(entry_bid.max()),
        entry_ask_min_tick=int(entry_ask.min()),
        entry_ask_max_tick=int(entry_ask.max()),
        exact_expiry=bool(paths.t[j - 1] == at * 1000 + HORIZON_MS),
    )
    last = (None, c, d)
    if last_entry - i > 1:
        last = paths.labels(at, atr, sell, end_bound, entry_index=last_entry - 1)
    for name, summary, quote_entry, quote_exit, shift in (
        ("C", c, entry_bid, paths.bid[i:j], atr * C2),
        (
            "D",
            d,
            entry_bid if sell else entry_ask,
            paths.ask[i:j] if sell else paths.bid[i:j],
            0,
        ),
    ):
        chosen = last[1 if name == "C" else 2]
        if sell:
            low = 0
            if last_entry < j:
                low = int(quote_exit[last_entry - i :].max() - quote_entry.max())
            high = int(quote_exit.max() - quote_entry.min())
        else:
            low = 0
            if last_entry < j:
                low = int(quote_entry.min() - quote_exit[last_entry - i :].min())
            high = int(quote_entry.max() - quote_exit.min())
        threshold = Decimal(str(atr))
        tick = Decimal("0.1")
        cost = Decimal(str(shift))
        result[f"{name}_entry_flip_possible"] = bool(
            last_entry - i > 1 and low * tick + cost < threshold <= high * tick + cost
        )
        result[f"{name}_entry_last_hit"] = bool(chosen["hit"])
        result[f"{name}_entry_last_mae_atr"] = chosen["mae_atr"]
        result[f"{name}_entry_last_first"] = chosen["first_observed_threshold"]
        result[f"{name}_entry_first_order_sensitive"] = bool(
            summary["first_observed_threshold"] != chosen["first_observed_threshold"]
            or summary["first_observed_threshold"] == "ambiguous_same_ms"
        )
    alt, ac, ad = (
        paths.labels(at, atr, sell, end_bound, include_expiry=False)
        if result["exact_expiry"]
        else ({}, c, d)
    )
    result["expiry_excluded_gap_ms"] = (
        alt.get("max_gap_ms")
        if result["exact_expiry"]
        else paths.window(at, end_bound)[-1]
    )
    for name, value in (("C", ac), ("D", ad)):
        result[f"{name}_expiry_excluded_hit"] = value.get("hit")
        result[f"{name}_expiry_excluded_mae_atr"] = value.get("mae_atr")
    return result
