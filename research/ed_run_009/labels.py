"""Quote-path labels without OHLC or price imputation."""

from decimal import Decimal

import numpy as np

from research.ed_run_009.data import OOS_MS

HORIZON_MS = 3600000
LIMITS = (15, 60, 300)
C2 = 0.05


class Paths:
    def __init__(self, t, bid, ask):
        if len(t) == 0 or t[-1] >= OOS_MS or np.any(np.diff(t) < 0):
            raise ValueError("Invalid chronology or 2026 quote access")
        self.t, self.bid, self.ask = t, bid, ask
        self.gaps = np.diff(t)

    def window(self, decision, end_bound, *, include_expiry=True, entry_index=None):
        at = decision * 1000
        end = at + HORIZON_MS
        if end > OOS_MS:
            raise ValueError("2026 final OOS is sealed")
        if end > end_bound:
            return None
        i = np.searchsorted(self.t, at, side="left")
        j = np.searchsorted(self.t, end, side="right" if include_expiry else "left")
        if entry_index is not None:
            if i >= j or not i <= entry_index < j or self.t[entry_index] != self.t[i]:
                raise ValueError("Alternative entry must share the first millisecond")
            i = entry_index
        if i == j or self.t[i] >= at + 60000:
            return None
        head, tail = int(self.t[i] - at), int(end - self.t[j - 1])
        internal = int(self.gaps[i : j - 1].max(initial=0))
        return i, j, head, tail, max(head, tail, internal)

    def labels(
        self, decision, atr, sell, end_bound, *, include_expiry=True, entry_index=None
    ):
        win = self.window(
            decision, end_bound, include_expiry=include_expiry, entry_index=entry_index
        )
        if win is None:
            return {}, {}, {}
        i, j, head, tail, gap = win
        b, a, t = self.bid[i:j], self.ask[i:j], self.t[i:j]
        prefix_i = max(i - 1, 0)
        spread_before = (
            (self.ask[prefix_i] - self.bid[prefix_i]) / 10
            if prefix_i < i and self.t[prefix_i] >= decision * 1000 - 60000
            else None
        )
        q = np.quantile((a - b) / 10, [0.5, 0.9, 0.95])
        details = {
            "entry_ms": int(t[0]),
            "entry_delay_ms": head,
            "last_ms": int(t[-1]),
            "expiry_freshness_ms": tail,
            "path_ms": int(t[-1] - t[0]),
            "max_gap_ms": gap,
            "entry_bid": b[0] / 10,
            "entry_ask": a[0] / 10,
            "entry_spread": (a[0] - b[0]) / 10,
            "preceding_spread": spread_before,
            "quote_count": len(t),
            "path_spread_median": q[0],
            "path_spread_p90": q[1],
            "path_spread_p95": q[2],
        }
        if not np.isfinite(atr) or atr <= 0:
            return details, {}, {}
        results = []
        for recorded in (False, True):
            # Represent signed movements as tick differences plus one exact
            # synthetic shift. Recorded spreads already live on the tick grid.
            shift = 0 if recorded else atr * C2
            if sell:
                entry = b[0] / 10
                delta = b[0] - (a if recorded else b)
            else:
                entry = (a[0] if recorded else b[0]) / 10 + shift
                delta = b - (a[0] if recorded else b[0])
            tick = Decimal("0.1")
            threshold = Decimal(str(atr))
            spread = Decimal(str(shift))
            adverse = Decimal(-int(delta.min())) * tick + spread
            favorable = Decimal(int(delta.max())) * tick - spread
            hit = adverse >= threshold
            sl_ticks = int(
                ((-threshold + spread) / tick).to_integral_value(rounding="ROUND_FLOOR")
            )
            tp_ticks = int(
                ((2 * threshold + spread) / tick).to_integral_value(
                    rounding="ROUND_CEILING"
                )
            )
            sl = np.flatnonzero(delta <= sl_ticks)
            tp = np.flatnonzero(delta >= tp_ticks)
            first, first_ms = "timeout", None
            if len(sl) and len(tp) and t[sl[0]] == t[tp[0]]:
                first, first_ms = "ambiguous_same_ms", int(t[sl[0]])
            elif len(sl) and (not len(tp) or sl[0] < tp[0]):
                first, first_ms = "sl", int(t[sl[0]])
            elif len(tp):
                first, first_ms = "tp", int(t[tp[0]])
            results.append(
                {
                    "mae_atr": float(max(adverse, 0) / threshold),
                    "mfe_atr": float(max(favorable, 0) / threshold),
                    "return": (int(delta[-1]) / 10 - shift) / entry,
                    "hit": hit,
                    "first_observed_threshold": first,
                    "first_observed_threshold_ms": first_ms,
                    "first_observed_adverse_ms": int(t[sl[0]]) if len(sl) else None,
                    "max_observed_adverse": float(adverse),
                }
            )
        return details, *results


def minute_label(bars, at, atr, sell, end_bound):
    if at * 1000 + HORIZON_MS > end_bound or not np.isfinite(atr) or atr <= 0:
        return {}
    i = np.searchsorted(bars["open_time"], at)
    frame = bars["open_time"][i : i + 60]
    if len(frame) != 60 or frame[0] != at or frame[-1] != at + 3540:
        return {}
    start = bars["open"][i] / 10
    spread = atr * C2
    low = bars["low"][i : i + 60].min() / 10
    high = bars["high"][i : i + 60].max() / 10
    close = bars["close"][i + 59] / 10
    if sell:
        adverse = high + spread - start
        favorable = start - (low + spread)
        change = start - (close + spread)
        entry = start
    else:
        entry = start + spread
        adverse = entry - low
        favorable = high - entry
        change = close - entry
    return {
        "hit": bool(max(adverse, 0) / atr >= 1),
        "mae_atr": max(adverse, 0) / atr,
        "mfe_atr": max(favorable, 0) / atr,
        "return": change / entry,
    }
