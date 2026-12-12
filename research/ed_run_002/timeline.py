"""Causal M5 episode state, shared across cost scenarios."""

from dataclasses import dataclass

import numpy as np

from research.ed_run_001.data import OOS

from .strategy import FAIL, PASS, UNKNOWN


@dataclass(frozen=True)
class Swing:
    opened: int
    confirmed: int
    price: float


def waves(opened, closed, high, low, close, direction):
    """Match the live pivot comparison and trailing 65-bar structure window."""
    if (
        np.any(closed > OOS)
        or np.any(closed != opened + 300)
        or np.any(np.diff(opened) <= 0)
    ):
        raise ValueError("Invalid direct M5 dates")
    upper, lower = [], []
    sign = 1 if direction == "BUY" else -1
    for i, at in enumerate(closed):
        j = i - 2
        if i >= 4:
            if high[j] > max(high[j - 2 : j]) and high[j] >= max(high[j + 1 : i + 1]):
                upper.append((j, Swing(int(opened[j]), int(at), float(high[j]))))
            if low[j] < min(low[j - 2 : j]) and low[j] <= min(low[j + 1 : i + 1]):
                lower.append((j, Swing(int(opened[j]), int(at), float(low[j]))))
        minimum = i - 62
        for points in (upper, lower):
            while points and points[0][0] < minimum:
                points.pop(0)
        ends, starts = (upper, lower) if sign > 0 else (lower, upper)
        end = ends[-1] if ends else None
        start = next((p for p in reversed(starts) if end and p[0] < end[0]), None)
        if start and sign * (end[1].price - start[1].price) > 0:
            yield int(at), (start[1], end[1]), sign * (close[i] - start[1].price) < 0
        else:
            yield int(at), None, False


AGE_NAMES = ("0", "1", "2-3", "4-6", "7-12", "13+", "unknown")


def age_band(age):
    return AGE_NAMES[
        6 if age is None else sum(age >= edge for edge in (1, 2, 4, 7, 13))
    ]


@dataclass
class Episodes:
    previous: int | None = None
    trend_known_off: bool = False
    trend: tuple | None = None
    pullback: tuple | None = None
    first_reversal: tuple | None = None
    first_b3: tuple | None = None
    latest_b3: tuple | None = None
    wave: tuple | None = None
    broken: bool = False
    pullback_known_off: bool = False
    index: int = 0
    previous_b3: int = UNKNOWN

    def clear_pullback(self):
        self.pullback = self.first_reversal = self.first_b3 = self.latest_b3 = None
        self.previous_b3 = UNKNOWN

    def step(self, at, trend, retracement, reversal, b3, wave, broken):
        if at >= OOS or (self.previous is not None and at <= self.previous):
            raise ValueError("Timeline is unordered or outside research dates")
        gap = self.previous is not None and at != self.previous + 300
        reason = "data_gap" if gap else None
        if gap or trend == UNKNOWN:
            self.trend = None
            self.trend_known_off = self.pullback_known_off = False
            self.wave = None
            self.broken = False
            self.clear_pullback()
        self.previous = at
        self.index += 1
        now = (at, self.index)
        updated = wave != self.wave
        if updated:
            self.clear_pullback()
            self.pullback_known_off = self.wave is not None and not gap
            self.broken = False
            self.wave = wave
            reason = reason or "swing_update"
        if trend != PASS:
            self.trend = None
            self.trend_known_off = trend == FAIL
            self.pullback_known_off = trend == FAIL
            self.clear_pullback()
            reason = reason or (
                "trend_ended" if trend == FAIL else "trend_unobservable"
            )
        else:
            if self.trend is None:
                self.trend = (*now, self.trend_known_off)
            if broken:
                self.broken = True
            if (
                self.broken
                or wave is None
                or not np.isfinite(retracement)
                or retracement <= 0
            ):
                self.clear_pullback()
                self.pullback_known_off = bool(
                    np.isfinite(retracement) and retracement <= 0
                )
                reason = reason or (
                    "structure_break"
                    if self.broken
                    else "pullback_ended"
                    if self.pullback_known_off
                    else "pullback_unobservable"
                )
            elif self.pullback is None:
                self.pullback = (*now, self.pullback_known_off)

        event = "none"
        if self.pullback is not None:
            if reversal == 1 and self.first_reversal is None:
                self.first_reversal = now
            if b3 == PASS:
                if self.first_b3 is None:
                    event = "first_observed"
                elif self.previous_b3 == FAIL:
                    event = "reestablished"
                else:
                    event = "continuation"
                self.first_b3 = self.first_b3 or now
                self.latest_b3 = now
            elif self.first_b3 is not None:
                event = "continuation"
        self.previous_b3 = b3
        unknown = (
            self.trend is not None
            and not self.trend[2]
            or self.pullback is not None
            and not self.pullback[2]
        )
        row = {
            "trend_episode_id": self.trend[0] if self.trend else None,
            "pullback_episode_id": self.pullback[0] if self.pullback else None,
            "state": "pullback"
            if self.pullback
            else "trend"
            if self.trend
            else "unobservable"
            if trend == UNKNOWN
            else "outside",
            "reason": reason,
            "swing_updated": updated,
            "gap": gap,
            "start_unknown": unknown,
            "b3_event": event,
            "b3_current": int(b3),
        }
        for name, stamp in (
            ("trend_start", self.trend),
            ("pullback_start", self.pullback),
            ("first_reversal", self.first_reversal),
            ("first_b3", self.first_b3),
            ("latest_b3", self.latest_b3),
        ):
            known = stamp is not None and (len(stamp) == 2 or stamp[2])
            row[name + "_time"] = stamp[0] if known else None
            row[name + "_seconds"] = at - stamp[0] if known else None
            row[name + "_bars"] = self.index - stamp[1] if known else None
        # An observed first B3 may follow an unobserved start of the same episode.
        row["b3_age"] = age_band(row["first_b3_bars"] if not unknown else None)
        for name, swing in zip(("base", "tip"), wave or (None, None), strict=True):
            row[name + "_open"] = swing.opened if swing else None
            row[name + "_confirmed"] = swing.confirmed if swing else None
            row[name + "_price"] = swing.price if swing else None
        return row
