"""Causal breakout and reversal episode tracking."""

from dataclasses import dataclass

import numpy as np

from research.ed_run_001.data import OOS
from research.ed_run_002.strategy import PASS, UNKNOWN


@dataclass
class Tracker:
    previous: int | None = None
    index: int = 0
    k_start: int | None = None
    k_index: int = 0
    k_level: int | None = None
    k_inside: bool = False
    r_start: int | None = None
    r_index: int = 0
    r_extreme: int | None = None
    r_previous: int = UNKNOWN
    r_structure_previous: float = 0
    r_confirmed: bool = False

    def step(
        self,
        at,
        k2,
        level,
        close,
        r1,
        r2,
        reversal,
        ema,
        adverse,
        prior_adverse,
        structure,
    ):
        if at >= OOS or (self.previous is not None and at <= self.previous):
            raise ValueError("Episode dates are unordered or outside research")
        self.index += 1
        gap = self.previous is not None and at != self.previous + 300
        unknown = self.previous is None or gap
        self.previous = at
        ke = re = kr = rr = ""
        if gap or not np.isfinite(close) or k2 == UNKNOWN:
            self.k_start = None
            kr = "gap" if gap else "unobservable"
        elif self.k_start is not None and self.index - self.k_index > 12:
            self.k_start = None
            kr = "expiry"
        if self.k_start is not None and k2 == PASS and level != self.k_level:
            self.k_start = None
            kr = "new_level"
        if self.k_start is None and k2 == PASS and np.isfinite(close):
            self.k_start, self.k_index = at, self.index
            self.k_level, self.k_inside = int(level), False
            ke = "new_level" if kr == "new_level" else "initial"
        elif self.k_start is not None:
            inside = close <= self.k_level
            ke = "rebreak" if self.k_inside and not inside else "continuation"
            self.k_inside = inside

        if gap or not np.isfinite(ema) or reversal == UNKNOWN:
            self.r_start = None
            rr = "gap" if gap else "unobservable"
        elif self.r_start is not None:
            if self.index - self.r_index > 12:
                rr = "expiry"
            elif adverse < self.r_extreme:
                rr = "adverse_extreme"
            elif ema >= 0:
                rr = "ema_return"
            if rr:
                self.r_start = None
        transfer = (
            UNKNOWN
            if rr in ("gap", "unobservable")
            or (self.r_start is not None and not np.isfinite(structure))
            else 0
        )
        if self.r_start is None:
            if r2 == PASS and np.isfinite(prior_adverse) and np.isfinite(ema):
                self.r_start, self.r_index = at, self.index
                self.r_extreme = int(prior_adverse)
                self.r_confirmed = False
                re = "initial"
                if adverse < self.r_extreme or ema >= 0:
                    rr = "adverse_extreme" if adverse < self.r_extreme else "ema_return"
            elif r1 == PASS:
                re = "setup"
        else:
            re = (
                "reversal_again"
                if reversal == PASS and self.r_previous == 0
                else "continuation"
            )
            if (
                structure == 1
                and self.r_structure_previous == 0
                and not self.r_confirmed
            ):
                transfer = 1
                self.r_confirmed = True
        self.r_previous = reversal
        self.r_structure_previous = structure
        row = {
            "k_event": ke,
            "r_event": re,
            "k_reason": kr,
            "r_reason": rr,
            "k_start": self.k_start,
            "r_start": self.r_start,
            "r_setup_time": self.r_start - 300
            if self.r_start is not None
            else at - 300
            if r1 == PASS
            else None,
            "k2_current": int(k2),
            "r1_current": int(r1),
            "r2_current": int(r2),
            "k_level": self.k_level if self.k_start is not None else None,
            "r_extreme": self.r_extreme if self.r_start is not None else None,
            "k_age": self.index - self.k_index if self.k_start is not None else None,
            "r_age": self.index - self.r_index if self.r_start is not None else None,
            "k_seconds": at - self.k_start if self.k_start is not None else None,
            "r_seconds": at - self.r_start if self.r_start is not None else None,
            "structure_transfer": transfer,
            "gap": gap,
            "start_unknown": unknown or kr == "unobservable" or rr == "unobservable",
        }
        if re == "initial" and rr in ("adverse_extreme", "ema_return"):
            self.r_start = None
        return row
