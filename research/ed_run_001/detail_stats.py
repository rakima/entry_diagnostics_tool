"""Bounded rank, cohort, and weekly-block summaries for ED-RUN-001-B."""

from dataclasses import dataclass

import numpy as np

from .analysis import correlation
from .detail_input import TRADE_FIELDS

WEEK = 7 * 86400
IDX = {name: i for i, name in enumerate(TRADE_FIELDS)}
METRICS = ("mean_r", "win_rate", "tp_rate", "sl_rate", "observed_rate")


def edges(values, probs):
    finite = values[np.isfinite(values)]
    if not len(finite):
        return ()
    bounds = np.unique(np.quantile(finite, probs))
    return tuple(float(v) for v in bounds if finite.min() < v < finite.max())


def assign(values, bounds):
    return np.where(
        np.isfinite(values), np.searchsorted(bounds, values, side="right"), -1
    )


def nonoverlap(times, offset, minutes=60):
    if np.any(np.diff(times) <= 0):
        raise ValueError("Nonoverlap requires sorted unique candidate times")
    kept = np.zeros(len(times), dtype=bool)
    index = offset
    while index < len(times):
        kept[index] = True
        index = int(np.searchsorted(times, times[index] + minutes * 60))
    return kept


def divide(num, denom):
    return float(num / denom) if denom else None


@dataclass(frozen=True)
class Population:
    times: np.ndarray
    trade: np.ndarray
    valid_name: str = "d3_valid"

    def summary(self, mask, *, forward=None, bootstrap=None):
        values = self.trade[mask]
        valid = values[:, IDX[self.valid_name]].astype(bool)
        r = values[valid, IDX["realized_r"]]
        if not np.isfinite(r).all():
            raise ValueError("Valid outcome missing realized R")
        reason = values[valid, IDX["exit_reason"]]
        unknown = values[:, IDX["outcome_unknown"]].astype(bool)
        if self.valid_name == "d2_valid":
            unknown |= values[:, IDX["post_exit_missing"]].astype(bool)
        n = len(values)
        seen = len(r)
        wins = int(np.count_nonzero(r > 0))
        tp = int(np.count_nonzero(reason == 1))
        sl = int(np.count_nonzero(reason == 2))
        timeout = int(np.count_nonzero(reason == 3))
        if tp + sl + timeout != seen:
            raise ValueError("Unclassified observed exit")
        result = {
            "candidates": n,
            "observed": seen,
            "unknown": int(unknown.sum()),
            "observed_rate": divide(seen, n),
            "unknown_rate": divide(unknown.sum(), n),
            "sum_r": float(r.sum()),
            "mean_r": divide(r.sum(), seen),
            "wins": wins,
            "win_rate": divide(wins, seen),
            "tp_rate": divide(tp, seen),
            "sl_rate": divide(sl, seen),
            "timeout_rate": divide(timeout, seen),
            "pf": divide(r[r > 0].sum(), -r[r < 0].sum()),
        }
        if forward is not None:
            for index, h in enumerate((5, 15, 30, 60, 120)):
                sample = forward[mask, index, :]
                group = sample[sample[:, 0] == 1]
                result[f"forward_{h}_n"] = len(group)
                eligible = np.count_nonzero(np.isfinite(sample[:, 0]))
                result[f"forward_{h}_candidates"] = int(eligible)
                result[f"forward_{h}_valid_rate"] = divide(len(group), eligible)
                for col, name in enumerate(
                    ("bid_return", "directional_return", "mfe", "mae"), 1
                ):
                    result[f"{name}_{h}"] = divide(group[:, col].sum(), len(group))
        if bootstrap is not None:
            weeks = weekly(self.times[mask], valid, r, reason)
            dist = bootstrap.single(weeks)
            result.update(
                weeks=int(np.count_nonzero(weeks[:, 1])),
                mean_r_ci_low=dist[0, 0],
                mean_r_ci_high=dist[1, 0],
                win_rate_ci_low=dist[0, 1],
                win_rate_ci_high=dist[1, 1],
            )
        return result

    def week_totals(self, mask):
        values = self.trade[mask]
        valid = values[:, IDX[self.valid_name]].astype(bool)
        r = values[valid, IDX["realized_r"]]
        reason = values[valid, IDX["exit_reason"]]
        return weekly(self.times[mask], valid, r, reason)


def weekly(at, valid, r, reason):
    weeks = (at + 3 * 86400) // WEEK
    origin = (1609459200 + 3 * 86400) // WEEK
    w = weeks - origin
    if np.any((w < 0) | (w >= 263)):
        raise ValueError("Week outside registered study")
    obs = w[valid]
    return np.array(
        [
            np.bincount(w, minlength=263),
            np.bincount(obs, minlength=263),
            np.bincount(obs, weights=r, minlength=263),
            np.bincount(obs, weights=r > 0, minlength=263),
            np.bincount(obs, weights=reason == 1, minlength=263),
            np.bincount(obs, weights=reason == 2, minlength=263),
        ]
    ).T


def rates(sums):
    sums = np.asarray(sums)
    x = sums[..., (2, 3, 4, 5, 1)]
    denom = sums[..., (1, 1, 1, 1, 0)]
    return np.divide(
        x, denom, out=np.full_like(x, np.nan, dtype=float), where=denom > 0
    )


class Bootstrap:
    def __init__(self, config):
        self.draws = config["draws"]
        self.minimum = config["minimum_weeks"]
        self.seed = config["seed"]
        self.weights = {}

    def resampling(self, n):
        if n not in self.weights:
            rng = np.random.default_rng(self.seed)
            sample = rng.integers(n, size=(self.draws, n))
            packed = sample + n * np.arange(self.draws)[:, None]
            self.weights[n] = np.bincount(
                packed.ravel(), minlength=self.draws * n
            ).reshape(self.draws, n)
        return self.weights[n]

    def single(self, weeks):
        seen = np.count_nonzero(weeks[:, 1])
        if seen < self.minimum:
            return np.full((2, len(METRICS)), np.nan)
        active = weeks[weeks[:, 1] > 0]
        return np.nanquantile(
            rates(self.resampling(len(active)) @ active), (0.025, 0.975), axis=0
        )

    def contrast(self, left, right):
        shared = int(np.count_nonzero((left[:, 1] > 0) & (right[:, 1] > 0)))
        estimate = rates(left.sum(axis=0)) - rates(right.sum(axis=0))
        result = {
            "left_n": int(left[:, 0].sum()),
            "right_n": int(right[:, 0].sum()),
            "left_observed": int(left[:, 1].sum()),
            "right_observed": int(right[:, 1].sum()),
            "observed_common_weeks": shared,
            "common_support": "adequate_weeks"
            if shared >= self.minimum
            else "insufficient_weeks",
        }
        ci = np.full((2, len(METRICS)), np.nan)
        if shared >= self.minimum:
            active = (left[:, 0] + right[:, 0]) > 0
            weights = self.resampling(np.count_nonzero(active))
            ci = np.nanquantile(
                rates(weights @ left[active]) - rates(weights @ right[active]),
                (0.025, 0.975),
                axis=0,
            )
        for i, name in enumerate(METRICS):
            scale = 1 if i == 0 else 100
            key = f"{name}_diff" if i == 0 else f"{name}_diff_pp"
            result.update(
                {
                    key: estimate[i] * scale,
                    f"{key}_low": ci[0, i] * scale,
                    f"{key}_high": ci[1, i] * scale,
                }
            )
        result["mean_r_direction"] = (
            "positive"
            if estimate[0] > 0
            else "negative"
            if estimate[0] < 0
            else "flat"
            if np.isfinite(estimate[0])
            else "unavailable"
        )
        return result


def distribution(values):
    filtered = values[np.isfinite(values)]
    return {
        "feature_n": len(filtered),
        "feature_missing": len(values) - len(filtered),
        "missing_rate": divide(len(values) - len(filtered), len(values)),
        **{
            name: (float(fn(filtered)) if len(filtered) else None)
            for name, fn in (
                ("minimum", np.min),
                ("q25", lambda v: np.quantile(v, 0.25)),
                ("median", np.median),
                ("q75", lambda v: np.quantile(v, 0.75)),
                ("maximum", np.max),
                ("feature_mean", np.mean),
                ("std", np.std),
            )
        },
    }


def point_bins(values, maxima):
    finite = np.isfinite(values) & np.isfinite(maxima) & (maxima > 0)
    ratios = np.divide(values, maxima, out=np.zeros_like(values), where=finite)
    return np.select(
        [~finite, np.isclose(ratios, 0), np.isclose(ratios, 1)],
        [-1, 0, 5],
        default=1 + np.searchsorted((0.25, 0.5, 0.75), ratios),
    )


def named_correlations(values):
    names = list(values)
    for i, name in enumerate(names):
        for other in names[i + 1 :]:
            n, p, s = correlation(values[name], values[other])
            yield name, other, n, p, s
