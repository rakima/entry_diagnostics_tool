"""Paired inference and target diagnostics."""

import numpy as np
from scipy.stats import rankdata

from research.ed_run_001.analysis import year_start
from research.ed_run_001.data import OOS
from research.ed_run_001.detail_stats import nonoverlap

SEED = 104729
DRAWS = 2000


def period(at, start, end, horizon):
    if end > OOS or np.any(at >= OOS):
        raise ValueError("2026 final OOS is sealed")
    return (at >= start) & (at < end) & (at + horizon * 60 <= end)


def splits(at, year, h):
    from datetime import UTC, datetime

    start, middle, boundary, end = (
        year_start(y) for y in (year - 2, year - 1, year, year + 1)
    )
    july = int(datetime(year - 1, 7, 1, tzinfo=UTC).timestamp())
    return [
        (period(at, start, middle, h), period(at, middle, july, h)),
        (period(at, start, july, h), period(at, july, boundary, h)),
        (period(at, start, boundary, h), period(at, boundary, end, h)),
    ]


def ratios(mfe, mae):
    total = mfe + mae
    return (
        total,
        mfe - mae,
        np.divide(
            mfe,
            total,
            out=np.full(len(total), np.nan),
            where=(total > 0) & (mfe >= 0) & (mae >= 0),
        ),
    )


def corr(x, y, rank=False):
    m = np.isfinite(x) & np.isfinite(y)
    a, b = x[m], y[m]
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None, int(m.sum())
    if rank:
        a, b = rankdata(a), rankdata(b)
    return float(np.corrcoef(a, b)[0, 1]), int(m.sum())


def describe(x):
    x = x[np.isfinite(x)]
    if not len(x):
        return {"observed": 0}
    return {
        "observed": len(x),
        "mean": float(x.mean()),
        "std": float(x.std()),
        "zero_rate": float((x == 0).mean()),
        **{f"p{q}": float(np.percentile(x, q)) for q in (0, 5, 25, 50, 75, 95, 100)},
    }


def weekly(at, *values):
    _, group = np.unique((at + 3 * 86400) // 604800, return_inverse=True)
    return np.column_stack([np.bincount(group, weights=v) for v in values])


def losses(y, p, metric):
    if metric == "rmse":
        return (y - p) ** 2
    if metric == "brier":
        return (y - p[:, 1]) ** 2
    return -np.log(np.maximum(p[np.arange(len(y)), y.astype(int)], 1e-15))


def inference(pools, metric):
    pools = [np.asarray(p).reshape(-1, 3) for p in pools]

    def reduce(rows):
        a = rows[..., 1:] / rows[..., 0, None]
        return np.sqrt(a) if metric == "rmse" else a

    n = sum(len(x) for x in pools)
    if not n:
        return {"p": 1.0, "positive_folds": 0, "defined": False}
    point = reduce(sum(p.sum(axis=0) for p in pools))
    base, model = point
    diff = base - model
    positive = sum(np.diff(reduce(p.sum(axis=0)))[0] < 0 for p in pools if len(p))
    weeks = [len(p) for p in pools]
    defined = len(pools) == 3 and min(weeks) >= 20 and base > 0
    result = {
        "baseline_loss": base,
        "model_loss": model,
        "improvement": 1 - model / base if base > 0 else None,
        "positive_folds": positive,
        "weeks": str(weeks),
        "defined": defined,
        "p": 1.0,
    }
    if defined:
        rng = np.random.default_rng(SEED)
        sampled = sum(
            p[rng.integers(len(p), size=(DRAWS, len(p)))].sum(axis=1) for p in pools
        )
        delta = -np.diff(reduce(sampled), axis=1)[:, 0]
        result.update(
            p=(1 + int((delta - diff >= diff).sum())) / (DRAWS + 1),
            ci_low=float(np.quantile(delta, 0.025)),
            ci_high=float(np.quantile(delta, 0.975)),
        )
    return result


def holm(values):
    order = np.argsort(values, kind="stable")
    out = np.empty(len(values))
    out[order] = np.minimum(
        1,
        np.maximum.accumulate(
            np.asarray(values)[order] * (len(values) - np.arange(len(values)))
        ),
    )
    return out


def mean_ci(at, value):
    m = np.isfinite(value)
    w = weekly(at[m], np.ones(m.sum()), value[m])
    if len(w) < 20:
        return {"mean_ci_low": None, "mean_ci_high": None, "observed_weeks": len(w)}
    rng = np.random.default_rng(SEED)
    r = w[rng.integers(len(w), size=(DRAWS, len(w)))].sum(axis=1)
    lo, hi = np.quantile(r[:, 1] / r[:, 0], (0.025, 0.975))
    return {
        "mean_ci_low": float(lo),
        "mean_ci_high": float(hi),
        "observed_weeks": len(w),
    }


def lag_check(at, values, h):
    m = np.isfinite(values)
    adjacent = (np.diff(at) == 300) & m[1:] & m[:-1]
    r, n = corr(values[:-1][adjacent], values[1:][adjacent])
    idx = np.flatnonzero(m)
    kept = idx[nonoverlap(at[idx], 0, minutes=h)]
    r2, n2 = corr(values[kept[:-1]], values[kept[1:]])
    return {
        "lag_5m": r,
        "lag_5m_pairs": n,
        "nonoverlap_serial": r2,
        "nonoverlap_pairs": n2,
    }
