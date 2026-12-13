"""Preregistered prediction metrics, applicability and missing-outcome bounds."""

import numpy as np

from research.ed_run_001.detail_stats import IDX, Population, assign, divide
from research.ed_run_005.statistics import corr, describe, holm, inference, weekly

from .core import LEVELS, QUANTILES, bounds, risk_bounds


def clean(v):
    if isinstance(v, np.generic):
        v = v.item()
    return None if isinstance(v, float) and not np.isfinite(v) else v


class Tables(dict):
    def add(self, name, **fields):
        self.setdefault(name, []).append({k: clean(v) for k, v in fields.items()})


def calibration(t, table, ctx, observed, pred, bins, mask=None):
    mask = np.ones(len(observed), dtype=bool) if mask is None else mask
    valid = mask & np.isfinite(observed) & np.isfinite(pred)
    bias = divide((pred[valid] - observed[valid]).sum(), valid.sum())
    total = 0.0
    codes = assign(pred, bins)
    for k in np.unique(codes[mask]):
        m = mask & (codes == k)
        f = m & valid
        e = divide((pred[f] - observed[f]).sum(), f.sum())
        if e is not None:
            total += abs(e) * f.sum()
        t.add(
            table,
            **ctx,
            bin=int(k),
            edges=str(tuple(float(v) for v in bins)),
            candidates=int(m.sum()),
            observed=int(f.sum()),
            observed_rate=divide(f.sum(), m.sum()),
            mean_forecast=divide(pred[f].sum(), f.sum()),
            mean_actual=divide(observed[f].sum(), f.sum()),
            actual_p10=float(np.quantile(observed[f], 0.1)) if f.any() else None,
            actual_p90=float(np.quantile(observed[f], 0.9)) if f.any() else None,
            bias=e,
        )
    return {"n": int(valid.sum()), "bias": bias, "ece": divide(total, valid.sum())}


def groups(t, ctx, x, y, p, lo, hi, status):
    at = x["at"]
    obs = np.isfinite(y)
    low = p <= lo if lo < hi else np.zeros(len(p), dtype=bool)
    high = p >= hi if lo < hi else np.zeros(len(p), dtype=bool)
    base = Population(at, x["trade"][:, 2])
    trial = {
        "low": low,
        "high": high,
        "all": np.ones(len(y), dtype=bool),
        "in_domain": status == 0,
        "outside": status != 0,
        "exclude_low_ATR": np.isfinite(x["F15"]) & (x["F15"] >= 0.6),
    }
    for name, m in trial.copy().items():
        if name in ("low", "high"):
            trial[name + "_exclude_low_ATR"] = m & trial["exclude_low_ATR"]
    outcomes = {}
    for name, m in trial.items():
        n, o, h = int(m.sum()), int((m & obs).sum()), int((m & obs & (y == 1)).sum())
        edges = bounds(n, o, h)
        d2 = int((m & (x["trade"][:, 2, IDX["d2_valid"]] == 1)).sum())
        d3 = int((m & (x["trade"][:, 2, IDX["d3_valid"]] == 1)).sum())
        t.add(
            "risk_groups",
            **ctx,
            risk=name,
            threshold_low=lo,
            threshold_high=hi,
            candidates=n,
            observed_path=o,
            observed_d2=d2,
            observed_d3=d3,
            exceedances=h,
            path_rate=divide(o, n),
            d2_rate=divide(d2, n),
            d3_rate=divide(d3, n),
            observed_exceedance_rate=divide(h, o),
            risk_lower=edges[0],
            risk_upper=edges[1],
            candidate_retained=divide(n, len(y)),
            threshold_ties=int((m & ((p == lo) | (p == hi))).sum()),
        )
        outcomes[name] = [n, o, h, *edges]
        if name in ("low", "high"):
            for cost in range(5):
                s = Population(at, x["trade"][:, cost])
                common = (
                    m
                    & (base.trade[:, IDX["d3_valid"]] == 1)
                    & (s.trade[:, IDX["d3_valid"]] == 1)
                )
                t.add(
                    "cost",
                    **ctx,
                    risk=name,
                    cost=cost,
                    **s.summary(m),
                    common=int(common.sum()),
                    paired_delta=divide(
                        (
                            s.trade[common, IDX["realized_r"]]
                            - base.trade[common, IDX["realized_r"]]
                        ).sum(),
                        common.sum(),
                    ),
                )
    lower, upper = risk_bounds(outcomes["low"][3:], outcomes["high"][3:])
    t.add(
        "identification",
        **ctx,
        lower=lower,
        upper=upper,
        identified=lower is not None and lower > 0,
    )
    mask = obs & (low | high)
    blocks = weekly(
        at[mask], low[mask], low[mask] * y[mask], high[mask], high[mask] * y[mask]
    )
    return {
        "low": outcomes["low"],
        "high": outcomes["high"],
        "all": outcomes["all"],
        "week": blocks.tolist(),
    }


def risk_inference(folds):
    blocks = [np.asarray(row["week"], dtype=float).reshape(-1, 4) for row in folds]
    counts = [g.sum(axis=0) for g in blocks]
    low = np.sum([r["low"][:3] for r in folds], axis=0)
    high = np.sum([r["high"][:3] for r in folds], axis=0)
    l, u = risk_bounds(bounds(*map(int, low)), bounds(*map(int, high)))

    def effect(c):
        with np.errstate(divide="ignore", invalid="ignore"):
            return c[..., 3] / c[..., 2] - c[..., 1] / c[..., 0]

    positive = int(sum(effect(c) > 0 for c in counts))
    estimate = effect(np.sum(counts, axis=0))
    lo = hi = None
    if all(min((w[:, 0] > 0).sum(), (w[:, 2] > 0).sum()) >= 20 for w in blocks):
        rng = np.random.default_rng(104729)
        draws = sum(
            w[rng.integers(len(w), size=(2000, len(w)))].sum(axis=1) for w in blocks
        )
        lo, hi = np.nanquantile(effect(draws), [0.025, 0.975])
    return {
        "difference": estimate,
        "positive_folds": positive,
        "ci_low": lo,
        "ci_high": hi,
        "identified_lower": l,
        "identified_upper": u,
        "B": bool(lo is not None and lo > 0 and estimate >= 0.1 and positive >= 2),
        "E": bool(l is not None and l > 0),
    }


def decide(units, t):
    primary = []
    axes = []
    for symbol, side in sorted({(r["symbol"], r["side"]) for r in units}):
        u = [r for r in units if (r["symbol"], r["side"]) == (symbol, side)]
        for base, model in (("V0", "V1"), ("V0", "V2"), ("V1", "V2")):
            f = inference([r["pair"][f"{base}/{model}"] for r in u], "brier")
            if symbol == "US100":
                primary.append(
                    {
                        "symbol": symbol,
                        "side": side,
                        "baseline": base,
                        "model": model,
                        **f,
                    }
                )
        for name in ("V1", "V2"):
            selected = [r["risk"][name] for r in u]
            info = risk_inference(selected)
            c = [r["cal"][name] for r in u]
            n = sum(g["n"] for g in c)
            pool_bias = divide(sum(g["n"] * (g["bias"] or 0) for g in c), n)
            # Aligned, fold-specific bins define the pooled weighted ECE.
            pool_ece = divide(sum(g["n"] * (g["ece"] or 0) for g in c), n)
            C = all(
                g["bias"] is not None and abs(g["bias"]) <= 0.05 and g["ece"] <= 0.05
                for g in c
            )
            D = all(
                g["all"][1] >= 0.7 * g["all"][0]
                and all(
                    g[k][0] > 0 and g[k][1] >= 0.6 * g[k][0] for k in ("low", "high")
                )
                for g in selected
            )
            axes.append(
                {
                    "symbol": symbol,
                    "side": side,
                    "model": name,
                    **info,
                    "C": C,
                    "D": D,
                    "pooled_bias": pool_bias,
                    "pooled_ece": pool_ece,
                }
            )
    if len(primary) != 6:
        raise ValueError("Holm family must contain exactly six")
    for r, p in zip(primary, holm([g["p"] for g in primary]), strict=True):
        material = (r.get("improvement") or 0) >= (
            0.0025 if r["baseline"] == "V1" else 0.005
        )
        t.add(
            "qualification",
            **r,
            adjusted_p=p,
            material=material,
            statistical=p < 0.05,
            passed=bool(material and p < 0.05 and r["positive_folds"] >= 2),
        )
    for r in axes:
        found = [
            q
            for q in t["qualification"]
            if q["symbol"] == r["symbol"]
            and q["side"] == r["side"]
            and q["model"] == r["model"]
        ]
        A = all(q["passed"] for q in found) if found else None
        t.add(
            "diagnostic_axes", **r, A=A, eligible=bool(A and all(r[k] for k in "BCDE"))
        )


def bracket(q, p, tolerance=1e-10):
    """Necessary inequalities at strict brackets; equality permits mass at q."""
    target = 1 - np.asarray(QUANTILES)
    below = np.where(
        np.asarray(LEVELS)[None, None, :] < q[:, :, None] - tolerance,
        p[:, None, :],
        np.inf,
    )
    above = np.where(
        np.asarray(LEVELS)[None, None, :] > q[:, :, None] + tolerance,
        p[:, None, :],
        -np.inf,
    )
    low = np.maximum(target - np.min(below, axis=2), 0)
    high = np.maximum(np.max(above, axis=2) - target, 0)
    return np.maximum(low, high), np.isclose(
        q[:, :, None], LEVELS, rtol=0, atol=tolerance
    ).any(axis=2)


def sample_audit(t, ctx, x, y, train, sample):
    chosen = np.zeros(len(y), dtype=bool)
    chosen[sample] = True
    at = x["at"]
    labels = {
        "month": at.astype("datetime64[s]").astype("datetime64[M]").astype(str),
        "hour": at // 3600 % 24,
        "ATR": assign(x["F15"], (0.6, 1.8)),
    }
    for kind, m in (("full", train & np.isfinite(y)), ("sample", chosen)):
        for axis, groups0 in labels.items():
            for v in np.unique(groups0[m]):
                f = m & (groups0 == v)
                t.add(
                    "sample_audit",
                    **ctx,
                    scope=kind,
                    axis=axis,
                    group=str(v),
                    weeks=len(np.unique((at[f] + 3 * 86400) // 604800)),
                    **describe(y[f]),
                )


def quant_metrics(t, ctx, at, x, y, q, base, prob):
    crossing = np.any(np.diff(q, axis=1) < 0, axis=1)
    error, equal = bracket(q, prob)
    t.add(
        "quantile_shape",
        **ctx,
        candidates=len(y),
        crossings=int(crossing.sum()),
        negative=int((q < 0).sum()),
        mean_q90_q50=float(np.mean(q[:, 2] - q[:, 0])),
    )
    for i, u in enumerate(QUANTILES):
        for axis, groups0 in (
            ("all", np.zeros(len(y), dtype=int)),
            ("ATR", assign(x["F15"], (0.6, 1.8))),
            ("hour", at // 3600 % 24),
        ):
            for k in np.unique(groups0):
                m = groups0 == k
                v = m & np.isfinite(y)
                d = y[v] - q[v, i]
                b = y[v] - base[v, i]
                pm = divide(np.maximum(u * d, (u - 1) * d).sum(), v.sum())
                pb = divide(np.maximum(u * b, (u - 1) * b).sum(), v.sum())
                cover = divide((d <= 0).sum(), len(d))
                t.add(
                    "quantile",
                    **ctx,
                    quantile=u,
                    axis=axis,
                    group=int(k),
                    candidates=int(m.sum()),
                    observed=int(v.sum()),
                    observed_rate=divide(v.sum(), m.sum()),
                    pinball=pm,
                    baseline=pb,
                    delta=pb - pm if pb is not None else None,
                    coverage=cover,
                    coverage_error=cover - u if cover is not None else None,
                )
        t.add(
            "quantile_probability",
            **ctx,
            quantile=u,
            candidates=len(y),
            equal_level=int(equal[:, i].sum()),
            violations=int((error[:, i] > 0).sum()),
            mean_severity=float(np.mean(error[:, i])),
            max_severity=float(np.max(error[:, i], initial=0)),
        )


def room_metrics(t, ctx, y, p, bins):
    mask = np.isfinite(y) & np.isfinite(p)
    d = y[mask] - p[mask]
    t.add(
        "room",
        **ctx,
        observed=int(mask.sum()),
        rmse=np.sqrt(np.mean(d * d)),
        mae=np.mean(np.abs(d)),
        spearman=corr(y, p, True)[0],
    )
    calibration(t, "room_calibration", ctx, y, p, bins)
