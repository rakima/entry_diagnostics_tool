"""Prediction, selection and paired week-block evaluation."""

import numpy as np
from scipy.stats import rankdata

from research.ed_run_001.detail_stats import IDX, Population, assign, divide, nonoverlap

from .models import PRIMARY, gate, top


def observed(trade):
    valid = trade[:, 0, IDX["d3_valid"]] == 1
    return np.where(valid, trade[:, 0, IDX["realized_r"]], np.nan)


def error(y, p, mask):
    mask = mask & np.isfinite(y) & np.isfinite(p)
    d = y[mask] - p[mask]
    return int(mask.sum()), float(d @ d)


def corr(x, y, rank=False):
    good = np.isfinite(x) & np.isfinite(y)
    a, b = x[good], y[good]
    if len(a) < 2 or a.min() == a.max() or b.min() == b.max():
        return None
    if rank:
        a, b = rankdata(a), rankdata(b)
    return float(np.corrcoef(a, b)[0, 1])


def week_sum(at, *values):
    w = (at + 3 * 86400) // 604800
    _, inv = np.unique(w, return_inverse=True)
    return np.column_stack([np.bincount(inv, weights=v) for v in values])


def paired_errors(at, y, p, q):
    valid = np.isfinite(y) & np.isfinite(p) & np.isfinite(q)
    return week_sum(
        at[valid],
        np.ones(valid.sum()),
        (y[valid] - p[valid]) ** 2,
        (y[valid] - q[valid]) ** 2,
    )


def block_draw(pool, rng):
    active = pool[pool[:, 0] > 0]
    if not len(active):
        return np.zeros((2000, pool.shape[1]))
    n = len(active)
    return active[rng.integers(n, size=(2000, n))].sum(axis=1)


def evaluate(x, pred, thresholds, references, name, fold):
    y = observed(x["trade2"])
    at = x["at"]
    main = Population(at, x["trade2"][:, 0])
    all_rows = np.ones(len(at), dtype=bool)
    n, sse = error(y, pred, all_rows)
    valid = np.isfinite(y) & np.isfinite(pred)
    calibration = {}
    if valid.sum() > 1 and np.std(pred[valid]) > 0:
        slope, intercept = np.polyfit(pred[valid], y[valid], 1)
        calibration = {"outer_slope": float(slope), "outer_intercept": float(intercept)}
    perf = {
        "observed": n,
        "rmse": np.sqrt(sse / n) if n else None,
        "mae": divide(np.abs(y[valid] - pred[valid]).sum(), n),
        "spearman": corr(pred, y, True),
        "all": len(at),
        **calibration,
    }
    result = {"prediction": [perf]}
    allowed = gate(x) if name == "M2" else all_rows
    selection = top(pred, thresholds[1]) & allowed
    subsets = {
        f"fixed_{pct}": top(pred, q) & allowed
        for pct, q in zip((20, 10, 5), thresholds, strict=True)
    }
    if name != "M0_raw":
        subsets["positive"] = np.isfinite(pred) & (pred > 0) & allowed
    for pct in (20, 10, 5):
        usable = pred[np.isfinite(pred)]
        if len(usable):
            subsets[f"rank_{pct}"] = (
                top(pred, np.quantile(usable, 1 - pct / 100)) & allowed
            )
    m0 = references["M0_raw"]
    if selection.any() and np.isfinite(m0).any():
        unique = np.sort(m0[np.isfinite(m0)])
        cut = unique[max(0, len(unique) - selection.sum())]
        subsets["m0_matched_rate"] = top(m0, cut)
    result["selection"] = [
        {"rule": key, **main.summary(mask)} for key, mask in subsets.items()
    ]
    result["calibration"] = []
    bins = assign(pred, thresholds)
    for group in np.unique(bins):
        mask = bins == group
        mean = divide(
            pred[mask & np.isfinite(pred)].sum(), (mask & np.isfinite(pred)).sum()
        )
        sample = main.summary(mask)
        result["calibration"].append(
            {
                "bin": int(group),
                "mean_prediction": mean,
                "bias_observed": float(np.mean(pred[mask & valid] - y[mask & valid]))
                if (mask & valid).any()
                else None,
                **sample,
            }
        )
    result["bias"] = []
    for field, groups in [
        ("atr", assign(x["F15"], (0.6, 1.8))),
        ("utc_hour", (at // 3600) % 24),
        *[(f, x[f]) for f in ("B3", "B3-no-position", "K2", "R2")],
    ]:
        for group in np.unique(groups):
            mask = groups == group
            result["bias"].append(
                {
                    "field": field,
                    "bin": int(group),
                    **main.summary(mask),
                    "selected": int((mask & selection).sum()),
                }
            )
    result["monthly"] = [
        {
            "month": str(m),
            **main.summary(
                selection & (at.astype("datetime64[s]").astype("datetime64[M]") == m)
            ),
        }
        for m in np.unique(at.astype("datetime64[s]").astype("datetime64[M]"))
    ]
    result["cost"] = []
    for c in range(5):
        trade = x[f"trade{c}"]
        p = Population(at, trade[:, 0])
        yy = observed(trade)
        common = selection & np.isfinite(y) & np.isfinite(yy)
        result["cost"].append(
            {
                "cost": f"C{c}",
                **p.summary(selection),
                "common": int(common.sum()),
                "paired_mean_r_difference": divide(
                    (yy[common] - y[common]).sum(), common.sum()
                ),
            }
        )
    result["sensitivity"] = []
    for mode in ("d2_valid", "d3_valid"):
        for s in (0, 1):
            p = Population(at, x["trade2"][:, s], mode)
            result["sensitivity"].append(
                {
                    "policy": mode,
                    "method": ("fixed", "structure")[s],
                    **p.summary(selection),
                }
            )
    d2 = x["trade2"][:, 0, IDX["d2_valid"]] == 1
    for label, mask in (("D2_D3", d2), ("D3_additional", ~d2 & np.isfinite(y))):
        result["sensitivity"].append(
            {"policy": label, "method": "fixed", **main.summary(selection & mask)}
        )
    result["forward"] = []
    for i, h in enumerate((5, 15, 30, 60, 120)):
        mask = selection & (at + h * 60 <= fold.end)
        f = x["forward"][mask, i]
        good = f[:, 0] == 1
        result["forward"].append(
            {
                "minutes": h,
                "n": len(f),
                "observed": int(good.sum()),
                "observed_rate": divide(good.sum(), len(f)),
                **{
                    k: divide(f[good, j].sum(), good.sum())
                    for j, k in ((2, "directional_return"), (3, "mfe"), (4, "mae"))
                },
            }
        )
    result["nonoverlap"] = [
        {"offset": k, **main.summary(selection & nonoverlap(at, k))} for k in (0, 3, 6)
    ]
    indices = np.flatnonzero(selection)
    kept = np.zeros(len(at), dtype=bool)
    kept[indices[nonoverlap(at[indices], 0)]] = True
    result["nonoverlap"].append({"offset": "selected_first", **main.summary(kept)})
    weekly = {}
    for n in ("Constant", "M0"):
        weekly[n] = paired_errors(at, y, pred, references[n]).tolist()
    weekly["B"] = week_sum(
        at[selection], np.isfinite(y[selection]), np.nan_to_num(y[selection])
    ).tolist()
    return result, weekly, selection


def decision(units):
    result = []
    for symbol, direction in sorted({(r["symbol"], r["direction"]) for r in units}):
        cohort = [
            r for r in units if (r["symbol"], r["direction"]) == (symbol, direction)
        ]
        for name in sorted({r["model"] for r in cohort}):
            rows = [r for r in cohort if r["model"] == name]
            if name in ("M0_raw",):
                continue
            outcome = {
                "symbol": symbol,
                "direction": direction,
                "model": name,
                "primary_family": name in PRIMARY,
            }
            checks = []
            for base in ("Constant", "M0", "B"):
                pools = [
                    np.asarray(r["weekly"][base]).reshape(-1, 2 if base == "B" else 3)
                    for r in rows
                ]
                weeks = [int((p[:, 0] > 0).sum()) for p in pools]
                enough = len(pools) == 3 and min(weeks) >= 20
                sums = np.stack([p.sum(axis=0) for p in pools])
                if base == "B":
                    values = np.divide(
                        sums[:, 1],
                        sums[:, 0],
                        out=np.full(len(sums), np.nan),
                        where=sums[:, 0] > 0,
                    )
                else:
                    with np.errstate(invalid="ignore", divide="ignore"):
                        values = np.sqrt(sums[:, 2] / sums[:, 0]) - np.sqrt(
                            sums[:, 1] / sums[:, 0]
                        )
                positive = int((values > 0).sum())
                lower = upper = adjusted = None
                if enough:
                    rng = np.random.default_rng(104729)
                    draws = sum(block_draw(p, rng) for p in pools)
                    delta = (
                        draws[:, 1] / draws[:, 0]
                        if base == "B"
                        else np.sqrt(draws[:, 2] / draws[:, 0])
                        - np.sqrt(draws[:, 1] / draws[:, 0])
                    )
                    lower, upper = map(float, np.quantile(delta, [0.025, 0.975]))
                    adjusted = (
                        float(np.quantile(delta, 0.025 / (2 * len(PRIMARY))))
                        if base != "B" and name in PRIMARY
                        else lower
                    )
                ok = enough and adjusted > 0 and positive >= 2
                if base == "B":
                    ok = ok and all(
                        r["selection_observed_rate"] is not None
                        and r["selection_observed_rate"] >= 0.7
                        for r in rows
                    )
                checks.append(ok)
                outcome.update(
                    {
                        f"{base}_weeks": str(weeks),
                        f"{base}_low": lower,
                        f"{base}_high": upper,
                        f"{base}_decision_low": adjusted,
                        f"{base}_positive_folds": positive,
                    }
                )
            a = all(checks[:2])
            b = checks[2]
            outcome.update(
                A=a,
                B=b,
                classification=(
                    "priority"
                    if a and b
                    else "selection"
                    if b
                    else "prediction"
                    if a
                    else "unconfirmed"
                ),
            )
            result.append(outcome)
    return result
