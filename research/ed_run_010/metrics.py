"""Fixed V0/V1 paired performance, sensitivities, and week inference."""

import numpy as np

from research.ed_run_006.analysis import Tables, calibration
from research.ed_run_007.evidence import identification
from research.ed_run_009.evaluation import describe, report_group, risk_group
from research.ed_run_009.labels import LIMITS


def paired_week_ci(at, losses):
    # Epoch day zero was Thursday. Offset three days for UTC Monday blocks.
    weeks = (at // 86400 + 3) // 7
    _, group = np.unique(weeks, return_inverse=True)
    counts = np.bincount(group)
    sums = np.bincount(group, weights=losses)
    n = len(counts)
    if n < 20:
        return n, None, None
    rng = np.random.default_rng(104729)
    sampled = rng.integers(0, n, (2000, n))
    samples = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
    return n, *map(float, np.quantile(samples, [0.025, 0.975]))


def finite_mean(v):
    return float(np.mean(v)) if len(v) else None


def fixed_table(rows, unit, ctx, t):
    def field(k):
        return np.asarray([r.get(k) for r in rows], dtype=float)

    at = field("decision_time").astype(np.int64)
    actual = field("D_hit")
    gap = field("max_gap_ms")
    p0, pold, pnew = (field(k) for k in ("v0", "p_old", "p"))
    probs = {"V0": p0, "V1_old": pold, "V1_official": pnew}
    common_pred = np.isfinite(p0) & np.isfinite(pold) & np.isfinite(pnew)
    gt = risk_group(pnew, unit["lo"], unit["hi"])
    t.add(
        "availability",
        **ctx,
        n=len(rows),
        features=int(np.isfinite(pnew).sum()),
        entry=int(np.isfinite(field("entry_ms")).sum()),
        history_400=int((field("history") == 400).sum()),
        restart_400=int(field("restart").sum()),
        expiry_exact=int(field("exact_expiry").astype(float).__eq__(1).sum()),
        entry_multiquote=int((field("entry_millisecond_distinct") > 1).sum()),
        boundary=int(
            sum(r["quality_reason"] == "archive_or_year_boundary" for r in rows)
        ),
        outside=int(field("outside").sum()),
    )
    for name, count in zip(
        *np.unique([r["quality_reason"] for r in rows], return_counts=True)
    ):
        t.add("exclusion", **ctx, reason=name, count=int(count))
    for metric in (
        "entry_bid_last_delta_ticks",
        "entry_ask_last_delta_ticks",
        "D_entry_last_mae_atr",
        "D_expiry_excluded_mae_atr",
        "D_mae_atr",
    ):
        t.add("boundary_distribution", **ctx, metric=metric, **describe(field(metric)))
    for mode in ("C", "D"):
        actual_mode = field(f"{mode}_hit")
        strict = (gap <= 60000) & np.isfinite(actual_mode)
        alt = field(f"{mode}_expiry_excluded_hit")
        last = field(f"{mode}_entry_last_hit")
        expiry_valid = (field("expiry_excluded_gap_ms") <= 60000) & np.isfinite(alt)
        both = strict & expiry_valid
        t.add(
            "boundary_audit",
            **ctx,
            method=mode,
            entry_flip_possible=int((field(f"{mode}_entry_flip_possible") == 1).sum()),
            first_order_sensitive=int(
                (field(f"{mode}_entry_first_order_sensitive") == 1).sum()
            ),
            last_entry_flips=int(
                (strict & np.isfinite(last) & (last != actual_mode)).sum()
            ),
            expiry_strict_lost=int((strict & ~expiry_valid).sum()),
            expiry_strict_gained=int((~strict & expiry_valid).sum()),
            expiry_flips_common=int((both & (alt != actual_mode)).sum()),
            expiry_mae_delta_mean=finite_mean(
                (field(f"{mode}_expiry_excluded_mae_atr") - field(f"{mode}_mae_atr"))[
                    both
                ]
            ),
        )
    regular = (gap <= 60000) & np.isfinite(actual)
    policies = {str(k): np.where(gap <= k * 1000, actual, np.nan) for k in LIMITS}
    policies.update(
        evidence=np.where(regular | (actual == 1), actual, np.nan),
        conservative_entry=np.where(
            regular & (field("D_entry_flip_possible") != 1), actual, np.nan
        ),
        expiry_excluded=np.where(
            field("expiry_excluded_gap_ms") <= 60000,
            field("D_expiry_excluded_hit"),
            np.nan,
        ),
    )
    for policy, y in policies.items():
        full = np.isfinite(y)
        common = common_pred & full
        target = y[common]
        rate = finite_mean(target)
        baseline = (p0[common] - target) ** 2
        for name, p in probs.items():
            use = full & np.isfinite(p)
            c = {"policy": policy, "model": name, **ctx}
            mean = finite_mean(p[common])
            score = finite_mean((p[common] - target) ** 2)
            info = calibration(t, "fixed_calibration", c, y, p, unit["edges"], common)
            t.add(
                "fixed_performance",
                **c,
                candidates=len(rows),
                observed=int(full.sum()),
                model_observed=int(use.sum()),
                common=int(common.sum()),
                observed_rate=float(full.mean()),
                mean_prediction=mean,
                actual_rate=rate,
                paired_common_brier=score,
                model_population_brier=finite_mean((p[use] - y[use]) ** 2),
                retrospective_constant_brier=rate * (1 - rate)
                if rate is not None
                else None,
                **info,
            )
            if name == "V0":
                continue
            delta = (p[common] - target) ** 2 - baseline
            weeks, ci_low, ci_high = paired_week_ci(at[common], delta)
            lower, upper = identification(
                y[common_pred], p[common_pred], p0[common_pred]
            )
            t.add(
                "fixed_paired",
                **c,
                n=int(common.sum()),
                eligible_predictions=int(common_pred.sum()),
                mean_loss_difference=finite_mean(delta),
                relative_improvement=(
                    -float(delta.mean()) / float(baseline.mean())
                    if len(delta) and baseline.mean() > 0
                    else None
                ),
                weeks=weeks,
                ci_low=ci_low,
                ci_high=ci_high,
                missing_lower=lower,
                missing_upper=upper,
            )
        for group in ("all", "low", "high"):
            included = np.ones(len(y), dtype=bool) if group == "all" else gt == group
            g = y[included]
            lo, hi = identification(g)
            observed = np.isfinite(g)
            t.add(
                "fixed_risk",
                **ctx,
                policy=policy,
                group=group,
                n=len(g),
                observed=int(observed.sum()),
                path_rate=float((regular & included).sum() / len(g))
                if len(g)
                else None,
                observation_rate=float(observed.mean()) if len(g) else None,
                hit_rate=finite_mean(g[observed]),
                lower=lo,
                upper=hi,
            )
        low, high = (y[gt == group] for group in ("low", "high"))
        if len(low) and len(high):
            ll, lu = identification(low)
            hl, hu = identification(high)
            a, b = (
                finite_mean(low[np.isfinite(low)]),
                finite_mean(high[np.isfinite(high)]),
            )
            t.add(
                "fixed_high_low",
                **ctx,
                policy=policy,
                lower=hl - lu,
                upper=hu - ll,
                difference=b - a if a is not None and b is not None else None,
            )
    for axis, vec in {
        "hour": at // 3600 % 24,
        "F15": np.digitize(field("F15"), [0.6, 1, 1.5]),
        "F16": np.digitize(field("F16"), [1, 2.5]),
        "ATR": np.digitize(field("atr"), [10, 20, 40]),
        "risk": gt,
    }.items():
        for band in np.unique(vec):
            m = vec == band
            for group in ("all", "low", "high"):
                g = m if group == "all" else m & (gt == group)
                if g.any():
                    t.add(
                        "environment_quality",
                        **ctx,
                        axis=axis,
                        band=str(band),
                        group=group,
                        n=int(g.sum()),
                        features=int((g & np.isfinite(pnew)).sum()),
                        outside=int((g & (field("outside") == 1)).sum()),
                        entry=int((g & np.isfinite(field("entry_ms"))).sum()),
                        eligible15=int(
                            (g & np.isfinite(actual) & (gap <= 15000)).sum()
                        ),
                        eligible60=int((g & regular).sum()),
                        eligible300=int(
                            (g & np.isfinite(actual) & (gap <= 300000)).sum()
                        ),
                        evidence=int((g & np.isfinite(policies["evidence"])).sum()),
                    )
                if group == "all":
                    for feat in (
                        "entry_spread",
                        "preceding_spread",
                        "path_spread_median",
                    ):
                        value = field(feat)
                        for u, v in (("price", value), ("ATR", value / field("atr"))):
                            t.add(
                                "spread_extra",
                                **ctx,
                                axis=axis,
                                band=str(band),
                                sample=feat,
                                unit=u,
                                **describe(v[g]),
                            )


def criteria(t):
    pairs = t["fixed_paired"]
    perf = t["fixed_performance"]
    risk = t["fixed_high_low"]
    for side in (0, 1):
        for model in ("V1_old", "V1_official"):
            rows = [r for r in pairs if r["side"] == side and r["model"] == model]
            main = next(
                r for r in rows if r["month"] == "annual" and r["policy"] == "60"
            )
            safe = next(
                r
                for r in rows
                if r["month"] == "annual" and r["policy"] == "conservative_entry"
            )
            months = [
                r["mean_loss_difference"]
                for r in rows
                if r["month"] != "annual"
                and r["policy"] == "60"
                and r["mean_loss_difference"] is not None
            ]
            cal = next(
                r
                for r in perf
                if (r["month"], r["side"], r["policy"], r["model"])
                == ("annual", side, "60", model)
            )
            sep = next(
                (
                    r["difference"]
                    for r in risk
                    if (r["month"], r["side"], r["policy"]) == ("annual", side, "60")
                ),
                None,
            )
            if model == "V1_old":
                # The high/low audit is reported with each model's own groups
                # below; its summary is filled from the separate old groups.
                sep = next(
                    (
                        r["difference"]
                        for r in t["fixed_high_low_old"]
                        if (r["month"], r["side"], r["policy"])
                        == ("annual", side, "60")
                    ),
                    None,
                )
            t.add(
                "criteria",
                side=side,
                model=model,
                relative_0p5pct=main["relative_improvement"] >= 0.005,
                ci_upper_negative=main["ci_high"] < 0
                if main["ci_high"] is not None
                else None,
                months_improved=sum(v < 0 for v in months),
                months_evaluable=len(months),
                majority_months=bool(
                    months and sum(v < 0 for v in months) > len(months) / 2
                ),
                high_low_ge_10pp=sep >= 0.1 if sep is not None else None,
                calibration_within_5pp=abs(cal["bias"]) <= 0.05 and cal["ece"] <= 0.05,
                missing_upper_negative=main["missing_upper"] < 0,
                conservative_entry_no_reversal=(main["mean_loss_difference"] < 0)
                == (safe["mean_loss_difference"] < 0),
            )


def old_groups(rows, unit, ctx, t):
    p = np.asarray([r["p_old"] for r in rows], dtype=float)
    y = np.asarray([r.get("D_hit") for r in rows], dtype=float)
    gap = np.asarray([r.get("max_gap_ms") for r in rows], dtype=float)
    g = risk_group(p, unit["lo"], unit["hi"])
    for h in (*LIMITS, "evidence"):
        eligible = gap <= (60 if h == "evidence" else h) * 1000
        label = np.where(eligible | ((h == "evidence") & (y == 1)), y, np.nan)
        low, high = label[g == "low"], label[g == "high"]
        if len(low) and len(high):
            ll, lu = identification(low)
            hl, hu = identification(high)
            a, b = (
                finite_mean(low[np.isfinite(low)]),
                finite_mean(high[np.isfinite(high)]),
            )
            t.add(
                "fixed_high_low_old",
                **ctx,
                policy=str(h),
                lower=hl - lu,
                upper=hu - ll,
                difference=b - a if a is not None and b is not None else None,
            )
            for name, v in (("low", low), ("high", high)):
                obs = np.isfinite(v)
                l, u = identification(v)
                t.add(
                    "fixed_risk_old",
                    **ctx,
                    policy=str(h),
                    group=name,
                    n=len(v),
                    observed=int(obs.sum()),
                    observation_rate=float(obs.mean()),
                    hit_rate=finite_mean(v[obs]),
                    lower=l,
                    upper=u,
                )


def summarize(rows, units, months):
    t = Tables()
    for side, unit in units.items():
        s = [r for r in rows if r["side"] == side]
        for month in ("annual", *months):
            here = s if month == "annual" else [r for r in s if r["month"] == month]
            if here:
                ctx = {
                    "month": month,
                    "side": side,
                    "scope": "annual" if month == "annual" else "month",
                }
                report_group(here, unit, ctx, t)
                fixed_table(here, unit, ctx, t)
                old_groups(here, unit, ctx, t)
    criteria(t)
    return t
