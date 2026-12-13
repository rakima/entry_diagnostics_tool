"""Aggregate fixed V1 results while retaining the unknown population."""

import numpy as np

from research.ed_run_006.analysis import Tables, calibration
from research.ed_run_007.evidence import identification
from research.ed_run_009.labels import LIMITS


def describe(a):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return {
            "n": 0,
            "mean": None,
            "p10": None,
            "median": None,
            "p90": None,
            "p95": None,
        }
    return {
        "n": len(a),
        "mean": float(a.mean()),
        **dict(
            zip(
                ("p10", "median", "p90", "p95"),
                map(float, np.quantile(a, [0.1, 0.5, 0.9, 0.95])),
            )
        ),
    }


def risk_group(p, lo, hi):
    if lo >= hi:
        return np.repeat("middle", len(p))
    return np.where(
        ~np.isfinite(p),
        "unavailable",
        np.where(p <= lo, "low", np.where(p >= hi, "high", "middle")),
    )


def outcome(data, name, policy):
    y = np.asarray(data[f"{name}_hit"], dtype=float)
    if name in ("A", "B"):
        return y
    gap = np.asarray(data["max_gap_ms"], dtype=float)
    if policy == "evidence":
        limit = 60
        eligible = (gap <= limit * 1000) | (y == 1)
    else:
        eligible = gap <= int(policy) * 1000
    return np.where(eligible, y, np.nan)


def report_group(block, models, ctx, t):
    field = lambda k: np.array([r.get(k) for r in block], dtype=float)
    data = {k: field(k) for k in ("A_hit", "B_hit", "C_hit", "D_hit", "max_gap_ms")}
    p_old, p = field("p_old"), field("p")
    groups = risk_group(p, models["lo"], models["hi"])
    groups_old = risk_group(p_old, models["lo"], models["hi"])
    hist = field("history")
    n = len(block)
    t.add(
        "history",
        **ctx,
        n=n,
        history_400=int((hist == 400).sum()),
        fresh_400=int(np.isfinite(p).sum()),
        restart_400=int(field("restart").sum()),
        suspect_bar_gaps=int((field("max_history_bar_gap") > 72 * 3600 + 300).sum()),
        outside_training_support=int(field("outside").sum()),
        history_span_median=describe(field("span_seconds"))["median"],
    )
    for name, a in (
        ("p", p),
        ("p_old", p_old),
        ("p_delta", p - p_old),
        ("abs_p_delta", abs(p - p_old)),
        ("F15", field("F15")),
        ("F16", field("F16")),
        ("atr", field("atr")),
        ("F15_difference", field("F15") - field("old_F15")),
        ("F16_difference", field("F16") - field("old_F16")),
        ("atr_difference", field("atr") - field("old_atr")),
    ):
        t.add("distribution", **ctx, feature=name, **describe(a))
    for policy in (*LIMITS, "evidence"):
        y = {mode: outcome(data, mode, policy) for mode in "ABCD"}
        d00 = np.zeros(n, dtype=bool)
        for mode, label in y.items():
            forecast = p_old if mode == "A" else p
            kind = groups_old if mode == "A" else groups
            masks = {"all": ~d00, "low": kind == "low", "high": kind == "high"}
            if mode != "A":
                masks["restart_400"] = field("restart") == 1
            for group, mask in masks.items():
                value = label[mask]
                prob = forecast[mask]
                valid = np.isfinite(value)
                paired = valid & np.isfinite(prob)
                lower, upper = identification(value)
                t.add(
                    "evaluation",
                    **ctx,
                    method=mode,
                    policy=str(policy),
                    group=group,
                    candidates=int(mask.sum()),
                    confirmed=int(valid.sum()),
                    unknown=int((~valid).sum()),
                    hits=int((value == 1).sum()),
                    prediction_count=int(np.isfinite(prob).sum()),
                    path_eligible=int(
                        (
                            mask
                            & np.isfinite(data[f"{mode}_hit"])
                            & (
                                (
                                    data["max_gap_ms"]
                                    <= (60 if policy == "evidence" else policy) * 1000
                                )
                                if mode in "CD"
                                else ~d00
                            )
                        ).sum()
                    ),
                    rate=float(valid.mean()) if len(value) else None,
                    hit_rate=float(value[valid].mean()) if valid.any() else None,
                    brier=float(np.mean((value[paired] - prob[paired]) ** 2))
                    if paired.any()
                    else None,
                    lower=lower,
                    upper=upper,
                )
            low = identification(label[kind == "low"])
            high = identification(label[kind == "high"])
            if None not in (*low, *high):
                t.add(
                    "high_low_bounds",
                    **ctx,
                    method=mode,
                    policy=str(policy),
                    lower=high[0] - low[1],
                    upper=high[1] - low[0],
                )
            if mode != "A":
                both = np.isfinite(p) & np.isfinite(p_old)
                lower, upper = identification(label[both], p[both], p_old[both])
                t.add(
                    "paired_brier_bounds",
                    **ctx,
                    method=mode,
                    policy=str(policy),
                    candidates=int(both.sum()),
                    lower=lower,
                    upper=upper,
                )
            if policy == 60:
                mask = np.isfinite(forecast)
                c = calibration(
                    t,
                    "calibration",
                    ctx | {"method": mode},
                    label,
                    forecast,
                    models["edges"],
                    mask,
                )
                t.add("calibration_summary", **ctx, method=mode, **c)
        for left, right in ("AB", "BC", "CD"):
            obs_left = np.isfinite(y[left])
            obs_right = np.isfinite(y[right])
            common = obs_left & obs_right
            left_y, right_y = y[left][common], y[right][common]
            qa = common & np.isfinite(p_old)
            qb = common & np.isfinite(p_old) & np.isfinite(p)
            t.add(
                "pair",
                **ctx,
                pair=left + right,
                policy=str(policy),
                common=int(common.sum()),
                left_only=int((obs_left & ~obs_right).sum()),
                right_only=int((obs_right & ~obs_left).sum()),
                neither=int((~obs_left & ~obs_right).sum()),
                left_hit_rate=float(left_y.mean()) if common.any() else None,
                right_hit_rate=float(right_y.mean()) if common.any() else None,
                fixed_old_p_brier_change=float(
                    np.mean(
                        (p_old[qa] - y[right][qa]) ** 2 - (p_old[qa] - y[left][qa]) ** 2
                    )
                )
                if qa.any()
                else None,
                new_p_brier_change_right_target=float(
                    np.mean(
                        (p[qb] - y[right][qb]) ** 2 - (p_old[qb] - y[right][qb]) ** 2
                    )
                )
                if qb.any()
                else None,
            )
        if policy != "evidence":
            mask = (
                (data["max_gap_ms"] <= policy * 1000)
                & np.isfinite(y["C"])
                & np.isfinite(y["D"])
            )
            delta = field("D_mae_atr") - field("C_mae_atr")
            strata = {
                "all": np.repeat("all", n),
                "risk": groups,
                "spread_atr": np.digitize(
                    field("entry_spread") / field("atr"), [0.05, 0.1, 0.2]
                ).astype(str),
                "F15": np.digitize(field("F15"), [0.6, 1, 1.5]).astype(str),
                "F16": np.digitize(field("F16"), [1, 2.5]).astype(str),
            }
            for axis, a in strata.items():
                for group in np.unique(a[mask]):
                    m = mask & (a == group)
                    c, d = y["C"][m], y["D"][m]
                    t.add(
                        "flip",
                        **ctx,
                        policy=str(policy),
                        axis=axis,
                        group=group,
                        n=int(m.sum()),
                        both_non=int(((c == 0) & (d == 0)).sum()),
                        c_only=int(((c == 1) & (d == 0)).sum()),
                        d_only=int(((c == 0) & (d == 1)).sum()),
                        both_hit=int(((c == 1) & (d == 1)).sum()),
                        rate_difference=float((d - c).mean()),
                        mean_mae_atr_difference=float(delta[m].mean()),
                    )
    axes = {
        "all": np.repeat("all", n),
        "hour": (field("decision_time") // 3600 % 24).astype(int).astype(str),
        "F15": np.digitize(field("F15"), [0.6, 1, 1.5]).astype(str),
        "F16": np.digitize(field("F16"), [1, 2.5]).astype(str),
        "entry_delay": np.digitize(field("entry_delay_ms"), [100, 1000, 15000]).astype(
            str
        ),
    }
    for feature in (
        "entry_spread",
        "preceding_spread",
        "spread_delta",
        "path_spread_median",
        "path_spread_p90",
        "path_spread_p95",
    ):
        values = (
            field(feature)
            if feature != "spread_delta"
            else field("entry_spread") - field("preceding_spread")
        )
        for axis, bands in axes.items():
            for group in np.unique(bands):
                mask = bands == group
                for unit, value in (("price", values), ("ATR", values / field("atr"))):
                    t.add(
                        "spread",
                        **ctx,
                        sample=feature,
                        axis=axis,
                        group=group,
                        unit=unit,
                        **describe(value[mask]),
                    )


def summarize(rows, models, windows):
    t = Tables()
    for year, side in models:
        for eligible_month in (m for m in windows if m.startswith(str(year))):
            rows_month = [
                r for r in rows if r["side"] == side and r["month"] == eligible_month
            ]
            for scope in ("month", "trial"):
                block = [r for r in rows_month if scope == "month" or r["trial"]]
                if block:
                    report_group(
                        block,
                        models[year, side],
                        {"month": eligible_month, "side": side, "scope": scope},
                        t,
                    )
    return t
