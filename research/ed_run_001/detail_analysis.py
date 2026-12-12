"""Fold-local analysis of precomputed features, labels and structure traces."""

import csv
import itertools
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .__main__ import mark, save_json, write_csv
from .analysis import FEATURES, FOLDS, SCORE_BANDS
from .data import sha256
from .detail_input import COMPONENTS, NAME_ORDER, SYMBOLS, read_json
from .detail_stats import (
    IDX,
    Bootstrap,
    Population,
    assign,
    distribution,
    divide,
    edges,
    named_correlations,
    nonoverlap,
    point_bins,
    weekly,
)
from .full import cache_hit

SIDES = ("BUY", "SELL")
METHODS = ("fixed_atr", "structure")
MID = (3, 4, 5)
SCORE_NAMES = ("0-40", "40-50", "50-55", "55-65", "65-75", "75-100")
RAW_TO_SCORE = {
    "F01": ("trend", "trend_M5"),
    "F02": ("trend", "trend_M5"),
    "F03": ("trend", "trend_M15"),
    "F04": ("trend", "trend_H1"),
    "F05": ("trend", "swing_progression"),
    "F06": ("pullback", "retracement"),
    "F07": ("pullback", "structure_touch"),
    "F08": ("pullback", "closed_reversal"),
    "F09": ("pullback", "closed_reversal"),
    "F10": ("stop", "stop_atr"),
    "F11": ("reward", "target_distance"),
    "F12": ("reward", "net_rr"),
    "F13": ("reward", "target_path"),
    "F14": ("market", "rsi"),
    "F15": ("market", "atr_regime"),
    "F16": ("market", "shock_and_range"),
    "F17": ("market", "spread"),
}
CONDITIONAL = ("F19", "F20", "F06", "F08", "F09", "F21", "upper_agreement", "F14")
TABLE_NAMES = (
    "m0_score_summary",
    "score_component_summary",
    "feature_bucket_summary",
    "feature_correlation_pearson",
    "feature_correlation_spearman",
    "feature_conditional_summary",
    "mid_high_score_comparison",
    "structure_fixed_comparison",
    "rr_outcome_summary",
    "cost_sensitivity_summary",
    "selection_bias_summary",
    "nonoverlap_sensitivity_summary",
    "monthly_summary",
    "score_information_loss",
    "effect_sizes",
    "training_quantiles",
    "forward_horizon_summary",
)


def load_project(out, symbol, year):
    return np.load(
        out / "cache" / symbol / str(year) / "projection.npz", allow_pickle=False
    )


def fit(out, symbol, fold, side):
    arrays = []
    from .features import utc

    final = utc(fold.split).year
    for year in (final - 2, final - 1):
        with load_project(out, symbol, year) as src:
            main = (src["pop"] == 0) & (src["cost"] == 2)
            keep = (src["side"][main] == side) & (src["at"][main] + 3600 <= fold.split)
            arrays.append(src["raw"][keep])
    training = np.concatenate(arrays)
    return {
        name: (
            edges(training[:, i], (0.2, 0.4, 0.6, 0.8)),
            edges(training[:, i], (1 / 3, 2 / 3)),
        )
        for i, name in enumerate(FEATURES)
    }


def score_bins(values):
    return assign(values, SCORE_BANDS[1:-1])


def rsi_mask(values, side):
    lo, hi = (45, 70) if side == 0 else (30, 55)
    return np.where(
        np.isfinite(values), ((values >= lo) & (values <= hi)).astype(int), -1
    )


def range_bin(values, lo, hi):
    return np.where(
        np.isfinite(values), np.where(values < lo, 0, np.where(values > hi, 2, 1)), -1
    )


def semantics(values, side):
    upper = (values["F03"] > 0).astype(int) + (values["F04"] > 0)
    upper[~np.isfinite(values["F03"] + values["F04"])] = -1
    return {
        "F01": assign(values["F01"], (-0.5, 0.5)),
        "F06": range_bin(values["F06"], 0.25, 0.75),
        "F08": assign(values["F08"], (0.5,)),
        "F10": assign(values["F10"], (0.75, 1, 2, 3, 5)),
        "F11": assign(values["F11"], (0.75, 1, 2, 3, 5)),
        "F12": assign(values["F12"], (1, 2, 3)),
        "F13": assign(values["F13"], (0.65,)),
        "F14": rsi_mask(values["F14"], side),
        "F15": range_bin(values["F15"], 0.6, 1.8),
        "upper_agreement": upper,
    }


def emit(tables, name, common, data):
    tables[name].append({**common, **data})


def contrast(tables, ctx, population, a, b, bs, hypothesis, comparison, *, other=None):
    other = population if other is None else other
    result = bs.contrast(population.week_totals(a), other.week_totals(b))
    emit(
        tables,
        "effect_sizes",
        ctx,
        {"hypothesis": hypothesis, "comparison": comparison, **result},
    )
    return result


def forward_contrast(tables, ctx, at, forward, left, right, bs, name):
    def sums(mask):
        valid = forward[mask, 3, 0] == 1
        r = forward[mask, 3, 2][valid]
        return weekly(at[mask], valid, r, np.zeros(len(r)))

    result = bs.contrast(sums(left), sums(right))
    emit(
        tables,
        "effect_sizes",
        ctx,
        {
            "hypothesis": "H02",
            "comparison": name,
            "endpoint": "60m_directional_return",
            **{
                k: v
                for k, v in result.items()
                if not k.startswith(("win_", "tp_", "sl_"))
            },
        },
    )


def summarize_score(tables, context, pop, val, score, bs, forward=None):
    for band in [-1, *range(6)]:
        mask = val & (score == band)
        row = pop.summary(mask, forward=forward, bootstrap=bs)
        emit(
            tables,
            "m0_score_summary",
            context,
            {"score_band": SCORE_NAMES[band] if band >= 0 else "missing", **row},
        )


def components(tables, ctx, pop, val, points, maxs, raw, forward, bs):
    features = {name: raw[:, i] for i, name in enumerate(FEATURES)}
    for i, name in enumerate(NAME_ORDER):
        actual = points[:, i]
        bins = point_bins(actual, maxs[:, i])
        valid_pts = val & (bins >= 0)
        zero = divide(np.count_nonzero(val & (bins == 0)), np.count_nonzero(valid_pts))
        full = divide(np.count_nonzero(val & (bins == 5)), np.count_nonzero(valid_pts))
        for band in [-1, 0, 1, 2, 3, 4, 5]:
            mask = val & (bins == band)
            if mask.any():
                emit(
                    tables,
                    "score_component_summary",
                    ctx,
                    {
                        "item": name,
                        "point_band": band,
                        "zero_rate": zero,
                        "full_rate": full,
                        **distribution(actual[val]),
                        **pop.summary(mask, forward=forward, bootstrap=bs),
                    },
                )
        if name in COMPONENTS:
            contrast(
                tables,
                ctx,
                pop,
                val & (bins == 5),
                val & (bins == 0),
                bs,
                "",
                f"{name}:full_vs_zero",
            )
        for feat, mapped in RAW_TO_SCORE.items():
            if name not in mapped:
                continue
            x = features[feat]
            from .analysis import correlation

            n, p, s = correlation(x[val], actual[val])
            for band in (0, 1, 2, 3, 4, 5):
                cohort = val & (bins == band)
                if not cohort.any():
                    continue
                emit(
                    tables,
                    "score_information_loss",
                    ctx,
                    {
                        "item": name,
                        "feature": feat,
                        "point_band": band,
                        "pearson": p,
                        "spearman": s,
                        "pair_n": n,
                        "zero_rate": zero,
                        "full_rate": full,
                        "score_std": distribution(actual[val])["std"],
                        **distribution(x[cohort]),
                        **pop.summary(cohort),
                    },
                )


def bucket_tables(tables, ctx, pop, val, x, quantiles, meaning, forward, bs):
    for name, data in x.items():
        b = assign(data, quantiles[name][0])
        for scheme, groups in (
            ("training_quintile", b),
            ("registered", meaning.get(name)),
        ):
            if groups is None:
                continue
            for level in np.unique(groups[val]):
                mask = val & (groups == level)
                emit(
                    tables,
                    "feature_bucket_summary",
                    ctx,
                    {
                        "feature": name,
                        "scheme": scheme,
                        "bucket": int(level),
                        **distribution(data[mask]),
                        **pop.summary(mask, forward=forward, bootstrap=bs),
                    },
                )
        top = len(quantiles[name][0])
        if top:
            contrast(
                tables,
                ctx,
                pop,
                val & (b == top),
                val & (b == 0),
                bs,
                "",
                f"{name}:top_vs_bottom",
            )
    for name, q in quantiles.items():
        emit(
            tables,
            "training_quantiles",
            ctx,
            {
                "feature": name,
                "quintile_edges": json.dumps(q[0]),
                "tertile_edges": json.dumps(q[1]),
            },
        )


def conditions(tables, ctx, pop, val, x, q, meaning, score, forward, points, bs):
    strength = assign(x["F02"], q["F02"][1])
    aligned = meaning["F01"] == 2
    trend = np.where(
        (strength >= 0) & (meaning["F01"] >= 0), strength + 3 * aligned, -1
    )
    atr = meaning["F15"]
    mappings = {
        "F19": "H03",
        "F20": "H03",
        "F06": "H03",
        "F08": "H05",
        "F09": "H12",
        "F21": "H12",
        "upper_agreement": "H09",
        "F14": "H08",
    }
    for name in CONDITIONAL:
        groups = (
            meaning[name]
            if name in ("F08", "upper_agreement")
            else assign(x[name], q[name][1])
        )
        for layer in np.unique(trend[val]):
            if layer < 0:
                continue
            base = val & (trend == layer)
            for value in np.unique(groups[base]):
                emit(
                    tables,
                    "feature_conditional_summary",
                    ctx,
                    {
                        "axis": name,
                        "trend_layer": int(layer),
                        "bucket": int(value),
                        **pop.summary(base & (groups == value), forward=forward),
                    },
                )
            high = 1 if name == "F08" else 2
            contrast(
                tables,
                {**ctx, "trend_layer": int(layer)},
                pop,
                base & (groups == high),
                base & (groups == 0),
                bs,
                mappings[name],
                f"{name}:{high}_vs_0",
            )
    progress = assign(x["F05"], (0.01,))
    for group in (0, 1, 2):
        within = val & (atr == group)
        for state in (0, 1):
            emit(
                tables,
                "feature_conditional_summary",
                ctx,
                {
                    "axis": "F15_times_F05",
                    "atr_group": group,
                    "bucket": state,
                    **pop.summary(within & (progress == state), forward=forward),
                },
            )
        contrast(
            tables,
            {**ctx, "atr_group": group},
            pop,
            within & (progress == 1),
            within & (progress == 0),
            bs,
            "",
            "ATR_layer_progress_vs_none",
        )
    for band in MID:
        group = val & (score == band)
        base = {"score_band": SCORE_NAMES[band]}
        for name, data in {
            **x,
            **dict(zip(COMPONENTS, points[:, :5].T, strict=True)),
        }.items():
            emit(
                tables,
                "mid_high_score_comparison",
                ctx,
                {
                    **base,
                    "comparison": "distribution",
                    "feature": name,
                    **distribution(data[group]),
                },
            )
        emit(
            tables,
            "mid_high_score_comparison",
            ctx,
            {
                **base,
                "comparison": "overall",
                **pop.summary(group, forward=forward, bootstrap=bs),
            },
        )
        for layer, regime in itertools.product(
            np.unique(trend[val]), np.unique(atr[val])
        ):
            mask = group & (trend == layer) & (atr == regime)
            if mask.any():
                emit(
                    tables,
                    "mid_high_score_comparison",
                    ctx,
                    {
                        **base,
                        "comparison": "common_stratum",
                        "trend_layer": int(layer),
                        "atr_group": int(regime),
                        "layer_share": divide(mask.sum(), group.sum()),
                        **pop.summary(mask, forward=forward),
                    },
                )
    for layer, regime in itertools.product(range(6), range(3)):
        common = val & (trend == layer) & (atr == regime)
        if common.any():
            for band in (3, 4):
                contrast(
                    tables,
                    {**ctx, "trend_layer": layer, "atr_group": regime},
                    pop,
                    common & (score == band),
                    common & (score == 5),
                    bs,
                    "",
                    f"{SCORE_NAMES[band]}_vs_75-100",
                )
    contrast(
        tables,
        ctx,
        pop,
        val & (score == 5),
        val & (score == 0),
        bs,
        "H01",
        "75-100_vs_0-40",
    )
    ret = meaning["F06"]
    contrast(
        tables,
        ctx,
        pop,
        val & (ret == 1),
        val & ((ret == 0) | (ret == 2)),
        bs,
        "H04",
        "retracement_in_vs_out",
    )
    for band in range(6):
        same = val & (score == band) & np.isfinite(points[:, 0])
        weakest = np.any(np.isclose(points[:, :5], 0), axis=1)
        contrast(
            tables,
            {**ctx, "score_band": SCORE_NAMES[band]},
            pop,
            same & ~weakest,
            same & weakest,
            bs,
            "H14",
            "no_zero_component_vs_zero_component",
        )
    proxy = np.where(
        meaning["F08"] < 0, -1, meaning["F08"] + 2 * aligned + 4 * (ret == 1)
    )
    for code in np.unique(proxy[val]):
        emit(
            tables,
            "feature_conditional_summary",
            ctx,
            {
                "axis": "H15_strategy_proxy",
                "bucket": int(code),
                **pop.summary(val & (proxy == code), forward=forward),
            },
        )


def outcome_comparison(tables, ctx, at, trade, val, x, meaning, bs):
    fixed = Population(at, trade[:, 0, :])
    struct = Population(at, trade[:, 1, :])
    common = (
        val & (trade[:, 0, IDX["d3_valid"]] == 1) & (trade[:, 1, IDX["d3_valid"]] == 1)
    )
    for method, p in zip(METHODS, (fixed, struct), strict=True):
        for name, mask in (("all", val), ("common_candidate", common)):
            emit(
                tables,
                "structure_fixed_comparison",
                ctx,
                {"method": method, "cohort": name, **p.summary(mask, bootstrap=bs)},
            )
    contrast(
        tables,
        ctx,
        struct,
        common,
        common,
        bs,
        "H06",
        "paired_structure_vs_fixed",
        other=fixed,
    )
    for rr in np.unique(meaning["F12"][val]):
        emit(
            tables,
            "rr_outcome_summary",
            ctx,
            {
                "rr_bucket": int(rr),
                **distribution(x["F12"][val & (meaning["F12"] == rr)]),
                **struct.summary(val & (meaning["F12"] == rr), bootstrap=bs),
            },
        )
    strong = meaning["F13"]
    contrast(
        tables,
        ctx,
        struct,
        val & (strong == 1),
        val & (strong == 0),
        bs,
        "H07",
        "strong_vs_weak_obstacle",
    )
    contrast(
        tables,
        ctx,
        struct,
        val & (meaning["F12"] == 3),
        val & (meaning["F12"] == 0),
        bs,
        "H13",
        "rr_ge_3_vs_lt_1",
    )


def sensitivity(tables, ctx, src, side, fold, bs):
    at, s, cost, pop = (src[n] for n in ("at", "side", "cost", "pop"))
    available = (s == side) & (at >= fold.split) & (at + 3600 <= fold.end)
    band = score_bins(src["score"])
    alltrade = src["trade"]
    for mode, c, method, label in itertools.product(
        range(2), range(5), range(2), ("D2", "D3")
    ):
        mask = available & (pop == mode) & (cost == c)
        p = Population(at, alltrade[:, method, :], label.lower() + "_valid")
        settings = {
            "mode": ("P", "S")[mode],
            "cost": f"C{c}",
            "method": METHODS[method],
            "label": label,
        }
        for grade in [-1, *range(6)]:
            cohort = mask & (band == grade)
            emit(
                tables,
                "cost_sensitivity_summary",
                ctx,
                {
                    **settings,
                    "score_band": SCORE_NAMES[grade] if grade >= 0 else "missing",
                    **p.summary(cohort, bootstrap=bs),
                },
            )
        if c == 2 and method == 0:
            # Convert once for each projected principal cohort, not the full label table.
            ix = np.flatnonzero(mask)
            months = at[ix].astype("datetime64[s]").astype("datetime64[M]")
            for month in np.unique(months):
                selected = np.zeros(len(at), dtype=bool)
                selected[ix[months == month]] = True
                emit(
                    tables,
                    "monthly_summary",
                    ctx,
                    {**settings, "month_utc": str(month), **p.summary(selected)},
                )
    main = available & (cost == 2)
    idx = [np.flatnonzero(main & (pop == mode)) for mode in (0, 1)]
    if not np.array_equal(at[idx[0]], at[idx[1]]):
        raise ValueError("P/S common population identity differs")
    lhs, rhs = (Population(at[i], alltrade[i, 0, :]) for i in idx)
    both = (lhs.trade[:, IDX["d3_valid"]] == 1) & (rhs.trade[:, IDX["d3_valid"]] == 1)
    for mode, p in (("P", lhs), ("S", rhs)):
        d2 = p.trade[:, IDX["d2_valid"]] == 1
        d3 = p.trade[:, IDX["d3_valid"]] == 1
        for label, mask in (
            ("P_S_common", both),
            ("D2_D3_common", d2 & d3),
            ("D3_only", d3 & ~d2),
            ("D3_unobserved", ~d3),
        ):
            emit(
                tables,
                "selection_bias_summary",
                ctx,
                {"mode": mode, "cohort": label, **p.summary(mask, bootstrap=bs)},
            )
    return lhs


def unit(src, quantiles, ctx, side, fold, config):
    bs = Bootstrap(config)
    tables = defaultdict(list)
    selector = (src["cost"] == 2) & (src["pop"] == 0)
    ix = np.flatnonzero(src["side"][selector] == side)
    times = src["at"][selector][ix]
    raw = src["raw"][ix]
    points = src["points"][ix]
    maxima = src["maxima"][ix]
    forward = src["forward"][ix]
    for index, h in enumerate((5, 15, 30, 60, 120)):
        # Common-cohort auxiliary data must still respect the outcome's own maturity.
        forward[times + h * 60 > fold.end, index, 0] = np.nan
    trade = src["trade"][selector][ix]
    p = Population(times, trade[:, 0, :])
    val = (times >= fold.split) & (times + 3600 <= fold.end)
    x = dict(zip(FEATURES, raw.T, strict=True))
    score = score_bins(src["score"][selector][ix])
    meaning = semantics(x, side)
    summarize_score(tables, ctx, p, val, score, bs, forward)
    components(tables, ctx, p, val, points, maxima, raw, forward, bs)
    bucket_tables(tables, ctx, p, val, x, quantiles, meaning, forward, bs)
    columns = {
        **dict(zip(NAME_ORDER, points[val].T, strict=True)),
        **{k: v[val] for k, v in x.items()},
        "result_observed": trade[val, 0, IDX["d3_valid"]],
    }
    for a, b, n, pearson, spearman in named_correlations(columns):
        for name, value in (("pearson", pearson), ("spearman", spearman)):
            emit(
                tables,
                f"feature_correlation_{name}",
                ctx,
                {"left": a, "right": b, "pair_n": n, "correlation": value},
            )
    conditions(tables, ctx, p, val, x, quantiles, meaning, score, forward, points, bs)
    outcome_comparison(tables, ctx, times, trade, val, x, meaning, bs)
    direction = meaning["F01"]
    slope = assign(x["F02"], quantiles["F02"][1])
    forward_contrast(
        tables,
        ctx,
        times,
        forward,
        val & (direction == 2),
        val & (direction == 0),
        bs,
        "F01_aligned_vs_opposed",
    )
    forward_contrast(
        tables,
        ctx,
        times,
        forward,
        val & (slope == 2),
        val & (slope == 0),
        bs,
        "F02_top_vs_bottom",
    )
    contrast(
        tables,
        ctx,
        p,
        val & (meaning["F14"] == 1),
        val & (meaning["F14"] == 0),
        bs,
        "H08",
        "RSI_in_vs_out",
    )
    contrast(
        tables,
        ctx,
        p,
        val & (meaning["upper_agreement"] == 2),
        val & (meaning["upper_agreement"] == 0),
        bs,
        "H09",
        "upper_2_vs_0_unconditional",
    )
    result = trade[:, 0, IDX["d3_valid"]] == 1
    for axis, g in (
        ("score_band", score),
        ("ATR", meaning["F15"]),
        (
            "holding_duration_after_observation",
            assign(
                np.where(result, trade[:, 0, IDX["holding_minutes"]], np.nan),
                (5, 15, 30, 60),
            ),
        ),
    ):
        for value in np.unique(g[val]):
            emit(
                tables,
                "selection_bias_summary",
                ctx,
                {"axis": axis, "bucket": int(value), **p.summary(val & (g == value))},
            )
    for offset in config["nonoverlap_offsets"]:
        selected = np.zeros(len(times), dtype=bool)
        selected[np.flatnonzero(val)[nonoverlap(times[val], offset)]] = True
        for label in ("D2", "D3"):
            population = Population(times, trade[:, 0, :], label.lower() + "_valid")
            for band in [-2, -1, *range(6)]:
                mask = selected if band == -2 else selected & (score == band)
                emit(
                    tables,
                    "nonoverlap_sensitivity_summary",
                    ctx,
                    {
                        "series_start_offset": offset,
                        "score_band": "all"
                        if band == -2
                        else SCORE_NAMES[band]
                        if band >= 0
                        else "missing",
                        "label": label,
                        **population.summary(mask, bootstrap=bs),
                    },
                )
    for i, minutes in enumerate((5, 15, 30, 60, 120)):
        in_fold = (times >= fold.split) & (times + minutes * 60 <= fold.end)
        for band in [-2, -1, *range(6)]:
            mask = in_fold if band == -2 else in_fold & (score == band)
            rows = forward[mask, i, :]
            observed = rows[rows[:, 0] == 1]
            emit(
                tables,
                "forward_horizon_summary",
                ctx,
                {
                    "horizon": minutes,
                    "score_band": "all"
                    if band == -2
                    else SCORE_NAMES[band]
                    if band >= 0
                    else "missing",
                    "candidates": len(rows),
                    "observed": len(observed),
                    "observed_rate": divide(len(observed), len(rows)),
                    **{
                        name: divide(observed[:, j].sum(), len(observed))
                        for j, name in enumerate(
                            ("bid_return", "directional_return", "mfe", "mae"), 1
                        )
                    },
                },
            )
    for band in [-2, *range(6)]:
        mask = val if band == -2 else val & (score == band)
        week = p.week_totals(mask)
        active = np.flatnonzero(week[:, 0])
        for position in active:
            emit(
                tables,
                "weekly_principal",
                ctx,
                {
                    "score_band": "all" if band == -2 else SCORE_NAMES[band],
                    "week": int(position),
                    "totals": json.dumps(week[position].tolist()),
                },
            )
    sensitivity(tables, ctx, src, side, fold, bs)
    return tables


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def reconciliation(root, out):
    index = {
        (r["symbol"], r["fold"], r["side"], r["score_band"]): r
        for r in read_csv(root / "primary_score_summary.csv")
    }
    verified = []
    for row in read_csv(out / "m0_score_summary.csv"):
        key = tuple(row[name] for name in ("symbol", "fold", "side", "score_band"))
        old = index.pop(key, None)
        if old is None:
            if int(row["candidates"]):
                raise ValueError(f"Principal comparison absent in A: {key}")
            continue
        exact = (
            ("observed", "d3"),
            ("candidates", "eligible_denominator"),
            ("unknown", "outcome_unknown"),
        )
        if any(int(row[name]) != int(old[old_name]) for name, old_name in exact):
            raise ValueError(f"A/B count differs: {key}")
        for name, old_name in (
            ("mean_r", "mean_r_observed"),
            ("observed_rate", "observed_rate"),
            ("mean_r_ci_low", "mean_r_ci_low"),
            ("mean_r_ci_high", "mean_r_ci_high"),
        ):
            left, right = row[name], old[old_name]
            if left in ("", "nan") and not right:
                continue
            if not (
                left
                and right
                and math.isclose(float(left), float(right), rel_tol=1e-6, abs_tol=1e-7)
            ):
                raise ValueError(f"A/B metric differs: {key} {name}")
        verified.append(
            {
                **dict(zip(("symbol", "fold", "side", "score_band"), key, strict=True)),
                "candidates": int(row["candidates"]),
                "observed": int(row["observed"]),
                "unknown": int(row["unknown"]),
                "mean_r": row["mean_r"],
                "match": True,
            }
        )
    if any(int(r["eligible_denominator"]) for r in index.values()):
        raise ValueError("A has primary groups absent in B")
    write_csv(out / "a_reconciliation.csv", verified)


def pair_comparisons(out, config):
    bins = defaultdict(lambda: np.zeros((263, 6)))
    for row in read_csv(out / "weekly_principal.csv"):
        key = tuple(row[name] for name in ("symbol", "side", "fold", "score_band"))
        bins[key][int(row["week"])] = json.loads(row["totals"])
    bs = Bootstrap(config)
    out_rows = []
    for symbol, fold, band in itertools.product(SYMBOLS, FOLDS, ("all", *SCORE_NAMES)):
        a = bins[symbol, "BUY", fold.name, band]
        b = bins[symbol, "SELL", fold.name, band]
        out_rows.append(
            {
                "symbol": symbol,
                "fold": fold.name,
                "score_band": band,
                "hypothesis": "H16",
                "comparison": "BUY_vs_SELL",
                **bs.contrast(a, b),
            }
        )
    for side, fold, band in itertools.product(SIDES, FOLDS, ("all", *SCORE_NAMES)):
        a = bins["US100", side, fold.name, band]
        b = bins["JP225", side, fold.name, band]
        out_rows.append(
            {
                "side": side,
                "fold": fold.name,
                "score_band": band,
                "hypothesis": "H10",
                "comparison": "US100_vs_JP225",
                **bs.contrast(a, b),
            }
        )
    return out_rows


def combine(out, units, name):
    # Tables for each completed unit have the same schema except for sparse optional fields.
    paths = [p / f"{name}.csv" for p in units if (p / f"{name}.csv").exists()]
    fields = {}
    for path in paths:
        with path.open(encoding="utf-8", newline="") as stream:
            fields.update(dict.fromkeys(next(csv.reader(stream), [])))
    if not fields:
        return
    temp = out / f"{name}.partial"
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        for path in paths:
            writer.writerows(read_csv(path))
    temp.replace(out / f"{name}.csv")


def analyze(root, out, config_path, config, preparation, launched):
    from .detail_report import create_report
    from .features import utc

    basis = Path(__file__).parent
    input_manifest = out / "input_verification.json"
    code = {
        name: sha256(basis / name)
        for name in (
            "detail.py",
            "detail_input.py",
            "detail_analysis.py",
            "detail_stats.py",
            "detail_report.py",
            "analysis.py",
        )
    }
    spec = Path("docs/research/ed-run-001-detail.md")
    units = []
    measurements = []
    for symbol, fold in itertools.product(SYMBOLS, FOLDS):
        year = utc(fold.split).year
        with load_project(out, symbol, year) as data:
            source = {name: data[name] for name in data.files}
        for side, name in enumerate(SIDES):
            started = time.perf_counter()
            target = out / "units" / symbol / fold.name / name
            target.mkdir(parents=True, exist_ok=True)
            key = {
                "code": code,
                "input_verified": sha256(input_manifest),
                "spec": sha256(spec),
                "config": sha256(config_path),
                "symbol": symbol,
                "fold": fold.name,
                "side": name,
            }
            outputs = tuple(
                target / f"{name}.csv" for name in (*TABLE_NAMES, "weekly_principal")
            )
            measured = target / "timing.json"
            cached = cache_hit(target / "complete.json", key, (*outputs, measured))
            if not cached:
                ctx = {
                    "symbol": symbol,
                    "fold": fold.name,
                    "side": name,
                    "validation_year": year,
                }
                tables = unit(
                    source, fit(out, symbol, fold, side), ctx, side, fold, config
                )
                for dest in outputs:
                    write_csv(dest, tables[dest.stem])
                save_json(measured, {**ctx, "seconds": time.perf_counter() - started})
                mark(target / "complete.json", key, (*outputs, measured))
            units.append(target)
            info = {**read_json(measured), "cached": cached}
            measurements.append(info)
            print(
                f"analysis {symbol}/{fold.name}/{name}: {info['seconds']:.1f}s cached={cached}",
                flush=True,
            )
        del source
    started = time.perf_counter()
    for name in (*TABLE_NAMES, "weekly_principal"):
        combine(out, units, name)
    reconciliation(root, out)
    comparisons = pair_comparisons(out, config)
    write_csv(out / "cross_population_effects.csv", comparisons)
    structures = []
    for item in preparation:
        for kind, combo, field, value, n in item["structure"]:
            structures.append(
                {
                    "symbol": item["symbol"],
                    "year": item["year"],
                    "kind": kind,
                    "side": SIDES[combo // 10],
                    "cost": f"C{combo % 10 // 2}",
                    "mode": ("P", "S")[combo % 2],
                    "field": field,
                    "bucket": value,
                    "count": n,
                }
            )
    write_csv(out / "structure_candidate_summary.csv", structures)
    # Retain the approved A sensitivity table for all other recorded holding windows and target variants.
    write_csv(
        out / "trade_horizon_sensitivity.csv",
        [
            r
            for r in read_csv(root / "score_observation.csv")
            if r["role"] == "validation"
        ],
    )
    create_report(out, root, comparisons)
    save_json(
        out / "run_manifest.json",
        {
            "code_sha256": code,
            "settings_sha256": sha256(config_path),
            "spec_sha256": sha256(spec),
            "input_verification_sha256": sha256(input_manifest),
            "holdout_evaluated": False,
            "feature_or_label_regeneration": False,
            "run_seconds": time.perf_counter() - launched,
            "merge_and_report_seconds": time.perf_counter() - started,
            "units": measurements,
            "artifacts": {p.name: sha256(p) for p in sorted(out.glob("*.csv"))},
        },
    )
