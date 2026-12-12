"""Predefined strategy contrasts and validation summaries."""

import numpy as np

from research.ed_run_001.analysis import score_bucket
from research.ed_run_001.detail_stats import (
    IDX,
    Population,
    assign,
    divide,
    edges,
    nonoverlap,
)

from .strategy import FAIL, PARENTS, PASS, UNKNOWN, stages
from .timeline import AGE_NAMES

POSITION = ("F06", "F07", "F09", "F19", "F20", "F21")
TIMING = ("F08", "F16", "F22_1m", "F22_3m", "F22_5m", "F23")
FEASIBILITY = ("F10", "F11", "F12", "F13", "F17")
FORWARD = (5, 15, 30, 60, 120)


def age_values(age):
    return np.select(
        [age < 0, age == 0, age == 1, age <= 3, age <= 6, age <= 12],
        ["unknown", "0", "1", "2-3", "4-6", "7-12"],
        default="13+",
    )


def analyze(x, training, timeline, fold, bootstrap):
    masks = stages(x, x["side"])
    at, fixed, structure = x["at"], x["trade"][:, 0], x["trade"][:, 1]
    eligible = at + 3600 <= fold.end
    pop = Population(at, fixed)
    forward = x["forward"].copy()
    for i, h in enumerate(FORWARD):
        forward[at + h * 60 > fold.end, i] = np.nan
    tables = {}

    def add(table, fields, mask, *, population=pop, ci=False, compare=None, fwd=False):
        result = population.summary(
            mask, bootstrap=bootstrap if ci else None, forward=forward if fwd else None
        )
        if ci:
            result["ci_status"] = (
                "ok" if result["weeks"] >= bootstrap.minimum else "insufficient_weeks"
            )
        if compare is not None:
            result.update(
                bootstrap.contrast(
                    population.week_totals(mask), population.week_totals(compare)
                )
            )
        tables.setdefault(table, []).append({**fields, **result})

    for name, states in masks.items():
        if name == "feasible":
            continue
        chosen = eligible & (states == PASS)
        fields = {
            "condition": name,
            "all_candidates": int(eligible.sum()),
            "score_unavailable": int(
                np.count_nonzero(eligible & ~np.isfinite(x["score"]))
            ),
            "feature_missing": int(
                np.count_nonzero(
                    eligible
                    & ~(
                        np.isfinite(x["F01"])
                        & np.isfinite(x["F02"])
                        & np.isfinite(x["F06"])
                        & np.isfinite(x["F07"])
                        & np.isfinite(x["F08"])
                    )
                )
            ),
            "engine_exclusion": int(np.count_nonzero(eligible & x["engine_exclusion"])),
            "formed": int(chosen.sum()),
            "failed": int(np.count_nonzero(eligible & (states == FAIL))),
            "undetermined": int(np.count_nonzero(eligible & (states == UNKNOWN))),
            "formation_rate": divide(chosen.sum(), eligible.sum()),
        }
        add("strategy_stages", fields, chosen, ci=True)
        for i, h in enumerate(FORWARD):
            horizon_mask = (at + h * 60 <= fold.end) & (states == PASS)
            data = forward[horizon_mask, i]
            seen = data[:, 0] == 1
            tables.setdefault("fixed_horizons", []).append(
                {
                    "condition": name,
                    "minutes": h,
                    "candidates": len(data),
                    "observed": int(seen.sum()),
                    "observed_rate": divide(seen.sum(), len(data)),
                    **{
                        label: divide(data[seen, j].sum(), seen.sum())
                        for j, label in (
                            (2, "directional_return"),
                            (3, "mfe"),
                            (4, "mae"),
                        )
                    },
                }
            )
        if name in PARENTS:
            parent = eligible & (masks[PARENTS[name]] == PASS)
            rejected = parent & (states == FAIL)
            add(
                "ablations",
                {
                    "child": name,
                    "parent": PARENTS[name],
                    "parent_n": int(parent.sum()),
                    "parent_unknown_child": int(
                        np.count_nonzero(parent & (states == UNKNOWN))
                    ),
                },
                parent & chosen,
                compare=rejected,
            )
        if name in ("B0", "B1", "B2", "B3", "B4"):
            months = at.astype("datetime64[s]").astype("datetime64[M]")
            for month in np.unique(months):
                month_base = eligible & (months == month)
                add(
                    "fold_month",
                    {
                        "condition": name,
                        "month": str(month),
                        "all_candidates": int(month_base.sum()),
                    },
                    chosen & month_base,
                )
            positions = np.flatnonzero(eligible)
            for offset in (0, 3, 6):
                sample = positions[nonoverlap(at[positions], offset)]
                kept = np.zeros(len(at), dtype=bool)
                kept[sample] = True
                add(
                    "nonoverlap",
                    {"condition": name, "offset": offset, "b0_count": len(sample)},
                    chosen & kept,
                    ci=True,
                )

    bands = np.array(
        [score_bucket(float(v) if np.isfinite(v) else None) for v in x["score"]]
    )
    for band in np.unique(bands):
        add("m0_baseline", {"score_band": band}, eligible & (bands == band), ci=True)

    train_trend = stages(training, training["side"])["B1"] == PASS
    trend = assign(x["F02"], edges(training["F02"][train_trend], (1 / 3, 2 / 3)))
    atr = assign(x["F15"], (0.6, 1.8))
    hour = (at // 3600) % 24
    trend_base = eligible & (masks["B1"] == PASS)
    for strength in np.unique(trend[trend_base]):
        stratum = trend_base & (trend == strength)
        for name in ("B2-R", "B2-T", "B2", "B3-no-position", "B3"):
            parent = stratum & (masks[PARENTS[name]] == PASS)
            add(
                "position_gate_strata",
                {
                    "trend_bin": int(strength),
                    "child": name,
                    "parent": PARENTS[name],
                    "parent_n": int(parent.sum()),
                    "unknown_n": int(
                        np.count_nonzero(parent & (masks[name] == UNKNOWN))
                    ),
                },
                parent & (masks[name] == PASS),
                compare=parent & (masks[name] == FAIL),
            )
    for name in (*POSITION, *TIMING):
        fixed_bounds = {"F08": (0.5,), "F22_3m": (0.0,)}
        bounds = fixed_bounds.get(name)
        if bounds is None:
            bounds = edges(training[name][train_trend], (1 / 3, 2 / 3))
        bins = assign(x[name], bounds)
        if name == "F22_3m":
            bins = np.where(x[name] == 0, 0, bins)
        for strength in np.unique(trend[trend_base]):
            stratum = trend_base & (trend == strength)
            for group in np.unique(bins[stratum]):
                reference = stratum & (bins == 0) if group > 0 else None
                add(
                    "position_timing_conditions",
                    {
                        "feature": name,
                        "trend_bin": int(strength),
                        "bin": int(group),
                        "train_edges": str(bounds),
                        "reference_bin": 0 if reference is not None else None,
                    },
                    stratum & (bins == group),
                    compare=reference,
                )
    for name in ("B0", "B1", "B2", "B3", "B4"):
        mask = eligible & (masks[name] == PASS)
        for field, groups in (("atr", atr), ("trend", trend), ("utc_hour", hour)):
            for group in np.unique(groups):
                add(
                    "selection_bias",
                    {"condition": name, "axis": field, "bin": int(group)},
                    mask & (groups == group),
                )

    for name, groups in (
        ("state", timeline["state"]),
        ("reason", timeline["reason"]),
        ("event", timeline["b3_event"]),
    ):
        for group in np.unique(groups):
            add(
                "timeline_states",
                {"axis": name, "group": group},
                eligible & (groups == group),
            )
    event = timeline["b3_event"]
    for event_name in ("first_observed", "continuation", "reestablished"):
        for age in AGE_NAMES:
            for current in (PASS, FAIL, UNKNOWN):
                add(
                    "entry_delay",
                    {
                        "origin": "first_b3",
                        "age_bars": age,
                        "event": event_name,
                        "b3_current": int(current),
                    },
                    eligible
                    & (event == event_name)
                    & (timeline["b3_age"] == age)
                    & (timeline["b3_current"] == current),
                    ci=True,
                )
    for origin in ("trend_start", "pullback_start"):
        ages = age_values(timeline[origin + "_bars"])
        for age in AGE_NAMES:
            add(
                "entry_delay",
                {"origin": origin, "age_bars": age, "event": "B3"},
                eligible & (masks["B3"] == PASS) & (ages == age),
                ci=True,
            )

    # Match each later event to the first observed B3 of its own episode once.
    episode = timeline["pullback_episode_id"]
    first = np.flatnonzero(eligible & (event == "first_observed") & (episode >= 0))
    for event_name in ("continuation", "reestablished"):
        later = np.flatnonzero(eligible & (event == event_name) & (episode >= 0))
        _, unique = np.unique(episode[later], return_index=True)
        later = later[unique]
        _, initial, follow = np.intersect1d(
            episode[first], episode[later], return_indices=True
        )
        a, b = first[initial], later[follow]
        both = (fixed[a, IDX["d3_valid"]] == 1) & (fixed[b, IDX["d3_valid"]] == 1)
        # Assign both sides to the initial event's week for paired resampling.
        left, right = Population(at[a], fixed[b]), Population(at[a], fixed[a])
        all_pairs = np.ones(len(a), dtype=bool)
        tables.setdefault("delay_paired", []).append(
            {
                "later_event": event_name,
                "common_episodes": len(a),
                **bootstrap.contrast(
                    left.week_totals(all_pairs & both),
                    right.week_totals(all_pairs & both),
                ),
            }
        )

    for name in ("B3", "B4"):
        base = eligible & (masks[name] == PASS)
        for field in ("all", *FEASIBILITY):
            bounds = (
                ()
                if field == "all"
                else {
                    "F10": (0.75, 1, 2, 3),
                    "F11": (1, 2, 3, 5),
                    "F12": (1, 2, 3),
                    "F13": (0.65,),
                    "F17": (0.1, 0.25),
                }[field]
            )
            groups = np.zeros(len(at)) if field == "all" else assign(x[field], bounds)
            for group in np.unique(groups[base]):
                mask = base & (groups == group)
                levels = mask & np.isfinite(x["sl"]) & np.isfinite(x["tp"])
                invalid_at_open = levels & x["invalid_at_open"]
                common = (
                    mask
                    & (fixed[:, IDX["d3_valid"]] == 1)
                    & (structure[:, IDX["d3_valid"]] == 1)
                )
                info = {
                    "condition": name,
                    "axis": field,
                    "bin": int(group),
                    "edges": str(bounds),
                    "diagnosis_structure": int(levels.sum()),
                    "diagnosis_structure_rate": divide(levels.sum(), mask.sum()),
                    "invalid_at_open": int(invalid_at_open.sum()),
                    "open_geometry_checked": int(
                        np.count_nonzero(levels & x["open_geometry_checked"])
                    ),
                    "invalid_at_open_per_diagnosis": divide(
                        invalid_at_open.sum(), levels.sum()
                    ),
                    "invalid_at_open_rate": divide(
                        invalid_at_open.sum(),
                        np.count_nonzero(levels & x["open_geometry_checked"]),
                    ),
                    "common_observed": int(common.sum()),
                }
                struct_pop = Population(at, structure)
                for method, population in (("fixed", pop), ("structure", struct_pop)):
                    add(
                        "trade_feasibility",
                        {**info, "method": method},
                        mask,
                        population=population,
                    )
                tables.setdefault("paired_exit_methods", []).append(
                    {
                        **info,
                        **bootstrap.contrast(
                            struct_pop.week_totals(common), pop.week_totals(common)
                        ),
                    }
                )
    return tables


def sensitivity(x, fold):
    masks = stages(x, x["side"])
    valid = (x["at"] >= fold.split) & (x["at"] + 3600 <= fold.end)
    for method, index in (("fixed", 0), ("structure", 1)):
        for policy in ("d2_valid", "d3_valid"):
            pop = Population(x["at"], x["trade"][:, index], policy)
            for name in ("B0", "B1", "B2", "B3", "B4"):
                selected = valid & (masks[name] == PASS)
                levels = selected & np.isfinite(x["sl"]) & np.isfinite(x["tp"])
                opening = levels & x["invalid_at_open"]
                yield {
                    "condition": name,
                    "method": method,
                    "policy": policy,
                    "diagnosis_structure_rate": divide(levels.sum(), selected.sum()),
                    "invalid_at_open": int(opening.sum()),
                    "open_geometry_checked": int(
                        np.count_nonzero(levels & x["open_geometry_checked"])
                    ),
                    "invalid_at_open_per_diagnosis": divide(
                        opening.sum(), levels.sum()
                    ),
                    "invalid_at_open_rate": divide(
                        opening.sum(),
                        np.count_nonzero(levels & x["open_geometry_checked"]),
                    ),
                    **pop.summary(selected),
                }
