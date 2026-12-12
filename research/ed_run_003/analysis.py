"""Bounded summaries of preregistered contrasts."""

from itertools import combinations

import numpy as np

from research.ed_run_001.detail_stats import (
    IDX,
    Population,
    assign,
    divide,
    nonoverlap,
)
from research.ed_run_002.strategy import FAIL, PASS, UNKNOWN

from .strategy import PARENTS

REPRESENTATIVE = ("B3", "B3-no-position", "K2", "K3", "R2", "R3", "R-structure")
FAMILIES = ("K0", "K1", "K2", "K3", "K4", "R0", "R1", "R2", "R3", "R4", "R-structure")
HORIZONS = (5, 15, 30, 60, 120)


def summarize(x, masks, regime, g, prior, timeline, fold, bs, bounds):
    at = x["at"]
    base = at + 3600 <= fold.end
    pop = Population(at, x["trade"][:, 0])
    structure = Population(at, x["trade"][:, 1])
    tables = {}

    def add(table, fields, mask, *, p=pop, ci=False, against=None):
        row = p.summary(mask, bootstrap=bs if ci else None)
        if ci:
            row["ci_status"] = (
                "ok" if row["weeks"] >= bs.minimum else "insufficient_weeks"
            )
        if against is not None:
            row.update(bs.contrast(p.week_totals(mask), p.week_totals(against)))
        tables.setdefault(table, []).append({**fields, **row})

    eligible = np.flatnonzero(base)
    scheduled = []
    for offset in (0, 3, 6):
        keep = np.zeros(len(at), dtype=bool)
        keep[eligible[nonoverlap(at[eligible], offset)]] = True
        scheduled.append(keep)
    for name, state in masks.items():
        chosen = base & (state == PASS)
        if name in FAMILIES or name in ("B3", "B3-no-position"):
            add(
                "stages",
                {
                    "condition": name,
                    "all_candidates": int(base.sum()),
                    "failed": int((base & (state == FAIL)).sum()),
                    "undetermined": int((base & (state == UNKNOWN)).sum()),
                    "formation_rate": divide(chosen.sum(), base.sum()),
                },
                chosen,
                ci=True,
            )
        if name in PARENTS:
            parent_name = PARENTS[name]
            parent = base & (masks[parent_name] == PASS)
            add(
                "ablations",
                {
                    "condition": name,
                    "parent": parent_name,
                    "parent_n": int(parent.sum()),
                    "undetermined": int((parent & (state == UNKNOWN)).sum()),
                },
                parent & chosen,
                against=parent & (state == FAIL),
            )
        if name not in (*FAMILIES, "B3", "B3-no-position", "K2-no-market"):
            continue
        for i, h in enumerate(HORIZONS):
            forward = x["forward"][(at + h * 60 <= fold.end) & (state == PASS), i]
            obs = forward[:, 0] == 1
            tables.setdefault("forward", []).append(
                {
                    "condition": name,
                    "minutes": h,
                    "candidates": len(forward),
                    "observed": int(obs.sum()),
                    "observed_rate": divide(obs.sum(), len(forward)),
                    **{
                        n: divide(forward[obs, j].sum(), obs.sum())
                        for j, n in ((2, "directional_return"), (3, "mfe"), (4, "mae"))
                    },
                }
            )
        month = at.astype("datetime64[s]").astype("datetime64[M]")
        for key in np.unique(month):
            add(
                "monthly",
                {"condition": name, "month": str(key)},
                chosen & (month == key),
            )
        for offset, keep in zip((0, 3, 6), scheduled, strict=True):
            add(
                "nonoverlap",
                {"condition": name, "offset": offset, "b0_count": int(keep.sum())},
                chosen & keep,
                ci=True,
            )

    for left, right in combinations(REPRESENTATIVE, 2):
        l, r = masks[left], masks[right]
        relation = (
            "nested"
            if (left, right) in (("B3", "B3-no-position"), ("K2", "K3"), ("R2", "R3"))
            else "cross_condition"
        )
        for name, mask in {
            "both": (l == PASS) & (r == PASS),
            "left_only": (l == PASS) & (r == FAIL),
            "right_only": (r == PASS) & (l == FAIL),
            "neither": (l == FAIL) & (r == FAIL),
            "indeterminate": (l == UNKNOWN) | (r == UNKNOWN),
        }.items():
            add(
                "overlap",
                {"left": left, "right": right, "relation": relation, "group": name},
                base & mask,
            )
    arr = np.stack([masks[n] for n in REPRESENTATIVE])
    for name, mask in {
        "multiple": (arr == PASS).sum(0) >= 2,
        "none": (arr == FAIL).all(0),
        "indeterminate": (arr == UNKNOWN).any(0),
        "single_confirmed": ((arr == PASS).sum(0) == 1) & ~(arr == UNKNOWN).any(0),
    }.items():
        add("overlap", {"group": name}, base & mask)

    atr = assign(x["F15"], (0.6, 1.8))
    if bounds is None:
        raise ValueError("Missing preregistered training-fold edges")
    for condition in ("K0", "K2-no-market", "K2", "K3", "R2", "R3", "R-structure"):
        chosen = base & (masks[condition] == PASS)
        numeric = {
            "atr_prior": assign(prior["F15"], (0.6, 1.8)),
            "atr_current": atr,
            "atr_change": np.sign(x["F15"] - prior["F15"]),
            "utc_hour": (at // 3600) % 24,
            "trend_strength": assign(prior["F02"], bounds),
            "prior_trend_age": assign(timeline["previous_trend_age"], (1, 4, 13)),
        }
        trend_now = (x["F01"] == 1) & (x["F02"] > 0)
        numeric["trend_transition"] = np.select(
            [regime == "unknown", trend_now & (regime == "aligned"), trend_now],
            ["unknown", "continuing", "new"],
            default="other",
        )
        for axis, values in {"market": regime, **numeric}.items():
            if values.dtype.kind == "f":
                values = np.where(np.isfinite(values), values, 99)
            for group in np.unique(values[chosen]):
                add(
                    "market_bias",
                    {
                        "condition": condition,
                        "axis": axis,
                        "bin": str(group),
                        "trend_train_edges": str(bounds),
                    },
                    chosen & (values == group),
                )
        measures = (
            {
                "distance": (g["distance"] / prior["atr"], (0, 0.5, 1)),
                "body": (g["body"], (0.5,)),
                "wick": (g["wick"], (0.25, 0.5)),
                "prior_distance": (g["prior_distance"] / prior["atr"], (0.25, 0.5, 1)),
                "m15": (prior["F03"], (0,)),
                "h1": (prior["F04"], (0,)),
            }
            if condition.startswith("K")
            else {
                "rsi": (x["F14"], (30, 70)),
                "ema50": (x["F20"], (-1, 0, 1)),
                "shock": (x["F16"], (2.5,)),
                "one_minute": (x["F22_1m"], (0,)),
                "three_minute": (x["F22_3m"], (0,)),
                "five_minute": (x["F22_5m"], (0,)),
                "shock_age": (timeline["shock_age"], (0, 1, 4, 13)),
            }
        )
        for name, (value, limits) in measures.items():
            bins = assign(value, limits)
            for group in np.unique(bins[chosen]):
                add(
                    "quality",
                    {
                        "condition": condition,
                        "measure": name,
                        "bin": int(group),
                        "edges": str(limits),
                    },
                    chosen & (bins == group),
                )
                if name == "distance" and condition in ("K2", "K3"):
                    for atr_group in (-1, 0, 1, 2):
                        add(
                            "quality",
                            {
                                "condition": condition,
                                "measure": name,
                                "bin": int(group),
                                "edges": str(limits),
                                "prior_atr_bin": atr_group,
                            },
                            chosen
                            & (bins == group)
                            & (numeric["atr_prior"] == atr_group),
                        )

    for prefix in ("k", "r"):
        events, reasons = timeline[prefix + "_event"], timeline[prefix + "_reason"]
        for axis, values in (("event", events), ("reason", reasons)):
            for group in np.unique(values):
                add(
                    "timeline",
                    {"strategy": prefix, "axis": axis, "state": group},
                    base & (values == group),
                )
        first_names = ("initial", "new_level") if prefix == "k" else ("initial",)
        first = np.flatnonzero(base & np.isin(events, first_names))
        for state in np.unique(events):
            if not state or state == "setup":
                continue
            for age in (-1, *range(13)):
                add(
                    "ages",
                    {"strategy": prefix, "state": state, "bars": age},
                    base
                    & (events == state)
                    & (
                        (timeline[prefix + "_age"] == age) & ~timeline["start_unknown"]
                        if age >= 0
                        else (
                            timeline["start_unknown"] | (timeline[prefix + "_age"] < 0)
                        )
                    ),
                    ci=True,
                )
        later = np.flatnonzero(
            base & (events == ("rebreak" if prefix == "k" else "reversal_again"))
        )
        episode = timeline[prefix + "_start"]
        _, unique = np.unique(episode[later], return_index=True)
        later = later[unique]
        _, i, j = np.intersect1d(episode[first], episode[later], return_indices=True)
        a, b = first[i], later[j]
        valid = (x["trade"][a, 0, IDX["d3_valid"]] == 1) & (
            x["trade"][b, 0, IDX["d3_valid"]] == 1
        )
        left = Population(at[a], x["trade"][b, 0])
        right = Population(at[a], x["trade"][a, 0])
        tables.setdefault("episode_pairs", []).append(
            {
                "strategy": prefix,
                "pairs": len(a),
                **bs.contrast(left.week_totals(valid), right.week_totals(valid)),
            }
        )
    for condition in ("K3", "K4", "R3", "R4"):
        chosen = base & (masks[condition] == PASS)
        for name, limits in {
            "all": (),
            "F10": (0.75, 1, 2, 3),
            "F11": (1, 2, 3, 5),
            "F12": (1, 2, 3),
            "F13": (0.65,),
            "F17": (0.1, 0.25),
        }.items():
            bins = (
                np.zeros(len(at), dtype=int)
                if name == "all"
                else assign(x[name], limits)
            )
            for group in np.unique(bins[chosen]):
                mask = chosen & (bins == group)
                levels = mask & np.isfinite(x["sl"]) & np.isfinite(x["tp"])
                geometry = levels & x["open_geometry_checked"]
                common = (
                    mask
                    & (x["trade"][:, 0, IDX["d3_valid"]] == 1)
                    & (x["trade"][:, 1, IDX["d3_valid"]] == 1)
                )
                info = {
                    "condition": condition,
                    "axis": name,
                    "bin": int(group),
                    "edges": str(limits),
                    "levels": int(levels.sum()),
                    "level_rate": divide(levels.sum(), mask.sum()),
                    "geometry_observed": int(geometry.sum()),
                    "geometry_unknown_rate": divide(
                        (levels & ~geometry).sum(), levels.sum()
                    ),
                    "open_invalid_rate": divide(
                        (geometry & x["invalid_at_open"]).sum(), geometry.sum()
                    ),
                }
                for method, p in (("fixed", pop), ("structure", structure)):
                    add("feasibility", {**info, "method": method}, mask, p=p)
                tables.setdefault("method_pairs", []).append(
                    {
                        **info,
                        **bs.contrast(
                            structure.week_totals(common), pop.week_totals(common)
                        ),
                    }
                )
    return tables
