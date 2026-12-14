"""Monthly candidate ownership and streaming label generation."""

import time

import numpy as np
import pyarrow.parquet as pq

from research.ed_run_007.run import peak_memory
from research.ed_run_009.__main__ import fit_frozen
from research.ed_run_009.evaluation import describe
from research.ed_run_009.labels import HORIZON_MS, LIMITS, Paths, minute_label
from research.ed_run_009.model import features
from research.ed_run_010.ingest import MONTHS, ROOT, YEAR, bounds
from research.ed_run_010.sensitivity import sensitivity


def file(month, kind, root=ROOT):
    return root / month / f"{month}-{kind}.parquet"


def bars(months, kind, root=ROOT):
    blocks = [pq.read_table(file(m, kind, root)) for m in months]
    return {
        k: np.concatenate([f[k].to_numpy() for f in blocks])
        for k in blocks[0].column_names
    }


def adjacent_indices(month, months=MONTHS):
    i = months.index(month)
    return i, months[max(i - 1, 0) : i + 2]


def quote_window(
    month, root=ROOT, *, months=MONTHS, month_bounds=bounds, tail_month=None
):
    _, neighbors = adjacent_indices(month, months)
    lo, hi = month_bounds(month)
    if tail_month is not None:
        neighbors = (*neighbors, tail_month)
        hi += 9 * 3600 * 1000
    blocks = []
    for m in neighbors:
        path = file(m, "ticks", root)
        if pq.read_schema(path).metadata[b"series"] != b"OANDA_OFFICIAL_US100":
            raise ValueError(f"Unexpected tick series for {m}")
        table = pq.read_table(
            path,
            columns=["utc_ms", "bid_tick", "ask_tick"],
            filters=[("utc_ms", ">=", lo - 60000), ("utc_ms", "<=", hi + HORIZON_MS)],
        )
        blocks.append(tuple(table[k].to_numpy() for k in table.column_names))
    t, b, a = (np.concatenate(s) for s in zip(*blocks))
    if np.any(np.diff(t) < 0):
        raise ValueError("Cross-month quote chronology differs")
    return t, b, a


def candidate_indices(
    at, month, *, months=MONTHS, year_bounds=YEAR, month_bounds=bounds
):
    lo, hi = month_bounds(month)
    # Keep any old candidates outside the archive footprint in the first or
    # last owner partition, where they receive an explicit boundary reason.
    left = year_bounds[0] if month == months[0] else lo
    right = year_bounds[1] if month == months[-1] else hi
    return np.flatnonzero((at * 1000 >= left) & (at * 1000 < right))


def month_rows(
    month,
    units,
    root=ROOT,
    *,
    months=MONTHS,
    year_bounds=YEAR,
    month_bounds=bounds,
    history_months=(),
    tail_month=None,
):
    start = time.perf_counter()
    i, near = adjacent_indices(month, months)
    t, bid, ask = quote_window(
        month, root, months=months, month_bounds=month_bounds, tail_month=tail_month
    )
    paths = Paths(t, bid, ask)
    # M5 is small. Load all available predecessor bar partitions so the
    # historical reset-state and trailing 400 bars are exactly reproducible.
    if tail_month is not None:
        near = (*near, tail_month)
    bars5 = bars(
        (*history_months, *months[: i + 1], *((tail_month,) if tail_month else ())),
        "M5",
        root,
    )
    bars1 = bars(near, "M1", root)
    end = (
        year_bounds[1]
        if tail_month
        else min(month_bounds(months[-1])[1], year_bounds[1])
    )
    loaded = time.perf_counter()
    ix = candidate_indices(
        units[0]["at"],
        month,
        months=months,
        year_bounds=year_bounds,
        month_bounds=month_bounds,
    )
    at0 = units[0]["at"][ix]
    f = features(bars5, at0)
    feature_done = time.perf_counter()
    rows, totals = (
        [],
        {
            "load_seconds": loaded - start,
            "feature_seconds": feature_done - loaded,
            "labels_seconds": 0.0,
            "inference_seconds": 0.0,
        },
    )
    for side, unit in units.items():
        s = time.perf_counter()
        idx = candidate_indices(
            unit["at"],
            month,
            months=months,
            year_bounds=year_bounds,
            month_bounds=month_bounds,
        )
        at = unit["at"][idx]
        if not np.array_equal(at, at0):
            raise ValueError("BUY and SELL monthly timing differs")
        p, outside = fit_frozen(unit, f, at)
        totals["inference_seconds"] += time.perf_counter() - s
        s = time.perf_counter()
        for j, k in enumerate(idx):
            decision = int(unit["at"][k])
            r = {
                "decision_time": decision,
                "candidate_id": str(unit["id"][k]),
                "side": side,
                "archive_month": month,
                "month": str(np.datetime64(decision, "s").astype("datetime64[M]")),
                "expiry_ms": decision * 1000 + HORIZON_MS,
                "p_old": unit["expected"][k],
                "p": p[j],
                "v0": unit["v0"],
                "outside": bool(outside[j]),
                "old_atr": unit["atr"][k],
                "old_F15": unit["F15"][k],
                "old_F16": unit["F16"][k],
                "A_hit": unit["observed"][k],
            }
            r.update({name: field[j] for name, field in f.items()})
            base = minute_label(bars1, decision, f["atr"][j], bool(side), end)
            details, c, d = paths.labels(decision, f["atr"][j], bool(side), end)
            r.update(details)
            r.update(sensitivity(paths, decision, f["atr"][j], bool(side), end, c, d))
            for mode, labeled in zip("BCD", (base, c, d)):
                r.update({f"{mode}_{key}": val for key, val in labeled.items()})
                if mode in "CD":
                    for limit in LIMITS:
                        valid = bool(labeled and details["max_gap_ms"] <= limit * 1000)
                        r[f"{mode}_eligible_{limit}"] = valid
                        r[f"{mode}_sl_tp_{limit}"] = (
                            labeled["first_observed_threshold"] if valid else None
                        )
            if r["expiry_ms"] > end or decision * 1000 < month_bounds(months[0])[0]:
                reason = "archive_or_year_boundary"
            elif r["history"] < 400:
                reason = "insufficient_400_m5"
            elif not np.isfinite(r["atr"]):
                reason = "stale_m5"
            elif not details:
                reason = "no_eligible_entry"
            elif details["max_gap_ms"] > 60000:
                reason = "quote_gap_over_60_seconds"
            else:
                reason = "eligible_60_seconds"
            r["quality_reason"] = reason
            rows.append(r)
        totals["labels_seconds"] += time.perf_counter() - s
    totals["peak_working_set_bytes"] = peak_memory()
    first = [
        r for r in rows if r["side"] == 0 and np.isfinite(r["atr"]) and r["atr"] > 0
    ]
    lo, hi = month_bounds(month)
    own = (t >= lo) & (t < hi)
    t, bid, ask = t[own], bid[own], ask[own]
    spread = (ask - bid) / 10
    attr = np.full(len(t), np.nan)
    f15, f16, risk = (np.full(len(t), -1, dtype=np.int8) for _ in range(3))
    if first:
        ref = np.array([r["decision_time"] * 1000 for r in first])
        idx = np.searchsorted(ref, t, side="right") - 1
        known = (idx >= 0) & (t - ref[np.maximum(idx, 0)] < 300000)
        k = idx[known]
        attr[known] = np.array([r["atr"] for r in first])[k]
        f15[known] = np.digitize(np.array([r["F15"] for r in first])[k], [0.6, 1, 1.5])
        f16[known] = np.digitize(np.array([r["F16"] for r in first])[k], [1, 2.5])
        p = np.array([r["p"] for r in first])[k]
        risk[known] = np.where(
            p <= units[0]["lo"], 0, np.where(p >= units[0]["hi"], 2, 1)
        )
    month_utc = (t // 1000).astype("datetime64[s]").astype("datetime64[M]")
    tick_spread = []
    axes = {
        "all": np.zeros(len(t), dtype=np.int8),
        "UTC_hour": (t // 3600000 % 24).astype(np.int8),
        "F15": f15,
        "F16": f16,
        "BUY_risk": risk,
        "ATR": np.where(np.isfinite(attr), np.digitize(attr, [10, 20, 40]), -1),
    }
    for tag in np.unique(month_utc):
        active = month_utc == tag
        for axis, band in axes.items():
            for k in np.unique(band[active]):
                m = active & (band == k)
                for unit, v in (("price", spread[m]), ("ATR", spread[m] / attr[m])):
                    tick_spread.append(
                        {
                            "archive_month": month,
                            "month_utc": str(tag),
                            "axis": axis,
                            "band": int(k),
                            "unit": unit,
                            **describe(v),
                        }
                    )
    totals["seconds"] = time.perf_counter() - start
    totals["peak_working_set_bytes"] = peak_memory()
    return rows, tick_spread, totals
