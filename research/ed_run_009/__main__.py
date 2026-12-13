"""Run independent official-tick and frozen ED006 comparisons."""

import argparse
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from research.ed_run_001.data import sha256
from research.ed_run_007.run import exclusive, peak_memory, write_csv
from research.ed_run_009.data import (
    MONTHS,
    PRIOR,
    RESULTS,
    ROOT,
    SEGMENTS,
    make_bars,
    month_bounds,
    read,
    segment,
    write,
)
from research.ed_run_009.evaluation import describe, summarize
from research.ed_run_009.ingest import ingest
from research.ed_run_009.labels import HORIZON_MS, LIMITS, Paths, minute_label
from research.ed_run_009.model import features, predict, replay

DEST = RESULTS / "ed-run-009"


def ts(v):
    return int(datetime.fromisoformat(v).timestamp())


def fit_frozen(unit, f, at):
    x = {"F15": f["F15"], "F16": f["F16"], "at": at}
    eligible = np.isfinite(x["F15"]) & np.isfinite(x["F16"])
    p = np.full(len(at), np.nan)
    if eligible.any():
        p[eligible] = predict(
            unit["estimators"], {k: v[eligible] for k, v in x.items()}
        )[:, 1]
    outside = np.zeros(len(at), dtype=bool)
    if unit["bounds"]:
        for key, (lo, hi) in unit["bounds"].items():
            outside |= (x[key] < lo) | (x[key] > hi)
    return p, outside


def candidate_span(unit, months):
    start, end = month_bounds(months[0])[0], month_bounds(months[-1])[1]
    select = (unit["at"] * 1000 >= start) & (unit["at"] * 1000 < end)
    return np.flatnonzero(select), end


def candidate_rows(months, models, windows, source):
    started = time.perf_counter()
    t, bid, ask = segment(months, source)
    bars5, _ = make_bars(t, bid, 300)
    bars1, _ = make_bars(t, bid, 60)
    paths = Paths(t, bid, ask)
    loaded = time.perf_counter()
    year = int(months[0][:4])
    rows = []
    metrics = {
        "segment_read_and_ohlc_seconds": loaded - started,
        "features_seconds": 0.0,
        "frozen_inference_seconds": 0.0,
        "labels_seconds": 0.0,
    }
    spans = {month: month_bounds(month) for month in months}
    feature_cache = {}
    for side in (0, 1):
        unit = models[year, side]
        ix, end_bound = candidate_span(unit, months)
        at = unit["at"][ix]
        start = time.perf_counter()
        key = at.tobytes()
        if key not in feature_cache:
            feature_cache[key] = features(bars5, at)
        f = feature_cache[key]
        metrics["features_seconds"] += time.perf_counter() - start
        start = time.perf_counter()
        p, outside = fit_frozen(unit, f, at)
        metrics["frozen_inference_seconds"] += time.perf_counter() - start
        start = time.perf_counter()
        for j, k in enumerate(ix):
            decision = int(unit["at"][k])
            month = next(
                m for m, (lo, hi) in spans.items() if lo <= decision * 1000 < hi
            )
            lo, hi = (ts(v) for v in windows[MONTHS[month]])
            row = {
                "decision_time": decision,
                "candidate_id": unit["id"][k].item(),
                "month": month,
                "side": side,
                "expiry_ms": decision * 1000 + HORIZON_MS,
                "trial": bool(lo <= decision and decision + 3600 <= hi),
                "p_old": unit["expected"][k],
                "p": p[j],
                "outside": bool(outside[j]),
                "old_atr": unit["atr"][k],
                "old_F15": unit["F15"][k],
                "old_F16": unit["F16"][k],
                "A_hit": unit["observed"][k],
            }
            row.update({name: field[j] for name, field in f.items()})
            minute = minute_label(bars1, decision, f["atr"][j], bool(side), end_bound)
            details, c, d = paths.labels(decision, f["atr"][j], bool(side), end_bound)
            row.update(details)
            for mode, res in zip("BCD", (minute, c, d)):
                row.update({f"{mode}_{k}": v for k, v in res.items()})
            for mode, res in zip("CD", (c, d)):
                for limit in LIMITS:
                    valid = bool(res and details["max_gap_ms"] <= limit * 1000)
                    row[f"{mode}_eligible_{limit}"] = valid
                    row[f"{mode}_y_{limit}"] = res["hit"] if valid else None
                    row[f"{mode}_sl_tp_{limit}"] = (
                        res["first_observed_threshold"] if valid else None
                    )
                row[f"{mode}_evidence"] = (
                    True
                    if res.get("hit")
                    else (False if row[f"{mode}_eligible_60"] else None)
                )
            if not details:
                row["quality_reason"] = (
                    "source_period_boundary"
                    if row["expiry_ms"] > end_bound
                    else "no_entry_in_minute"
                )
            elif not np.isfinite(row["atr"]):
                row["quality_reason"] = "no_fresh_400_m5"
            elif details["max_gap_ms"] > 60000:
                row["quality_reason"] = "quote_gap_over_60_seconds"
            else:
                row["quality_reason"] = "eligible_60_seconds"
            rows.append(row)
        metrics["labels_seconds"] += time.perf_counter() - start
    # ATR for the all-tick reference is the most recent eligible candidate
    # in the same five-minute interval. Report its actual denominator.
    first = [
        r for r in rows if r["side"] == 0 and np.isfinite(r["atr"]) and r["atr"] > 0
    ]
    ref = np.array([r["decision_time"] * 1000 for r in first])
    ratio = np.empty(0)
    tick_stats = []
    if len(ref):
        idx = np.searchsorted(ref, t, side="right") - 1
        support = (idx >= 0) & (t - ref[np.maximum(idx, 0)] < 300000)
        ar = np.array([r["atr"] for r in first])
        ratio = (ask[support] - bid[support]) / 10 / ar[idx[support]]
    else:
        support = np.zeros(len(t), dtype=bool)
    for month in months:
        lo, hi = spans[month]
        mask = (t >= lo) & (t < hi)
        for hour in (None, *range(24)):
            sel = mask if hour is None else mask & (t // 3600000 % 24 == hour)
            for unit, values in (
                ("price", (ask[sel] - bid[sel]) / 10),
                ("ATR", ratio[sel[support]]),
            ):
                tick_stats.append(
                    {
                        "month": month,
                        "utc_hour": hour,
                        "unit": unit,
                        "sample": "all_ticks",
                        **describe(values),
                    }
                )
    metrics["rows"] = len(rows)
    metrics["peak_working_set_bytes"] = peak_memory()
    if len(months) > 1:
        if months != ("2023-11", "2023-12"):
            raise ValueError("Unregistered adjacent months")
        j = int(np.searchsorted(t, spans[months[1]][0]))
        metrics["nov_dec_boundary_gap_ms"] = int(t[j] - t[j - 1])
        if metrics["nov_dec_boundary_gap_ms"] != 235:
            raise ValueError("November–December boundary differs")
    return rows, metrics, tick_stats


def write_rows(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    pq.write_table(
        pa.table({k: [r.get(k) for r in rows] for k in keys}), path, compression="zstd"
    )


def run():
    started = time.perf_counter()
    if (DEST / "manifest.json").exists():
        raise FileExistsError("An ED009 completed result already exists")
    windows = read(PRIOR.parent / "ed-run-008-trial" / "trial_windows.json")
    replay_start = time.perf_counter()
    models = {
        (year, side): replay(year, side) for year in (2023, 2024) for side in (0, 1)
    }
    replay_seconds = time.perf_counter() - replay_start
    replay_audit = [
        {
            "year": y,
            "side": s,
            "candidates": len(v["at"]),
            "max_replay_error": v["max_replay_error"],
            "model_sha256": v["model_hash"],
            "prediction_sha256": v["prediction_hash"],
            "risk_thresholds": [v["lo"], v["hi"]],
            "calibration_edges": v["edges"],
            "support_bounds": v["bounds"],
        }
        for (y, s), v in models.items()
    ]
    DEST.mkdir(parents=True, exist_ok=True)
    audit = ingest()
    with exclusive(DEST):
        pending = DEST / f"pending-{uuid4()}"
        pending.mkdir()
        write(pending / "input_manifest.json", audit)
        write(pending / "replay.json", replay_audit)
        all_rows, tick_spread, performance = [], [], {}
        for months in SEGMENTS:
            rows, timing, spreads = candidate_rows(months, models, windows, ROOT)
            start = time.perf_counter()
            for month in months:
                write_rows(
                    pending / f"{month}-candidate-labels.parquet",
                    [r for r in rows if r["month"] == month],
                )
            timing["write_labels_seconds"] = time.perf_counter() - start
            all_rows.extend(rows)
            tick_spread.extend(spreads)
            performance["+".join(months)] = timing
            print(months, timing, flush=True)
        start = time.perf_counter()
        reference = summarize(all_rows, models, MONTHS)
        for name, records in reference.items():
            write_csv(pending / f"{name}.csv", records)
        write_csv(pending / "tick_spreads.csv", tick_spread)
        write(
            pending / "performance.json",
            {
                "replay_seconds": replay_seconds,
                "segments": performance,
                "aggregation_seconds": time.perf_counter() - start,
                "seconds": time.perf_counter() - started,
                "peak_working_set_bytes": peak_memory(),
            },
        )
        code = Path(__file__).parent
        manifest = {
            "sealed_2026": True,
            "official_series": "OANDA_OFFICIAL_US100",
            "weeks_minimum": 20,
            "inference": "descriptive; ED006 frozen, no refit",
            "registered_windows": windows,
            "code": {f.name: sha256(f) for f in code.glob("*.py")},
            "preregistration_sha256": sha256(code / "README.md"),
            "input_rows": sum(v["rows"] for v in audit.values()),
            "outputs": {
                f.name: {"bytes": f.stat().st_size, "sha256": sha256(f)}
                for f in pending.iterdir()
            },
        }
        write(pending / "manifest.json", manifest)
        for name in manifest["outputs"]:
            (pending / name).replace(DEST / name)
        (pending / "manifest.json").replace(DEST / "manifest.json")
        pending.rmdir()


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
