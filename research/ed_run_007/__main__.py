"""Reassess ED006 with unchanged predictions and partial-M1 witnesses."""

import argparse
import ast
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from research.ed_run_001.data import sha256
from research.ed_run_006.analysis import Tables, calibration
from research.ed_run_006.core import OUT
from research.ed_run_007.evidence import identification
from research.ed_run_007.run import (
    DEST,
    M1,
    M5,
    YEARS,
    compare_prices,
    dump,
    exclusive,
    gap_audit,
    m5_audit,
    peak_memory,
    prices,
    projected,
    rows,
    unit,
    verify,
    write_csv,
)

MODELS = ("V0", "V1", "V2")


def existing(table, side, year):
    return [
        r
        for r in rows(OUT / f"{table}.csv")
        if (r["symbol"], r["side"], r["year"], r["minutes"], r["level"])
        == ("US100", str(side), str(year), "60", "1.0")
    ]


def summary(mask, y, p):
    known = mask & np.isfinite(y)
    n, o = int(mask.sum()), int(known.sum())
    h = int((known & (y == 1)).sum())
    lower, upper = identification(y[mask])
    b0, b1 = identification(y[mask], p[mask])
    return {
        "candidates": n,
        "observed": o,
        "hits": h,
        "nonhits": o - h,
        "unknown": n - o,
        "certainty_rate": o / n if n else None,
        "hit_rate": h / o if o else None,
        "brier": float(np.mean((y[known] - p[known]) ** 2)) if o else None,
        "lower": lower,
        "upper": upper,
        "brier_lower": b0,
        "brier_upper": b1,
    }


def aggregate(folder, year, side, m1, m5):
    x = projected(year, side)
    states, coverage, supplemental, new = compare_prices(folder, x, m1, m5, side)
    legacy = x["old"]
    forecast_file = OUT / f"US100/{('BUY', 'SELL')[side]}/{year}/probability.parquet"
    risk = existing("risk_groups", side, year)
    old_cal = existing("calibration", side, year)
    old_perf = existing("probability", side, year)
    t = Tables()
    ctx = {"year": year, "fold": year - 2022, "direction": ("BUY", "SELL")[side]}
    original_path = np.isfinite(legacy)
    impact = coverage != 60
    missing_entry = states == "missing_next_open"
    at = x["at"]
    hours = at // 3600 % 24
    months = at.astype("datetime64[s]").astype("datetime64[M]").astype(str)
    axes = {
        "month": months,
        "hour": hours.astype(str),
        "F15": np.digitize(np.nan_to_num(x["F15"], nan=-1), [0, 0.6, 1, 1.5]).astype(
            str
        ),
        "F16": np.digitize(np.nan_to_num(x["F16"], nan=-1), [0, 1, 2.5]).astype(str),
        **{k: x[k].astype(str) for k in ("B3", "K2", "R2")},
    }
    joint = np.char.add(np.char.add(axes["hour"], "/"), axes["F15"])
    joint = np.char.add(np.char.add(joint, "/"), axes["F16"])
    axes["hour_F15_F16"] = joint
    populations = {
        "complete": original_path,
        "m1_new": np.isin(states, ["prefix", "suffix"]),
        "m1_confirmed": np.isfinite(new),
        "m5_additional": supplemental,
        "unknown": ~np.isfinite(new),
        "unknown_after_m5": ~np.isfinite(new) & ~supplemental,
        "all": np.ones(len(at), dtype=bool),
    }
    y_m5 = np.where(supplemental, 1, new)
    probabilities = {}
    for model in MODELS:
        data = pq.read_table(
            forecast_file,
            filters=[
                ("minutes", "=", 60),
                ("level", "=", 1.0),
                ("model", "=", model),
            ],
        )
        if not (
            np.array_equal(data["decision_time"].to_numpy(), at)
            and np.array_equal(data["candidate_id"].to_numpy(), x["id"])
            and np.array_equal(data["observed"].to_numpy(), legacy, equal_nan=True)
        ):
            raise ValueError("Fixed forecast keys or existing targets differ")
        p = data["forecast"].to_numpy()
        if not ((p >= 0) & (p <= 1)).all():
            raise ValueError("Invalid stored probability")
        probabilities[model] = p
        ref = next(
            r
            for r in old_perf
            if r["stage"] == "PAVA" and r["model"] == model and r["population"] == "all"
        )
        c = ctx | {"model": model}
        risk_reference = {r["risk"]: r for r in risk if r["model"] == model}
        lo, hi = (
            float(risk_reference["all"][f"threshold_{key}"]) for key in ("low", "high")
        )
        groups = {
            "all": populations["all"],
            "low": (p <= lo) & (lo < hi),
            "high": (p >= hi) & (lo < hi),
        }
        bins = tuple(
            ast.literal_eval(
                next(
                    r["edges"]
                    for r in old_cal
                    if r["stage"] == "PAVA" and r["model"] == model
                )
            )
        )
        baseline = summary(groups["all"], legacy, p)
        if (
            baseline["candidates"] != int(ref["candidates"])
            or baseline["observed"] != int(ref["observed"])
            or not np.isclose(
                baseline["brier"], float(ref["brier"]), atol=1e-14, rtol=0
            )
        ):
            raise ValueError("ED006 probability table differs")
        t.add(
            "legacy_replay",
            **c,
            candidates=baseline["candidates"],
            observed=baseline["observed"],
            brier=baseline["brier"],
            status="matched",
            forecast_sha256=sha256(forecast_file),
        )
        for name, g in groups.items():
            old = summary(g, legacy, p)
            source = risk_reference[name]
            for measured, stored in (
                ("candidates", "candidates"),
                ("observed", "observed_path"),
                ("hits", "exceedances"),
            ):
                if old[measured] != int(source[stored]):
                    raise ValueError("ED006 risk group differs")
            for stage, y in (("legacy", legacy), ("m1", new), ("m5_sensitivity", y_m5)):
                s = summary(g, y, p)
                if s["observed"] < old["observed"] or s["upper"] != old["upper"]:
                    raise ValueError("Positive-only recovery invariant failed")
                t.add(
                    "risk_bounds",
                    **c,
                    group=name,
                    stage=stage,
                    **s,
                    threshold_low=lo,
                    threshold_high=hi,
                    path_observed=old["observed"],
                    s_path_observed=int((g & x["s_path"]).sum()),
                    d2_observed=int((g & x["d2_valid"]).sum()),
                    d3_observed=int((g & x["d3_valid"]).sum()),
                )
            if name != "all":
                for axis, values in axes.items():
                    for band in np.unique(values):
                        m = g & (values == band)
                        t.add(
                            "environment",
                            **c,
                            group=name,
                            axis=axis,
                            band=band,
                            count=int(m.sum()),
                            path_observed=int((m & original_path).sum()),
                            m1_recovered=int((m & populations["m1_new"]).sum()),
                        )
        for stage, y in (("legacy", legacy), ("m1", new), ("m5_sensitivity", y_m5)):
            a, b = [summary(groups[n], y, p) for n in ("low", "high")]
            if a["candidates"] and b["candidates"]:
                t.add(
                    "high_low",
                    **c,
                    stage=stage,
                    lower=b["lower"] - a["upper"],
                    upper=b["upper"] - a["lower"],
                    observed_difference=b["hit_rate"] - a["hit_rate"]
                    if a["hit_rate"] is not None and b["hit_rate"] is not None
                    else None,
                )
        for name, mask in populations.items():
            y = (
                y_m5
                if name == "m5_additional"
                else legacy
                if name == "complete"
                else new
            )
            cal = calibration(
                t, "calibration", c | {"population": name}, y, p, bins, mask
            )
            t.add("performance", **c, population=name, **summary(mask, y, p), **cal)
    for model, reference in (("V1", "V0"), ("V2", "V1")):
        for stage, y in (("legacy", legacy), ("m1", new), ("m5_sensitivity", y_m5)):
            low, high = identification(
                y, probabilities[model], probabilities[reference]
            )
            t.add(
                "paired_brier",
                **ctx,
                model=model,
                reference=reference,
                stage=stage,
                lower=low,
                upper=high,
            )
    for axis in ("month", "hour"):
        for group in np.unique(axes[axis]):
            g = axes[axis] == group
            t.add(
                "impact",
                **ctx,
                axis=axis,
                group=group,
                candidates=int(g.sum()),
                affected=int((g & impact).sum()),
                affected_rate=float(impact[g].mean()),
                missing_entry=int((g & missing_entry).sum()),
                window_gap=int((g & impact & ~missing_entry).sum()),
                verified_closure=0,
                prefix=int((g & (states == "prefix")).sum()),
                suffix=int((g & (states == "suffix")).sum()),
                m5=int((g & supplemental).sum()),
            )
    for name, records in t.items():
        write_csv(folder / f"{name}.csv", records)


def run(output):
    started = time.perf_counter()
    if output.resolve() != DEST.resolve():
        raise ValueError("Use the registered ED007 output directory")
    provenance = verify()
    input_seconds = time.perf_counter() - started
    m1, m5 = prices(M1, "time", 60), prices(M5, "open_time", 300)
    output.mkdir(parents=True, exist_ok=True)

    def quality(p):
        write_csv(p / "gaps.csv", gap_audit(m1))
        dump(p / "m5_trial.json", m5_audit(m1, m5))

    with exclusive(output):
        run_units(output, provenance, quality, m1, m5, started, input_seconds)


def run_units(output, provenance, quality, m1, m5, started, input_seconds):
    markers = {"quality": unit(output / "quality", provenance, quality)}
    for year in YEARS:
        for side in (0, 1):
            name = f"{year}-{('BUY', 'SELL')[side]}"
            markers[name] = unit(
                output / name,
                provenance | {"year": year, "side": side},
                lambda p, y=year, d=side: aggregate(p, y, d, m1, m5),
            )
            print(name, markers[name]["seconds"], markers[name]["bytes"], flush=True)
    manifest = {
        "inputs": provenance,
        "units": markers,
        "input_seconds": input_seconds,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_working_set_bytes": peak_memory(),
    }
    pending = output / "manifest.partial"
    dump(pending, manifest)
    pending.replace(output / "manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEST)
    run(parser.parse_args().output)
