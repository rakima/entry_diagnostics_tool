"""Run all preregistered ED-RUN-006 folds, with hash-checked resumption."""

import argparse
import time
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from research.ed_run_001.__main__ import mark, reusable, save_json, write_csv
from research.ed_run_001.analysis import year_start
from research.ed_run_001.data import sha256
from research.ed_run_001.detail_stats import IDX, assign, divide
from research.ed_run_002.__main__ import record
from research.ed_run_005.models import take
from research.ed_run_005.statistics import splits, weekly

from .analysis import (
    Tables,
    calibration,
    decide,
    groups,
    quant_metrics,
    room_metrics,
    sample_audit,
)
from .core import (
    COLS,
    HORIZONS,
    LEVELS,
    OUT,
    QUANTILES,
    decreasing,
    load,
    old_prediction,
    qualify,
    quantiles,
    read,
    sample_keys,
    support,
    threshold_fit,
    total_ridge,
    violations,
)


def export(t):
    for n, rows in t.items():
        write_csv(OUT / f"{n}.csv", [dict(sorted(r.items())) for r in rows])


def risk_cells(t, ctx, x, y, p, bins):
    valid = np.isfinite(y)
    types = {
        "ATR": assign(x["F15"], (0.6, 1.8)),
        "UTC_hour": x["at"] // 3600 % 24,
        "probability": assign(p, bins),
        **{n: x[n] for n in ("K2", "B3", "R2")},
    }
    for axis, value in types.items():
        for k in np.unique(value):
            g = value == k
            n = int(g.sum())
            o = int((g & valid).sum())
            count = int((g & (y == 1)).sum())
            trade = x["trade"][:, 2]
            t.add(
                "observability",
                **ctx,
                axis=axis,
                group=int(k),
                n=n,
                path_observed=o,
                d2_observed=int((g & (trade[:, IDX["d2_valid"]] == 1)).sum()),
                d3_observed=int((g & (trade[:, IDX["d3_valid"]] == 1)).sum()),
                hits=count,
                path_rate=divide(o, n),
                observed_exceedance=divide(count, o),
            )


def run_unit(folder, symbol, side, year):
    start = time.perf_counter()
    x = load(symbol, side, range(year - 2, year + 1))
    s = load(symbol, side, [year], "S")
    t = Tables()
    common = np.isfinite(x["mae"]).all(axis=1) & (
        x["at"] + 7200 <= year_start(year + 1)
    )
    pending = folder / "probability.partial"
    pred_file = folder / "probability.parquet"
    writer = None
    probabilities = {v: [] for v in COLS}
    outer = {}
    maindata = {}
    folds = {"symbol": symbol, "side": side, "year": year}
    inference = {**folds, "risk": {}, "cal": {}, "pair": {}}
    models = {}
    elapsed = {
        "load_seconds": time.perf_counter() - start,
        "logistic_seconds": 0.0,
        "aggregation_seconds": 0.0,
        "write_seconds": 0.0,
    }
    try:
        for j, h in enumerate(HORIZONS):
            mae = x["mae"][:, j]
            split = splits(x["at"], year, h)
            train, test = split[-1]
            at = x["at"][test]
            xt = {n: a[test] for n, a in x.items()}
            stay = np.isin(s["at"], at)
            if not np.array_equal(s["at"][stay], at) or not np.array_equal(
                s["ids"][stay], xt["ids"]
            ):
                raise ValueError("P/S prediction keys differ")
            obs = np.isfinite(mae[test])
            outer[h] = (at, test)
            for variant in COLS:
                tick = time.perf_counter()
                raw, estimators, logs = threshold_fit(x, mae, train, test, variant)
                p = decreasing(raw)
                if h == 60:
                    oof = decreasing(
                        np.concatenate(
                            [
                                threshold_fit(x, mae, tr, va, variant)[0]
                                for tr, va in split[:2]
                            ]
                        )
                    )
                    models[f"logistic_{variant}"] = estimators
                else:
                    oof = None
                elapsed["logistic_seconds"] += time.perf_counter() - tick
                tick = time.perf_counter()
                ctx = {**folds, "minutes": h, "model": variant}
                for log in logs:
                    t.add("fit", **ctx, **log)
                for name, a, b, n, d in [
                    ("raw", i, k, n, w) for i, k, n, w in violations(-raw)
                ] + [("PAVA", i, k, n, w) for i, k, n, w in violations(-p)]:
                    t.add(
                        "pava_violations",
                        **ctx,
                        stage=name,
                        lower=LEVELS[a],
                        upper=LEVELS[b],
                        count=n,
                        max_gap=d,
                    )
                status, support_bounds = support(x, train, test, variant)
                for name, v in (
                    ("inside", 0),
                    ("missing_core", 1),
                    ("outside_quantiles", 2),
                ):
                    g = status == v
                    t.add(
                        "support",
                        **ctx,
                        reason=name,
                        count=int(g.sum()),
                        observed=int((g & obs).sum()),
                        retained=divide(g.sum(), len(g)),
                        bounds=str(support_bounds),
                        fallback=sum(bool(q["reason"]) for q in logs),
                    )
                probabilities[variant].append(p)
                if variant == "V0":
                    ps = p
                else:
                    ps = decreasing(
                        np.column_stack(
                            [
                                m.predict(take(s, stay, COLS[variant]), "model")[:, 1]
                                for m in estimators
                            ]
                        )
                    )
                for i, level in enumerate(LEVELS):
                    kctx = {**ctx, "level": level}
                    y = np.where(obs, mae[test] >= level, np.nan)
                    so = s["mae"][stay, j]
                    sob = np.isfinite(so)
                    ys = np.where(sob, so >= level, np.nan)
                    edges = (
                        np.unique(np.quantile(oof[:, i], [0.1, 0.25, 0.5, 0.75, 0.9]))
                        if oof is not None
                        else np.arange(0.1, 1, 0.1)
                    )
                    for stage, f in (("raw", raw[:, i]), ("PAVA", p[:, i])):
                        for name, mask in (
                            ("all", np.ones(len(at), dtype=bool)),
                            ("common_120", common[test]),
                            ("inside", status == 0),
                        ):
                            valid = obs & mask
                            t.add(
                                "probability",
                                **kctx,
                                stage=stage,
                                population=name,
                                candidates=int(mask.sum()),
                                observed=int(valid.sum()),
                                brier=divide(
                                    ((f[valid] - y[valid]) ** 2).sum(), valid.sum()
                                ),
                                mean_abs_change=float(
                                    np.mean(np.abs(raw[:, i] - p[:, i]))
                                ),
                                max_abs_change=float(
                                    np.max(np.abs(raw[:, i] - p[:, i]))
                                ),
                                changed=int(
                                    (np.abs(raw[:, i] - p[:, i]) > 1e-12).sum()
                                ),
                            )
                        cal = calibration(
                            t, "calibration", kctx | {"stage": stage}, y, f, edges
                        )
                        t.add("calibration_summary", **kctx, stage=stage, **cal)
                    both = obs & sob
                    t.add(
                        "p_s",
                        **kctx,
                        both=int(both.sum()),
                        p_only=int((obs & ~sob).sum()),
                        s_only=int((sob & ~obs).sum()),
                        neither=int((~obs & ~sob).sum()),
                        brier_p=divide(((p[both, i] - y[both]) ** 2).sum(), both.sum()),
                        brier_s=divide(
                            ((ps[both, i] - ys[both]) ** 2).sum(), both.sum()
                        ),
                    )
                    if h == 60 and i == 1:
                        maindata[variant] = p[:, i]
                        inference["cal"][variant] = cal
                        risk_cells(t, kctx, xt, y, p[:, i], edges)
                        lo, hi = np.quantile(oof[:, i], [0.1, 0.9])
                        inference["risk"][variant] = groups(
                            t, kctx, xt, y, p[:, i], lo, hi, status
                        )
                    elapsed["aggregation_seconds"] += time.perf_counter() - tick
                    tick = time.perf_counter()
                    data = pa.table(
                        {
                            "decision_time": at,
                            "candidate_id": xt["ids"],
                            "minutes": np.full(len(at), h, dtype=np.int16),
                            "model": np.repeat(variant, len(at)),
                            "level": np.full(len(at), level),
                            "observed": y,
                            "raw": raw[:, i],
                            "forecast": p[:, i],
                            "support": status,
                        }
                    )
                    if writer is None:
                        writer = pq.ParquetWriter(
                            pending, data.schema, compression="zstd"
                        )
                    writer.write_table(data)
                    elapsed["write_seconds"] += time.perf_counter() - tick
                    tick = time.perf_counter()
                if h == 60:
                    main_train, main_test = train, test
                    main_status = status if variant == "V2" else None
    finally:
        if writer is not None:
            writer.close()
    pending.replace(pred_file)
    for variant, values in probabilities.items():
        at = outer[120][0]
        indices = [np.searchsorted(outer[h][0], at) for h in HORIZONS]
        for h, idx in zip(HORIZONS, indices, strict=True):
            if not np.array_equal(outer[h][0][idx], at):
                raise ValueError("Horizon candidate keys differ")
        for k, level in enumerate(LEVELS):
            arr = np.column_stack(
                [p[idx, k] for p, idx in zip(values, indices, strict=True)]
            )
            for scope, mask in (
                ("all_common_keys", np.ones(len(at), dtype=bool)),
                ("all_observed", common[outer[120][1]]),
            ):
                for i, j, n, maxgap in violations(arr[mask]):
                    t.add(
                        "horizon_violations",
                        **folds,
                        model=variant,
                        level=level,
                        population=scope,
                        short=HORIZONS[i],
                        long=HORIZONS[j],
                        candidates=int(mask.sum()),
                        count=n,
                        max_gap=maxgap,
                    )
    at = x["at"][main_test]
    m = x["mae"][:, 3]
    f = x["mfe"][:, 3]
    y = np.where(np.isfinite(m[main_test]), m[main_test] >= 1, np.nan)
    for a, b in (("V0", "V1"), ("V0", "V2"), ("V1", "V2")):
        valid = np.isfinite(y)
        inference["pair"][f"{a}/{b}"] = weekly(
            at[valid],
            np.ones(valid.sum()),
            (y[valid] - maindata[a][valid]) ** 2,
            (y[valid] - maindata[b][valid]) ** 2,
        ).tolist()
    quant_t = time.perf_counter()
    sample = sample_keys(x["at"], main_train, m)
    sample_audit(t, folds, x, m, main_train, sample)
    write_csv(
        folder / "quantile_sample_keys.csv",
        [{"candidate_id": x["ids"][i], "at": x["at"][i]} for i in sample],
    )
    base = np.broadcast_to(np.quantile(m[sample], QUANTILES), (len(at), 3))
    extended = {
        "decision_time": at,
        "candidate_id": x["ids"][main_test],
        "mae": m[main_test],
        "mfe": f[main_test],
    }
    for variant in (*COLS, "V0_full"):
        q, created = (
            (
                np.broadcast_to(
                    np.quantile(m[main_train & np.isfinite(m)], QUANTILES), (len(at), 3)
                ),
                None,
            )
            if variant == "V0_full"
            else quantiles(x, m, sample, main_test, variant)
        )
        models[f"quantile_{variant}"] = created
        aligned = probabilities["V0" if variant == "V0_full" else variant][3]
        for i, val in enumerate(QUANTILES):
            extended[f"{variant}_q{int(val * 100)}"] = q[:, i]
        quant_metrics(
            t,
            folds | {"model": variant},
            at,
            {"F15": x["F15"][main_test]},
            m[main_test],
            q,
            base,
            aligned,
        )
    elapsed["quantile_seconds"] = time.perf_counter() - quant_t
    room_t = time.perf_counter()
    old = old_prediction(symbol, side, year, at, m[main_test], f[main_test])
    target = m + f
    rbase = np.full(len(at), np.nanmean(target[main_train]))
    room = {"V0": rbase, "ED005_sum": old["T3"][1][:, 0] + old["T4"][1][:, 0]}
    for variant in ("V1", "V2"):
        room[variant], models[f"ridge_{variant}"] = total_ridge(
            x, target, main_train, main_test, variant
        )
    shared = np.isfinite(target[main_test]) & np.all(
        [np.isfinite(p) for p in room.values()], axis=0
    )
    for variant, p in room.items():
        extended[f"room_{variant}"] = p
        room_metrics(
            t,
            folds | {"model": variant},
            np.where(shared, target[main_test], np.nan),
            p,
            (0, 1, 2, 3, 4, 6, 10),
        )
    for name, (actual, pred) in old.items():
        for c in range(3 if name == "T5" else 1):
            obs = (
                np.where(np.isfinite(actual), actual == c, np.nan)
                if name == "T5"
                else actual
            )
            bins = np.arange(0.1, 1, 0.1) if name == "T5" else (0, 0.5, 1, 1.5, 2, 3, 5)
            for group, mask in (
                ("all", np.ones(len(at), dtype=bool)),
                ("in_domain", main_status == 0),
                ("out_of_domain", main_status != 0),
            ):
                calibration(
                    t,
                    "ed005_calibration",
                    folds | {"target": name, "class": c, "scope": group},
                    obs,
                    pred[:, c],
                    bins,
                    mask,
                )
    elapsed["room_and_existing_seconds"] = time.perf_counter() - room_t
    tick = time.perf_counter()
    extended_path = folder / "excursions.parquet"
    pq.write_table(pa.table(extended), extended_path, compression="zstd")
    model_file = folder / "models.joblib"
    joblib.dump(models, model_file, compress=3)
    info = folder / "summary.json"
    save_json(info, {"tables": t, "inference": inference})
    elapsed["write_seconds"] += time.perf_counter() - tick
    record(
        folder,
        "performance",
        elapsed
        | {
            "prediction_bytes": pred_file.stat().st_size + extended_path.stat().st_size,
            "models_bytes": model_file.stat().st_size,
        },
        time.perf_counter() - start,
    )
    return [
        pred_file,
        extended_path,
        model_file,
        info,
        folder / "performance.json",
        folder / "quantile_sample_keys.csv",
    ]


def run(args):
    start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    inputs_path = OUT / "input_verification.json"
    evidence = qualify()
    save_json(inputs_path, evidence)
    key = {
        "inputs": evidence,
        "spec": sha256(Path("docs/research/ed-run-006.md")),
        "code": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "env": {
            n: version(n)
            for n in ("numpy", "scipy", "pyarrow", "joblib", "scikit-learn")
        },
    }
    t = Tables()
    outcomes = []
    cases = [
        (s, d, y)
        for s in ("US100", "JP225")
        for d in (0, 1)
        for y in (2023, 2024, 2025)
    ]
    for symbol, side, year in cases:
        if args.unit and args.unit != f"{symbol}/{side}/{year}":
            continue
        folder = OUT / symbol / ("BUY", "SELL")[side] / str(year)
        folder.mkdir(parents=True, exist_ok=True)
        marker = folder / "complete.json"
        contract = {"run": key, "symbol": symbol, "side": side, "year": year}
        files = (
            [folder / n for n in read(marker)["artifacts"]] if marker.exists() else []
        )
        if not files or not reusable(marker, contract, files):
            mark(marker, contract, run_unit(folder, symbol, side, year))
        data = read(folder / "summary.json")
        outcomes.append(data["inference"])
        for n, rows in data["tables"].items():
            t.setdefault(n, []).extend(rows)
    if args.unit:
        return
    decide(outcomes, t)
    export(t)
    save_json(
        OUT / "manifest.json",
        {
            "key": key,
            "holdout_evaluated": False,
            "outputs": {f"{n}.csv": sha256(OUT / f"{n}.csv") for n in t},
            "markers": {
                p.relative_to(OUT).as_posix(): sha256(p)
                for p in OUT.glob("*/*/*/complete.json")
            },
        },
    )
    record(
        OUT,
        "run_performance",
        {"units": len(cases), "tables": len(t)},
        time.perf_counter() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unit")
    with threadpool_limits(limits=1):
        run(parser.parse_args())
