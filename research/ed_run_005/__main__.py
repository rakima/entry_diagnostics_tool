"""Execute preregistered ED-RUN-005."""

import itertools
import math
import time
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from research.ed_run_001.__main__ import mark, reusable, save_json, write_csv
from research.ed_run_001.analysis import year_start
from research.ed_run_001.data import sha256
from research.ed_run_001.detail_stats import IDX, Population, assign, divide, nonoverlap
from research.ed_run_002.__main__ import record

from .data import (
    FI,
    HORIZONS,
    OUT,
    REASONS,
    SYMBOLS,
    TRADE_HORIZONS,
    label,
    panel,
    prediction_004,
    project,
    read,
    targets,
    verified,
)
from .models import VARIANT_COLUMNS, score_models
from .statistics import (
    corr,
    describe,
    holm,
    inference,
    lag_check,
    losses,
    mean_ci,
    period,
    ratios,
    weekly,
)

PRIMARY = ("T1", "T2", "T3", "T4", "T5")
SELECTION = {
    "T2": ((1, "upper"),),
    "T3": ((None, "upper"),),
    "T4": ((None, "lower"), (None, "upper")),
    "T5": ((0, "upper"), (1, "upper")),
}


def clean(value):
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not math.isfinite(value) else value


def append(tables, name, **r):
    tables.setdefault(name, []).append({k: clean(v) for k, v in r.items()})


def export(out, tables):
    for n, rows in tables.items():
        write_csv(out / f"{n}.csv", [dict(sorted(r.items())) for r in rows])


def scope(proj, symbol, side, year, tables):
    xp = panel(proj, symbol, side, "P", [year])
    xs = panel(proj, symbol, side, "S", [year])
    start, end = year_start(year), year_start(year + 1)
    at = xp["at"]
    context = {"symbol": symbol, "side": side, "year": year}
    observed = {h: targets(xp, h) for h in HORIZONS}
    for h, targets0 in observed.items():
        allowed = period(at, start, end, h)
        sf = targets(xs, h)
        for name, y in targets0.items():
            valid = np.isfinite(y)
            p = valid & allowed
            s = np.isfinite(sf[name]) & allowed
            t = label(xp, h, name == "T5")
            append(
                tables,
                "distributions",
                **context,
                minutes=h,
                target=name,
                candidates=int(allowed.sum()),
                observed_rate=divide(p.sum(), allowed.sum()),
                **describe(y[allowed]),
            )
            append(
                tables,
                "autocorrelation",
                **context,
                minutes=h,
                target=name,
                **lag_check(at[allowed], y[allowed], h),
            )
            append(
                tables,
                "population",
                **context,
                minutes=h,
                target=name,
                both=int((p & s).sum()),
                p_only=int((p & ~s).sum()),
                s_only=int((s & ~p).sum()),
                neither=int((allowed & ~p & ~s).sum()),
                d2=int(((t[:, FI["d2_valid"]] == 1) & allowed).sum()),
                d3=int(((t[:, FI["d3_valid"]] == 1) & allowed).sum()),
            )
            for reason in np.unique(t[allowed & ~valid, FI["d3_reason"]]):
                append(
                    tables,
                    "missing",
                    **context,
                    minutes=h,
                    target=name,
                    reason=REASONS[int(reason)],
                    count=int(
                        (allowed & ~valid & (t[:, FI["d3_reason"]] == reason)).sum()
                    ),
                )
            for axis, values in (
                ("ATR", assign(xp["F15"], (0.6, 1.8))),
                ("UTC_hour", at // 3600 % 24),
                *[(n, xp[n]) for n in ("B3", "K2", "R2")],
            ):
                for v in np.unique(values[allowed]):
                    m = allowed & (values == v)
                    append(
                        tables,
                        "observability",
                        **context,
                        minutes=h,
                        target=name,
                        axis=axis,
                        level=v,
                        candidates=int(m.sum()),
                        observed=int((m & valid).sum()),
                        rate=divide((m & valid).sum(), m.sum()),
                    )
        if h in TRADE_HORIZONS:
            t = label(xp, h, True)
            for flags in ("both_hit", "gap_exit"):
                append(
                    tables,
                    "trade_flags",
                    **context,
                    minutes=h,
                    flag=flags,
                    count=int((allowed & (t[:, FI[flags]] == 1)).sum()),
                )
        for n, m in itertools.combinations(PRIMARY, 2):
            if n not in targets0 or m not in targets0:
                continue
            if "T5" in (n, m):
                trade = n if n == "T5" else m
                other = m if n == "T5" else n
                values = targets0[trade]
                for k in (0, 1, 2):
                    r, nn = corr(
                        np.where(np.isfinite(values), values == k, np.nan)[allowed],
                        targets0[other][allowed],
                        True,
                    )
                    append(
                        tables,
                        "target_correlation",
                        **context,
                        minutes=h,
                        left=other,
                        right=f"T5_class{k}",
                        rho=r,
                        common=nn,
                    )
                continue
            r, nn = corr(targets0[n][allowed], targets0[m][allowed], True)
            append(
                tables,
                "target_correlation",
                **context,
                minutes=h,
                left=n,
                right=m,
                rho=r,
                common=nn,
            )
    full = period(at, start, end, 120)
    for name in PRIMARY:
        available = [h for h in HORIZONS if name in observed[h]]
        common = full & np.all(
            [np.isfinite(observed[h][name]) for h in available], axis=0
        )
        for h, k in itertools.combinations(available, 2):
            m = period(at, start, end, max(h, k))
            a, b = observed[h][name], observed[k][name]
            if name == "T5":
                valid = m & np.isfinite(a) & np.isfinite(b)
                append(
                    tables,
                    "horizon_correlation",
                    **context,
                    target=name,
                    left=h,
                    right=k,
                    common=int(valid.sum()),
                    all_horizons=int(common.sum()),
                    agreement=divide((a[valid] == b[valid]).sum(), valid.sum()),
                    common_agreement=divide(
                        (a[common] == b[common]).sum(), common.sum()
                    ),
                )
            else:
                r, n = corr(a[m], b[m], True)
                rr, _ = corr(a[common], b[common], True)
                append(
                    tables,
                    "horizon_correlation",
                    **context,
                    target=name,
                    left=h,
                    right=k,
                    rho=r,
                    common=n,
                    all_horizons=int(common.sum()),
                    all_horizons_rho=rr,
                )


def symmetry(proj, symbol, year, tables):
    a, b = (panel(proj, symbol, i, "P", [year]) for i in (0, 1))
    if not np.array_equal(a["at"], b["at"]):
        raise ValueError("BUY/SELL symmetry keys differ")
    for h in HORIZONS:
        x, y = (label(v, h, scenario="c0") for v in (a, b))
        k = (x[:, FI["d3_valid"]] == 1) & (y[:, FI["d3_valid"]] == 1)
        n = label(a, h)
        q = label(b, h)
        rr = x[k, FI["directional_return"]]
        sr = y[k, FI["directional_return"]]
        mismatch = int((rr != -sr).sum())
        mfe_mae = int((x[k, FI["mfe"]] != y[k, FI["mae"]]).sum())
        mae_mfe = int((x[k, FI["mae"]] != y[k, FI["mfe"]]).sum())
        wrong_class = int(((rr != 0) & ((rr > 0) == (sr > 0))).sum())
        append(
            tables,
            "symmetry",
            symbol=symbol,
            year=year,
            minutes=h,
            common=int(k.sum()),
            missing=int((~k).sum()),
            one_side_missing=int(
                ((x[:, FI["d3_valid"]] == 1) != (y[:, FI["d3_valid"]] == 1)).sum()
            ),
            zeros=int((rr == 0).sum()),
            return_mismatch=mismatch,
            nonzero_class_mismatch=wrong_class,
            mfe_mae_mismatch=mfe_mae,
            mae_mfe_mismatch=mae_mfe,
            c2_non_opposite=int(
                (
                    n[k, FI["directional_return"]] != -q[k, FI["directional_return"]]
                ).sum()
            ),
        )
        if mismatch or mfe_mae or mae_mfe or wrong_class:
            raise ValueError("Unexpected C0 BUY/SELL inconsistency")


def assess(y, p, b, at, metric, classification, mask):
    use = (
        mask
        & np.isfinite(y)
        & (
            np.isfinite(p).all(axis=1)
            if classification
            else np.isfinite(p) & np.isfinite(b)
        )
    )
    yy, pp, bb = y[use], p[use], b[use]
    v, w = losses(yy, pp, metric), losses(yy, bb, metric)

    def average(a):
        return (
            float(np.sqrt(a.mean()) if metric == "rmse" else a.mean())
            if len(a)
            else None
        )

    base, model = average(w), average(v)
    r = {
        "candidates": int(mask.sum()),
        "observed": len(yy),
        "metric": metric,
        "baseline": base,
        "model_loss": model,
        "relative_improvement": 1 - model / base
        if base and model is not None
        else None,
    }
    if classification:
        r["log_loss"] = divide(losses(yy, pp, "log").sum(), len(yy))
        r["brier"] = divide(
            ((pp[:, 1] - yy) ** 2).sum()
            if classification == 2
            else ((pp - np.eye(classification)[yy.astype(int)]) ** 2).sum(),
            len(yy),
        )
        for c in range(classification):
            cls = yy == c
            if 0 < cls.sum() < len(cls):
                r[f"auc_{c}"] = roc_auc_score(cls, pp[:, c])
                r[f"pr_auc_{c}"] = average_precision_score(cls, pp[:, c])
    else:
        r["mae"] = divide(np.abs(yy - pp).sum(), len(yy))
        r["mean_baseline_mae"] = divide(np.abs(yy - bb).sum(), len(yy))
        r["spearman"] = corr(yy, pp, True)[0]
    return r, weekly(at[use], np.ones(len(v)), w, v)


def selection_tables(tables, ctx, x, at, pred, oof, te, end):
    target = ctx["target"]
    h = ctx["minutes"]
    actual = label(x, h)[te]
    ref = Population(at, x["trade2"][te, 0])
    y = ref.trade[:, IDX["realized_r"]]
    v = ref.trade[:, IDX["d3_valid"]] == 1
    risk = np.where(v, y, np.nan)
    eligible = at + 3600 <= end
    for c, d in SELECTION.get(target, ()):
        probs = pred if c is None else pred[:, c]
        fit = oof if c is None else oof[:, c]
        fit = fit[np.isfinite(fit)]
        if not len(fit):
            continue
        cut = float(np.quantile(fit, 0.9 if d == "upper" else 0.1))
        selected = np.isfinite(probs) & (
            (probs >= cut) if d == "upper" else (probs <= cut)
        )
        m = selected & eligible
        group = {
            **ctx,
            "class": c,
            "tail": d,
            "threshold": cut,
            "ties": int((eligible & (probs == cut)).sum()),
            "residual_rate": divide(m.sum(), eligible.sum()),
            "threshold_candidates": int(eligible.sum()),
        }
        feat = actual[m]
        finite = feat[np.isfinite(feat[:, FI["mae_atr"]])]
        append(
            tables,
            "selection",
            **group,
            **ref.summary(m),
            **mean_ci(at[m], risk[m]),
            path_observed=len(finite),
            mean_mfe=divide(finite[:, FI["mfe_atr"]].sum(), len(finite)),
            mean_mae=divide(finite[:, FI["mae_atr"]].sum(), len(finite)),
            mean_return=divide(finite[:, FI["directional_return"]].sum(), len(finite)),
            mae_ge1=divide((finite[:, FI["mae_atr"]] >= 1).sum(), len(finite)),
            **{f"mae_{k}": z for k, z in describe(finite[:, FI["mae_atr"]]).items()},
        )
        for cost in range(5):
            pc0 = Population(at, x[f"trade{cost}"][te, 0])
            rv = pc0.trade[:, IDX["realized_r"]]
            both = m & v & (pc0.trade[:, IDX["d3_valid"]] == 1)
            append(
                tables,
                "cost",
                **group,
                cost=cost,
                **pc0.summary(m),
                common=int(both.sum()),
                paired_r_delta=divide((rv[both] - y[both]).sum(), both.sum()),
            )
        for offset in (0, 3, 6):
            keep = np.zeros(len(at), dtype=bool)
            idx = np.flatnonzero(eligible)
            keep[idx[nonoverlap(at[idx], offset, minutes=max(60, h))]] = True
            append(
                tables, "nonoverlap", **group, offset=offset, **ref.summary(m & keep)
            )


def targets_for(h):
    names = (
        "T1",
        "T1_ratio",
        "T1_C2",
        "T2",
        "T2_C2",
        "T3",
        "T3_price",
        "T4",
        "T4_price",
    )
    return (*names, "T5") if h in TRADE_HORIZONS else names


def run_unit(proj, symbol, side, year, unit):
    start = time.perf_counter()
    x = panel(proj, symbol, side, "P", range(year - 2, year + 1))
    end = year_start(year + 1)
    all_forward = np.all([np.isfinite(targets(x, h)["T1"]) for h in HORIZONS], axis=0)
    all_trades = np.all(
        [np.isfinite(targets(x, h)["T5"]) for h in TRADE_HORIZONS], axis=0
    )
    tables = {}
    models = []
    infer = []
    timing = {
        "load_seconds": time.perf_counter() - start,
        "training_seconds": 0.0,
        "aggregation_seconds": 0.0,
        "write_seconds": 0.0,
    }
    path = unit / "predictions.parquet"
    temp = path.with_suffix(".partial")
    writer = None
    try:
        for h in HORIZONS:
            values = targets(x, h)
            excursion = {}
            for name in targets_for(h):
                y = values[name]
                classes = 3 if name == "T5" else 2 if name.startswith("T2") else 0
                metric = "log" if classes == 3 else "brier" if classes else "rmse"
                variants = ["X1"]
                if h == 60:
                    if name in ("T2", "T4", "T5"):
                        variants.append("X3")
                    if name in ("T4", "T5"):
                        variants.append("X4")
                    if name in ("T3", "T4"):
                        variants.append("Vol")
                    if name in ("T2", "T4"):
                        variants.extend(("Shared_direction", "Shared_instrument"))
                    if len(variants) > 1:
                        variants.append("Fixed_X1")
                for variant in variants:
                    timer = time.perf_counter()
                    columns = VARIANT_COLUMNS[
                        "X3_shared"
                        if variant.startswith("Shared")
                        else "X1"
                        if variant == "Fixed_X1"
                        else variant
                    ]
                    shared = None
                    if variant.startswith("Shared"):
                        other = (
                            symbol
                            if variant == "Shared_direction"
                            else ("JP225" if symbol == "US100" else "US100")
                        )
                        d = 1 - side if variant == "Shared_direction" else side
                        o = panel(proj, other, d, "P", range(year - 2, year + 1))
                        yy = targets(o, h)[name]
                        shared = (
                            {n: np.concatenate((x[n], o[n])) for n in ("at", *columns)},
                            np.concatenate((y, yy)),
                        )
                        del o
                    model, p, b, oof, te, tr, logs = score_models(
                        x, y, year, h, columns, classes, variant, shared
                    )
                    del shared
                    timing["training_seconds"] += time.perf_counter() - timer
                    timer = time.perf_counter()
                    ctx = {
                        "symbol": symbol,
                        "side": side,
                        "year": year,
                        "minutes": h,
                        "target": name,
                        "variant": variant,
                    }
                    for log in logs:
                        append(tables, "solver", **ctx, **log)
                    at = x["at"][te]
                    yy = y[te]
                    for group, m in (
                        ("all", np.ones(len(at), dtype=bool)),
                        (
                            "common_120",
                            ((all_trades if name == "T5" else all_forward)[te])
                            & (at + 7200 <= end),
                        ),
                    ):
                        metrics, w = assess(yy, p, b, at, metric, classes, m)
                        if not classes and model.median is not None:
                            keep = m & np.isfinite(yy)
                            metrics["median_baseline_mae"] = divide(
                                np.abs(yy[keep] - model.median).sum(), keep.sum()
                            )
                        append(
                            tables, "performance", **ctx, population=group, **metrics
                        )
                        if (
                            group == "all"
                            and variant == "X1"
                            and h == 60
                            and name in PRIMARY
                        ):
                            infer.append(
                                {"target": name, "metric": metric, "weekly": w.tolist()}
                            )
                    for c in range(classes) if classes else [None]:
                        pred = p[:, c] if classes else p
                        train_p = oof[:, c] if classes else oof
                        finite = train_p[np.isfinite(train_p)]
                        bins = assign(
                            pred,
                            np.unique(np.quantile(finite, [0.1, 0.25, 0.5, 0.75, 0.9]))
                            if len(finite)
                            else (),
                        )
                        for group in np.unique(bins):
                            chosen = bins == group
                            obs = chosen & np.isfinite(yy)
                            append(
                                tables,
                                "calibration",
                                **ctx,
                                cls=c,
                                bin=int(group),
                                candidates=int(chosen.sum()),
                                observed=int(obs.sum()),
                                observed_rate=divide(obs.sum(), chosen.sum()),
                                predicted=divide(
                                    pred[chosen & np.isfinite(pred)].sum(),
                                    (chosen & np.isfinite(pred)).sum(),
                                ),
                                actual=divide(
                                    ((yy[obs] == c) if classes else yy[obs]).sum(),
                                    obs.sum(),
                                ),
                            )
                    if variant == "X1":
                        selection_tables(tables, ctx, x, at, p, oof, te, end)
                        if name in ("T3", "T4"):
                            excursion[name] = p
                        if name == "T5" and h == 60:
                            t = label(x, h, True)[:, FI["realized_r"]]
                            means = np.array(
                                [
                                    divide(
                                        t[tr & (y == k)].sum(), (tr & (y == k)).sum()
                                    )
                                    for k in (0, 1, 2)
                                ],
                                dtype=float,
                            )
                            expected = p @ means
                            evidence = prediction_004(
                                symbol, ("BUY", "SELL")[side], year, at, x["id"][te]
                            )
                            truth = evidence.pop("realized_r")
                            original = np.where(np.isfinite(yy), t[te], np.nan)
                            if not np.allclose(original, truth, equal_nan=True):
                                raise ValueError("T6 observed R differs")
                            candidates = {**evidence, "T5_mixture": expected}
                            for model_name, pp in candidates.items():
                                paired = np.isfinite(truth) & np.isfinite(pp)
                                common = paired & np.isfinite(expected)
                                append(
                                    tables,
                                    "expected_r",
                                    **ctx,
                                    model=model_name,
                                    common=int(common.sum()),
                                    observed=int(paired.sum()),
                                    rmse=float(
                                        np.sqrt(
                                            np.mean((truth[paired] - pp[paired]) ** 2)
                                        )
                                    ),
                                    common_rmse=float(
                                        np.sqrt(
                                            np.mean((truth[common] - pp[common]) ** 2)
                                        )
                                    ),
                                    training_class_means=str(means.tolist()),
                                )
                            extra = unit / "expected_r.parquet"
                            partial = extra.with_suffix(".partial")
                            pq.write_table(
                                pa.table(
                                    {
                                        "decision_time": at,
                                        "candidate_id": x["id"][te],
                                        "realized_r": truth,
                                        **candidates,
                                    }
                                ),
                                partial,
                                compression="zstd",
                            )
                            partial.replace(extra)
                            models.append(extra)
                            append(
                                tables,
                                "expected_r",
                                **ctx,
                                model="T5_mixture_distribution",
                                **describe(expected),
                            )
                    timing["aggregation_seconds"] += time.perf_counter() - timer
                    start_write = time.perf_counter()
                    fn = unit / f"{name}-{h}-{variant}.joblib"
                    joblib.dump(model, fn, compress=3)
                    models.append(fn)
                    c0 = np.full(len(at), np.nan)
                    probs = [
                        p[:, k] if classes > k else p if not classes and k == 0 else c0
                        for k in range(3)
                    ]
                    baselines = [
                        b[:, k] if classes > k else b if not classes and k == 0 else c0
                        for k in range(3)
                    ]
                    table = pa.table(
                        {
                            "at": at,
                            "target": np.repeat(name, len(at)),
                            "minutes": np.full(len(at), h, dtype=np.int16),
                            "variant": np.repeat(variant, len(at)),
                            "observed": yy,
                            **{
                                f"pred{k}": np.asarray(a, dtype=np.float64)
                                for k, a in enumerate(probs)
                            },
                            **{
                                f"base{k}": np.asarray(a, dtype=np.float64)
                                for k, a in enumerate(baselines)
                            },
                        }
                    )
                    if writer is None:
                        writer = pq.ParquetWriter(
                            temp, table.schema, compression="zstd"
                        )
                    writer.write_table(table)
                    timing["write_seconds"] += time.perf_counter() - start_write
            for key, observed, predicted in zip(
                ("total", "difference", "ratio"),
                ratios(values["T3"][te], values["T4"][te]),
                ratios(excursion["T3"], excursion["T4"]),
                strict=True,
            ):
                r, n = corr(observed, predicted, True)
                append(
                    tables,
                    "excursions",
                    symbol=symbol,
                    side=side,
                    year=year,
                    minutes=h,
                    measure=key,
                    negative_mfe=int((excursion["T3"] < 0).sum()),
                    negative_mae=int((excursion["T4"] < 0).sum()),
                    common=n,
                    spearman=r,
                    pred_defined=int(np.isfinite(predicted).sum()),
                    **describe(observed),
                )
    finally:
        if writer is not None:
            writer.close()
    temp.replace(path)
    result = unit / "results.json"
    save_json(result, {"tables": tables, "inference": infer})
    record(
        unit,
        "performance",
        timing
        | {
            "prediction_bytes": path.stat().st_size,
            "model_bytes": sum(p.stat().st_size for p in models),
        },
        time.perf_counter() - start,
    )
    return [path, result, unit / "performance.json", *models]


def run():
    start = time.perf_counter()
    inputs = verified()
    OUT.mkdir(parents=True, exist_ok=True)
    save_json(OUT / "input_verification.json", inputs)
    key = {
        "inputs": inputs,
        "requirements": sha256(Path("research/config/ed-run-004-requirements.txt")),
        "settings": sha256(Path("docs/research/ed-run-005.md")),
        "code": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "environment": {
            n: version(n)
            for n in ("numpy", "scipy", "pyarrow", "scikit-learn", "joblib")
        },
    }
    proj = OUT / "projection"
    proj.mkdir(exist_ok=True)
    for symbol in SYMBOLS:
        for year in range(2021, 2026):
            started = time.perf_counter()
            m = proj / f"{symbol}-{year}.json"
            files = [
                proj / f"{symbol}-{direction}-{mode}-{year}.npz"
                for direction in (0, 1)
                for mode in ("P", "S")
            ]
            project_key = {**key, "code": {"data.py": key["code"]["data.py"]}}
            contract = {"run": project_key, "symbol": symbol, "year": year}
            cached = reusable(m, contract, files)
            if not cached and m.exists():
                previous = read(m)["key"]
                old_run = previous["run"]
                if old_run["code"].get("data.py") == key["code"]["data.py"]:
                    reduced = {
                        **previous,
                        "run": {**old_run, "code": project_key["code"]},
                    }
                    cached = reduced == contract and reusable(m, previous, files)
            if not cached:
                project(proj, symbol, year)
            mark(m, contract, files)
            record(
                proj,
                f"{symbol}-{year}-performance",
                {"cached": cached, "bytes": sum(p.stat().st_size for p in files)},
                time.perf_counter() - started,
            )
    tables = {}
    tick = time.perf_counter()
    audit = OUT / "distribution_checkpoint.json"
    result = OUT / "distribution.json"
    if not reusable(audit, key, [result]):
        for symbol in SYMBOLS:
            for year in range(2021, 2026):
                for side in (0, 1):
                    scope(proj, symbol, side, year, tables)
                symmetry(proj, symbol, year, tables)
        save_json(result, tables)
        mark(audit, key, [result])
    tables = read(result)
    export(OUT, tables)
    record(
        OUT,
        "distribution_performance",
        {"tables": len(tables)},
        time.perf_counter() - tick,
    )
    all_infer = {}
    for symbol in SYMBOLS:
        for side, direction in enumerate(("BUY", "SELL")):
            for year in range(2023, 2026):
                unit = OUT / symbol / direction / str(year)
                unit.mkdir(parents=True, exist_ok=True)
                m = unit / "complete.json"
                files = [unit / n for n in read(m)["artifacts"]] if m.exists() else []
                contract = {"run": key, "symbol": symbol, "side": side, "year": year}
                if not files or not reusable(m, contract, files):
                    paths = run_unit(proj, symbol, side, year, unit)
                    mark(m, contract, paths)
                data = read(unit / "results.json")
                for table, rows in data["tables"].items():
                    tables.setdefault(table, []).extend(rows)
                for row in data["inference"]:
                    all_infer.setdefault(
                        (symbol, side, row["target"], row["metric"]), []
                    ).append(row["weekly"])
    outcomes = []
    for ident, pools in sorted(all_infer.items()):
        symbol, side, target, metric = ident
        outcomes.append(
            {
                "symbol": symbol,
                "side": side,
                "target": target,
                "metric": metric,
                "primary": symbol == "US100",
                **inference(pools, metric),
            }
        )
    indices = [i for i, row in enumerate(outcomes) if row["primary"]]
    if len(indices) != 10:
        raise ValueError("Primary family must contain exactly ten hypotheses")
    adjusted = holm([outcomes[i]["p"] for i in indices])
    for i, padj in zip(indices, adjusted, strict=True):
        row = outcomes[i]
        material = (row.get("improvement") or 0) >= 0.005
        evidence = padj < 0.05
        row.update(
            adjusted_p=float(padj),
            material=material,
            statistical=evidence,
            passed=bool(material and evidence and row["positive_folds"] >= 2),
        )
    tables["qualification"] = [
        {k: clean(v) for k, v in row.items()} for row in outcomes
    ]
    export(OUT, tables)
    save_json(
        OUT / "manifest.json",
        {
            "key": key,
            "holdout_evaluated": False,
            "markers": {
                p.relative_to(OUT).as_posix(): sha256(p)
                for p in OUT.glob("*/*/*/complete.json")
            },
            "outputs": {f"{n}.csv": sha256(OUT / f"{n}.csv") for n in sorted(tables)},
        },
    )
    record(OUT, "run_performance", {"tables": len(tables)}, time.perf_counter() - start)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
