"""Run ED-RUN-004 with immutable research inputs."""

import itertools
import json
import math
import platform
import time
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from research.ed_run_001.__main__ import mark, reusable, save_json, write_csv
from research.ed_run_001.analysis import FOLDS
from research.ed_run_001.data import sha256
from research.ed_run_001.detail_stats import IDX, Population
from research.ed_run_002.__main__ import record

from .data import OUTPUT, SETS, annual, complete_features, verify
from .evaluate import corr, decision, error, evaluate, observed, paired_errors
from .models import FIXED_SPECS, GRIDS, STRATEGIES, choose, fit, folds, gate, subset


def clean(v):
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def combine(parts):
    return {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}


def expose(model, x):
    baseline_missing = ~np.isfinite(x["F01"]) & ~np.isfinite(x["F02"])
    result = model.predict(x)
    if model.kind != "raw":
        result[baseline_missing] = model.average
    return result


def coefficient_rows(model, name, x, y, train, params):
    if model.transform is None or not hasattr(model.model, "coef_"):
        return []
    estimators = {"common": model.model}
    if model.kind == "strategy":
        estimators.update({n: e for n, e in model.extra.items() if e is not None})
    result = []
    for strategy, est in estimators.items():
        population = train & np.isfinite(y)
        if strategy != "common":
            population &= x[strategy] == 1
        for feature, w in zip(model.transform.names, est.coef_, strict=True):
            result.append(
                {
                    "model": name,
                    "strategy": strategy,
                    "feature": feature,
                    "coefficient": float(w),
                    "intercept": float(est.intercept_),
                    "regularization": str(params),
                    "alpha": float(est.alpha),
                    "training_n": int(population.sum()),
                    "zero": bool(w == 0),
                }
            )
    return result


def training_stats(x, y, train):
    result = []
    for name in STRATEGIES:
        m = train & (x[name] == 1) & np.isfinite(y)
        weeks = len(np.unique((x["at"][m] + 3 * 86400) // 604800))
        result.append(
            {
                "strategy": name,
                "observed": int(m.sum()),
                "weeks": weeks,
                "qualified": bool(m.sum() >= 500 and weeks >= 20),
            }
        )
    return result


def parquet(path, columns):
    temp = path.with_suffix(".partial")
    pq.write_table(pa.table(columns), temp, compression="zstd")
    temp.replace(path)


def run_unit(x, s, year, unit, shared=None):
    started = time.perf_counter()
    splits = folds(x["at"], year)
    train, test = splits[-1]
    y = observed(x["trade2"])
    test_x = subset(x, test)
    test_s = subset(s, folds(s["at"], year)[-1][1])
    if not np.array_equal(test_x["at"], test_s["at"]):
        raise ValueError("P/S validation times differ")
    preds, pred_s, cut, model_info, tables = {}, {}, {}, {}, {}
    durations = {
        "internal_seconds": 0.0,
        "refit_seconds": 0.0,
        "prediction_seconds": 0.0,
        "aggregation_seconds": 0.0,
    }
    models = {**{n: (f, [p]) for n, (f, p) in FIXED_SPECS.items()}, **GRIDS}
    if shared is not None:
        models.update(
            Shared_direction=("X3_shared", [("ridge", 0.01)]),
            Shared_instrument=("X3_shared", [("ridge", 0.01)]),
        )
    artifacts = []
    for name, (features, grid) in models.items():
        t = time.perf_counter()
        xx = x if shared is None or name not in shared else shared[name]
        yy = y if xx is x else observed(xx["trade2"])
        ss = splits if xx is x else folds(xx["at"], year)
        columns = SETS[features]
        internal_file = unit / f"{name}-internal.parquet"
        writers = []
        losses = []
        all_predictions = []
        for index, params in enumerate(grid):
            pieces = []
            n = sse = 0
            for j, (inner_train, inner_valid) in enumerate(ss[:2]):
                model = fit(xx, yy, inner_train, columns, params)
                # For sharing variants retain this cohort's own inner forecast stream.
                evaluation = splits[j][1]
                vv = subset(x, evaluation)
                p = expose(model, vv)
                actual = y[evaluation]
                cnt, total = error(actual, p, np.ones(len(p), dtype=bool))
                n += cnt
                sse += total
                pieces.append(p)
                writers.append(
                    pa.table(
                        {
                            "configuration": np.full(len(p), index, dtype=np.int16),
                            "split": np.full(len(p), j + 1, dtype=np.int8),
                            "at": vv["at"],
                            "candidate_id": vv["id"],
                            "prediction": p,
                        }
                    )
                )
                tables.setdefault("internal_selection", []).append(
                    {
                        "model": name,
                        "configuration": index,
                        "split": j + 1,
                        "parameters": str(params),
                        "n": cnt,
                        "rmse": math.sqrt(total / cnt) if cnt else None,
                    }
                )
            all_predictions.append(np.concatenate(pieces))
            losses.append(math.sqrt(sse / n) if n else math.inf)
        winner = choose(losses)
        internal = pa.concat_tables(writers)
        pq.write_table(internal, internal_file, compression="zstd")
        artifacts.append(internal_file)
        durations["internal_seconds"] += time.perf_counter() - t
        vals = all_predictions[winner]
        vals = vals[np.isfinite(vals)]
        cut[name] = (
            np.quantile(vals, (0.8, 0.9, 0.95)) if len(vals) else np.full(3, np.nan)
        )
        tables.setdefault("thresholds", []).extend(
            {
                "model": name,
                "top_percent": pct,
                "threshold": float(q),
                "configuration": winner,
                "oof_n": len(vals),
                "internal_rmse": losses[winner],
            }
            for pct, q in zip((20, 10, 5), cut[name], strict=True)
        )
        t = time.perf_counter()
        params = grid[winner]
        model = fit(xx, yy, ss[-1][0], columns, params)
        model_file = unit / f"{name}.joblib"
        joblib.dump(model, model_file, compress=3)
        artifacts.append(model_file)
        tables.setdefault("coefficients", []).extend(
            coefficient_rows(model, name, xx, yy, ss[-1][0], params)
        )
        model_info[name] = {
            "features": features,
            "params": params,
            "training_candidates": int(ss[-1][0].sum()),
            "observed_training": int(np.count_nonzero(ss[-1][0] & np.isfinite(yy))),
            "transformed_columns": model.transform.names if model.transform else [],
            "train_transform": [str(v) for v in model.transform.specs]
            if model.transform
            else [],
        }
        if name == "M3":
            tables["strategy_training"] = training_stats(x, y, train)
            for row in tables["strategy_training"]:
                row["features"] = len(model.transform.names)
        durations["refit_seconds"] += time.perf_counter() - t
        t = time.perf_counter()
        preds[name] = expose(model, test_x)
        pred_s[name] = expose(model, test_s)
        sample = subset(test_x, np.arange(len(test_x["at"])) < 32)
        if not np.allclose(
            expose(joblib.load(model_file), sample), preds[name][:32], equal_nan=True
        ):
            raise ValueError(f"Model round trip changed prediction: {name}")
        if name == "M3":
            available = np.stack(
                [
                    test_x[n] == 1
                    if model.extra[n] is not None
                    else np.zeros(len(test_x["at"]), dtype=bool)
                    for n in STRATEGIES
                ]
            )
            raw_flags = np.stack([test_x[n] == 1 for n in STRATEGIES])
            tables["strategy_fallback"] = [
                {
                    "candidates": len(test_x["at"]),
                    "fallback": int((available.sum(0) == 0).sum()),
                    "no_formed_strategy": int((raw_flags.sum(0) == 0).sum()),
                    "formed_but_untrained": int(
                        ((available.sum(0) == 0) & (raw_flags.sum(0) > 0)).sum()
                    ),
                    "multiple": int((raw_flags.sum(0) > 1).sum()),
                    "effective_multiple": int((available.sum(0) > 1).sum()),
                    "nested_B3_both": int((raw_flags[0] & raw_flags[1]).sum()),
                }
            ]
            model_info[name]["strategy_active"] = available.sum(0)
        durations["prediction_seconds"] += time.perf_counter() - t
    t = time.perf_counter()
    fold = FOLDS[year - 2023]
    evaluations = []
    masks = {}
    for name, p in preds.items():
        res, weekly, mask = evaluate(test_x, p, cut[name], preds, name, fold)
        masks[name] = mask
        for table, entries in res.items():
            tables.setdefault(table, []).extend(
                {"model": name, **row} for row in entries
            )
        pp = Population(test_s["at"], test_s["trade2"][:, 0])
        s_mask = np.isfinite(pred_s[name]) & (pred_s[name] >= cut[name][1])
        if name == "M2":
            s_mask &= gate(test_s)
        for n, m in (
            ("S_own_selection", s_mask),
            ("P_S_common", mask & s_mask),
            ("P_only", mask & ~s_mask),
            ("S_only", s_mask & ~mask),
        ):
            tables.setdefault("population_sensitivity", []).append(
                {"model": name, "population": n, **pp.summary(m)}
            )
        selected = next(r for r in res["selection"] if r["rule"] == "fixed_10")
        evaluations.append(
            {
                "model": name,
                "weekly": weekly,
                "selection_observed_rate": selected["observed_rate"],
            }
        )
    yy = observed(test_x["trade2"])
    for left, right in itertools.combinations(preds, 2):
        tables.setdefault("correlations", []).append(
            {
                "left": left,
                "right": right,
                "pearson": corr(preds[left], preds[right]),
                "spearman": corr(preds[left], preds[right], True),
            }
        )
    pairs = [
        ("Fixed_X1", "Fixed_X2"),
        ("Fixed_X2", "Fixed_X3"),
        ("Fixed_X3", "Fixed_X4"),
        ("Fixed_X1", "Fixed_X1_points"),
        ("Fixed_X1", "Fixed_X1_score"),
        ("Fixed_score", "Fixed_points"),
        ("Fixed_X3", "M3"),
        ("Ridge_X3", "HGB_X3"),
        ("Ridge_X3", "Elastic_X3"),
    ]
    if shared:
        pairs.extend(("Fixed_X3", n) for n in shared)
    for left, right in pairs:
        w = paired_errors(test_x["at"], yy, preds[right], preds[left])
        n, ss1, ss0 = w.sum(axis=0)
        tables.setdefault("feature_comparison", []).append(
            {
                "baseline": left,
                "model": right,
                "common": int(n),
                "rmse_baseline": math.sqrt(ss0 / n) if n else None,
                "rmse_model": math.sqrt(ss1 / n) if n else None,
            }
        )
    predictions = unit / "predictions.parquet"
    pred_columns = {
        "candidate_id": test_x["id"],
        "decision_time": test_x["at"],
        "observed": np.isfinite(yy),
        "outcome_unknown": test_x["trade2"][:, 0, IDX["outcome_unknown"]] == 1,
        "applicability_missing": ~np.isfinite(test_x["F01"])
        & ~np.isfinite(test_x["F02"]),
        "realized_r": yy,
    }
    for name, prediction in preds.items():
        pred_columns[name] = prediction
        pred_columns[f"{name}_S"] = pred_s[name]
        pred_columns[f"{name}_selected"] = masks[name]
    pred_columns["M3_strategy_models"] = model_info["M3"].pop("strategy_active")
    parquet(predictions, pred_columns)
    artifacts.append(predictions)
    info_file = unit / "model_info.json"
    save_json(info_file, model_info)
    artifacts.append(info_file)
    durations["aggregation_seconds"] += time.perf_counter() - t
    result = unit / "results.json"
    save_json(
        result,
        {
            "evaluations": evaluations,
            "tables": {
                n: [{k: clean(v) for k, v in r.items()} for r in rows]
                for n, rows in tables.items()
            },
        },
    )
    artifacts.append(result)
    record(
        unit,
        "performance",
        {
            **durations,
            "predictions_bytes": predictions.stat().st_size,
            "models_bytes": sum(
                p.stat().st_size for p in artifacts if p.suffix == ".joblib"
            ),
            "internal_bytes": sum(
                p.stat().st_size
                for p in artifacts
                if p.name.endswith("internal.parquet")
            ),
        },
        time.perf_counter() - started,
    )
    artifacts.append(unit / "performance.json")
    return artifacts


def run():
    start = time.perf_counter()
    evidence = verify()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    save_json(OUTPUT / "input_verification.json", evidence)
    versions = {
        "python": platform.python_version(),
        **{
            n: version(n)
            for n in (
                "numpy",
                "pyarrow",
                "scipy",
                "scikit-learn",
                "joblib",
                "threadpoolctl",
            )
        },
    }
    key = {
        "inputs": evidence,
        "environment": versions,
        "spec": sha256(Path("docs/research/ed-run-004.md")),
        "requirements": sha256(Path("research/config/ed-run-004-requirements.txt")),
        "code": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
    }
    save_json(
        OUTPUT / "feature_contract.json",
        {
            "sets": SETS,
            "time_contract": "decision-time only; prior strategy fields from sealed causal sidecars; labels isolated",
        },
    )
    tables = {}
    decisions = []
    projection_start = time.perf_counter()
    raw = {}
    for symbol in ("US100", "JP225"):
        for year in range(2021, 2026):
            for side, mode, x in annual(symbol, year):
                raw[symbol, side, mode, year] = x
    record(
        OUTPUT,
        "projection",
        {"annual_partitions": 10},
        time.perf_counter() - projection_start,
    )
    for symbol in ("US100", "JP225"):
        for side, direction in enumerate(("BUY", "SELL")):
            for year in range(2023, 2026):
                unit = OUTPUT / symbol / direction / str(year)
                unit.mkdir(parents=True, exist_ok=True)
                marker = unit / "complete.json"
                contract = {
                    **key,
                    "symbol": symbol,
                    "direction": direction,
                    "year": year,
                }
                previous = (
                    json.loads(marker.read_text(encoding="utf-8"))
                    if marker.exists()
                    else {}
                )
                paths = [unit / n for n in previous.get("artifacts", {})]
                if not paths or not reusable(marker, contract, paths):

                    def panel(inst, d, mode, year=year):
                        return complete_features(
                            combine(
                                [
                                    raw[inst, d, mode, y]
                                    for y in range(year - 2, year + 1)
                                ]
                            )
                        )

                    x = panel(symbol, side, "P")
                    s = panel(symbol, side, "S")

                    def shared_panel(identities):
                        xx = combine([panel(inst, d, "P") for inst, d in identities])
                        return subset(xx, np.argsort(xx["at"], kind="stable"))

                    other = "JP225" if symbol == "US100" else "US100"
                    shared = {
                        "Shared_direction": shared_panel(
                            [(symbol, side), (symbol, 1 - side)]
                        ),
                        "Shared_instrument": shared_panel(
                            [(symbol, side), (other, side)]
                        ),
                    }
                    paths = run_unit(x, s, year, unit, shared)
                    mark(marker, contract, paths)
                    del x, s, shared
                info = json.loads((unit / "results.json").read_text(encoding="utf-8"))
                common = {
                    "symbol": symbol,
                    "direction": direction,
                    "year": year,
                    "fold": FOLDS[year - 2023].name,
                }
                decisions.extend({**common, **r} for r in info["evaluations"])
                for name, rows in info["tables"].items():
                    tables.setdefault(name, []).extend({**common, **r} for r in rows)
    verdict = decision(decisions)
    tables["qualification"] = verdict
    tables["follow_up"] = [r for r in verdict if r["A"] or r["B"]]
    for name, rows in tables.items():
        write_csv(OUTPUT / f"{name}.csv", [dict(sorted(r.items())) for r in rows])
    save_json(
        OUTPUT / "manifest.json",
        {
            "run_key": key,
            "holdout_evaluated": False,
            "units": 12,
            "outputs": {p.name: sha256(p) for p in sorted(OUTPUT.glob("*.csv"))},
            "markers": {
                p.relative_to(OUTPUT).as_posix(): sha256(p)
                for p in OUTPUT.glob("*/*/*/complete.json")
            },
        },
    )
    record(
        OUTPUT, "run_performance", {"tables": len(tables)}, time.perf_counter() - start
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
