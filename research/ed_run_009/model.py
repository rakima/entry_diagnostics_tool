"""Replay the frozen V1 model and compute the official-series features."""

import ast
import csv
from datetime import UTC, datetime

import joblib
import numpy as np
import pyarrow.parquet as pq

from entry_diagnostics_tool.config import load_settings
from entry_diagnostics_tool.indicators import calculate
from entry_diagnostics_tool.model import Bar
from research.ed_run_001.data import sha256
from research.ed_run_005.statistics import splits
from research.ed_run_006.core import LEVELS, decreasing
from research.ed_run_009.data import RESULTS, read

OLD = RESULTS / "ed-run-006"
PROJECTION = RESULTS / "ed-run-005" / "projection"


def references(table, year, side):
    with (OLD / f"{table}.csv").open(newline="", encoding="utf-8") as source:
        return [
            row
            for row in csv.DictReader(source)
            if (row["symbol"], row["year"], row["side"], row["model"], row["minutes"])
            == ("US100", str(year), str(side), "V1", "60")
            and row.get("level", "1.0") == "1.0"
        ]


def predict(estimators, x):
    return decreasing(
        np.column_stack([m.predict(x, "model")[:, 1] for m in estimators])
    )


def replay(year, side):
    folder = OLD / "US100" / ("BUY", "SELL")[side] / str(year)
    marker = read(folder / "complete.json")["artifacts"]
    for file in ("models.joblib", "probability.parquet"):
        if sha256(folder / file) != marker[file]:
            raise ValueError("ED006 model or forecast hash differs")
    estimators = joblib.load(folder / "models.joblib")["logistic_V1"]
    with np.load(PROJECTION / f"US100-{side}-P-{year}.npz") as f:
        old = {k: f[k] for k in ("at", "id", "atr", "F15", "F16")}
    at = old["at"]
    # The ED006 period mask includes the full two-year development span,
    # but only this validation-year projection is needed for replay.
    _, test = splits(at, year, 60)[-1]
    old = {k: v[test] for k, v in old.items()}
    x = {k: old[k] for k in ("F15", "F16")}
    p = predict(estimators, x)
    observations = None
    for i, level in enumerate(LEVELS):
        q = pq.read_table(
            folder / "probability.parquet",
            filters=[("model", "=", "V1"), ("minutes", "=", 60), ("level", "=", level)],
        )
        if not np.array_equal(
            q["decision_time"].to_numpy(), old["at"]
        ) or not np.array_equal(q["candidate_id"].to_numpy(), old["id"]):
            raise ValueError("V1 replay candidate keys differ")
        expected = q["forecast"].to_numpy()
        if not np.allclose(p[:, i], expected, rtol=0, atol=2e-14):
            raise ValueError(f"V1 replay differs: {year}/{side}/{level}")
        if level == 1:
            observations = q["observed"].to_numpy()
            old["expected"] = expected
    risk = next(r for r in references("risk_groups", year, side) if r["risk"] == "all")
    cal = next(r for r in references("calibration", year, side) if r["stage"] == "PAVA")
    bounds = (
        ast.literal_eval(references("support", year, side)[0]["bounds"])
        if references("support", year, side)
        else None
    )
    return {
        **old,
        "p": p[:, 1],
        "observed": observations,
        "estimators": estimators,
        "lo": float(risk["threshold_low"]),
        "hi": float(risk["threshold_high"]),
        "edges": ast.literal_eval(cal["edges"]),
        "bounds": bounds,
        "model_hash": marker["models.joblib"],
        "prediction_hash": marker["probability.parquet"],
        "max_replay_error": float(abs(p[:, 1] - old["expected"]).max()),
    }


def features(bars, candidates):
    at = bars["open_time"]
    bars_py = tuple(
        Bar(datetime.fromtimestamp(int(t), UTC), *(float(p) / 10 for p in prices))
        for t, prices in zip(
            at, zip(*(bars[k] for k in ("open", "high", "low", "close")))
        )
    )
    rules = load_settings().rules
    end = np.searchsorted(bars["close_time"], candidates, side="right")
    since = np.maximum.accumulate(
        np.where(np.r_[False, np.diff(at) > 72 * 3600 + 300], np.arange(len(at)), 0)
    )
    rows = []
    for decision, j in zip(candidates, end):
        if j < 400:
            rows.append((np.nan, np.nan, np.nan, int(j), 0, False, False, None))
            continue
        time_span = int(decision - at[j - 400])
        fresh = decision == bars["close_time"][j - 1]
        restart = j - int(since[j - 1]) >= 400 and fresh
        h = calculate(bars_py[j - 400 : j], rules) if fresh else None
        rows.append(
            (
                h.atr,
                h.atr_ratio,
                h.shock,
                400,
                time_span,
                fresh,
                restart,
                int(np.diff(at[j - 400 : j]).max()),
            )
            if h
            else (
                np.nan,
                np.nan,
                np.nan,
                400,
                time_span,
                False,
                False,
                int(np.diff(at[j - 400 : j]).max()),
            )
        )
    columns = zip(*rows)
    return dict(
        zip(
            (
                "atr",
                "F15",
                "F16",
                "history",
                "span_seconds",
                "fresh",
                "restart",
                "max_history_bar_gap",
            ),
            map(np.array, columns),
        )
    )
