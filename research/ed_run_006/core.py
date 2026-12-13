"""Audited inputs and fixed diagnostic estimators."""

import hashlib
import json
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import QuantileRegressor, Ridge

from research.ed_run_001.__main__ import reusable
from research.ed_run_001.analysis import year_start
from research.ed_run_001.data import OOS, sha256
from research.ed_run_004.data import SETS
from research.ed_run_004.models import Transform
from research.ed_run_005.data import FI, HORIZONS, SLOTS, read, verified
from research.ed_run_005.models import fit, take

OLD = Path("research/results/ed-run-005")
OUT = Path("research/results/ed-run-006")
LEVELS = (0.5, 1.0, 1.5, 2.0, 3.0)
QUANTILES = (0.5, 0.8, 0.9)
COLS = {"V0": (), "V1": ("F15", "F16"), "V2": SETS["X1"]}


def qualify():
    inputs = verified()
    manifest = read(OLD / "manifest.json")
    if (
        inputs != read(OLD / "input_verification.json")
        or manifest["holdout_evaluated"]
        or len(manifest["markers"]) != 12
    ):
        raise ValueError("Incorrect ED005 input lineage")
    archive = OLD / "ED-RUN-005-review.zip"
    digest = sha256(archive)
    if digest != "251cf309fb3caad99409bafbe49f6683629505f21bf7956b6211d84159e814cd":
        raise ValueError("Incorrect ED005 review archive")
    with ZipFile(archive) as z:
        if z.testzip():
            raise ValueError("ED005 CRC")
        members = json.loads(z.read(f"{OLD.as_posix()}/review_manifest.json"))["files"]
        if (
            len(members) + 1 != len(z.namelist())
            or json.loads(z.read(f"{OLD.as_posix()}/manifest.json")) != manifest
        ):
            raise ValueError("ED005 archive manifest mismatch")
        for name, stat in members.items():
            data = z.read(name)
            if (
                len(data) != stat["bytes"]
                or hashlib.sha256(data).hexdigest() != stat["sha256"]
            ):
                raise ValueError(f"ED005 archive member changed: {name}")
    for n, h in manifest["outputs"].items():
        if sha256(OLD / n) != h:
            raise ValueError("ED005 summary changed")
    for n, h in manifest["markers"].items():
        marker = OLD / n
        m = read(marker)
        files = [marker.parent / name for name in m["artifacts"]]
        if h != sha256(marker) or not reusable(marker, m["key"], files):
            raise ValueError("ED005 unit changed")
    projections = {}
    for symbol in ("US100", "JP225"):
        for y in range(2021, 2026):
            path = OLD / "projection" / f"{symbol}-{y}.json"
            m = read(path)
            if m["key"]["run"]["inputs"] != inputs or not reusable(
                path, m["key"], [path.parent / n for n in m["artifacts"]]
            ):
                raise ValueError("ED005 projection changed")
            projections[path.name] = sha256(path)
    return {
        "previous_inputs": inputs,
        "ed005_archive": digest,
        "ed005_manifest": sha256(OLD / "manifest.json"),
        "projections": projections,
    }


def load(symbol, side, years, mode="P"):
    columns = set(COLS["V2"]) | {"at", "K2", "B3", "R2"}
    pieces = []
    for year in years:
        if year not in range(2021, 2026):
            raise ValueError("2026 final OOS is sealed")
        with np.load(OLD / "projection" / f"{symbol}-{side}-{mode}-{year}.npz") as f:
            at = f["at"]
            if np.any(
                (at < year_start(year)) | (at >= min(OOS, year_start(year + 1)))
            ) or np.any(np.diff(at) <= 0):
                raise ValueError("Candidate chronology differs")
            x = {n: f[n] for n in columns}
            a = f["labels"]
            if a.shape != (len(at), len(SLOTS), len(FI)):
                raise ValueError("Unexpected label layout")
            forward = a[:, [SLOTS["forward", h] for h in HORIZONS]]
            valid = forward[:, :, FI["d3_valid"]] == 1
            x["mae"] = np.where(valid, forward[:, :, FI["mae_atr"]], np.nan)
            x["mfe"] = np.where(valid, forward[:, :, FI["mfe_atr"]], np.nan)
            x["reason"] = forward[:, :, FI["d3_reason"]].astype(np.int8)
            x["trade"] = np.stack([f[f"trade{c}"][:, 0] for c in range(5)], axis=1)
            x["ids"] = f["id"]
            pieces.append(x)
    return {n: np.concatenate([p[n] for p in pieces]) for n in pieces[0]}


def old_prediction(symbol, side, year, at, mae, mfe):
    folder = OLD / symbol / ("BUY", "SELL")[side] / str(year)
    result = {}
    for n in ("T3", "T4", "T5"):
        t = pq.read_table(
            folder / "predictions.parquet",
            filters=[("minutes", "=", 60), ("variant", "=", "X1"), ("target", "=", n)],
            columns=["at", "observed", "pred0", "pred1", "pred2"],
        )
        if not np.array_equal(t["at"].to_numpy(), at):
            raise ValueError("ED005 forecast keys differ")
        obs = t["observed"].to_numpy()
        if n != "T5" and not np.allclose(
            obs, mae if n == "T4" else mfe, equal_nan=True
        ):
            raise ValueError("ED005 excursion labels differ")
        result[n] = (obs, np.column_stack([t[f"pred{i}"].to_numpy() for i in range(3)]))
    return result


def decreasing(p):
    """Equal-weight rowwise PAVA via the equivalent min-max interval means."""
    p = np.asarray(p, dtype=float)
    prefix = np.column_stack((np.zeros(len(p)), np.cumsum(p, axis=1)))
    return np.column_stack(
        [
            np.minimum.reduce(
                [
                    np.maximum.reduce(
                        [
                            (prefix[:, end + 1] - prefix[:, start]) / (end - start + 1)
                            for end in range(i, p.shape[1])
                        ]
                    )
                    for start in range(i + 1)
                ]
            )
            for i in range(p.shape[1])
        ]
    )


def violations(p):
    return [
        (
            i,
            j,
            int((p[:, i] > p[:, j]).sum()),
            float(np.maximum(p[:, i] - p[:, j], 0).max(initial=0)),
        )
        for i, j in combinations(range(p.shape[1]), 2)
    ]


def threshold_fit(x, mae, train, test, variant):
    estimators = []
    all_p = []
    fallback = []
    z = take(x, test, COLS[variant])
    for level in LEVELS:
        y = np.where(np.isfinite(mae), mae >= level, np.nan)
        good = train & np.isfinite(y)
        if variant == "V0":
            p = (y[good].sum() + 1) / (good.sum() + 2)
            all_p.append(np.full(test.sum(), p))
        else:
            model, w, n = fit(x, y, train, COLS[variant], 0.01, 2)
            all_p.append(model.predict(z, "model")[:, 1])
            estimators.append(model)
            fallback.append(
                {
                    "level": level,
                    "reason": model.reason,
                    "warnings": " | ".join(w),
                    "iterations": n,
                    "n": int(good.sum()),
                    "C": 1 / (good.sum() * 0.01) if good.any() else None,
                }
            )
    return np.column_stack(all_p), estimators, fallback


def sample_keys(at, train, mae, limit=20000):
    eligible = np.flatnonzero(train & np.isfinite(mae))
    ordered = eligible[np.argsort(at[eligible], kind="stable")]
    if len(ordered) <= limit:
        return ordered
    return ordered[np.arange(limit, dtype=np.int64) * (len(ordered) - 1) // (limit - 1)]


def quantiles(x, y, sample, test, variant):
    if variant == "V0":
        q = np.quantile(y[sample], QUANTILES)
        return np.broadcast_to(q, (test.sum(), 3)), None
    train = np.zeros(len(y), dtype=bool)
    train[sample] = True
    cols = COLS[variant]
    prep = Transform.fit(x, train, cols)
    z = prep.apply(take(x, train, cols))
    future = prep.apply(take(x, test, cols))
    models = [
        QuantileRegressor(quantile=q, alpha=0.001, solver="highs").fit(z, y[train])
        for q in QUANTILES
    ]
    return np.column_stack([m.predict(future) for m in models]), (prep, models)


def total_ridge(x, y, train, test, variant):
    mask = train & np.isfinite(y)
    cols = COLS[variant]
    prep = Transform.fit(x, train, cols)
    model = Ridge(alpha=0.01 * mask.sum(), solver="cholesky").fit(
        prep.apply(take(x, mask, cols)), y[mask]
    )
    return model.predict(prep.apply(take(x, test, cols))), (prep, model)


def support(x, train, test, variant):
    required = ("F15", "F16") + (("F01", "F02") if variant == "V2" else ())
    missing = np.any([~np.isfinite(x[n][test]) for n in required], axis=0)
    outside = np.zeros(test.sum(), dtype=bool)
    bounds = {}
    for n in ("F15", "F16"):
        a = x[n][train & np.isfinite(x[n])]
        lower, upper = np.quantile(a, [0.01, 0.99])
        bounds[n] = [float(lower), float(upper)]
        outside |= (x[n][test] < lower) | (x[n][test] > upper)
    return np.where(missing, 1, np.where(outside, 2, 0)), bounds


def bounds(n, o, h):
    if not 0 <= h <= o <= n:
        raise ValueError("Invalid H/O/N")
    return (h / n, (h + n - o) / n) if n else (None, None)


def risk_bounds(low, high):
    if low[0] is None or high[0] is None:
        return None, None
    return high[0] - low[1], high[1] - low[0]
