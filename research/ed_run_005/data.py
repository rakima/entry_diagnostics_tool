"""Read verified partitions without regenerating market features or labels."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from research.ed_run_001.__main__ import reusable
from research.ed_run_001.data import OOS, sha256
from research.ed_run_001.detail_input import IDENTITIES, KEYS, code, ints, keys
from research.ed_run_001.full import LABEL_V2
from research.ed_run_004.data import SETS, A, annual, complete_features, verify

ROOT = Path("research/results")
OLD = ROOT / "ed-run-004"
OUT = ROOT / "ed-run-005"
SYMBOLS = ("US100", "JP225")
HORIZONS = (5, 15, 30, 60, 120)
TRADE_HORIZONS = (15, 30, 60, 120)
REASONS = (
    "",
    "period_boundary",
    "missing_next_open",
    "missing_minute",
    "missing_causal_atr",
    "missing_before_exit",
    "verified_closure",
)
EXITS = ("", "tp", "sl", "timeout")
FIELDS = (
    "future_return",
    "directional_return",
    "entry_bid",
    "mfe",
    "mae",
    "mfe_atr",
    "mae_atr",
    "realized_r",
    "d2_valid",
    "d3_valid",
    "exit_reason",
    "d2_reason",
    "d3_reason",
    "both_hit",
    "gap_exit",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verified():
    inputs = verify()
    if inputs != read(OLD / "input_verification.json"):
        raise ValueError("ED004 source qualification differs")
    archive = OLD / "ED-RUN-004-review.zip"
    digest = sha256(archive)
    if digest != "74d4362f0edb09ff30501e9ec4859663c4dfcbcf884a0f6fc5a754ffa579e764":
        raise ValueError("ED004 ZIP hash differs")
    with ZipFile(archive) as z:
        if z.testzip():
            raise ValueError("ED004 CRC failed")
        paths = json.loads(z.read(f"{OLD.as_posix()}/review_manifest.json"))["files"]
        if len(z.namelist()) != len(paths) + 1:
            raise ValueError("ED004 ZIP member count differs")
        for n, record in paths.items():
            b = z.read(n)
            if (
                len(b) != record["bytes"]
                or hashlib.sha256(b).hexdigest() != record["sha256"]
            ):
                raise ValueError("ED004 ZIP member differs")
        run = json.loads(z.read(f"{OLD.as_posix()}/manifest.json"))
    if (
        run != read(OLD / "manifest.json")
        or run["holdout_evaluated"]
        or len(run["markers"]) != 12
    ):
        raise ValueError("Incorrect ED004 run")
    for n, h in run["outputs"].items():
        if sha256(OLD / n) != h:
            raise ValueError(f"ED004 output differs: {n}")
    for n, h in run["markers"].items():
        p = OLD / n
        m = read(p)
        if sha256(p) != h or not reusable(
            p, m["key"], [p.parent / k for k in m["artifacts"]]
        ):
            raise ValueError("ED004 marker differs")
    return {
        **inputs,
        "ed004_archive": digest,
        "ed004_manifest": sha256(OLD / "manifest.json"),
    }


def numeric(batch, name):
    col = batch[name]
    if name in ("exit_reason", "d2_reason", "d3_reason"):
        options = EXITS if name == "exit_reason" else REASONS
        out = np.zeros(len(col), dtype=np.float32)
        for i, s in enumerate(options[1:], 1):
            out[ints(pc.fill_null(pc.equal(col, s), False))] = i
        if np.any(ints(pc.is_valid(col)) & (out == 0)):
            raise ValueError(f"Unregistered reason or class: {name}")
        return out
    if name in ("d2_valid", "d3_valid", "both_hit", "gap_exit"):
        return ints(pc.fill_null(col, False))
    return ints(col)


def labels(symbol, year):
    path = A / symbol / str(year) / "labels.parquet"
    if not pq.read_schema(path).equals(LABEL_V2, check_metadata=True):
        raise ValueError("Label schema differs")
    cache = ROOT / "ed-run-002" / symbol / str(year) / "projection.npz"
    with np.load(cache) as p:
        at, side, cost, pop = (p[n] for n in ("at", "side", "cost", "pop"))
    stride = len(IDENTITIES)
    which = np.array(
        [
            i
            for i, (m, h, t) in enumerate(IDENTITIES)
            if m == "forward" or (m == "fixed_atr" and t == 2)
        ]
    )
    horizons = np.array([IDENTITIES[i][1] for i in which])
    np.arange(len(which))[:, None]
    keep_c2 = cost == 2
    keep_c0 = (cost == 0) & (pop == 0)
    selected = keep_c2 | keep_c0
    f = pq.ParquetFile(path)
    storage = np.empty((selected.sum(), len(which), len(FIELDS)), dtype=np.float64)
    offset = pos = 0
    for batch in f.iter_batches(
        batch_size=stride * 8192,
        columns=[*KEYS, "label_end", "method", "horizon", "target_atr", *FIELDS],
    ):
        n = len(batch) // stride
        is_sel = selected[offset : offset + n]
        idx = (np.flatnonzero(is_sel)[:, None] * stride + which).ravel()
        if len(idx):
            b = batch.take(idx)
            s = slice(offset, offset + n)
            expected = code([a[s][is_sel] for a in (at, side, cost, pop)])
            shape = (len(expected), len(which))
            if not np.all(code(keys(b)).reshape(shape) == expected[:, None]):
                raise ValueError("Candidate label keys differ")
            if not np.all(ints(b["horizon"]).reshape(shape) == horizons):
                raise ValueError("Label horizons differ")
            if not np.all(
                ints(b["label_end"]).reshape(shape)
                == at[s][is_sel, None] + horizons * 60
            ):
                raise ValueError("Nominal label maturity differs")
            fixed = np.array([IDENTITIES[i][0] == "fixed_atr" for i in which])
            if not np.all(
                ints(pc.equal(b["method"], "fixed_atr")).reshape(shape) == fixed
            ) or not np.all(
                ints(pc.fill_null(b["target_atr"], 0)).reshape(shape) == 2 * fixed
            ):
                raise ValueError("Trade model differs")
            for j, key in enumerate(FIELDS):
                storage[pos : pos + shape[0], :, j] = numeric(b, key).reshape(shape)
            pos += shape[0]
        offset += n
    if offset != len(at) or pos != len(storage) or np.any(at >= OOS):
        raise ValueError("Label completeness or cutoff failed")
    output = {}
    for d in (0, 1):
        for m in (0, 1):
            group = (side[selected] == d) & (pop[selected] == m)
            main = group & (cost[selected] == 2)
            output[d, m] = (at[selected][main], storage[main])
            if m == 0:
                none = group & (cost[selected] == 0)
                if not np.array_equal(at[selected][none], at[selected][main]):
                    raise ValueError("Price-scenario candidate mismatch")
                output[d, 2] = (at[selected][none], storage[none])
    return output


def project(folder, symbol, year):
    if year not in range(2021, 2026):
        raise ValueError("2026 final OOS is sealed")
    y = labels(symbol, year)
    for side, mode, x in annual(symbol, year):
        pop = int(mode == "S")
        times, dd = y[side, pop]
        if not np.array_equal(x["at"], times):
            raise ValueError("Feature and target keys differ")
        keep = set(
            SETS["X4"]
            + (
                "at",
                "id",
                "side",
                "instrument",
                "atr",
                "distance",
                "prior_distance",
                "body",
            )
        )
        # Additional strategy fields are derived from prior stored causal rows.
        x = {
            k: v
            for k, v in x.items()
            if k in keep or k in ("trade0", "trade1", "trade2", "trade3", "trade4")
        }
        x["labels"] = dd
        if pop == 0:
            x["c0"] = y[side, 2][1]
        target = folder / f"{symbol}-{side}-{mode}-{year}.npz"
        with target.with_suffix(".partial").open("wb") as f:
            np.savez_compressed(f, **x)
        target.with_suffix(".partial").replace(target)


def panel(folder, symbol, side, mode, years):
    rows = []
    for year in years:
        with np.load(folder / f"{symbol}-{side}-{mode}-{year}.npz") as f:
            rows.append(dict(f))
    return complete_features({n: np.concatenate([r[n] for r in rows]) for n in rows[0]})


FI = {n: i for i, n in enumerate(FIELDS)}
SLOTS = {
    (m, h): j
    for j, (m, h, t) in enumerate(
        r for r in IDENTITIES if r[0] == "forward" or r[0] == "fixed_atr" and r[2] == 2
    )
}


def label(x, h, trade=False, scenario="labels"):
    return x[scenario][:, SLOTS["fixed_atr" if trade else "forward", h], :]


def targets(x, h):
    a = label(x, h)
    gross = np.where(x["side"] == 0, 1, -1) * a[:, FI["future_return"]]
    net = a[:, FI["directional_return"]]
    values = {
        "T1": gross * a[:, FI["entry_bid"]] / x["atr"],
        "T1_ratio": gross,
        "T1_C2": net,
        "T2": np.where(np.isfinite(gross), gross > 0, np.nan),
        "T2_C2": np.where(np.isfinite(net), net > 0, np.nan),
        "T3": a[:, FI["mfe_atr"]],
        "T4": a[:, FI["mae_atr"]],
        "T3_price": a[:, FI["mfe"]],
        "T4_price": a[:, FI["mae"]],
    }
    if h in TRADE_HORIZONS:
        t = label(x, h, True)
        valid = t[:, FI["d3_valid"]] == 1
        values["T5"] = np.where(valid, t[:, FI["exit_reason"]] - 1, np.nan)
    for name, array in values.items():
        if name != "T5":
            values[name] = np.where(a[:, FI["d3_valid"]] == 1, array, np.nan)
    return values


def prediction_004(symbol, direction, year, at, ids):
    path = OLD / symbol / direction / str(year) / "predictions.parquet"
    names = ("Constant", "M0", "Ridge_X1", "realized_r")
    table = pq.read_table(path, columns=["decision_time", "candidate_id", *names])
    source = table["decision_time"].to_numpy()
    idx = np.searchsorted(source, at)
    if (
        np.any(idx >= len(source))
        or not np.array_equal(source[idx], at)
        or not np.array_equal(table["candidate_id"].to_numpy()[idx], ids)
    ):
        raise ValueError("T6 candidate keys differ")
    return {n: table[n].to_numpy()[idx] for n in names}
