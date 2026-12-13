"""ED-RUN-007 fixed-prediction observation audit."""

import csv
import ctypes
import json
import os
import time
import tomllib
import uuid
from collections import Counter
from contextlib import contextmanager
from decimal import Decimal
from itertools import pairwise
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from research.ed_run_001.analysis import year_start
from research.ed_run_001.data import sha256
from research.ed_run_001.detail_stats import IDX
from research.ed_run_001.full import SPREADS
from research.ed_run_005.data import FI, SLOTS
from research.ed_run_006.core import OLD, OUT, qualify, read
from research.ed_run_007.evidence import OOS, coordinates, evaluate

RESULTS = Path("research/results")
A = RESULTS / "ed-run-001-a-corrected"
M1 = RESULTS / "ed-run-001-full-run-v2/US100/M1.parquet"
M5 = Path("research/data/processed/ed-run-001-full-direct/US100-M5.parquet")
DEST = RESULTS / "ed-run-007-final"
CONFIG = Path("research/config/ed-run-001-full.toml")
HASHES = {
    M5: "381e1a06aafc4154dfc75af5b39dbd41d7329d1b70d97e85be407d4c776cab26",
    OUT
    / "ED-RUN-006-review.zip": "89056093d8977ca1812572766ae82f87bd165ae5042a0a92a9638832cb59a7b4",
}
YEARS = (2023, 2024, 2025)


def peak_memory():
    if os.name != "nt":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t)
            for name in (
                "peak",
                "current",
                "peak_paged",
                "paged",
                "peak_nonpaged",
                "nonpaged",
                "pagefile",
                "peak_pagefile",
            )
        ]

    api = ctypes.windll.kernel32
    api.GetCurrentProcess.restype = wintypes.HANDLE
    counters = Counters()
    counters.size = ctypes.sizeof(counters)
    get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    if not get_memory(api.GetCurrentProcess(), ctypes.byref(counters), counters.size):
        raise OSError("Could not read process peak working set")
    return counters.peak


def verify():
    config = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    symbol = config["market"]["US100"]
    if symbol["verified_closures"] or symbol["tick_size"] != 0.1:
        raise ValueError("Registered US100 closure or tick settings changed")
    previous = qualify()
    manifest = read(OUT / "manifest.json")
    if manifest["holdout_evaluated"]:
        raise ValueError("ED006 final OOS was accessed")
    for path, digest in HASHES.items():
        check_hash(path, digest)
    with ZipFile(OUT / "ED-RUN-006-review.zip") as z:
        if (
            z.testzip()
            or json.loads(z.read(f"{OUT.as_posix()}/manifest.json")) != manifest
        ):
            raise ValueError("ED006 archive differs")
    for name, digest in manifest["outputs"].items():
        check_hash(OUT / name, digest)
    for name, digest in manifest["markers"].items():
        path = OUT / name
        check_hash(path, digest)
        for member, digest in read(path)["artifacts"].items():
            check_hash(path.parent / member, digest)
    digest = sha256(M1)
    for year in range(2021, 2026):
        if read(A / f"US100/{year}/correction.json")["key"]["m1_sha256"] != digest:
            raise ValueError("M1 is outside corrected input lineage")
    return {
        "previous": previous,
        "m1": digest,
        "m5": HASHES[M5],
        "ed006_manifest": sha256(OUT / "manifest.json"),
        "archive": HASHES[OUT / "ED-RUN-006-review.zip"],
        "config_sha256": sha256(CONFIG),
        "code": {
            name: sha256(Path(__file__).with_name(name))
            for name in ("__main__.py", "evidence.py", "run.py")
        },
        "scope": "US100 BUY/SELL P/C2 MAE>=1 ATR 60m 2021–2025",
        "holdout_evaluated": False,
    }


def check_hash(path, digest):
    if sha256(path) != digest:
        raise ValueError(f"SHA-256 mismatch in {path}")


def dump(path, value):
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
    )


@contextmanager
def exclusive(folder):
    lock = folder / "running.lock"
    with lock.open("x", encoding="utf-8") as f:
        json.dump(
            {
                "pid": os.getpid(),
                "owner": str(uuid.uuid4()),
                "host": os.environ.get("COMPUTERNAME", "unknown"),
            },
            f,
        )
    try:
        yield
    finally:
        lock.unlink()


def unit(folder, key, work):
    folder.mkdir(parents=True, exist_ok=True)
    with exclusive(folder):
        marker = folder / "complete.json"
        if marker.exists():
            previous = read(marker)
            if previous["key"] != key:
                raise ValueError(f"Use a different output for changed inputs: {folder}")
            for name, digest in previous["files"].items():
                check_hash(folder / name, digest)
            return previous
        pending = folder / f"pending-{uuid.uuid4()}"
        pending.mkdir()
        start = time.perf_counter()
        work(pending)
        files = {p.name: sha256(p) for p in pending.iterdir()}
        stats = {
            "key": key,
            "files": files,
            "seconds": time.perf_counter() - start,
            "peak_working_set_bytes": peak_memory(),
            "bytes": sum(p.stat().st_size for p in pending.iterdir()),
        }
        dump(pending / marker.name, stats)
        for name in files:
            (pending / name).replace(folder / name)
        (pending / marker.name).replace(marker)
        pending.rmdir()
        return stats


def prices(path, time_col, bar):
    data = pq.read_table(path)
    times = data[time_col].to_numpy()
    if np.any(times >= OOS) or np.any(times % bar) or np.any(np.diff(times) <= 0):
        raise ValueError(f"Invalid price time axis or OOS input: {path}")
    if bar == 300 and np.any(data["close_time"].to_numpy() != times + bar):
        raise ValueError("M5 time boundary mismatch")
    levels = tuple(
        coordinates(data[n].to_numpy()) for n in ("open", "high", "low", "close")
    )
    o, h, l, c = levels
    if np.any((l > np.minimum(o, c)) | (h < np.maximum(o, c))):
        raise ValueError("Invalid price OHLC")
    return times, *levels


def m5_audit(m1, m5):
    times, o, h, l, c = m1
    mtime, mo, mh, ml, mc = m5
    left = np.searchsorted(times, mtime)
    right = np.searchsorted(times, mtime + 300)
    complete = right - left == 5
    i, j = left[complete], right[complete]
    ix = i[:, None] + np.arange(5)
    if not (
        np.array_equal(o[i], mo[complete])
        and np.array_equal(c[j - 1], mc[complete])
        and np.array_equal(h[ix].max(axis=1), mh[complete])
        and np.array_equal(l[ix].min(axis=1), ml[complete])
    ):
        raise ValueError("Direct M5 and M1 disagree on complete bars")
    sample = (mtime >= 1701388800) & (mtime < 1701993600)
    partial = sample & ~complete & (right > left)
    wider = sum(
        mh[k] > h[left[k] : right[k]].max() or ml[k] < l[left[k] : right[k]].min()
        for k in np.flatnonzero(partial)
    )
    return {
        "bars": int(sample.sum()),
        "complete": int((sample & complete).sum()),
        "partial": int(partial.sum()),
        "wider": int(wider),
        "all_complete_matches": int(complete.sum()),
    }


def gap_audit(m1):
    times = m1[0]
    counters = Counter()
    for a, b in pairwise(times):
        if a < year_start(2021) or b - a <= 60:
            continue
        period = np.datetime64(int(a), "s")
        size = int((b - a) // 60)
        group = (
            str(period.astype("datetime64[M]")),
            int(a // 3600 % 24),
            "2"
            if size == 2
            else "3-5"
            if size <= 5
            else "6-60"
            if size <= 60
            else "61-1440"
            if size <= 1440
            else "1441+",
        )
        counters[group + ("intervals",)] += 1
        counters[group + ("missing_minutes",)] += size - 1
    return [
        {
            "month_utc": month,
            "hour_utc": hour,
            "spacing_minutes": size,
            "metric": metric,
            "value": count,
            "cause": "unknown",
        }
        for (month, hour, size, metric), count in sorted(counters.items())
    ]


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, data):
    if not data:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in data for k in r))
        )
        writer.writeheader()
        writer.writerows(data)


def projected(year, side):
    base = OLD / "projection"
    with np.load(base / f"US100-{side}-P-{year}.npz") as data:
        r = {k: data[k] for k in ("at", "id", "atr", "F15", "F16", "B3", "K2", "R2")}
        label = data["labels"][:, SLOTS["forward", 60], :]
        r["old"] = np.where(
            label[:, FI["d3_valid"]] == 1, label[:, FI["mae_atr"]] >= 1, np.nan
        )
        r["mae_atr"] = label[:, FI["mae_atr"]]
        r["entry_bid"] = label[:, FI["entry_bid"]]
        trade = data["trade2"][:, 0]
        for key in ("d2_valid", "d3_valid"):
            r[key] = trade[:, IDX[key]] == 1
    with np.load(base / f"US100-{side}-S-{year}.npz") as data:
        if not np.array_equal(data["at"], r["at"]) or not np.array_equal(
            data["id"], r["id"]
        ):
            raise ValueError("P/S candidate mismatch")
        r["s_path"] = data["labels"][:, SLOTS["forward", 60], FI["d3_valid"]] == 1
    at = r["at"]
    end = year_start(year + 1)
    if (
        np.any(at >= OOS)
        or np.any(at < year_start(year))
        or np.any(at % 60)
        or np.any(np.diff(at) <= 0)
    ):
        raise ValueError("Projection time or OOS boundary mismatch")
    return {k: a[at + 3600 <= end] for k, a in r.items()}


def compare_prices(folder, x, m1, m5, side):
    times, opens, highs, lows, _ = m1
    mt, _, mh, ml, _ = m5
    at = x["at"]
    pos = np.searchsorted(times, at)
    has = (pos < len(times)) & (times[np.minimum(pos, len(times) - 1)] == at)
    valid_entry = np.isfinite(x["entry_bid"])
    if np.any(valid_entry & ~has) or np.any(
        coordinates(x["entry_bid"][valid_entry]) != opens[pos[valid_entry]]
    ):
        raise ValueError("Archived entry price differs from fixed M1")
    states, timestamps, adverse, coverage, supplemental, differences = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for i, t in enumerate(at):
        entry = int(opens[pos[i]]) if has[i] else None
        atr = float(x["atr"][i])
        spread = atr * SPREADS[2]
        observed = evaluate(times, highs, lows, int(t), entry, atr, spread, side == 1)
        old = x["old"][i]
        if np.isfinite(old) and (
            (observed.reason == "full") != bool(old)
            or observed.reason not in ("full", "nonhit")
        ):
            boundary = observed.adverse is not None and observed.adverse == Decimal(
                str(atr)
            )
            differences.append(
                {
                    "candidate_id": str(x["id"][i]),
                    "at": int(t),
                    "old": int(old),
                    "new": int(observed.reason == "full"),
                    "entry_tick": entry,
                    "adverse": str(observed.adverse),
                    "atr": atr,
                    "spread": spread,
                    "old_mae_atr": float(x["mae_atr"][i]),
                    "classification": "float_equality_boundary"
                    if boundary
                    else "unresolved",
                }
            )
        extra = None
        if observed.reason == "missing_minute":
            e = evaluate(mt, mh, ml, int(t), entry, atr, spread, side == 1, bar=300)
            extra = e.quote_time if e.reason == "m5" else None
        states.append(observed.reason)
        timestamps.append(observed.quote_time)
        adverse.append(str(observed.adverse) if observed.adverse is not None else None)
        coverage.append(observed.observed_minutes)
        supplemental.append(extra)
    dump(
        folder / "parity.json",
        {"compared": int(np.isfinite(x["old"]).sum()), "differences": differences},
    )
    if any(d["classification"] == "unresolved" for d in differences):
        raise ValueError(f"Material legacy label parity difference: {folder}")
    states = np.array(states)
    if np.any(~np.isfinite(x["old"]) & np.isin(states, ["full", "nonhit"])):
        raise ValueError("Legacy eligibility differs despite a complete M1 window")
    new = np.where(np.isin(states, ["prefix", "suffix"]), 1, x["old"])
    if np.any(np.isfinite(x["old"]) & (new != x["old"])):
        raise ValueError("Existing observation was changed")
    pq.write_table(
        pa.table(
            {
                "decision_time": at,
                "candidate_id": x["id"],
                "source": states,
                "y_legacy": x["old"],
                "y_m1_recovered": new,
                "observed_m1": coverage,
                "m1_witness_open": timestamps,
                "m5_witness_open": supplemental,
                "max_observed_adverse": adverse,
            }
        ),
        folder / "evidence.parquet",
        compression="zstd",
    )
    return (
        states,
        np.array(coverage),
        np.array([v is not None for v in supplemental]),
        new,
    )
