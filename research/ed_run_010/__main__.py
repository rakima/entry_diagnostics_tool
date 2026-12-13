"""Expand the frozen US100 official-tick research to the approved 2023 archives."""

import argparse
import time
from itertools import pairwise
from pathlib import Path
from uuid import uuid4

import numpy as np
import pyarrow.parquet as pq

from research.ed_run_001.data import sha256
from research.ed_run_007.run import exclusive, peak_memory, write_csv
from research.ed_run_009.__main__ import write_rows
from research.ed_run_009.data import read, write
from research.ed_run_010.annual import adjacent_indices, month_rows
from research.ed_run_010.calendar import calendar_ledger
from research.ed_run_010.ingest import (
    MONTHS,
    PREVIOUS,
    RESULT,
    ROOT,
    YEAR,
    bounds,
    ingest,
    inventory,
)
from research.ed_run_010.metrics import summarize
from research.ed_run_010.model import fixed_models

REVIEW = "9668f2fd3df5ba1b08d3a1bc33044bef2e3c5705b0d149489a950ee3bf17728c"


def boundary_audit(audits):
    records = []
    for a, b in pairwise(MONTHS):
        gap = audits[b]["first_utc_ms"] - audits[a]["last_utc_ms"]
        if bounds(a)[1] != bounds(b)[0] or gap <= 0:
            raise ValueError("Archive boundary overlap or unregistered month gap")
        records.append(
            {
                "left": a,
                "right": b,
                "jst_boundary_utc_ms": bounds(a)[1],
                "left_last_utc_ms": audits[a]["last_utc_ms"],
                "right_first_utc_ms": audits[b]["first_utc_ms"],
                "gap_ms": gap,
            }
        )
    if records[-1]["gap_ms"] != 235:
        raise ValueError("November-December reference gap differs")
    return records


def dependencies(month):
    i, nearby = adjacent_indices(month)
    marks = {
        m: read(ROOT / m / "complete.json") for m in set(nearby) | set(MONTHS[: i + 1])
    }
    return {
        m: {
            name: digest
            for name, digest in sorted(v["files"].items())
            if (name.endswith("-M5.parquet") and m in MONTHS[: i + 1])
            or (m in nearby and not name.endswith("-M5.parquet"))
        }
        for m, v in sorted(marks.items())
    }


def monthly(month, units, key):
    folder = RESULT / month
    marker = folder / "complete.json"
    dep = dependencies(month)
    expected = {"run": key, "price_dependencies": dep, "month": month}
    if marker.exists():
        state = read(marker)
        if state["key"] != expected or any(
            sha256(folder / n) != v for n, v in state["files"].items()
        ):
            raise ValueError(f"Existing result has different provenance: {month}")
        return state
    temporary = RESULT / f"pending-{month}-{uuid4()}"
    temporary.mkdir()
    rows, spreads, timing = month_rows(month, units)
    started = time.perf_counter()
    write_rows(temporary / "candidate_labels.parquet", rows)
    write_csv(temporary / "tick_spreads.csv", spreads)
    timing["write_seconds"] = time.perf_counter() - started
    timing["candidate_rows"] = len(rows)
    timing["bytes"] = sum(p.stat().st_size for p in temporary.iterdir())
    mark = {
        "key": expected,
        "files": {p.name: sha256(p) for p in temporary.iterdir()},
        "performance": timing,
    }
    write(temporary / "complete.json", mark)
    temporary.rename(folder)
    return mark


def run():
    start = time.perf_counter()
    inventory()
    if sha256(PREVIOUS / "ED-RUN-009-review.zip") != REVIEW:
        raise ValueError("Approved ED009 archive hash differs")
    if (RESULT / "manifest.json").exists():
        raise FileExistsError("Completed ED010 result already exists")
    units = fixed_models()
    replay_done = time.perf_counter()
    audited = ingest()
    intake_done = time.perf_counter()
    boundary = boundary_audit(audited)
    replay = [
        {
            "side": s,
            "candidates": len(u["at"]),
            "v0": u["v0"],
            "model_sha256": u["model_hash"],
            "prediction_sha256": u["prediction_hash"],
            "v1_max_error_at_one_atr": u["max_replay_error"],
            "risk_low": u["lo"],
            "risk_high": u["hi"],
            "calibration_edges": u["edges"],
            "support": u["bounds"],
        }
        for s, u in units.items()
    ]
    code = Path(__file__).parent
    reuse = code.parent / "ed_run_009"
    key = {
        "code": {
            f.as_posix(): sha256(f)
            for folder in (code, reuse)
            for f in sorted(folder.glob("*.py"))
        },
        "preregistration_sha256": sha256(code / "README.md"),
        "reference": REVIEW,
        "fixed_models": replay,
        "sealed_2026": True,
        "archive_bounds_ms": [bounds(MONTHS[0])[0], bounds(MONTHS[-1])[1]],
        "evaluation_utc_bounds_ms": YEAR,
    }
    RESULT.mkdir(parents=True, exist_ok=True)
    with exclusive(RESULT):
        performance = {}
        for month in MONTHS:
            state = monthly(month, units, key)
            performance[month] = state["performance"]
            print(month, state["performance"], flush=True)
        aggregate_start = time.perf_counter()
        rows = []
        for month in MONTHS:
            rows.extend(
                pq.read_table(RESULT / month / "candidate_labels.parquet").to_pylist()
            )
        for s, u in units.items():
            selected = [r for r in rows if r["side"] == s]
            ids = [r["candidate_id"] for r in selected]
            if (
                len(set(ids)) != 70669
                or not np.array_equal(ids, u["id"].astype(str))
                or not np.array_equal([r["decision_time"] for r in selected], u["at"])
            ):
                raise ValueError("Annual partition keys differ from ED006")
        tables = summarize(rows, units, MONTHS)
        out = RESULT / f"pending-summary-{uuid4()}"
        out.mkdir()
        for name, records in tables.items():
            write_csv(out / f"{name}.csv", records)
        write(out / "input_manifest.json", audited)
        write(out / "model_replay.json", replay)
        write_csv(out / "month_boundaries.csv", boundary)
        write_csv(out / "closure_evidence.csv", calendar_ledger(units[0]["at"]))
        write(
            out / "performance.json",
            {
                "seconds": time.perf_counter() - start,
                "replay_seconds": replay_done - start,
                "ingest_or_validate_seconds": intake_done - replay_done,
                "aggregation_seconds": time.perf_counter() - aggregate_start,
                "peak_working_set_bytes": peak_memory(),
                "months": performance,
            },
        )
        summary = {p.name: sha256(p) for p in out.iterdir()}
        write(
            out / "manifest.json",
            {
                "key": key,
                "candidates": len(rows),
                "rows": sum(r["rows"] for r in audited.values()),
                "outputs": summary,
                "partitions": {m: sha256(RESULT / m / "complete.json") for m in MONTHS},
            },
        )
        for name in summary:
            (out / name).replace(RESULT / name)
        (out / "manifest.json").replace(RESULT / "manifest.json")
        out.rmdir()


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
