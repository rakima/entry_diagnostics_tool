"""Approved standalone replay and annual orchestration."""

import argparse
import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import numpy as np
import pyarrow.parquet as pq

from research.ed_run_001.data import sha256
from research.ed_run_007.run import exclusive, peak_memory, write_csv
from research.ed_run_009.__main__ import write_rows
from research.ed_run_009.data import RAW, normalize_month, periods, read, write
from research.ed_run_010.annual import month_rows
from research.ed_run_010.ingest import ROOT as BASE
from research.ed_run_010.ingest import record
from research.ed_run_010.metrics import summarize
from research.ed_run_010.model import fixed_models

OUT = Path("research/results/ed-run-011")
DATA = Path("research/data/processed/ed-run-011-oanda-ticks")
REFERENCE = Path("research/results/ed-run-010")
EXPECTED = {2023: 70669, 2024: 71013, 2025: 70512}
SPEC = Path(__file__).with_name("approved.json")


def months(year):
    if year not in EXPECTED:
        raise ValueError("Unapproved year, including 2026")
    return tuple(f"{year}-{i:02}" for i in range(1, 13))


def utc_year(year):
    months(year)
    return tuple(
        int(datetime(y, 1, 1, tzinfo=UTC).timestamp()) * 1000 for y in (year, year + 1)
    )


def month_bounds(month):
    if month not in {m for y in EXPECTED for m in months(y)}:
        raise ValueError("Unapproved month, including 2026")
    year, m = map(int, month.split("-"))
    return tuple(
        int((d - timedelta(hours=9)).timestamp()) * 1000
        for d in (
            datetime(year, m, 1, tzinfo=UTC),
            datetime(year + (m == 12), m % 12 + 1, 1, tzinfo=UTC),
        )
    )


def verify_partition(directory, marker):
    for n, h in marker["files"].items():
        if sha256(directory / n) != h:
            raise ValueError(f"Changed dependency: {directory / n}")


def same_provenance(stored, expected):
    """Accept the first execution's serialization-only runner revision."""
    old, new = (json.loads(json.dumps(v)) for v in (stored, expected))
    a, b = (v.get("run", v) for v in (old, new))
    for item in (a, b):
        item["code"] = {k[k.index("research/") :]: h for k, h in item["code"].items()}
    runner = "research/ed_run_011/__main__.py"
    legacy = "9c685fcdc1ed94eba1b53003bf185fd70b5846becd6d62ec3af2928d52049fdb"
    if a["code"].get(runner) == legacy:
        a["code"][runner] = b["code"][runner]
    return old == new


def materialize(month, key):
    month_bounds(month)
    folder = DATA / month
    if month in months(2023):
        prior = read(BASE / month / "complete.json")
        verify_partition(BASE / month, prior)
        return prior
    source = record(month, RAW / f"ticks_US100_{month}.zip", month_bounds=month_bounds)
    fingerprint = {"source": source, **key}
    if folder.exists():
        prior = read(folder / "complete.json")
        if not same_provenance(prior["key"], fingerprint):
            raise ValueError("Normalization provenance changed")
        verify_partition(folder, prior)
        return prior
    temporary = DATA / f"pending-{month}-{uuid4()}"
    temporary.mkdir()
    audit = normalize_month(
        month, source, periods(), temporary, bounds=month_bounds(month)
    )
    audit["peak_working_set_bytes"] = peak_memory()
    marker = {
        "key": fingerprint,
        "audit": audit,
        "files": {q.name: sha256(q) for q in temporary.iterdir()},
    }
    write(temporary / "complete.json", marker)
    temporary.rename(folder)
    print(month, audit["rows"], audit["bytes"], flush=True)
    return marker


def old_parity(month, table):
    prior = pq.read_table(REFERENCE / month / "candidate_labels.parquet")
    if set(prior.column_names) != set(table.column_names):
        raise ValueError("2023 column contract changed")
    for n in prior.column_names:
        a, b = prior[n], table[n]
        if a.equals(b):
            continue
        if str(a.type).startswith("double") and np.array_equal(
            a.to_numpy(), b.to_numpy(), equal_nan=True
        ):
            continue
        raise ValueError(f"2023 candidate parity failed: {month}/{n}")
    return len(prior)


def run(replay_only=False):
    started = time.perf_counter()
    approved = read(SPEC)
    if approved["years"] != list(EXPECTED) or approved[
        "candidates_per_direction"
    ] != list(EXPECTED.values()):
        raise ValueError("Unapproved run manifest")
    if sha256(REFERENCE / "ED-RUN-010-review.zip") != approved["reference_zip_sha256"]:
        raise ValueError("Approved reference hash changed")
    files = [RAW / f"ticks_US100_{m}.zip" for y in EXPECTED for m in months(y)]
    if not replay_only and any(not f.is_file() for f in files):
        raise FileNotFoundError("Approved archive missing")
    OUT.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)
    code = Path(__file__).parent
    key = {
        "code": {
            p.relative_to(Path.cwd()).as_posix(): sha256(p)
            for d in (code, code.parent / "ed_run_010", code.parent / "ed_run_009")
            for p in sorted(d.glob("*.py"))
            if p.name != "report.py"
        },
        "spec_sha256": sha256(SPEC),
        "clock_sha256": sha256(
            Path("research/data/processed/ed-run-001-full-direct/manifest.json")
        ),
    }
    with exclusive(OUT), exclusive(DATA):
        verified = {}
        for year, count in EXPECTED.items():
            cohort = months(year)
            units = fixed_models(year, count)
            if year == 2023:
                for month in cohort:
                    verified[month] = materialize(month, key)
                sources = BASE
            else:
                for month in (*cohort, *((months(2025)[0],) if year == 2024 else ())):
                    verified[month] = materialize(month, key)
                sources = DATA
                if year == 2024:
                    # Only the read-only normalized prior December is required.
                    target = DATA / "2023-12"
                    if not target.exists():
                        import shutil

                        temp = DATA / f"pending-history-{uuid4()}"
                        shutil.copytree(BASE / "2023-12", temp)
                        temp.rename(target)
                    verify_partition(target, verified["2023-12"])
            run_year(year, units, sources, verified, key)
            if replay_only:
                return
        from research.ed_run_011.report import report

        report(OUT, verified, key, started)


def run_year(year, units, sources, verified, key):
    cohort = months(year)
    destination = OUT / str(year)
    destination.mkdir(exist_ok=True)
    history = (months(year - 1)[-1],) if year > 2023 else ()
    reference = read(REFERENCE / "manifest.json")
    result = []
    parity = []
    for index, month in enumerate(cohort):
        tail = months(2025)[0] if year == 2024 and index == 11 else None
        used = (*history, *cohort[: index + 2], *((tail,) if tail else ()))
        dependency = {m: verified[m]["files"] for m in used}
        stamp = {
            "run": key,
            "dependencies": dependency,
            "models": {str(s): u["model_hash"] for s, u in units.items()},
            "predictions": {str(s): u["prediction_hash"] for s, u in units.items()},
        }
        folder = destination / month
        if folder.exists():
            marker = read(folder / "complete.json")
            if not same_provenance(marker["key"], stamp):
                raise ValueError(f"Candidate provenance changed: {month}")
            verify_partition(folder, marker)
        else:
            t = time.perf_counter()
            rows, spread, perf = month_rows(
                month,
                units,
                sources,
                months=cohort,
                year_bounds=utc_year(year),
                month_bounds=month_bounds,
                history_months=history,
                tail_month=tail,
            )
            temp = destination / f"pending-{month}-{uuid4()}"
            temp.mkdir()
            write_rows(temp / "labels.parquet", rows)
            write_csv(temp / "tick_spreads.csv", spread)
            perf["seconds_including_write"] = time.perf_counter() - t
            perf["bytes"] = sum(p.stat().st_size for p in temp.iterdir())
            write(
                temp / "complete.json",
                {
                    "key": stamp,
                    "performance": perf,
                    "files": {p.name: sha256(p) for p in temp.iterdir()},
                },
            )
            temp.rename(folder)
            print(year, month, perf["seconds_including_write"], flush=True)
        tab = pq.read_table(folder / "labels.parquet")
        if year == 2023:
            old = REFERENCE / month
            if sha256(old / "complete.json") != reference["partitions"][month]:
                raise ValueError("Reference marker mismatch")
            verify_partition(old, read(old / "complete.json"))
            parity.append(
                {"month": month, "exact_candidate_rows": old_parity(month, tab)}
            )
        result.extend(tab.to_pylist())
    for side, unit in units.items():
        selected = [r for r in result if r["side"] == side]
        if not np.array_equal(
            [r["candidate_id"] for r in selected], unit["id"].astype(str)
        ) or not np.array_equal([r["decision_time"] for r in selected], unit["at"]):
            raise ValueError("Candidate coverage differs from ED006")
    table = summarize(result, units, cohort)
    if year == 2023:
        for name in (
            "fixed_paired",
            "fixed_performance",
            "fixed_calibration",
            "fixed_high_low",
            "fixed_risk",
        ):
            import tempfile

            with tempfile.TemporaryDirectory(dir=destination) as td:
                p = Path(td) / f"{name}.csv"
                write_csv(p, table[name])
                if sha256(p) != reference["outputs"][p.name]:
                    raise ValueError(f"2023 aggregate parity failed: {name}")
        if not (destination / "reproduction.json").exists():
            write(
                destination / "reproduction.json",
                {
                    "candidate_parity": parity,
                    "aggregate_parity": "exact",
                    "tolerance": 0,
                },
            )
    for name, rows in table.items():
        path = destination / f"{name}.csv"
        if not path.exists():
            write_csv(path, rows)
    if not (destination / "replay.json").exists():
        write(
            destination / "replay.json",
            [
                {
                    k: u[k]
                    for k in (
                        "v0",
                        "model_hash",
                        "prediction_hash",
                        "max_replay_error",
                        "lo",
                        "hi",
                        "edges",
                        "bounds",
                    )
                }
                | {"side": s, "candidates": len(u["at"])}
                for s, u in units.items()
            ],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-only", action="store_true")
    run(parser.parse_args().replay_only)
