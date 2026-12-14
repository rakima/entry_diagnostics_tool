"""Manifest and atomic monthly normalization for the limited 2023 cohort."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile

from research.ed_run_001.data import sha256
from research.ed_run_007.run import exclusive, peak_memory
from research.ed_run_009.data import HEADER, RAW, normalize_month, periods, read, write

MONTHS = tuple(f"2023-{n:02}" for n in range(1, 13))
ROOT = Path("research/data/processed/ed-run-010-oanda-ticks")
RESULT = Path("research/results/ed-run-010")
CLOCK = Path("research/data/processed/ed-run-001-full-direct/manifest.json")
PREVIOUS = Path("research/results/ed-run-009")
YEAR = (1672531200000, 1704067200000)


def bounds(month):
    if month not in MONTHS:
        raise ValueError("Only registered 2023 months are permitted")
    i = MONTHS.index(month) + 1
    start = datetime(2023, i, 1, tzinfo=UTC)
    end = datetime(2023 + (i == 12), i % 12 + 1, 1, tzinfo=UTC)
    return tuple(int((d - timedelta(hours=9)).timestamp()) * 1000 for d in (start, end))


def inventory(raw=RAW):
    items = {m: raw / f"ticks_US100_{m}.zip" for m in MONTHS}
    missing = [p.name for p in items.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing official archives: " + ", ".join(missing))
    return items


def record(month, path, *, month_bounds=bounds):
    member = f"ticks_US100_{month}.csv"
    with ZipFile(path) as archive:
        if archive.namelist() != [member]:
            raise ValueError(f"Unexpected ZIP member in {path.name}")
        info = archive.getinfo(member)
        with archive.open(member) as source:
            if (
                tuple(source.readline().decode("utf-8-sig").rstrip().split("\t"))
                != HEADER
            ):
                raise ValueError(f"Unexpected ZIP schema in {path.name}")
            n, trailing = 0, b""
            for block in iter(lambda: source.read(1024 * 1024), b""):
                n += block.count(b"\n")
                trailing = block[-1:]
        # Reading the member to EOF also verifies its ZIP CRC.
    return {
        "file": path.name,
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
        "member": member,
        "crc32": f"{info.CRC:08x}",
        "schema": list(HEADER),
        "counts": {"rows": n + int(trailing not in (b"", b"\n"))},
        "jst_month_utc_bounds_ms": month_bounds(month),
    }


def ingest():
    paths = inventory()
    prior = read(PREVIOUS / "input_manifest.json")
    clock = periods()
    norm_sources = [Path(__file__), Path(normalize_month.__code__.co_filename)]
    normalization = {p.name: sha256(p) for p in norm_sources}
    ROOT.mkdir(parents=True, exist_ok=True)
    audits = {}
    with exclusive(ROOT):
        for month, path in paths.items():
            source = record(month, path)
            if month in prior and source["sha256"] != prior[month]["source_sha256"]:
                raise ValueError(f"Established official input changed: {month}")
            key = {
                "source": source,
                "clock_sha256": sha256(CLOCK),
                "code": normalization,
            }
            directory = ROOT / month
            marker = directory / "complete.json"
            if marker.exists():
                old = read(marker)
                if old["key"] != key or any(
                    sha256(directory / n) != h for n, h in old["files"].items()
                ):
                    raise ValueError(
                        f"Invalid existing normalization partition: {month}"
                    )
                audit = old["audit"]
            else:
                temp = ROOT / f"pending-{month}-{uuid4()}"
                temp.mkdir()
                audit = normalize_month(
                    month, source, clock, temp, bounds=bounds(month)
                )
                audit["peak_working_set_bytes"] = peak_memory()
                files = {p.name: sha256(p) for p in temp.iterdir()}
                write(
                    temp / "complete.json", {"key": key, "files": files, "audit": audit}
                )
                temp.rename(directory)
            audits[month] = audit
            print(month, audit["rows"], audit["bytes"], flush=True)
    return audits


if __name__ == "__main__":
    ingest()
