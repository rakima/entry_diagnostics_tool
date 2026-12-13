"""Materialize one independently verified OANDA archive at a time."""

from uuid import uuid4

from research.ed_run_001.data import sha256
from research.ed_run_007.run import exclusive, peak_memory
from research.ed_run_009.data import (
    ROOT,
    normalize_month,
    periods,
    read,
    verify_inputs,
    write,
)


def ingest():
    inputs = verify_inputs()
    ROOT.mkdir(parents=True, exist_ok=True)
    clock = periods()
    audits = {}
    with exclusive(ROOT):
        for month, record in inputs.items():
            directory = ROOT / month
            files = [
                f"{month}-ticks.parquet",
                f"{month}-M1.parquet",
                f"{month}-M5.parquet",
            ]
            marker = directory / "complete.json"
            if marker.exists():
                audit = read(marker)
                if (
                    audit["source_sha256"] != record["sha256"]
                    or sha256(directory / files[0]) != audit["output_sha256"]
                ):
                    raise ValueError("Archived tick partition differs")
                for width, file in zip(("60", "300"), files[1:]):
                    if sha256(directory / file) != audit["bars"][width]["sha256"]:
                        raise ValueError("Archived bar partition differs")
            else:
                directory = ROOT / f"pending-{month}-{uuid4()}"
                directory.mkdir()
                audit = normalize_month(month, record, clock, directory)
                audit["peak_working_set_bytes"] = peak_memory()
                write(directory / "complete.json", audit)
                directory.rename(ROOT / month)
            audits[month] = audit
            print(month, audit["rows"], audit["bytes"], flush=True)
    return audits


if __name__ == "__main__":
    ingest()
