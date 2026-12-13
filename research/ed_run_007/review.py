"""Package an immutable ED007 run for review, excluding price and candidate data."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from research.ed_run_001.data import sha256
from research.ed_run_006.core import read
from research.ed_run_007.run import DEST, check_hash, dump, rows, write_csv

SPEC = Path("research/ed_run_007/README.md")


def standardize(records, axis):
    """Decompose high-minus-low path observation on jointly supported strata."""
    result = []
    for model in ("V1", "V2"):
        cells = {}
        for r in records:
            if r["model"] == model and r["axis"] == axis:
                cells.setdefault(r["band"], {})[r["group"]] = (
                    int(r["count"]),
                    int(r["path_observed"]),
                )
        common = [
            (v["high"], v["low"])
            for v in cells.values()
            if v.get("high", (0,))[0] and v.get("low", (0,))[0]
        ]
        nh = sum(h[0] for h, _ in common)
        nl = sum(l[0] for _, l in common)
        mix = within = 0.0
        for (hn, ho), (ln, lo) in common:
            wh, wl = hn / nh, ln / nl
            rh, rl = ho / hn, lo / ln
            mix += (wh - wl) * (rh + rl) / 2
            within += (wh + wl) * (rh - rl) / 2
        result.append(
            {
                "model": model,
                "axis": axis,
                "shared_high": nh,
                "shared_low": nl,
                "all_high": sum(v.get("high", (0,))[0] for v in cells.values()),
                "all_low": sum(v.get("low", (0,))[0] for v in cells.values()),
                "shared_strata": len(common),
                "composition_pp": 100 * mix if common else None,
                "within_pp": 100 * within if common else None,
                "total_pp": 100 * (mix + within) if common else None,
            }
        )
    return result


def package(root, report, tests):
    manifest = read(root / "manifest.json")
    files = [root / "manifest.json", report, tests, SPEC]
    stats, balance = [], []
    for name, unit in manifest["units"].items():
        folder = root / name
        files.append(folder / "complete.json")
        for member, digest in unit["files"].items():
            path = folder / member
            check_hash(path, digest)
            if path.suffix in (".json", ".csv"):
                files.append(path)
        stats.append(
            {k: v for k, v in unit.items() if k not in ("key", "files")}
            | {"unit": name}
        )
        if name != "quality":
            records = rows(folder / "environment.csv")
            for axis in ("hour", "F15", "F16", "hour_F15_F16"):
                balance.extend({"unit": name, **r} for r in standardize(records, axis))
    for name, data in (("unit_performance.csv", stats), ("composition.csv", balance)):
        path = root / name
        write_csv(path, data)
        files.append(path)
    files.extend(Path("research/ed_run_007").glob("*.py"))
    files.append(Path("research/tests/test_ed_run_007.py"))
    check = root / "review_manifest.json"
    dump(
        check,
        {
            "files": {
                p.as_posix(): {"sha256": sha256(p), "bytes": p.stat().st_size}
                for p in files
            }
        },
    )
    archive = root / "ED-RUN-007-review.zip"
    with ZipFile(archive, "x", ZIP_DEFLATED) as z:
        for path in (*files, check):
            z.write(path, path.as_posix())
    with ZipFile(archive) as z:
        bad = z.testzip()
        if bad is not None:
            raise ValueError(f"Invalid ZIP CRC: {bad}")
        for p in (*files, check):
            if z.read(p.as_posix()) != p.read_bytes():
                raise ValueError(f"Archive member contents differ: {p}")
    metadata = {
        "files": len(files) + 1,
        "bytes": archive.stat().st_size,
        "crc": "pass",
        "sha256": sha256(archive),
    }
    dump(root / "zip_verification.json", metadata)
    print(metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEST / "research_report.md")
    parser.add_argument("--tests", type=Path, default=DEST / "tests.txt")
    args = parser.parse_args()
    package(DEST, args.report, args.tests)
