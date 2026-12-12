"""ED-RUN-001-B from immutable, qualified Parquet artifacts."""

import argparse
import time
import tomllib
from pathlib import Path

from .__main__ import mark, save_json
from .data import sha256
from .detail_input import SYMBOLS, YEARS, prepare, read_json, verify_inputs
from .full import cache_hit


def prepare_all(root, out, config, provenance, settings_hash):
    reports = []
    code = sha256(Path(__file__).with_name("detail_input.py"))
    for symbol in SYMBOLS:
        for year in YEARS:
            label = f"{symbol}/{year}"
            target = out / "cache" / Path(label)
            target.mkdir(parents=True, exist_ok=True)
            marker = target / "complete.json"
            result = target / "performance.json"
            files = (target / "projection.npz", result)
            key = {
                "code": code,
                "input": provenance["partitions"][label],
                "setup": settings_hash,
            }
            cached = cache_hit(marker, key, files)
            if not cached:
                save_json(result, prepare(root, symbol, year, target))
                mark(marker, key, files)
            item = read_json(result)
            reports.append({"symbol": symbol, "year": year, "cached": cached, **item})
            print(
                f"projection {label}: {item['rows']:,} feature keys, "
                f"{sum(v for k, v in item.items() if k.endswith('_seconds')):.1f}s, cached={cached}",
                flush=True,
            )
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("research/config/ed-run-001-detail.toml")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("research/results/ed-run-001-b")
    )
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    start = time.perf_counter()
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    if (
        config["draws"],
        config["minimum_weeks"],
        config["seed"],
        config["nonoverlap_offsets"],
    ) != (2000, 20, 104729, [0, 3, 6]):
        raise ValueError("Registered study settings differ")
    root = Path(config["input"]).resolve()
    out = args.output.resolve()
    if (
        out == root
        or out.is_relative_to(root)
        or out.parent != Path("research/results").resolve()
        or not out.name.startswith("ed-run-001-b")
    ):
        raise ValueError("Use a separate ED-RUN-001-B results directory")
    out.mkdir(exist_ok=True)
    provenance = verify_inputs(root, config["review_sha256"])
    save_json(out / "input_verification.json", provenance)
    reports = prepare_all(root, out, config, provenance, sha256(args.config))
    save_json(out / "projection_performance.json", reports)
    if not args.prepare_only:
        from .detail_analysis import analyze

        analyze(root, out, args.config, config, reports, start)


if __name__ == "__main__":
    main()
