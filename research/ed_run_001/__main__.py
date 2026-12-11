import argparse
import csv
import itertools
import json
import logging
import subprocess
import sys
import time
import tomllib
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from entry_diagnostics_tool.config import load_settings
from entry_diagnostics_tool.engine import VERSION

from .analysis import FOLDS, analyze, match_labels, year_start
from .data import (
    MINUTE,
    OOS,
    PERIODS,
    Minute,
    RowWriter,
    aggregate,
    audit,
    classify_gap,
    read_minutes,
    sha256,
    write_minutes,
)
from .features import FEATURE_SCHEMA, BarBook, feature_rows
from .labels import KEYS, LABEL_SCHEMA, label_rows

LOG = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
REAL_INPUTS = ROOT / "research" / "data" / "raw"
PRIOR_AUDIT = {
    "US100": (2364386, 0.0065, (0.9748, 0.9515, 0.8999)),
    "JP225": (2149008, 0.0345, (0.8563, 0.7551, 0.5934)),
}
OUTPUTS = (
    "data_audit",
    "bar_coverage_summary",
    "data_exclusion_summary",
    "m0_score_summary",
    "score_bucket_summary",
    "feature_bucket_summary",
    "feature_correlation",
    "feature_conditional_summary",
    "cost_sensitivity_summary",
    "symbol_side_summary",
    "monthly_summary",
    "fold_summary",
    "label_quality_summary",
    "sample_overlap_summary",
    "forward_summary",
    "structure_comparison_summary",
    "training_quantiles",
    "score_correlation",
    "data_gaps",
)
BAR_SCHEMA = pa.schema(
    [
        ("bar_open_time", pa.int64()),
        ("bar_close_time", pa.int64()),
        *((name, pa.float64()) for name in ("open", "high", "low", "close")),
        ("expected_m1_count", pa.int16()),
        ("actual_m1_count", pa.int16()),
        ("coverage_ratio", pa.float64()),
        ("max_internal_gap", pa.int16()),
        ("is_complete", pa.bool_()),
    ]
)


def write_csv(path, rows):
    rows = list(rows)
    keys = list(dict.fromkeys(key for row in rows for key in row)) or ["status"]
    partial = path.with_suffix(".partial")
    with partial.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, keys)
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(path)


def save_json(path, data):
    partial = path.with_suffix(".partial")
    partial.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    partial.replace(path)


def parquet_rows(path, columns=None):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=columns):
        yield from batch.to_pylist()


def date(text):
    value = datetime.fromisoformat(text)
    if value.utcoffset() not in (None, timedelta(0)):
        raise ValueError("Date boundaries must be UTC")
    value = value.replace(tzinfo=UTC)
    if (value.second, value.microsecond) != (0, 0):
        raise ValueError("Date boundaries must use whole minutes")
    return int(value.timestamp())


def periods_for(config):
    periods = []
    for item in config["data"].get("periods", []):
        start, end = date(item["start"]), date(item["end"])
        offset = item["offset_seconds"]
        if (
            start >= end
            or type(offset) is not int
            or offset % 60
            or abs(offset) > 50400
        ):
            raise ValueError("Invalid explicit timezone interval")
        periods.append((start, end, offset))
    periods.sort()
    if any(a[1] > b[0] for a, b in itertools.pairwise(periods)):
        raise ValueError("Overlapping explicit UTC intervals")
    return periods


def parameters(args, config, symbols):
    data, execution = config["data"], config["execution"]
    if (
        data["time_basis"] not in {"utc", "server_intervals"}
        or data["timestamp_semantics"] != "open"
    ):
        raise ValueError(
            "Set an explicit time basis and confirm that source timestamps are M1 opens"
        )
    if data["price_basis"] not in {"verified_bid", "assumed_bid"}:
        raise ValueError("Explicitly confirm or declare the bid-price assumption")
    periods = periods_for(config)
    if data["time_basis"] == "server_intervals" and not periods:
        raise ValueError("Server time requires explicit UTC interval mapping")
    coverage = data["coverage"]
    if (
        not coverage
        or len({f"{item:.3f}" for item in coverage}) != len(coverage)
        or not all(0 < item <= 1 for item in coverage)
    ):
        raise ValueError("Coverage must contain distinct proportions in (0,1]")
    if data["long_gap_minutes"] <= 1:
        raise ValueError("Long gap must be longer than one minute")
    if execution["spread_atr"] != [0, 0.025, 0.05, 0.1, 0.2]:
        raise ValueError(
            "ED-RUN-001 scenarios must match the registered spread settings"
        )
    if not all(
        np.isfinite(execution[key]) and execution[key] >= 0
        for key in ("commission", "slippage")
    ):
        raise ValueError("Commission and slippage must be finite non-negative values")
    if not all(
        type(execution[key]) is int and execution[key] > 0
        for key in ("bootstrap_draws", "minimum_blocks")
    ):
        raise ValueError("Bootstrap counts must be positive integers")
    if type(execution["seed"]) is not int or execution["seed"] < 0:
        raise ValueError("Bootstrap seed must be a non-negative integer")
    for name in symbols:
        tick = config["market"][name].get("tick_size", 0)
        if not np.isfinite(tick) or tick <= 0:
            raise ValueError(f"{name}: explicit positive tick_size is required")
    if not args.smoke and args.confirm_run != "ED-RUN-001":
        raise ValueError(
            "Processing real data requires --confirm-run ED-RUN-001 after approval"
        )
    return periods


def audit_inputs(inputs, config, out, *, synthetic=False):
    audits, bars, gaps = [], [], []
    longest = config["data"]["long_gap_minutes"]
    clock = config["data"]["time_basis"]
    periods = periods_for(config)
    for symbol, path in sorted(inputs.items()):
        LOG.info("audit %s", symbol)
        closures = []
        for item in config["market"][symbol].get("verified_closures", []):
            left, right = date(item["start"]), date(item["end"])
            if left >= right or item["kind"] not in {
                "scheduled_closure",
                "daily_break",
            }:
                raise ValueError(f"{symbol}: invalid verified closure")
            closures.append((left, right, item["kind"]))

        def gap(before, after, minutes, symbol=symbol, closures=closures):
            status = classify_gap(before, after, clock, periods, closures, longest)
            gaps.append(
                {
                    "symbol": symbol,
                    "previous_source_stamp": before,
                    "next_source_stamp": after,
                    "gap_minutes": minutes,
                    "classification": status,
                    "session_verified": status in {"scheduled_closure", "daily_break"},
                }
            )

        row, bins = audit(path, longest, on_gap=gap)
        if not synthetic:
            prior_rows, prior_gap_rate, prior_coverage = PRIOR_AUDIT[symbol]
            gap_rate = (
                row["gap_over_1m"] / (row["rows"] - 1) if row["rows"] > 1 else None
            )
            row.update(
                prior_rows=prior_rows,
                row_difference=row["rows"] - prior_rows,
                gap_rate=gap_rate,
                prior_gap_rate=prior_gap_rate,
                gap_rate_difference=gap_rate - prior_gap_rate
                if gap_rate is not None
                else None,
            )
            for item, prior in zip(bins, prior_coverage, strict=True):
                actual = item["complete_rate"]
                item.update(
                    prior_complete_rate=prior,
                    complete_rate_difference=actual - prior
                    if actual is not None
                    else None,
                )
        audits.append(
            {
                "symbol": symbol,
                "file": path.name,
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
                **row,
            }
        )
        bars.extend(
            {"symbol": symbol, "clock_basis": "source_wall_clock", **item}
            for item in bins
        )
    write_csv(out / "data_audit.csv", audits)
    write_csv(out / "bar_coverage_summary.csv", bars)
    write_csv(out / "data_gaps.csv", gaps)
    return audits


def get_git_commit():
    git = ["git", "-c", f"safe.directory={ROOT.as_posix()}", "-C", str(ROOT)]
    return subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()


def reusable(marker, key, paths):
    if not marker.exists() or any(not path.is_file() for path in paths):
        return False
    existing = json.loads(marker.read_text(encoding="utf-8"))
    return existing == {
        "key": key,
        "artifacts": {
            path.relative_to(marker.parent).as_posix(): sha256(path) for path in paths
        },
    }


def mark(marker, key, paths):
    save_json(
        marker,
        {
            "key": key,
            "artifacts": {
                path.relative_to(marker.parent).as_posix(): sha256(path)
                for path in paths
            },
        },
    )


def prepare(symbol, path, processed, data, periods, end, key):
    directory = processed / symbol
    directory.mkdir(parents=True, exist_ok=True)
    m1 = directory / "M1.parquet"
    files = [m1, *(directory / f"{frame}.parquet" for frame in PERIODS)]
    marker = directory / "prepared.json"
    if not reusable(marker, key, files):
        LOG.info("prepare %s", symbol)
        write_minutes(m1, read_minutes(path, data["time_basis"], periods, end))
        minutes = [Minute(**row) for row in parquet_rows(m1)]
        for frame, seconds in PERIODS.items():
            with RowWriter(directory / f"{frame}.parquet", BAR_SCHEMA) as sink:
                for bar in aggregate(minutes, seconds):
                    if bar.bar_close_time <= end:
                        sink.append(asdict(bar))
        mark(marker, key, files)
    return m1


def evaluate_symbol(symbol, directory, m1, cfg, settings, start, end, cap, key):
    book = BarBook(
        [Minute(**row) for row in parquet_rows(m1)],
        cfg["data"]["long_gap_minutes"] * MINUTE,
    )
    products = []
    for year in range(
        datetime.fromtimestamp(start, UTC).year,
        datetime.fromtimestamp(end - 1, UTC).year + 1,
    ):
        left, right = max(start, year_start(year)), min(end, year_start(year + 1))
        path = directory / f"{symbol}-{year}.parquet"
        feat = directory / "features.parquet" / path.name
        lab = directory / "labels.parquet" / path.name
        marker = directory / f"{symbol}-{year}.json"
        products.append((feat, lab))
        if reusable(marker, key, (feat, lab)):
            continue
        LOG.info("evaluate %s %d", symbol, year)
        with (
            RowWriter(feat, FEATURE_SCHEMA) as features,
            RowWriter(lab, LABEL_SCHEMA) as labels,
        ):
            for coverage in cfg["data"]["coverage"]:
                records = feature_rows(
                    book,
                    symbol,
                    settings,
                    coverage,
                    cfg["execution"]["spread_atr"],
                    cfg["market"][symbol]["tick_size"],
                    left,
                    right,
                )
                candidates = itertools.groupby(
                    records, key=lambda row: row["candidate_id"]
                )
                if cap is not None:
                    candidates = itertools.islice(candidates, cap)
                for _, rows in candidates:
                    for row in rows:
                        features.append(row)
                        for label in label_rows(
                            row,
                            book.minutes,
                            cfg["execution"]["commission"],
                            cfg["execution"]["slippage"],
                            end,
                        ):
                            labels.append(label)
        mark(marker, key, (feat, lab))
    return products


def results_pairs(products):
    for feat, label in products:
        groups = itertools.groupby(
            parquet_rows(label), key=lambda row: tuple(row[name] for name in KEYS)
        )
        yield from match_labels(parquet_rows(feat), groups)


def review_report(out, audits, tables, cfg, smoke):
    report = [
        "# ED-RUN-001",
        "",
        "合成データの動作検証です。" if smoke else "2021～2025年の探索的分析です。",
        "2026年最終OOSは品質監査以外に使用していません。Live・Shadow承認はありません。",
        "",
        "## データ前提",
        "",
        f"- 時刻方式: `{cfg['data']['time_basis']}`。入力時刻はM1始値時点。",
        f"- 価格方式: `{cfg['data']['price_basis']}`。スプレッドは全シナリオが仮定値です。",
        "- スコアはM0-P。優先時間帯を除外し、項目点を96点満点から換算しています。",
        "- 固定ATRと構造候補は全候補と共通候補を別表で確認できます。",
        "- UTC月曜始まりの週を再標本化します。ブロック不足時は区間を空欄にします。",
        "- 複数条件を探索するため、特定の好成績のみで採用を判断しません。",
        "",
        "## 監査",
        "",
    ]
    for row in audits:
        report.append(
            f"- {row['symbol']}: {row['rows']:,}行、1分超の間隔 {row['gap_over_1m']:,}件、"
            f"最大の空白 {row['max_gap_minutes']:,}分。"
        )
    report.extend(
        (
            "",
            "## 検証区間の主指標",
            "",
            "C2・固定ATR TP2・60分。各表の分母と欠損区分を併読してください。",
            "",
        )
    )
    for row in tables.get("fold_summary", ()):
        result = "算出不可" if row["mean_r"] is None else f"{row['mean_r']:.4f}"
        report.append(
            f"- {row['fold']} {row['symbol']} {row['direction']} {row['population']}: "
            f"{row['valid']:,}/{row['candidates']:,}件、平均R {result}"
        )
    report.extend(
        (
            "",
            "## 確認用の集計",
            "",
            "- スコア帯、特徴量別・条件付き、コスト・構造SL/TP、月別、重複感度は各CSVを参照。",
            "- 欠損・不成立・負の結果も集計に保持します。結果表は運用モデルの採用判定を意味しません。",
            "- 祝日カレンダー未検証の間は、休場と観測不能を区別できないギャップを未分類扱いとします。",
            "- 重複候補のRは実取引の損益列やドローダウンとして扱いません。",
            "",
        )
    )
    (out / "research_report.md").write_text("\n".join(report), encoding="utf-8")


def package(out):
    required = ("run_manifest.json", "research_report.md")
    if any(not (out / name).is_file() for name in required):
        raise ValueError("Complete the analysis before packaging")
    selected = [
        *(out / f"{name}.csv" for name in OUTPUTS if name != "data_gaps"),
        *(out / name for name in required),
    ]
    target = out / "ed-run-001-review.zip"
    with ZipFile(target, "w", ZIP_DEFLATED) as archive:
        for file in selected:
            if file.is_file():
                archive.write(file, file.name)
    return target


def generate_smoke(directory, start, end):
    directory.mkdir(parents=True, exist_ok=True)
    outputs = {}
    years = range(
        datetime.fromtimestamp(start, UTC).year,
        datetime.fromtimestamp(end - 1, UTC).year + 1,
    )
    for symbol, trend in (("US100", 1), ("JP225", -1)):
        path = directory / f"{symbol}_synthetic.csv"
        outputs[symbol] = path
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                ("timestamp", "open", "high", "low", "close", "tick_volume", "volume")
            )
            for year in years:
                first = year_start(year) - 425 * 3600
                for index in range(425 * 60 + 360):
                    at = first + index * MINUTE
                    price = (
                        300
                        + trend * index / 4000
                        + 2 * np.sin(index / 22)
                        + np.sin(index / 85)
                    )
                    time_text = (
                        datetime.fromtimestamp(at, UTC).replace(tzinfo=None).isoformat()
                    )
                    writer.writerow(
                        (time_text, price, price + 0.2, price - 0.2, price + 0.02, 3, 0)
                    )
    return outputs


def protect_outputs(inputs, out, processed):
    for path in (out, processed):
        if path == REAL_INPUTS or REAL_INPUTS in path.parents:
            raise ValueError("Outputs cannot be written in raw data")
        if any(path == raw or path in raw.parents for raw in inputs.values()):
            raise ValueError("Output directories cannot contain input CSVs")
    if out == processed or out in processed.parents or processed in out.parents:
        raise ValueError("Processed and result directories must be separate")


def run(args):
    started = time.perf_counter()
    config_path = args.config.resolve()
    cfg = tomllib.loads(config_path.read_text(encoding="utf-8"))
    start, end = date(args.start), date(args.end)
    if not year_start(2021) <= start < end <= OOS:
        raise ValueError(
            "Evaluation dates must be in 2021–2025; 2026 final OOS is sealed"
        )
    out, processed = args.output.resolve(), args.processed.resolve()
    if args.stage == "package":
        protect_outputs({}, out, processed)
        print(package(out))
        return
    symbols = (args.symbol,) if args.symbol else ("US100", "JP225")
    inputs = {name: (ROOT / cfg["inputs"][name]).resolve() for name in symbols}
    for name, path in (("US100", args.us100), ("JP225", args.jp225)):
        if path and name in inputs:
            inputs[name] = path.resolve()
    protect_outputs(inputs, out, processed)
    out.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        generated = generate_smoke(processed / "synthetic_input", start, end)
        inputs = {name: generated[name] for name in symbols}
        cfg["data"].update(
            time_basis="utc", timestamp_semantics="open", price_basis="verified_bid"
        )
        cfg["market"] = {name: {"tick_size": 0.01} for name in symbols}
        cfg["execution"].update(bootstrap_draws=31, minimum_blocks=2)
    if args.stage == "audit":
        audit_inputs(inputs, cfg, out, synthetic=args.smoke)
        return
    periods = parameters(args, cfg, symbols)
    if VERSION != "1.4.0":
        raise ValueError("This preregistration requires baseline v1.4.0")
    audits = audit_inputs(inputs, cfg, out, synthetic=args.smoke)
    if any(
        row[field]
        for row in audits
        for field in (
            "duplicates",
            "out_of_order",
            "invalid_ohlc",
            "invalid_timestamp_or_price",
        )
    ):
        raise ValueError("Audit found structural CSV failures; see data_audit.csv")
    settings = load_settings()
    commit = get_git_commit()
    code_files = [
        *Path(__file__).parent.glob("*.py"),
        *(ROOT / "src/entry_diagnostics_tool").glob("*.py"),
        ROOT / "src/entry_diagnostics_tool/default.toml",
    ]
    code_digest = {
        path.relative_to(ROOT).as_posix(): sha256(path) for path in sorted(code_files)
    }
    cap = args.limit if args.limit is not None else (30 if args.smoke else None)
    if cap is not None and cap <= 0:
        raise ValueError("Candidate cap must be positive")
    effective = {
        "data": {
            key: cfg["data"][key]
            for key in (
                "time_basis",
                "timestamp_semantics",
                "price_basis",
                "long_gap_minutes",
                "coverage",
            )
        },
        "utc_periods": periods,
        "market": {
            symbol: {
                "tick_size": cfg["market"][symbol]["tick_size"],
                "verified_closures": [
                    {key: item[key] for key in ("start", "end", "kind")}
                    for item in cfg["market"][symbol].get("verified_closures", [])
                ],
            }
            for symbol in symbols
        },
        "execution": {
            key: cfg["execution"][key]
            for key in (
                "spread_atr",
                "slippage",
                "commission",
                "seed",
                "bootstrap_draws",
                "minimum_blocks",
            )
        },
    }
    manifest = {
        "run_id": "ED-RUN-001",
        "synthetic": args.smoke,
        "commit": commit,
        "engine_version": VERSION,
        "code_sha256": code_digest,
        "config_sha256": sha256(config_path),
        "effective_config": effective,
        "engine_settings": asdict(settings),
        "inputs": audits,
        "python": sys.version,
        "dependencies": {"numpy": np.__version__, "pyarrow": pa.__version__},
        "start_utc": start,
        "end_utc_exclusive": end,
        "final_oos_start_utc": OOS,
        "holdout_evaluated": False,
        "live_approved": False,
        "shadow_approved": False,
        "folds": [asdict(item) for item in FOLDS],
        "candidate_cap_per_year_population": cap,
        "missing_policy": "no fills; labels require every minute; reset warmup across long gaps",
        "execution_policy": "next open, executable Bid/Ask, stop-first, gap open/sl and target capped, time-close",
    }
    key = json.loads(json.dumps(manifest, sort_keys=True))
    pairs = []
    for symbol in symbols:
        m1 = prepare(symbol, inputs[symbol], processed, cfg["data"], periods, end, key)
        if args.stage != "prepare":
            pairs.extend(
                evaluate_symbol(symbol, out, m1, cfg, settings, start, end, cap, key)
            )
    if args.stage in {"prepare", "evaluate"}:
        return
    LOG.info("analyze")
    tables, hashes = analyze(
        results_pairs(pairs),
        (row for feat, _ in pairs for row in parquet_rows(feat)),
        cfg["execution"],
    )
    exclusions = Counter(
        (
            row["symbol"],
            row["direction"],
            row["population"],
            row["scenario"],
            row["exclusion"] or "eligible",
        )
        for feat, _ in pairs
        for row in parquet_rows(
            feat, ["symbol", "direction", "population", "scenario", "exclusion"]
        )
    )
    tables["data_exclusion_summary"] = [
        dict(
            zip(
                ("symbol", "direction", "population", "scenario", "reason", "count"),
                (*key, count),
                strict=True,
            )
        )
        for key, count in sorted(exclusions.items())
    ]
    for name, rows in tables.items():
        write_csv(out / f"{name}.csv", rows)
    for name in OUTPUTS:
        path = out / f"{name}.csv"
        if not path.is_file():
            write_csv(path, [])
    review_report(out, audits, tables, cfg, args.smoke)
    artifact_paths = [
        *(out / f"{name}.csv" for name in OUTPUTS),
        out / "research_report.md",
        *(path for pair in pairs for path in pair),
    ]
    manifest.update(
        comparison_population_sha256=hashes,
        execution_seconds=time.perf_counter() - started,
        executed_at_utc=datetime.now(UTC).isoformat(),
        artifacts={
            path.relative_to(out).as_posix(): sha256(path)
            for path in sorted(artifact_paths)
        },
        processed_artifacts={
            symbol: json.loads(
                (processed / symbol / "prepared.json").read_text(encoding="utf-8")
            )["artifacts"]
            for symbol in symbols
        },
    )
    save_json(out / "run_manifest.json", manifest)
    if args.stage == "run":
        LOG.info("review ZIP: %s", package(out))


def main():
    parser = argparse.ArgumentParser(description="ED-RUN-001 offline research")
    parser.add_argument(
        "stage", choices=("audit", "prepare", "evaluate", "analyze", "run", "package")
    )
    parser.add_argument(
        "--config", type=Path, default=ROOT / "research/configs/ed_run_001.toml"
    )
    parser.add_argument(
        "--processed", type=Path, default=ROOT / "research/data/processed"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "research/results/ed-run-001"
    )
    parser.add_argument("--us100", type=Path)
    parser.add_argument("--jp225", type=Path)
    parser.add_argument("--symbol", choices=("US100", "JP225"))
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2026-01-01")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--confirm-run")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    try:
        run(args)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"ED-RUN-001: {error}\n")


if __name__ == "__main__":
    main()
