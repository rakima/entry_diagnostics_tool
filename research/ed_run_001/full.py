"""Partitioned ED-RUN-001 research pipeline. No MT5 or order API."""

import argparse
import json
import math
import time
import tomllib
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from itertools import groupby
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from entry_diagnostics_tool.config import load_settings

from .__main__ import mark, parquet_rows, reusable, save_json, write_csv
from .analysis import FOLDS, interval, score_bucket
from .data import (
    MINUTE,
    OHLC,
    OOS,
    PERIODS,
    Candle,
    RowWriter,
    inspect_csv,
    normalize,
    sha256,
)
from .features import FEATURE_SCHEMA, BarBook, feature_rows
from .labels import LABEL_SCHEMA, label_rows
from .pilot02 import baseline, regimes
from .structure_trace import KEYS as TRACE_KEYS
from .structure_trace import TRACE_SCHEMA, validate_trace

VERSION = b"2"
START = int(datetime(2021, 1, 1, tzinfo=UTC).timestamp())
HISTORY = int(datetime(2020, 12, 1, tzinfo=UTC).timestamp())
MAX_PATH = 120 * MINUTE
SYMBOLS = ("US100", "JP225")
SPREADS = (0, 0.025, 0.05, 0.1, 0.2)
GAP = 4320 * MINUTE
MODES = ("P", "S")
WEEK = 7 * 86400
MINUTE_SCHEMA = pa.schema(
    [("time", pa.int64()), *((key, pa.float64()) for key in OHLC)]
)
FEATURE_V2 = FEATURE_SCHEMA.append(
    pa.field("unknown_long_gap", pa.bool_())
).with_metadata({b"schema_version": VERSION})
LABEL_V2 = LABEL_SCHEMA
for name, typ in (
    ("post_exit_missing", pa.bool_()),
    ("d2_valid", pa.bool_()),
    ("d3_valid", pa.bool_()),
    ("d2_reason", pa.string()),
    ("d3_reason", pa.string()),
    ("pre_exit_missing", pa.bool_()),
    ("outcome_unknown", pa.bool_()),
):
    LABEL_V2 = LABEL_V2.append(pa.field(name, typ))
LABEL_V2 = LABEL_V2.with_metadata({b"schema_version": VERSION})


class CheckedWriter(RowWriter):
    def __init__(self, path, schema, chunk=8192):
        super().__init__(path, schema, chunk)
        self.fields = frozenset(schema.names)

    def append(self, row):
        extra = row.keys() - self.fields
        if extra:
            raise ValueError(f"Unregistered Parquet fields: {sorted(extra)}")
        super().append(row)


def compatible_labels(path):
    """Legacy rows have null v2 fields, including the unknown post-exit status."""
    schema = pq.read_schema(path)
    metadata = schema.metadata or {}
    version = metadata.get(b"schema_version")
    if version not in (None, VERSION) or (version == VERSION and schema != LABEL_V2):
        raise ValueError("Unsupported label schema")
    for row in parquet_rows(path):
        yield {name: row.get(name) for name in LABEL_V2.names}


def timestamp(text):
    stamp = datetime.fromisoformat(text)
    if stamp.utcoffset() != timedelta(0) or stamp.second or stamp.microsecond:
        raise ValueError("Expected UTC minute boundary")
    return int(stamp.timestamp())


def year(at):
    return datetime.fromtimestamp(at, UTC).year


def partitions(start, end, split=True):
    if not START <= start < end <= OOS:
        raise ValueError("Research interval outside 2021–2025 or final OOS access")
    if not split:
        yield "combined", start, end
        return
    for y in range(year(start), year(end - 1) + 1):
        left = int(datetime(y, 1, 1, tzinfo=UTC).timestamp())
        right = int(datetime(y + 1, 1, 1, tzinfo=UTC).timestamp())
        yield str(y), max(left, start), min(right, end)


def reset_times(gaps, closures):
    return tuple(
        right
        for left, right in gaps
        if not any(a <= left < right <= b for a, b in closures)
    )


def native_book(minutes, candles, resets=()):
    book = BarBook((), GAP, direct_candles=candles)
    book.minutes = minutes
    book.segments = resets
    return book


def native_slice(folder, symbol, start, end, warmup):
    if end > OOS:
        raise ValueError("Final OOS access")
    candles = {}
    for frame, width in PERIODS.items():
        path = folder / f"{symbol}-{frame}.parquet"
        # Backtrack by time until enough actual bars are available, including after closures.
        lookback = 2 * warmup * width
        while True:
            left = max(HISTORY, start - lookback)
            source = pq.read_table(
                path,
                filters=[
                    ("open_time", ">=", left),
                    ("close_time", "<=", end),
                ],
            ).to_pylist()
            before = bisect_right([row["close_time"] for row in source], start)
            if before >= warmup or left == HISTORY:
                break
            lookback *= 2
        selected = source[max(0, before - warmup) :]
        rows = []
        for row in selected:
            at, closed = row["open_time"], row["close_time"]
            prices = tuple(row[key] for key in OHLC)
            opened, high, low, close = prices
            if (
                at % width
                or closed != at + width
                or rows
                and rows[-1].bar_close_time > at
                or not all(math.isfinite(price) and price > 0 for price in prices)
                or not low <= min(opened, close) <= max(opened, close) <= high
            ):
                raise ValueError(f"Invalid native bar: {symbol} {frame} {at}")
            rows.append(Candle(at, closed, *prices, width // MINUTE, 0, 1, 0, False))
        candles[frame] = tuple(rows)
    return candles


def read_m1(path, clock, end):
    # Raw CSV timestamps are server wall time. Stop before the first OOS row.
    last = None
    lower = HISTORY + clock[0][2]
    upper = end + next(offset for a, b, offset in clock if a <= end - 1 < b)
    for raw, _, error in inspect_csv(path):
        if error:
            raise ValueError(f"Malformed M1 row in {path.name}: {error}")
        if raw.time < lower:
            continue
        if raw.time >= upper:
            break
        minute = normalize(raw, "server_intervals", clock)
        if minute.time >= end:
            break
        if last is not None and minute.time <= last:
            raise ValueError("Unordered or duplicate M1")
        last = minute.time
        yield minute


def clean_native_manifest(folder, symbol):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    digests = {}
    for frame in PERIODS:
        name = f"{symbol}-{frame}.parquet"
        meta = manifest["files"][name]
        digest = sha256(folder / name)
        if (
            (meta["symbol"], meta["timeframe"], meta["price_basis"], meta["sha256"])
            != (
                symbol,
                frame,
                "Bid",
                digest,
            )
            or meta["duplicate_rows"]
            or meta["ohlc_invalid"]
        ):
            raise ValueError(f"Invalid source provenance: {name}")
        digests[frame] = digest
    clock = tuple(
        (timestamp(a), timestamp(b), offset)
        for a, b, offset in manifest["clock_periods"]
    )
    return clock, digests


def cache_hit(marker, key, paths):
    try:
        return reusable(marker, key, paths)
    except (ValueError, OSError):
        return False


def prepare_m1(source, path, clock, end, key):
    marker = path.with_suffix(".json")
    gap_file = path.with_name("gaps.json")
    if cache_hit(marker, key, (path, gap_file)):
        return json.loads(gap_file.read_text(encoding="utf-8")), True
    previous = None
    gaps = []
    with CheckedWriter(path, MINUTE_SCHEMA, chunk=1440) as sink:
        for minute in read_m1(source, clock, end):
            if previous is not None and minute.time - previous >= GAP:
                gaps.append([previous + MINUTE, minute.time])
            previous = minute.time
            sink.append(vars(minute))
    save_json(gap_file, gaps)
    mark(marker, key, (path, gap_file))
    return gaps, False


def price_path(path, start, end):
    from .data import Minute

    return {
        r["time"]: Minute(**r)
        for r in pq.read_table(
            path, filters=[("time", ">=", start), ("time", "<", end)]
        ).to_pylist()
    }


def features_for(
    minutes,
    candles,
    resets,
    symbol,
    settings,
    tick,
    start,
    end,
    *,
    share=True,
    trace_structure=False,
):
    p_book = native_book(minutes, candles)
    s_book = native_book(minutes, candles, resets)
    args = (symbol, settings, 1.0, SPREADS, tick, start, end)
    windows = p_book.windows(1.0)
    earliest = {
        frame: tuple(c.bar_open_time for c in rows) for frame, rows in candles.items()
    }
    warmup = settings.rules.warmup

    def affected(at):
        index = bisect_left(resets, at)
        if not index:
            return False
        lower = resets[index - 1]
        for frame, (ends, _) in windows.items():
            last = bisect_right(ends, at)
            if last >= warmup and earliest[frame][last - warmup] < lower:
                return True
        return False

    def rows(book):
        yield from feature_rows(
            book, *args, production_clock=True, trace_structure=trace_structure
        )

    if not share:
        mixed = zip(rows(p_book), rows(s_book), strict=True)
    else:
        mixed = ((row, row) for row in rows(p_book))

    for p, s in mixed:
        at = p["decision_time"]
        flag = affected(at)
        yield {**p, "population": "P", "unknown_long_gap": flag}
        if share and flag:
            # S could reject even when P lacked a different frame. Both have the
            # same warmup exclusion for that case.
            s = {
                key: p[key]
                for key in (
                    "candidate_id",
                    "symbol",
                    "decision_bid",
                    "decision_time",
                    "direction",
                    "scenario",
                )
            }
            s["exclusion"] = "warmup_or_gap"
        yield {**s, "population": "S", "unknown_long_gap": flag}


def dual_labels(row, minutes, end, closures, *, tick_size=None):
    for label in label_rows(
        row,
        minutes,
        0,
        0,
        end,
        until_exit=True,
        blocked_gaps=closures,
        tick_size=tick_size,
    ):
        trade = label["method"] != "forward"
        blocked = trade and any(
            label["decision_time"] < b and a < label["label_end"] for a, b in closures
        )
        if blocked and label.get("invalid_reason") != "period_boundary":
            for field in (
                "exit_time",
                "exit_price",
                "exit_reason",
                "gross_pnl",
                "net_pnl",
                "realized_r",
                "tp_first_realized_r",
                "holding_minutes",
                "gap_exit",
                "both_hit",
            ):
                label.pop(field, None)
            label.update(label_valid=False, invalid_reason="verified_closure")
        valid, reason = baseline(label)
        if blocked and label["invalid_reason"] == "verified_closure":
            valid, reason = False, "verified_closure"
        after = bool(label.get("post_exit_missing"))
        invalid = label.get("invalid_reason")
        # Without valid entry geometry, it is not possible to distinguish a
        # non-trade from an outcome censored by a missing price.
        before = (
            trade
            and bool(row.get("atr"))
            and (invalid == "missing_before_exit" or invalid == "missing_next_open")
        )
        yield {
            **label,
            "d2_valid": valid,
            "d3_valid": label["label_valid"],
            "d2_reason": reason,
            "d3_reason": invalid,
            "post_exit_missing": after if trade else None,
            "pre_exit_missing": before if trade else None,
            "outcome_unknown": before if trade else None,
        }


def run_partition(
    folder,
    path,
    candles,
    resets,
    symbol,
    settings,
    tick,
    start,
    end,
    label_end,
    closures,
    key,
    share,
    trace_structure=True,
):
    folder.mkdir(parents=True, exist_ok=True)
    features = folder / "features.parquet"
    labels = folder / "labels.parquet"
    structure = folder / "structure_candidates.parquet"
    output = {"partition": folder.name, "symbol": symbol}
    started = time.perf_counter()
    for name, destination, schema in (
        ("features", features, FEATURE_V2),
        ("labels", labels, LABEL_V2),
    ):
        stage = time.perf_counter()
        marker = destination.with_suffix(".json")
        stage_key = {**key, "stage": name}
        if name == "labels":
            stage_key["features_sha256"] = sha256(features)
        with_trace = name == "features" and trace_structure
        paths = (destination, structure) if with_trace else (destination,)
        cached = cache_hit(marker, stage_key, paths)
        if not cached:
            trace_context = (
                CheckedWriter(structure, TRACE_SCHEMA) if with_trace else nullcontext()
            )
            with (
                CheckedWriter(destination, schema) as writer,
                trace_context as trace_writer,
            ):
                if name == "features":
                    minutes = price_path(path, start - 5 * MINUTE, end)
                    for row in features_for(
                        minutes,
                        candles,
                        resets,
                        symbol,
                        settings,
                        tick,
                        start,
                        end,
                        share=share,
                        trace_structure=with_trace,
                    ):
                        details = row.pop("_structure_trace", None)
                        if trace_writer is not None:
                            trace_row = {field: row[field] for field in TRACE_KEYS}
                            trace_row.update(
                                details
                                if details is not None
                                else {
                                    "status": "not_evaluated",
                                    "reason": row.get("exclusion"),
                                    "tp_trace": [],
                                }
                            )
                            validate_trace(trace_row)
                            trace_writer.append(trace_row)
                        writer.append(row)
                else:
                    minutes = price_path(path, start, min(end + MAX_PATH, label_end))
                    previous = previous_labels = None
                    for feature in parquet_rows(features):
                        # Adjacent P/S rows can share an identical execution path.
                        signature = tuple(
                            feature[field]
                            for field in (
                                "candidate_id",
                                "direction",
                                "scenario",
                                "atr",
                                "spread",
                                "sl",
                                "tp",
                            )
                        )
                        if not share or signature != previous:
                            previous_labels = list(
                                dual_labels(
                                    feature,
                                    minutes,
                                    label_end,
                                    closures,
                                    tick_size=tick,
                                )
                            )
                            previous = signature
                        for row in previous_labels:
                            writer.append({**row, "population": feature["population"]})
            mark(marker, stage_key, paths)
        output[name] = {
            "seconds": time.perf_counter() - stage,
            "cached": cached,
            "rows": pq.ParquetFile(destination).metadata.num_rows,
            "bytes": destination.stat().st_size,
        }
    if trace_structure:
        output["structure_candidates"] = {
            "rows": pq.ParquetFile(structure).metadata.num_rows,
            "bytes": structure.stat().st_size,
            "sha256": sha256(structure),
        }
    output["seconds"] = time.perf_counter() - started
    return output, (features, labels)


def quality_role(fold, at, nominal_end, end):
    role = fold.role(at, nominal_end)
    return "purged" if role and nominal_end > end else role


def comparison_key(row):
    return tuple(row[name] for name in ("candidate_id", "direction", "scenario"))


class ScoreCell:
    def __init__(self):
        self.counts = Counter()
        self.sums = Counter()
        self.weeks = defaultdict(lambda: [0, 0.0, 0])

    def add(self, feature, row, other, role):
        self.counts["candidates"] += 1
        if role == "purged":
            self.counts["purged"] += 1
            return
        self.counts["eligible_denominator"] += 1
        self.counts["features"] += not bool(feature["exclusion"])
        self.counts["valid_sl_tp"] += (
            row["sl"] is not None
            and row["tp"] is not None
            and row["d3_reason"] != "structure_invalid_at_open"
        )
        self.counts["d2"] += row["d2_valid"]
        self.counts["d3"] += row["d3_valid"]
        self.counts["outcome_unknown"] += bool(row["outcome_unknown"])
        self.counts["extra_post_exit"] += bool(row["post_exit_missing"])
        value = row["realized_r"]
        if row["d3_valid"] and value is not None:
            self.counts["observed_r"] += 1
            self.sums["observed"] += value
            # UTC Monday blocks; all observations from a week move together.
            block = (row["decision_time"] + 3 * 86400) // WEEK
            stats = self.weeks[block]
            stats[0] += 1
            stats[1] += value
            stats[2] += value > 0
            if row["d2_valid"]:
                self.counts["d2_d3_common"] += 1
                self.sums["d2_d3_common"] += value
            if other["d3_valid"]:
                self.counts["p_s_common"] += 1
                self.sums["p_s_common"] += value

    def export(self, config):
        counts = self.counts
        draws, minimum = config["bootstrap_draws"], config["minimum_blocks"]
        low, high, win_low, win_high = interval(
            self.weeks, draws, config["seed"], minimum
        )
        return {
            **{
                name: counts[name]
                for name in (
                    "candidates",
                    "purged",
                    "eligible_denominator",
                    "features",
                    "valid_sl_tp",
                    "d2",
                    "d3",
                    "outcome_unknown",
                    "extra_post_exit",
                    "observed_r",
                    "d2_d3_common",
                    "p_s_common",
                )
            },
            "unknown_rate": counts["outcome_unknown"] / counts["eligible_denominator"]
            if counts["eligible_denominator"]
            else None,
            "observed_rate": counts["d3"] / counts["eligible_denominator"]
            if counts["eligible_denominator"]
            else None,
            **{
                f"mean_r_{name}": self.sums[name] / counts[count]
                if counts[count]
                else None
                for name, count in (
                    ("observed", "observed_r"),
                    ("d2_d3_common", "d2_d3_common"),
                    ("p_s_common", "p_s_common"),
                )
            },
            "week_blocks": len(self.weeks),
            "ci_status": "available" if low is not None else "insufficient_week_blocks",
            "mean_r_ci_low": low,
            "mean_r_ci_high": high,
            "win_fraction_ci_low": win_low,
            "win_fraction_ci_high": win_high,
        }


def aggregate_results(pairs, folder, config, end):
    availability, overlaps, quality = Counter(), Counter(), Counter()
    scores = defaultdict(ScoreCell)
    for features, labels in pairs:
        feature_groups = groupby(parquet_rows(features), comparison_key)
        label_columns = [
            "candidate_id",
            "direction",
            "scenario",
            "population",
            "method",
            "horizon",
            "target_atr",
            "decision_time",
            "label_end",
            "sl",
            "tp",
            "d2_valid",
            "d3_valid",
            "d2_reason",
            "d3_reason",
            "outcome_unknown",
            "post_exit_missing",
            "realized_r",
        ]
        label_groups = groupby(parquet_rows(labels, label_columns), comparison_key)
        for (fk, frows), (lk, lrows) in zip(feature_groups, label_groups, strict=True):
            if fk != lk:
                raise ValueError("Misaligned feature/label candidate")
            f = {row["population"]: row for row in frows}
            at = f["P"]["decision_time"]
            base = (f["P"]["symbol"], f["P"]["direction"], f["P"]["scenario"])
            instant = datetime.fromtimestamp(at, UTC)
            month = instant.strftime("%Y-%m")
            hour = (instant.hour + 9) % 24
            by_mode = {mode: not bool(f[mode]["exclusion"]) for mode in MODES}
            market_regimes = {mode: regimes(f[mode]) for mode in MODES}
            bands = {
                mode: score_bucket(f[mode]["m0_partial_score_normalized"])
                for mode in MODES
            }
            overlaps[(*base, month, by_mode["P"], by_mode["S"])] += 1
            for mode in MODES:
                atr_group, trend = market_regimes[mode]
                for axis, value in (
                    ("month", month),
                    ("year", instant.year),
                    ("hour_jst", hour),
                    ("atr_group", atr_group),
                    ("trend_proxy", trend),
                ):
                    availability[
                        (*base, mode, axis, value, f[mode]["exclusion"] or "valid")
                    ] += 1
            labels_by_mode = defaultdict(dict)
            for row in lrows:
                identity = row["method"], row["horizon"], row["target_atr"]
                labels_by_mode[row["population"]][identity] = row
            for identity, p in labels_by_mode["P"].items():
                s = labels_by_mode["S"][identity]
                method, horizon, target = identity
                for fold in FOLDS:
                    role = quality_role(fold, at, p["label_end"], end)
                    if role is None:
                        continue
                    for mode, row, other in (("P", p, s), ("S", s, p)):
                        atr_group, trend = market_regimes[mode]
                        group = (*base, fold.name, role, mode, method, horizon, target)
                        # Primary rate tables report separate strata to bound cardinality.
                        # Keep the primary C2 strata while retaining every C0–C4 baseline count.
                        axes = [("all", "all")]
                        if base[2] == "C2":
                            axes.extend(
                                (
                                    ("month", month),
                                    ("year", instant.year),
                                    ("hour_jst", hour),
                                    ("atr_group", atr_group),
                                    ("trend_proxy", trend),
                                )
                            )
                        for axis, value in axes:
                            for label_mode in (
                                ("D2", "D3") if method != "forward" else ("D2",)
                            ):
                                reason = (
                                    "purged"
                                    if role == "purged"
                                    else row[f"{label_mode.lower()}_reason"]
                                    or "observed"
                                )
                                quality[(*group, axis, value, label_mode, reason)] += 1
                        if method != "forward":
                            band = bands[mode]
                            scores[(*group, band)].add(f[mode], row, other, role)

    def table(name, fields, counts):
        write_csv(
            folder / name,
            [
                {**dict(zip(fields, key, strict=True)), "count": count}
                for key, count in counts.items()
            ],
        )

    prefix = ("symbol", "side", "scenario")
    table(
        "feature_availability.csv",
        (*prefix, "mode", "axis", "value", "outcome"),
        availability,
    )
    table("p_s_overlap.csv", (*prefix, "month", "p_available", "s_available"), overlaps)
    group = (*prefix, "fold", "role", "mode", "method", "horizon", "target")
    table(
        "label_selection.csv",
        (*group, "axis", "value", "label_mode", "outcome"),
        quality,
    )
    write_csv(
        folder / "score_observation.csv",
        [
            {
                **dict(zip((*group, "score_band"), key, strict=True)),
                **cell.export(config),
            }
            for key, cell in scores.items()
        ],
    )


def config_intervals(entries):
    result = []
    for row in entries:
        left, right = timestamp(row["start"]), timestamp(row["end"])
        if left >= right or not str(row.get("source", "")).startswith("https://"):
            raise ValueError(
                "Verified closure requires interval and primary-source URL"
            )
        result.append((left, right))
    return tuple(sorted(result))


def schema_key():
    import hashlib

    return {
        name: hashlib.sha256(schema.serialize().to_pybytes()).hexdigest()
        for name, schema in (
            ("features", FEATURE_V2),
            ("labels", LABEL_V2),
            ("structure_candidates", TRACE_SCHEMA),
        )
    }


def run(args):
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    start, end = timestamp(args.start), timestamp(args.end)
    pieces = tuple(partitions(start, end, not args.combined))
    trace_structure = not getattr(args, "no_structure_trace", False)
    if args.trial:
        if end - start > 14 * 86400:
            raise ValueError("Trial interval must be at most 14 days")
    elif (
        (start, end) != (START, OOS)
        or args.combined
        or args.no_share
        or not trace_structure
    ):
        raise ValueError(
            "Full mode requires the registered interval and year partitions"
        )
    if (cfg["bootstrap_draws"], cfg["minimum_blocks"]) != (2000, 20):
        raise ValueError("Bootstrap specification changed")
    folder = args.output.resolve()
    allowed = Path("research/results").resolve()
    prefix = "ed-run-001-boundary-" if args.trial else "ed-run-001-full-run-"
    if folder.parent != allowed or not folder.name.startswith(prefix):
        raise ValueError(f"Use a {prefix}* output under research/results")
    folder.mkdir(exist_ok=True)
    settings = load_settings()
    if settings.rules.warmup != 400:
        raise ValueError("ED-RUN-001 requires exactly 400 warmup bars")
    global_key = {
        "window": [start, end],
        "split": not args.combined,
        "sharing": not args.no_share,
        "trace_structure": trace_structure,
        "code": {
            p.as_posix(): sha256(p)
            for p in [
                *sorted(Path(__file__).parent.glob("*.py")),
                *sorted(Path("src/entry_diagnostics_tool").glob("*.py")),
                Path("src/entry_diagnostics_tool/default.toml"),
            ]
        },
        "config": sha256(args.config),
        "schema": schema_key(),
        "policy": {
            "features": "direct-P/S",
            "labels": "shared-D2/D3",
            "long_gap_seconds": GAP,
        },
    }
    started = time.perf_counter()
    reports, pairs, prepared = [], [], {}
    for symbol in SYMBOLS:
        if args.symbol and args.symbol != symbol:
            continue
        info = cfg["market"][symbol]
        closures = config_intervals(info.get("verified_closures", []))
        source = Path(info["m1"])
        direct = Path(cfg["direct"])
        clock, digests = clean_native_manifest(direct, symbol)
        key = {
            **global_key,
            "symbol": symbol,
            "m1": sha256(source),
            "direct": digests,
            "direct_manifest": sha256(direct / "manifest.json"),
        }
        src_path = folder / symbol / "M1.parquet"
        prep_started = time.perf_counter()
        gaps, reused = prepare_m1(source, src_path, clock, end, key)
        prepared[symbol] = {
            "seconds": time.perf_counter() - prep_started,
            "cached": reused,
            "bytes": src_path.stat().st_size,
            "unknown_long_gaps": reset_times(gaps, closures),
        }
        for name, left, right in pieces:
            load_started = time.perf_counter()
            candles = native_slice(direct, symbol, left, right, settings.rules.warmup)
            loading = time.perf_counter() - load_started
            report, pair = run_partition(
                folder / symbol / name,
                src_path,
                candles,
                reset_times(gaps, closures),
                symbol,
                settings,
                info["tick_size"],
                left,
                right,
                end,
                closures,
                {**key, "partition": [left, right]},
                not args.no_share,
                trace_structure,
            )
            report["direct_read_seconds"] = loading
            reports.append(report)
            pairs.append(pair)
    stage = time.perf_counter()
    aggregate_results(pairs, folder, cfg, end)
    summary = {
        "start": args.start,
        "end": args.end,
        "prepared": prepared,
        "partitions": reports,
        "analysis_seconds": time.perf_counter() - stage,
        "wall_seconds": time.perf_counter() - started,
        "keys": global_key,
        "holdout_evaluated": False,
        "mode": "trial" if args.trial else "full",
    }
    save_json(folder / "run.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--trial", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--combined", action="store_true")
    parser.add_argument("--no-share", action="store_true")
    parser.add_argument(
        "--no-structure-trace", action="store_true", help="Trial benchmark only"
    )
    parser.add_argument("--symbol", choices=SYMBOLS)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
