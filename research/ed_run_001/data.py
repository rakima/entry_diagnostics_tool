import csv
import hashlib
import math
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from itertools import groupby, pairwise
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

MINUTE = 60
PERIODS = {"M5": 300, "M15": 900, "H1": 3600}
OHLC = ("open", "high", "low", "close")
AUDIT_COLUMNS = {"timestamp", *OHLC, "tick_volume", "volume"}
OOS = int(datetime(2026, 1, 1, tzinfo=UTC).timestamp())


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class Minute:
    time: int
    open: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class Candle:
    bar_open_time: int
    bar_close_time: int
    open: float
    high: float
    low: float
    close: float
    expected_m1_count: int
    actual_m1_count: int
    coverage_ratio: float
    max_internal_gap: int
    is_complete: bool


def inspect_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not AUDIT_COLUMNS.issubset(reader.fieldnames or ()):
            raise ValueError(f"Required columns missing in {path.name}")
        for row in reader:
            missing = sum(
                not row[name] or not row[name].strip() for name in AUDIT_COLUMNS
            )
            try:
                stamp = datetime.fromisoformat(row["timestamp"])
                if stamp.tzinfo is not None or stamp.second or stamp.microsecond:
                    raise ValueError("Expected a naive minute timestamp")
                epoch = int(stamp.replace(tzinfo=UTC).timestamp())
                prices = tuple(float(row[name]) for name in OHLC)
            except (TypeError, ValueError, OverflowError):
                yield None, missing, "invalid_timestamp_or_price"
                continue
            minute = Minute(epoch, *prices)
            error = None
            if not all(math.isfinite(p) and p > 0 for p in prices) or not (
                minute.low
                <= min(minute.open, minute.close)
                <= max(minute.open, minute.close)
                <= minute.high
            ):
                error = "invalid_ohlc"
            yield minute, missing, error


def audit(path, long_gap_minutes, *, on_gap=None):
    counts = Counter()
    covered = {frame: Counter() for frame in PERIODS}
    previous = None
    seen = set()
    first = last = None
    largest = 0
    for minute, missing, error in inspect_csv(path):
        counts["rows"] += 1
        counts["missing_cells"] += missing
        if error:
            counts[error] += 1
        if minute is None:
            continue
        t = minute.time
        first = t if first is None else min(first, t)
        last = t if last is None else max(last, t)
        if previous is not None:
            delta = t - previous
            counts["out_of_order"] += delta < 0
            counts["gap_over_1m"] += delta > MINUTE
            counts["long_gap"] += delta >= long_gap_minutes * MINUTE
            largest = max(largest, delta)
            if on_gap is not None and delta > MINUTE:
                on_gap(previous, t, delta // MINUTE)
        previous = t
        if t in seen:
            counts["duplicates"] += 1
        else:
            seen.add(t)
            for frame, size in PERIODS.items():
                covered[frame][t // size] += 1
    result = {
        field: counts[field]
        for field in (
            "rows",
            "missing_cells",
            "invalid_timestamp_or_price",
            "invalid_ohlc",
            "out_of_order",
            "duplicates",
            "gap_over_1m",
            "long_gap",
        )
    }
    return {
        **result,
        "first_source_time": datetime.fromtimestamp(first, UTC)
        .replace(tzinfo=None)
        .isoformat()
        if first is not None
        else None,
        "last_source_time": datetime.fromtimestamp(last, UTC)
        .replace(tzinfo=None)
        .isoformat()
        if last is not None
        else None,
        "max_gap_minutes": largest // MINUTE,
    }, [
        {
            "frame": frame,
            "bars": len(bins),
            "complete": sum(n == PERIODS[frame] // MINUTE for n in bins.values()),
            "complete_rate": sum(n == PERIODS[frame] // MINUTE for n in bins.values())
            / len(bins)
            if bins
            else None,
        }
        for frame, bins in covered.items()
    ]


def normalize(minute, mode, periods):
    if mode == "utc":
        return minute
    if mode != "server_intervals" or not periods:
        raise ValueError(
            "Timestamp basis must be explicitly selected before processing"
        )
    matches = [
        adjusted
        for start, end, offset in periods
        if start <= (adjusted := minute.time - offset) < end
    ]
    if len(matches) != 1:
        raise ValueError("Source timestamp has missing or ambiguous UTC mapping")
    return Minute(matches[0], minute.open, minute.high, minute.low, minute.close)


def classify_gap(before, after, mode, periods, closures, long_minutes):
    """Classify only fully covered gaps using explicitly verified UTC closures."""
    if after - before >= long_minutes * MINUTE:
        return "long_blank"
    if closures and mode in {"utc", "server_intervals"}:
        try:
            first = normalize(Minute(before, 1, 1, 1, 1), mode, periods).time + MINUTE
            last = normalize(Minute(after, 1, 1, 1, 1), mode, periods).time
        except ValueError:
            pass
        else:
            for start, end, kind in closures:
                if start <= first < last <= end:
                    return kind
    return "short_unclassified" if after - before <= 5 * MINUTE else "unclassified"


def read_minutes(path, mode, periods, end):
    previous = None
    for raw, _, error in inspect_csv(path):
        if error:
            raise ValueError(f"{path.name}: {error}")
        minute = normalize(raw, mode, periods)
        if minute.time >= end:
            break
        if previous is not None and minute.time <= previous:
            raise ValueError(
                f"{path.name}: duplicate or out-of-order normalized timestamp"
            )
        previous = minute.time
        yield minute


def aggregate(minutes, seconds):
    for start, grouped in groupby(
        minutes, key=lambda row: row.time // seconds * seconds
    ):
        rows = tuple(grouped)
        expected = seconds // MINUTE
        actual = len(rows)
        yield Candle(
            start,
            start + seconds,
            rows[0].open,
            max(row.high for row in rows),
            min(row.low for row in rows),
            rows[-1].close,
            expected,
            actual,
            actual / expected,
            max(
                ((b.time - a.time) // MINUTE - 1 for a, b in pairwise(rows)), default=0
            ),
            actual == expected,
        )


class RowWriter:
    """Bound output memory and publish a complete Parquet file by replacement."""

    def __init__(self, path: Path, schema: pa.Schema, chunk=8192):
        self.path = path
        self.partial = path.with_suffix(".partial")
        self.schema = schema
        self.chunk = chunk
        self.rows = []
        self.count = 0

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.writer = pq.ParquetWriter(self.partial, self.schema, compression="zstd")
        return self

    def append(self, row):
        self.rows.append(row)
        self.count += 1
        if len(self.rows) >= self.chunk:
            self.flush()

    def flush(self):
        if self.rows:
            self.writer.write_table(pa.Table.from_pylist(self.rows, schema=self.schema))
            self.rows.clear()

    def __exit__(self, exc_type, _exc, _trace):
        try:
            if exc_type is None:
                self.flush()
        finally:
            self.writer.close()
        if exc_type is None:
            self.partial.replace(self.path)
        else:
            self.partial.unlink(missing_ok=True)


def write_minutes(path, minutes):
    schema = pa.schema([("time", pa.int64()), *((name, pa.float64()) for name in OHLC)])
    with RowWriter(path, schema) as writer:
        for minute in minutes:
            writer.append(asdict(minute))
    return writer.count
