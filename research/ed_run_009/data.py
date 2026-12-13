"""Official-tick input, normalization, and bar output."""

import json
import time
from collections import Counter
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from entry_diagnostics_tool.mt5_source import ClockPeriod, normalize
from research.ed_run_001.data import sha256
from research.ed_run_001.labels import tick_coordinate

RESULTS = Path("research/results")
ROOT = Path("research/data/processed/ed-run-009-oanda-ticks")
RAW = Path("research/data/raw/oanda_ticks/US100")
PRIOR = RESULTS / "ed-run-008-b"
MONTHS = {
    "2023-01": "jan_lower",
    "2023-11": "nov_high",
    "2023-12": "dec_fixed",
    "2024-11": "control",
}
SEGMENTS = (("2023-01",), ("2023-11", "2023-12"), ("2024-11",))
HEADER = ("<DATE>", "<TIME>", "<BID>", "<ASK>", "<LAST>", "<VOLUME>")
OOS_MS = 1767225600000


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    with path.open("x", encoding="utf-8") as out:
        json.dump(data, out, indent=2, ensure_ascii=False, allow_nan=False)


def verify_inputs():
    archive = PRIOR / "ED-RUN-008-B-review.zip"
    digest = sha256(archive)
    if digest != "aae9c0f0b0d4b11ff6760e733222b535fb2e1e80178d230638c82b7d0e9dac2f":
        raise ValueError("ED008-B review hash differs")
    with ZipFile(archive) as z:
        if z.testzip() or json.loads(z.read("input_manifest.json")) != read(
            PRIOR / "input_manifest.json"
        ):
            raise ValueError("ED008-B archive differs")
    inputs = read(PRIOR / "input_manifest.json")
    if sum(v["counts"]["rows"] for v in inputs.values()) != 11544239:
        raise ValueError("Unexpected registered row count")
    return {m: inputs[name] for m, name in MONTHS.items()}


def periods():
    p = Path("research/data/processed/ed-run-001-full-direct/manifest.json")
    return tuple(
        ClockPeriod(datetime.fromisoformat(a), datetime.fromisoformat(b), c)
        for a, b, c in read(p)["clock_periods"]
    )


def month_bounds(month):
    if month not in MONTHS:
        raise ValueError("Month is outside the registered inputs")
    year, number = map(int, month.split("-"))
    from datetime import timedelta

    start = datetime(year, number, 1, tzinfo=UTC)
    end = datetime(year + (number == 12), number % 12 + 1, 1, tzinfo=UTC)
    shift = timedelta(hours=9)
    return tuple(int((d - shift).timestamp()) * 1000 for d in (start, end))


def archive_rows(z, member, clock, bounds):
    @lru_cache(maxsize=1024)
    def hour(raw):
        wall = datetime.fromisoformat(raw.replace(".", "-").replace("\t", "T") + ":00")
        return (
            int(normalize(wall.replace(tzinfo=UTC).timestamp(), clock).timestamp())
            * 1000
        )

    @lru_cache(maxsize=65536)
    def price(raw):
        return tick_coordinate(float(raw), 0.1)

    with z.open(member) as stream:
        if tuple(stream.readline().decode("utf-8-sig").rstrip().split("\t")) != HEADER:
            raise ValueError("Unexpected official tick schema")
        for line in stream:
            day, stamp, b, a, last, volume = (
                line.decode("ascii").rstrip("\r\n").split("\t")
            )
            if len(stamp) != 12 or last or volume:
                raise ValueError("Unexpected tick precision or nonempty Last/Volume")
            at = hour(day + "\t" + stamp[:2] + ":00")
            at += (60 * int(stamp[3:5]) + int(stamp[6:8])) * 1000 + int(stamp[9:])
            bid, ask = price(b), price(a)
            if not bounds[0] <= at < min(OOS_MS, bounds[1]) or bid <= 0 or ask < bid:
                raise ValueError(f"Invalid tick price, month, or holdout time: {at}")
            yield at, bid, ask


def normalize_month(month, record, clock, directory, *, bounds=None):
    started = time.perf_counter()
    path = RAW / record["file"]
    if sha256(path) != record["sha256"] or path.stat().st_size != record["bytes"]:
        raise ValueError("Official ZIP hash or size mismatch")
    bounds = month_bounds(month) if bounds is None else bounds
    total = 0
    n = record["counts"]["rows"]
    arr = np.empty((n, 3), dtype=np.int64)
    audit_seconds = time.perf_counter()
    with ZipFile(path) as z:
        if z.testzip() or z.namelist() != [record["member"]]:
            raise ValueError("Official ZIP CRC or member mismatch")
        crc_seconds = time.perf_counter()
        for i, row in enumerate(archive_rows(z, record["member"], clock, bounds)):
            arr[i] = row
            total += 1
    if total != n or np.any(np.diff(arr[:, 0]) < 0):
        raise ValueError("Row count or original time order differs")
    t, b, a = arr.T
    dt = np.empty(n, dtype=np.int64)
    dt[0], dt[1:] = -1, np.diff(t)
    origin = np.arange(n, dtype=np.int32)
    slot = origin - np.maximum.accumulate(np.where(dt != 0, origin, 0))
    changes = np.r_[4, (np.diff(b) != 0).astype(np.int8) + 2 * (np.diff(a) != 0)]
    exact = np.r_[False, (dt[1:] == 0) & (changes[1:] == 0)]
    parsed = time.perf_counter()
    out = directory / f"{month}-ticks.parquet"
    pq.write_table(
        pa.table(
            {
                "utc_ms": t,
                "source_row": origin + 2,
                "same_time_order": slot,
                "bid_tick": b.astype(np.int32),
                "ask_tick": a.astype(np.int32),
                "spread_tick": (a - b).astype(np.int32),
                "previous_delta_ms": dt,
                "change_kind": changes.astype(np.int8),
                "exact_adjacent_repeat": exact,
                "quality_flags": (dt == 0).astype(np.uint8)
                + 2 * exact.astype(np.uint8),
            }
        ).replace_schema_metadata(
            {
                "source_file": record["file"],
                "member": record["member"],
                "source_sha256": record["sha256"],
                "series": "OANDA_OFFICIAL_US100",
                "clock": "ED001 ClockPeriod; UTC milliseconds",
                "tick_size": "0.1",
            }
        ),
        out,
        compression="zstd",
    )
    written = time.perf_counter()
    bars = {}
    for width in (60, 300):
        bar, gaps = make_bars(t, b, width)
        target = directory / f"{month}-M{width // 60}.parquet"
        pq.write_table(pa.table(bar), target, compression="zstd")
        bars[str(width)] = {
            "rows": len(bar["open_time"]),
            "sha256": sha256(target),
            **gaps,
        }
    h, hc = np.unique(t // 3600000 * 3600, return_counts=True)
    sp, sc = np.unique(a - b, return_counts=True)
    bins = [
        0,
        1,
        10,
        100,
        1000,
        15000,
        60000,
        300000,
        3600000,
        86400000,
        np.iinfo(np.int64).max,
    ]
    return {
        "input": record,
        "rows": n,
        "first_utc_ms": int(t[0]),
        "last_utc_ms": int(t[-1]),
        "source_sha256": record["sha256"],
        "output_sha256": sha256(out),
        "bytes": out.stat().st_size,
        "utc_hour_counts": dict(zip(map(str, h), map(int, hc))),
        "quote_changes": dict(Counter(map(int, changes))),
        "interval_counts": {
            str(k): int(v) for k, v in zip(bins, np.histogram(dt[1:], bins)[0])
        },
        "spread_ticks": dict(zip(map(str, sp), map(int, sc))),
        "same_time_additional": int((dt == 0).sum()),
        "adjacent_exact_repeat": int(exact.sum()),
        "bars": bars,
        "first_jst_month_utc_ms": bounds[0],
        "next_jst_month_utc_ms": bounds[1],
        "input_sha_seconds": audit_seconds - started,
        "crc_seconds": crc_seconds - audit_seconds,
        "normalize_seconds": parsed - crc_seconds,
        "write_ticks_seconds": written - parsed,
        "bars_and_audit_seconds": time.perf_counter() - written,
    }


def make_bars(t, bid, width):
    key = t // (width * 1000) * width
    i = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
    e = np.r_[i[1:], len(t)]
    delta = np.r_[0, np.diff(t)]
    incoming = delta[i].copy()
    delta[i] = 0
    maximum = np.maximum.reduceat(delta, i)
    first, last = t[i], t[e - 1]
    incoming[0] = -1
    outgoing = np.r_[incoming[1:], -1]
    return {
        "open_time": key[i],
        "close_time": key[i] + width,
        "open": bid[i].astype(np.int32),
        "high": np.maximum.reduceat(bid, i).astype(np.int32),
        "low": np.minimum.reduceat(bid, i).astype(np.int32),
        "close": bid[e - 1].astype(np.int32),
        "first_utc_ms": first,
        "last_utc_ms": last,
        "size": (e - i).astype(np.int32),
        "max_internal_gap_ms": maximum,
        "gap_to_previous_tick_ms": incoming,
        "gap_to_next_tick_ms": outgoing,
        "offset_from_start_ms": first - key[i] * 1000,
        "offset_to_end_ms": (key[i] + width) * 1000 - last,
        "quality_flags": (
            (maximum > 60000).astype(np.uint8)
            + 2 * ((first - key[i] * 1000) > 60000).astype(np.uint8)
            + 4 * (((key[i] + width) * 1000 - last) > 60000).astype(np.uint8)
        ),
    }, {"empty_between_first_last": int((key[i][-1] - key[i][0]) // width + 1 - len(i))}


def segment(months, directory):
    if tuple(months) not in SEGMENTS:
        raise ValueError("Unregistered or non-adjacent source segment")
    blocks = []
    for month in months:
        p = directory / month / f"{month}-ticks.parquet"
        t = pq.read_table(p, columns=["utc_ms", "bid_tick", "ask_tick"])
        if t.schema.metadata[b"series"] != b"OANDA_OFFICIAL_US100":
            raise ValueError("Price-series mismatch")
        blocks.append(
            tuple(t[k].to_numpy() for k in ("utc_ms", "bid_tick", "ask_tick"))
        )
    t, b, a = (np.concatenate(s) for s in zip(*blocks))
    if np.any(np.diff(t) < 0) or t[-1] >= OOS_MS:
        raise ValueError("Out-of-order monthly boundary or 2026 input")
    return t, b, a
