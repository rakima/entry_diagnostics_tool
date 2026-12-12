"""Run the approved ED-RUN-002 workflow on the corrected research artifacts."""

import argparse
import csv
import ctypes
import json
import math
import os
import time
import tomllib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from research.ed_run_001.__main__ import mark, reusable, save_json, write_csv
from research.ed_run_001.analysis import FOLDS, year_start
from research.ed_run_001.data import OOS, sha256
from research.ed_run_001.detail_input import SYMBOLS, YEARS
from research.ed_run_001.detail_stats import Bootstrap

from .analysis import analyze, sensitivity
from .inputs import FEATURES, project, qualified
from .strategy import stages
from .timeline import Episodes, waves

SIDES = ("BUY", "SELL")
CONFIG = Path("research/config/ed-run-002.toml")
TIMES = ("trend_start", "pullback_start", "first_reversal", "first_b3", "latest_b3")
SCHEMA = pa.schema(
    [
        ("symbol", pa.string()),
        ("decision_time", pa.int64()),
        ("direction", pa.string()),
        ("population", pa.string()),
        ("trend_episode_id", pa.int64()),
        ("pullback_episode_id", pa.int64()),
        ("state", pa.string()),
        ("reason", pa.string()),
        ("swing_updated", pa.bool_()),
        ("gap", pa.bool_()),
        ("start_unknown", pa.bool_()),
        ("b3_event", pa.string()),
        ("b3_current", pa.int8()),
        ("b3_age", pa.string()),
        *(
            (f"{name}_{unit}", pa.int64())
            for name in TIMES
            for unit in ("time", "seconds", "bars")
        ),
        *(
            (f"{pivot}_{field}", typ)
            for pivot in ("base", "tip")
            for field, typ in (
                ("open", pa.int64()),
                ("confirmed", pa.int64()),
                ("price", pa.float64()),
            )
        ),
    ],
    metadata={b"schema_version": b"1"},
)


def peak_bytes():
    if os.name == "nt":

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("faults", ctypes.c_ulong),
                ("peak", ctypes.c_size_t),
                ("rest", ctypes.c_size_t * 7),
            ]

        info = Counters()
        info.cb = ctypes.sizeof(info)
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(-1), ctypes.byref(info), info.cb
        )
        return info.peak if ok else None
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def atomic_npz(path, data):
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as handle:
        np.savez(handle, **data)
    temporary.replace(path)


def sidecar(path, x, symbol, wave_maps, states):
    temp = path.with_suffix(".partial")
    with pq.ParquetWriter(temp, SCHEMA, compression="zstd") as writer:
        for side, direction in enumerate(SIDES):
            wave_map = wave_maps[side]
            for pop, population in enumerate(("P", "S")):
                state = states[side, pop]
                mask = (x["side"] == side) & (x["pop"] == pop) & (x["cost"] == 2)
                f = {name: x[name][mask] for name in FEATURES}
                at = x["at"][mask]
                s = stages(f, side)
                chunk = []
                for timestamp, b1, retreat, reversal, b3 in zip(
                    at, s["B1"], f["F06"], f["F08"], s["B3"], strict=True
                ):
                    timestamp = int(timestamp)
                    if timestamp not in wave_map:
                        # No newly closed direct M5 at this candidate.
                        wave, broken = None, False
                        b1 = -1
                    else:
                        wave, broken = wave_map[timestamp]
                    row = state.step(timestamp, b1, retreat, reversal, b3, wave, broken)
                    row.update(
                        symbol=symbol,
                        decision_time=timestamp,
                        direction=direction,
                        population=population,
                    )
                    if row.keys() != set(SCHEMA.names):
                        raise ValueError("Timeline schema contract violated")
                    chunk.append(row)
                    if len(chunk) == 8192:
                        writer.write_table(pa.Table.from_pylist(chunk, schema=SCHEMA))
                        chunk.clear()
                if chunk:
                    writer.write_table(pa.Table.from_pylist(chunk, schema=SCHEMA))
    temp.replace(path)


def timeline_columns(path, direction, at):
    columns = [
        "direction",
        "population",
        "decision_time",
        "state",
        "reason",
        "b3_event",
        "b3_age",
        "trend_start_bars",
        "pullback_start_bars",
        "pullback_episode_id",
        "b3_current",
    ]
    table = pq.read_table(
        path,
        columns=columns,
        filters=[("direction", "=", direction), ("population", "=", "P")],
    )
    if not np.array_equal(table["decision_time"].to_numpy(), at):
        raise ValueError("Timeline candidate keys differ")
    return {
        name: (
            np.array([value or "" for value in table[name].to_pylist()])
            if pa.types.is_string(table[name].type)
            else np.nan_to_num(table[name].to_numpy(), nan=-1)
        )
        for name in columns[3:]
    }


def take(x, mask):
    is_main = (x["cost"] == 2) & (x["pop"] == 0)
    return {
        name: arr[mask[is_main]] if name == "forward" else arr[mask]
        for name, arr in x.items()
    }


def learn(path, side, fold):
    pieces = []
    with np.load(path) as f:
        mask = (
            (f["side"] == side)
            & (f["cost"] == 2)
            & (f["pop"] == 0)
            & (f["at"] >= fold.start)
            & (f["at"] + 3600 <= fold.split)
        )
        pieces.append({name: f[name][mask] for name in (*FEATURES, "side")})
    return pieces[0]


def baseline(path):
    with path.open(encoding="utf-8", newline="") as file:
        result = {}
        for row in csv.DictReader(file):
            if row["score_band"] != "all":
                continue
            key = row["symbol"], row["fold"], row["side"]
            totals = np.array(json.loads(row["totals"]))
            result[key] = result.get(key, 0) + totals
        return result


def record(output, name, info, seconds):
    info.update(seconds=seconds, peak_process_bytes=peak_bytes())
    save_json(output / f"{name}.json", info)
    print(name, json.dumps(info, default=str), flush=True)


def run(config_path):
    start = time.perf_counter()
    with config_path.open("rb") as file:
        config = tomllib.load(file)
    if config["bootstrap"] != {"draws": 2000, "minimum_weeks": 20, "seed": 104729}:
        raise ValueError("Bootstrap does not match preregistration")
    out = Path(config["output"])
    a, b, direct = (Path(config[k]) for k in ("source_a", "source_b", "direct"))
    if any(out.resolve().is_relative_to(path.resolve()) for path in (a, b, direct)):
        raise ValueError("Output must be separate from input")
    verified = qualified(config)
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "input_verification.json", verified)
    key = {
        "config": sha256(config_path),
        "inputs": verified,
        "schema": str(SCHEMA),
        "code": {
            p.as_posix(): sha256(p)
            for parent in (Path(__file__).parent, Path("research/ed_run_001"))
            for p in sorted(parent.glob("*.py"))
        },
    }
    bootstrap = Bootstrap(config["bootstrap"])
    reference = baseline(b / "weekly_principal.csv")
    tables = {}
    for symbol in SYMBOLS:
        wave_map = {}
        data = pq.read_table(
            direct / f"{symbol}-M5.parquet",
            columns=["open_time", "close_time", "high", "low", "close"],
        )
        for side, direction in enumerate(SIDES):
            wave_map[side] = {
                at: (wave, broken)
                for at, wave, broken in waves(
                    *(col.to_numpy() for col in data.columns), direction
                )
                if year_start(2021) <= at < OOS
            }
        state = {(s, p): Episodes() for s in (0, 1) for p in (0, 1)}
        previous_state = None
        for year in YEARS:
            tick = time.perf_counter()
            unit = out / symbol / str(year)
            unit.mkdir(parents=True, exist_ok=True)
            projection, episodes, checkpoint = (
                unit / n for n in ("projection.npz", "episodes.parquet", "state.json")
            )
            marker = unit / "complete.json"
            keys = {
                "run": key,
                "symbol": symbol,
                "year": year,
                "previous_state": previous_state,
            }
            if reusable(marker, keys, (projection, episodes, checkpoint)):
                from .timeline import Swing

                for slot, fields in zip(
                    state, json.loads(checkpoint.read_text()), strict=True
                ):
                    if fields["wave"] is not None:
                        fields["wave"] = tuple(Swing(**p) for p in fields["wave"])
                    state[slot] = Episodes(**fields)
                with np.load(projection) as file:
                    x = dict(file)
                reused = True
            else:
                from dataclasses import asdict

                x = project(
                    a, b, symbol, year, verified["partitions"][f"{symbol}/{year}"]
                )
                atomic_npz(projection, x)
                sidecar(episodes, x, symbol, wave_map, state)
                save_json(checkpoint, [asdict(value) for value in state.values()])
                mark(marker, keys, (projection, episodes, checkpoint))
                reused = False
            previous_state = sha256(checkpoint)
            record(
                unit,
                "performance",
                {
                    "rows": len(x["at"]),
                    "cache_reused": reused,
                    "episode_rows": pq.ParquetFile(episodes).metadata.num_rows,
                    "bytes": projection.stat().st_size + episodes.stat().st_size,
                },
                time.perf_counter() - tick,
            )
            if year >= 2023:
                fold = FOLDS[year - 2023]
                for side, direction in enumerate(SIDES):
                    tick = time.perf_counter()
                    summary = unit / f"{direction}.json"
                    summary_marker = unit / f"{direction}-complete.json"
                    summary_key = {**keys, "direction": direction}
                    if reusable(summary_marker, summary_key, (summary,)):
                        results = json.loads(summary.read_text(encoding="utf-8"))
                    else:
                        main = take(
                            x, (x["side"] == side) & (x["cost"] == 2) & (x["pop"] == 0)
                        )
                        training = [
                            learn(out / symbol / str(y) / "projection.npz", side, fold)
                            for y in (year - 2, year - 1)
                        ]
                        training = {
                            name: np.concatenate([part[name] for part in training])
                            for name in training[0]
                        }
                        timeline = timeline_columns(episodes, direction, main["at"])
                        results = analyze(main, training, timeline, fold, bootstrap)
                        row = results["strategy_stages"][0]
                        actual = [
                            row[k] for k in ("candidates", "observed", "sum_r", "wins")
                        ]
                        expected = reference[symbol, fold.name, direction]
                        if not np.allclose(actual, expected[:4], atol=1e-9, rtol=1e-10):
                            raise ValueError(
                                f"B0 principal reconciliation: {symbol}/{year}/{direction} "
                                f"{actual} != {expected[:4]}"
                            )
                        results["b0_reconciliation"] = [
                            {
                                "candidates": actual[0],
                                "observed": actual[1],
                                "sum_r": actual[2],
                                "wins": actual[3],
                                "status": "matched_corrected_B",
                            }
                        ]
                        results["sensitivity"] = [
                            {"population": p, "scenario": f"C{c}", **row}
                            for pop, p in enumerate(("P", "S"))
                            for c in range(5)
                            for row in sensitivity(
                                take(
                                    x,
                                    (x["side"] == side)
                                    & (x["cost"] == c)
                                    & (x["pop"] == pop),
                                ),
                                fold,
                            )
                        ]
                        save_json(summary, results)
                        mark(summary_marker, summary_key, (summary,))
                    for name, rows in results.items():
                        tables.setdefault(name, []).extend(
                            {
                                "symbol": symbol,
                                "direction": direction,
                                "fold": fold.name,
                                "year": year,
                                **r,
                            }
                            for r in rows
                        )
                    record(
                        unit,
                        f"{direction}-performance",
                        {"output_bytes": summary.stat().st_size},
                        time.perf_counter() - tick,
                    )
    for name, rows in tables.items():
        write_csv(
            out / f"{name}.csv",
            [
                {
                    k: None if isinstance(v, float) and not math.isfinite(v) else v
                    for k, v in row.items()
                }
                for row in rows
            ],
        )
    save_json(
        out / "manifest.json",
        {
            "run_key": key,
            "holdout_evaluated": False,
            "analysis_units": 12,
            "outputs": {p.name: sha256(p) for p in out.glob("*.csv")},
        },
    )
    record(
        out, "run_performance", {"csv_tables": len(tables)}, time.perf_counter() - start
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    run(parser.parse_args().config)


if __name__ == "__main__":
    main()
