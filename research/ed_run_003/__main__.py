"""Run the preregistered ED-RUN-003 analysis."""

import argparse
import csv
import json
import math
import time
import tomllib
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from research.ed_run_001.__main__ import mark, reusable, save_json, write_csv
from research.ed_run_001.analysis import FOLDS, score_bucket, year_start
from research.ed_run_001.data import OOS, sha256
from research.ed_run_001.detail_input import (
    KEYS,
    SYMBOLS,
    YEARS,
    code,
    ints,
    keys,
    read_json,
)
from research.ed_run_001.detail_stats import IDX, Bootstrap, Population, divide, edges
from research.ed_run_002.__main__ import baseline, record, take
from research.ed_run_002.inputs import qualified
from research.ed_run_002.strategy import PASS, UNKNOWN

from .analysis import FAMILIES, summarize
from .strategy import geometry, lag, strategy
from .timeline import Tracker

CONFIG = Path("research/config/ed-run-003.toml")
LAGS = ("F01", "F02", "F03", "F04", "F15", "F19", "atr")
SIDES = ("BUY", "SELL")
STRINGS = ("k_event", "r_event", "k_reason", "r_reason")
INTS = (
    "k_start",
    "r_start",
    "r_setup_time",
    "k2_current",
    "r1_current",
    "r2_current",
    "k_age",
    "r_age",
    "k_seconds",
    "r_seconds",
    "k_level",
    "r_extreme",
    "structure_transfer",
    "shock_age",
)
SCHEMA = pa.schema(
    [
        ("decision_time", pa.int64()),
        ("direction", pa.string()),
        ("population", pa.string()),
        *((n, pa.string()) for n in STRINGS),
        *((n, pa.int64()) for n in INTS),
        ("gap", pa.bool_()),
        ("start_unknown", pa.bool_()),
        *(
            (n, pa.float64())
            for n in (
                "level",
                "swing",
                "swing_confirmed",
                "distance",
                "body",
                "wick",
                "prior_distance",
            )
        ),
    ],
    metadata={b"schema_version": b"1"},
)


def input_check(cfg, base):
    attested = qualified(base)
    root = Path(base["output"])
    archive = root / "ED-RUN-002-review.zip"
    if sha256(archive) != cfg["ed002_zip_sha256"]:
        raise ValueError("Incorrect ED-RUN-002 archive")
    with ZipFile(archive) as z:
        if z.testzip():
            raise ValueError("ED-RUN-002 archive CRC")
        reference = json.loads(z.read(f"{root.as_posix()}/manifest.json"))
    if reference != read_json(root / "manifest.json") or reference["holdout_evaluated"]:
        raise ValueError("Incorrect ED-RUN-002 manifest")
    if attested != read_json(root / "input_verification.json"):
        raise ValueError("ED-RUN-002 attests to different source")
    for name, digest in reference["outputs"].items():
        if sha256(root / name) != digest:
            raise ValueError(f"Incorrect ED-RUN-002 output: {name}")
    for symbol in SYMBOLS:
        previous = None
        for year in YEARS:
            unit = root / symbol / str(year)
            files = [
                unit / n for n in ("projection.npz", "episodes.parquet", "state.json")
            ]
            contract = {
                "run": reference["run_key"],
                "symbol": symbol,
                "year": year,
                "previous_state": previous,
            }
            if not reusable(unit / "complete.json", contract, files):
                raise ValueError(f"ED-RUN-002 partition differs: {symbol}/{year}")
            previous = sha256(files[-1])
    return {
        **attested,
        "ed002_sha256": cfg["ed002_zip_sha256"],
        "ed002_manifest": sha256(root / "manifest.json"),
    }


def align(at, direct_at, direct):
    indices = np.searchsorted(direct_at, at)
    present = (indices < len(direct_at)) & (
        direct_at[np.minimum(indices, len(direct_at) - 1)] == at
    )
    return {
        n: np.where(present, v[np.minimum(indices, len(v) - 1)], np.nan)
        for n, v in direct.items()
    }


def prior_features(x, carry):
    answer = {name: lag(x["at"], x[name]) for name in LAGS}
    if carry and x["at"][0] == carry["at"] + 300:
        for name in LAGS:
            answer[name][0] = carry[name]
    return answer


def episodes(x, g, mask, state, carry, shock_time):
    previous = lag(x["at"], g["adverse"])
    if carry and x["at"][0] == carry["at"] + 300:
        previous[0] = carry["adverse"]
    rows = []
    for i, at in enumerate(x["at"]):
        at = int(at)
        if state.previous is not None and at - state.previous != 300:
            shock_time = None
        if x["F16"][i] >= 2.5:
            shock_time = at
        row = state.step(
            at,
            mask["K2"][i],
            g["level"][i],
            g["close"][i],
            mask["R1"][i],
            mask["R2"][i],
            int(x["F08"][i]) if np.isfinite(x["F08"][i]) else UNKNOWN,
            x["F19"][i],
            g["adverse"][i],
            previous[i],
            g["structure"][i],
        )
        row["shock_age"] = (at - shock_time) // 300 if shock_time is not None else None
        rows.append(row)
    return rows, shock_time


def source_projection(root, a, symbol, year):
    with np.load(root / symbol / str(year) / "projection.npz") as file:
        x = dict(file)
    k = code([x[n] for n in ("at", "side", "cost", "pop")])
    if np.any(
        (x["at"] < year_start(year)) | (x["at"] >= min(OOS, year_start(year + 1)))
    ) or len(np.unique(k)) != len(k):
        raise ValueError("Invalid projection candidate keys")
    path = a / symbol / str(year) / "features.parquet"
    raw = pq.read_table(path, columns=[*KEYS, "F14"])
    if not np.array_equal(k, code(keys(raw))):
        raise ValueError("RSI feature keys differ")
    x["F14"] = ints(raw["F14"])
    return x


def training_edges(root, symbol, side, fold, year):
    arrays = []
    for y in (year - 2, year - 1):
        with np.load(root / symbol / str(y) / "projection.npz") as x:
            at = x["at"]
            chosen = (
                (x["side"] == side)
                & (x["cost"] == 2)
                & (x["pop"] == 0)
                & (at >= fold.start)
                & (at + 3600 <= fold.split)
            )
            arrays.append(x["F02"][chosen])
    return edges(np.concatenate(arrays), (1 / 3, 2 / 3))


def sensitivity(x, masks, fold, cost, population):
    valid = x["at"] + 3600 <= fold.end
    for condition in FAMILIES:
        chosen = valid & (masks[condition] == PASS)
        levels = chosen & np.isfinite(x["sl"]) & np.isfinite(x["tp"])
        assessed = levels & x["open_geometry_checked"]
        for i, method in enumerate(("fixed", "structure")):
            for policy in ("d2_valid", "d3_valid"):
                p = Population(x["at"], x["trade"][:, i], policy)
                yield {
                    "condition": condition,
                    "method": method,
                    "policy": policy,
                    "cost": f"C{cost}",
                    "population": population,
                    "levels": int(levels.sum()),
                    "level_rate": divide(levels.sum(), chosen.sum()),
                    "geometry_unknown_rate": divide(
                        (levels & ~assessed).sum(), levels.sum()
                    ),
                    "open_invalid_rate": divide(
                        (assessed & x["invalid_at_open"]).sum(), assessed.sum()
                    ),
                    **p.summary(chosen),
                }


def paired_cost(
    primary, primary_masks, other, other_masks, fold, bootstrap, cost, population
):
    eligible = primary["at"] + 3600 <= fold.end
    for name in ("K2", "K3", "R2", "R3"):
        shared = eligible & (primary_masks[name] == PASS) & (other_masks[name] == PASS)
        for slot, method in enumerate(("fixed", "structure")):
            first = primary["trade"][:, slot]
            second = other["trade"][:, slot]
            observed = (
                shared
                & (first[:, IDX["d3_valid"]] == 1)
                & (second[:, IDX["d3_valid"]] == 1)
            )
            left = Population(primary["at"], second)
            right = Population(primary["at"], first)
            yield {
                "condition": name,
                "cost": f"C{cost}",
                "population": population,
                "method": method,
                "shared_candidates": int(shared.sum()),
                "shared_observed": int(observed.sum()),
                **bootstrap.contrast(
                    left.week_totals(observed), right.week_totals(observed)
                ),
            }


def clean(value):
    if isinstance(value, (float, np.floating)) and not math.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def run(config_path):
    start = time.perf_counter()
    cfg = tomllib.loads(config_path.read_text(encoding="utf-8"))
    base_path = Path(cfg["base_config"])
    base = tomllib.loads(base_path.read_text(encoding="utf-8"))
    if base["bootstrap"] != {"draws": 2000, "minimum_weeks": 20, "seed": 104729}:
        raise ValueError("Unexpected bootstrap specification")
    out, root, a, b, direct = (
        Path(v)
        for v in (
            cfg["output"],
            base["output"],
            base["source_a"],
            base["source_b"],
            base["direct"],
        )
    )
    if any(out.resolve().is_relative_to(p.resolve()) for p in (root, a, b, direct)):
        raise ValueError("Output overlaps inputs")
    attested = input_check(cfg, base)
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "input_verification.json", attested)
    key = {
        "config": sha256(config_path),
        "base_config": sha256(base_path),
        "inputs": attested,
        "schema": str(SCHEMA),
        "spec": sha256(Path("docs/research/ed-run-003.md")),
        "code": {
            p.as_posix(): sha256(p)
            for directory in (
                Path("research/ed_run_003"),
                Path("research/ed_run_002"),
                Path("research/ed_run_001"),
            )
            for p in sorted(directory.glob("*.py"))
        },
    }
    bs = Bootstrap(base["bootstrap"])
    reference = baseline(b / "weekly_principal.csv")
    with (root / "b0_reconciliation.csv").open(encoding="utf-8", newline="") as f:
        second = {
            (r["symbol"], r["fold"], r["direction"]): r for r in csv.DictReader(f)
        }
    tables = {}
    for symbol in SYMBOLS:
        table = pq.read_table(direct / f"{symbol}-M5.parquet")
        dates = table["close_time"].to_numpy()
        if not np.all(dates - table["open_time"].to_numpy() == 300):
            raise ValueError("A direct M5 bar has incorrect closure")
        geo = [
            geometry(
                dates,
                *(table[n].to_numpy() for n in ("open", "high", "low", "close")),
                side,
            )
            for side in (0, 1)
        ]
        states = {f"{side}/{pop}": Tracker() for side in range(2) for pop in range(2)}
        carried = {}
        shocks = {}
        previous = None
        for year in YEARS:
            tick = time.perf_counter()
            unit = out / symbol / str(year)
            unit.mkdir(parents=True, exist_ok=True)
            timeline_path, summary_path, state_path = (
                unit / n for n in ("episodes.parquet", "stats.json", "state.json")
            )
            cache = unit / "complete.json"
            contract = {
                "run": key,
                "symbol": symbol,
                "year": year,
                "previous_state": previous,
            }
            files = (timeline_path, summary_path, state_path)
            hit = reusable(cache, contract, files)
            if hit:
                saved = read_json(state_path)
                states = {slot: Tracker(**s) for slot, s in saved["states"].items()}
                carried, shocks = saved["carried"], saved["shocks"]
                results = read_json(summary_path)
            else:
                x = source_projection(root, a, symbol, year)
                results = {}
                pending = timeline_path.with_suffix(".partial")
                with pq.ParquetWriter(pending, SCHEMA, compression="zstd") as writer:
                    for side, direction in enumerate(SIDES):
                        current = {}
                        fold = FOLDS[year - 2023] if year >= 2023 else None
                        base_unit = root / symbol / str(year)
                        if fold:
                            bounds = training_edges(root, symbol, side, fold, year)
                        for pop, population in enumerate(("P", "S")):
                            slot = f"{side}/{pop}"
                            c2 = (
                                (x["side"] == side)
                                & (x["pop"] == pop)
                                & (x["cost"] == 2)
                            )
                            v = take(x, c2)
                            g = align(v["at"], dates, geo[side])
                            prior = prior_features(v, carried.get(slot))
                            masks, regime = strategy(v, g, side, prior)
                            rows, shocks[slot] = episodes(
                                v,
                                g,
                                masks,
                                states[slot],
                                carried.get(slot),
                                shocks.get(slot),
                            )
                            transfer = np.array(
                                [r["structure_transfer"] for r in rows], dtype=np.int8
                            )
                            masks["R-structure"] = transfer
                            old = pq.read_table(
                                base_unit / "episodes.parquet",
                                columns=[
                                    "decision_time",
                                    "trend_start_bars",
                                    "b3_current",
                                ],
                                filters=[
                                    ("direction", "=", direction),
                                    ("population", "=", population),
                                ],
                            )
                            if not np.array_equal(
                                old["decision_time"].to_numpy(), v["at"]
                            ) or not np.array_equal(
                                old["b3_current"].to_numpy(), masks["B3"]
                            ):
                                raise ValueError("ED-RUN-002 candidate or B3 mismatch")
                            if fold and pop == 0:
                                when = time.perf_counter()
                                timeline = {
                                    n: np.array(
                                        [
                                            r[n]
                                            if r[n] is not None
                                            else (np.nan if n == "shock_age" else -1)
                                            for r in rows
                                        ]
                                    )
                                    for n in (*STRINGS, *INTS, "start_unknown")
                                }
                                timeline["previous_trend_age"] = lag(
                                    v["at"], old["trend_start_bars"].to_numpy()
                                )
                                current = summarize(
                                    v,
                                    masks,
                                    regime,
                                    g,
                                    prior,
                                    timeline,
                                    fold,
                                    bs,
                                    bounds,
                                )
                                values = current["stages"][0]
                                actual = [
                                    values[n]
                                    for n in ("candidates", "observed", "sum_r", "wins")
                                ]
                                key0 = symbol, fold.name, direction
                                explicit = [
                                    float(second[key0][n])
                                    for n in ("candidates", "observed", "sum_r", "wins")
                                ]
                                if not np.allclose(
                                    actual, reference[key0][:4], rtol=1e-10, atol=1e-9
                                ) or not np.allclose(
                                    actual, explicit, rtol=1e-10, atol=1e-9
                                ):
                                    raise ValueError(f"K0/R0 mismatch: {key0}")
                                current["baseline_reconciliation"] = [
                                    {
                                        "status": "matched_B_and_002",
                                        **dict(
                                            zip(
                                                (
                                                    "candidates",
                                                    "observed",
                                                    "sum_r",
                                                    "wins",
                                                ),
                                                actual,
                                                strict=True,
                                            )
                                        ),
                                    }
                                ]
                                bands = np.array(
                                    [
                                        score_bucket(
                                            float(s) if np.isfinite(s) else None
                                        )
                                        for s in v["score"]
                                    ]
                                )
                                p = Population(v["at"], v["trade"][:, 0])
                                current["m0_baseline"] = [
                                    {
                                        "score_band": band,
                                        **p.summary(
                                            (bands == band)
                                            & (v["at"] + 3600 <= fold.end)
                                        ),
                                    }
                                    for band in np.unique(bands)
                                ]
                                record(
                                    unit,
                                    f"{direction}-analysis",
                                    {
                                        "tables": len(current),
                                        "candidate_rows": len(rows),
                                        "summary_bytes": len(
                                            json.dumps(current, default=str)
                                        ),
                                    },
                                    time.perf_counter() - when,
                                )
                            if fold:
                                for cost in range(5):
                                    vx = take(
                                        x,
                                        (x["side"] == side)
                                        & (x["pop"] == pop)
                                        & (x["cost"] == cost),
                                    )
                                    if not np.array_equal(vx["at"], v["at"]):
                                        raise ValueError("Cost keys differ")
                                    sm, _ = strategy(vx, g, side, prior)
                                    sm["R-structure"] = transfer
                                    current.setdefault("sensitivity", []).extend(
                                        sensitivity(vx, sm, fold, cost, population)
                                    )
                                    if cost != 2:
                                        current.setdefault("paired_cost", []).extend(
                                            paired_cost(
                                                v,
                                                masks,
                                                vx,
                                                sm,
                                                fold,
                                                bs,
                                                cost,
                                                population,
                                            )
                                        )
                            carried[slot] = {n: clean(v[n][-1]) for n in (*LAGS, "at")}
                            carried[slot]["adverse"] = clean(g["adverse"][-1])
                            for i, row in enumerate(rows):
                                row.update(
                                    decision_time=int(v["at"][i]),
                                    direction=direction,
                                    population=population,
                                )
                                row.update(
                                    {
                                        n: clean(g[n][i])
                                        for n in (
                                            "level",
                                            "swing",
                                            "swing_confirmed",
                                            "distance",
                                            "body",
                                            "wick",
                                            "prior_distance",
                                        )
                                    }
                                )
                            writer.write_table(
                                pa.Table.from_pylist(rows, schema=SCHEMA),
                                row_group_size=8192,
                            )
                        for name, entries in current.items():
                            results.setdefault(name, []).extend(
                                {
                                    "symbol": symbol,
                                    "year": year,
                                    "direction": direction,
                                    "fold": fold.name,
                                    **{k: clean(v) for k, v in row.items()},
                                }
                                for row in entries
                            )
                pending.replace(timeline_path)
                save_json(summary_path, results)
                save_json(
                    state_path,
                    {
                        "states": {k: asdict(v) for k, v in states.items()},
                        "carried": carried,
                        "shocks": shocks,
                    },
                )
                mark(cache, contract, files)
            previous = sha256(state_path)
            for name, entries in results.items():
                tables.setdefault(name, []).extend(entries)
            record(
                unit,
                "performance",
                {
                    "reused": hit,
                    "rows": pq.ParquetFile(timeline_path).metadata.num_rows,
                    "bytes": sum(p.stat().st_size for p in files),
                },
                time.perf_counter() - tick,
            )
    if len(tables["baseline_reconciliation"]) != 12:
        raise ValueError("Incomplete validation units")
    for name, entries in tables.items():
        write_csv(out / f"{name}.csv", [dict(sorted(row.items())) for row in entries])
    save_json(
        out / "manifest.json",
        {
            "run_key": key,
            "holdout_evaluated": False,
            "analysis_units": 12,
            "outputs": {p.name: sha256(p) for p in sorted(out.glob("*.csv"))},
        },
    )
    record(out, "run_performance", {"tables": len(tables)}, time.perf_counter() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    run(parser.parse_args().config)


if __name__ == "__main__":
    main()
