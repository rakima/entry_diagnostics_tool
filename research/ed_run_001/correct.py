"""Correct only the structural execution fields of the immutable A run."""

import argparse
import csv
import shutil
import sys
import time
import tomllib
from collections import Counter, defaultdict
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .__main__ import mark, save_json, write_csv
from .analysis import FOLDS, SCORE_BANDS, score_bucket
from .data import OOS, sha256
from .detail_input import (
    IDENTITIES,
    SYMBOLS,
    YEARS,
    code,
    ints,
    keys,
    read_json,
    verify_inputs,
)
from .full import (
    LABEL_V2,
    ScoreCell,
    cache_hit,
    config_intervals,
    dual_labels,
    price_path,
    quality_role,
)
from .labels import KEYS, structure_geometry
from .pilot02 import regimes

BASE = Path("research/results/ed-run-001-full-run-v2")
OUT = Path("research/results/ed-run-001-a-corrected")
SOURCE_CONFIG = Path("research/config/ed-run-001-full.toml")
SOURCE_SHA = "42680d67c383872fb0544b24e28e0044a5375405c3ac392e06e8d270cec6e365"
STRUCT = [i for i, (method, _, _) in enumerate(IDENTITIES) if method == "structure"]
HORIZONS = tuple(IDENTITIES[i][1] for i in STRUCT)
STRIDE = len(IDENTITIES)
AUDIT_METRICS = (
    "equal_stop",
    "equal_target",
    "nonpositive",
    "subtick",
    "nan",
    "inf",
    "abs_r_gt10",
    "abs_r_gt100",
    "abs_r_gt1000",
    "abs_r_gt10000",
)
FIXED_FIELDS = ("valid_sl_tp", "d2", "d3", "outcome_unknown", "extra_post_exit", "r")
LOG_SCHEMA = pa.schema(
    [LABEL_V2.field(name) for name in (*KEYS, "horizon")]
    + [
        (name, pa.bool_())
        for name in (
            "old_position_valid",
            "new_position_valid",
            "old_sl_positive",
            "new_sl_positive",
            "old_tp_positive",
            "new_tp_positive",
        )
    ]
    + [
        (f"{when}_{col}", LABEL_V2.field(col).type)
        for when in ("old", "new")
        for col in ("price_risk", "initial_risk", "realized_r", "d2_valid", "d3_valid")
    ]
    + [("correction_reason", pa.string())],
    metadata={b"schema_version": b"1"},
)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def copy_verified(source, out, expected=None):
    digest = sha256(source) if expected is None else expected
    if out.is_file():
        if sha256(out) != digest:
            raise ValueError(f"Unexpected existing artifact: {out}")
        return
    partial = out.with_suffix(out.suffix + ".partial")
    shutil.copyfile(source, partial)
    if sha256(partial) != digest:
        raise ValueError(f"Copy digest differs: {source}")
    partial.replace(out)


def coordinate(values, tick):
    """Vectorized equivalent of tick_coordinate for audited decimal tick grids."""
    decimal = Decimal(str(tick))
    numerator, denominator = decimal.as_integer_ratio()
    if not 0 < numerator or denominator > 10**9 or np.any(~np.isfinite(values)):
        raise ValueError("Invalid tick coordinates")
    steps = np.rint(values / tick).astype(np.int64)
    if np.any(np.abs(steps) >= (2**53 // numerator)):
        raise ValueError("Tick-coordinate precision would be lost")
    if np.any((values != steps * tick) & (values != steps * numerator / denominator)):
        raise ValueError("Price off verified tick grid")
    return steps, numerator, denominator


def batch_geometry(side, bid, spread, sl, tp, tick):
    if np.any((~np.isfinite(spread)) | (spread < 0)):
        raise ValueError("Invalid synthetic spread")
    bid_i, num, den = coordinate(bid, tick)
    sl_i, _, _ = coordinate(sl, tick)
    tp_i, _, _ = coordinate(tp, tick)
    sign = np.where(side == 0, 1, -1)
    risk = sign * ((bid_i - sl_i) * num) / den
    reward = sign * ((tp_i - bid_i) * num) / den
    # Zero-spread and SELL prices stay on the decimal tick grid.
    for i in np.flatnonzero((side == 0) & (spread != 0)):
        risk[i], reward[i] = structure_geometry(
            "BUY", bid[i], spread[i], sl[i], tp[i], tick
        )
    return risk, reward


def selected_batches(feature_file, label_file):
    f = pq.ParquetFile(feature_file)
    l = pq.ParquetFile(label_file)
    if not l.schema_arrow.equals(LABEL_V2, check_metadata=True):
        raise ValueError("Unexpected source label schema")
    feature_columns = [
        *KEYS,
        "decision_bid",
        "sl",
        "tp",
        "spread",
        "atr",
        "F01",
        "F02",
        "F15",
        "m0_partial_score_normalized",
    ]
    for a, b in zip(
        f.iter_batches(batch_size=1024, columns=feature_columns),
        l.iter_batches(batch_size=1024 * STRIDE),
        strict=True,
    ):
        if len(b) != STRIDE * len(a) or np.any(ints(a["decision_time"]) >= OOS):
            raise ValueError("Unexpected row count or final OOS access")
        if not np.all(code(keys(b)).reshape(-1, STRIDE) == code(keys(a))[:, None]):
            raise ValueError("Label/feature keys differ")
        for name, expected in (
            ("method", [m for m, _, _ in IDENTITIES]),
            ("horizon", [h for _, h, _ in IDENTITIES]),
            ("target_atr", [t for _, _, t in IDENTITIES]),
        ):
            pattern = pa.array(expected * len(a), type=b[name].type)
            if not b[name].equals(pattern):
                raise ValueError("Unexpected label method, horizon, or target order")
        for name in ("candidate_id", "symbol"):
            expected = pc.take(a[name], pa.array(np.repeat(np.arange(len(a)), STRIDE)))
            if not expected.equals(b[name]):
                raise ValueError("Label symbol or candidate ID differs")
        yield a, b


def replace_rows(table, indices, updates):
    if not len(indices):
        return table
    mask = np.zeros(len(table), dtype=bool)
    mask[indices] = True
    if np.any(np.diff(indices) <= 0):
        raise ValueError("Unordered replacement offsets")
    for name, replacement in updates.items():
        col = table.schema.get_field_index(name)
        value = (
            replacement
            if isinstance(replacement, (pa.Array, pa.ChunkedArray))
            else pa.array(replacement, type=table.schema.field(col).type)
        )
        if isinstance(value, pa.ChunkedArray):
            value = value.combine_chunks()
        original = table[name].combine_chunks()
        table = table.set_column(col, name, pc.replace_with_mask(original, mask, value))
    return table


def update_batch(features, old, tick, closures, minutes_for):
    matrix = (np.arange(len(features))[:, None] * STRIDE + STRUCT).ravel()
    struct = old.take(pa.array(matrix))
    bid, entry, stop, goal = (
        ints(struct[k]) for k in ("entry_bid", "entry_price", "sl", "tp")
    )
    spread = np.repeat(ints(features["spread"]), 4)
    side = np.repeat(keys(features)[1], 4)
    complete = (
        np.isfinite(bid) & np.isfinite(entry) & np.isfinite(stop) & np.isfinite(goal)
    )
    i = np.flatnonzero(complete)
    risk = np.full(len(struct), np.nan)
    reward = risk.copy()
    # Each horizon uses identical execution geometry for an eligible candidate.
    first = np.unique(i // 4)
    if len(first):
        raw = i[np.searchsorted(i // 4, first)]
        r, t = batch_geometry(
            side[raw], bid[raw], spread[raw], stop[raw], goal[raw], tick
        )
        index = np.searchsorted(first, i // 4)
        risk[i], reward[i] = r[index], t[index]
    sign = np.where(side == 0, 1, -1)
    old_risk, old_reward = sign * (entry - stop), sign * (goal - entry)
    previous = complete & (old_risk > 0) & (old_reward > 0)
    following = complete & (risk > 0) & (reward > 0)
    gate = np.flatnonzero(previous != following)
    replay = []
    for local in np.unique(gate // 4):
        record = features.slice(int(local), 1).to_pylist()[0]
        at = record["decision_time"]
        candidates = {
            r["horizon"]: r
            for r in dual_labels(record, minutes_for(at), OOS, closures, tick_size=tick)
            if r["method"] == "structure"
        }
        for index in gate[gate // 4 == local]:
            replay.append((int(index), candidates[HORIZONS[index % 4]]))
    initial = ints(struct["initial_risk"])
    numeric = np.flatnonzero(
        previous & following & ints(struct["d3_valid"]) & (risk != initial)
    )
    if len(numeric):
        net = ints(struct["net_pnl"])[numeric]
        both = ints(pc.fill_null(struct["both_hit"], False))[numeric]
        alternate = np.where(
            both, sign[numeric] * (goal[numeric] - entry[numeric]), net
        )
        structs = replace_rows(
            struct,
            numeric,
            {
                "price_risk": risk[numeric],
                "initial_risk": risk[numeric],
                "realized_r": net / risk[numeric],
                "tp_first_realized_r": alternate / risk[numeric],
            },
        )
    else:
        structs = struct
    if replay:
        offsets, records = zip(*replay, strict=True)
        structs = replace_rows(
            structs,
            np.array(offsets),
            {
                name: [r.get(name) for r in records]
                for name in LABEL_V2.names
                if name not in KEYS
                and name not in ("method", "horizon", "target_atr", "label_end")
            },
        )
    proposed = np.sort(np.concatenate((numeric, gate)))
    if len(proposed):
        before = struct.take(pa.array(proposed))
        after = structs.take(pa.array(proposed))
        filtered = np.ones(len(proposed), dtype=bool)
        for k, pos in enumerate(np.searchsorted(proposed, gate)):
            a, b = replay[k]
            assert proposed[pos] == a
            filtered[pos] = struct.slice(a, 1).to_pylist()[0] != {
                name: b.get(name) for name in LABEL_V2.names
            }
        proposed = proposed[filtered]
        before = before.filter(filtered)
        after = after.filter(filtered)
        corrected = replace_rows(
            old,
            matrix[proposed],
            {
                name: after[name]
                for name in LABEL_V2.names
                if name not in KEYS
                and name not in ("method", "horizon", "target_atr", "label_end")
            },
        )
        for col in (*KEYS, "method", "horizon", "target_atr", "label_end"):
            if not corrected[col].equals(old[col]):
                raise ValueError("Correction changed a label key or nominal maturity")
        old_d3, new_d3 = ints(before["d3_valid"]), ints(after["d3_valid"])
        classification = np.select(
            [
                old_d3 & ~new_d3,
                ~old_d3 & new_d3,
                previous[proposed] != following[proposed],
            ],
            [
                "old_valid_new_invalid",
                "old_invalid_new_valid",
                "geometry_reason_changed",
            ],
            default="normalized_risk",
        )
        log = pa.Table.from_arrays(
            [before[name] for name in (*KEYS, "horizon")]
            + [
                pa.array(previous[proposed]),
                pa.array(following[proposed]),
                *(
                    pa.array(field[proposed] > 0)
                    for field in (old_risk, risk, old_reward, reward)
                ),
            ]
            + [
                obj[name]
                for obj in (before, after)
                for name in (
                    "price_risk",
                    "initial_risk",
                    "realized_r",
                    "d2_valid",
                    "d3_valid",
                )
            ]
            + [pa.array(classification)],
            schema=LOG_SCHEMA,
        )
    else:
        corrected = old
        log = LOG_SCHEMA.empty_table()
    if np.any(ints(structs["d3_valid"])[complete] & ~following[complete]):
        raise ValueError("Invalid normalized geometry passed")
    deltas = []
    for index in gate:
        x = int(index)
        a, b = (obj.slice(x, 1).to_pylist()[0] for obj in (struct, structs))
        if any(a[f] != b[f] for f in ("d2_reason", "d3_reason")):
            feat = features.slice(x // 4, 1).to_pylist()[0]
            deltas.append(
                {
                    **{name: a[name] for name in (*KEYS, "horizon", "label_end")},
                    "F01": feat["F01"],
                    "F02": feat["F02"],
                    "F15": feat["F15"],
                    **{
                        f"{phase}_{mode}_reason": r[f"{mode}_reason"]
                        for phase, r in (("old", a), ("new", b))
                        for mode in ("d2", "d3")
                    },
                }
            )
    stats = {
        "geometry_tested": len(i),
        "equal_stop": int(np.count_nonzero((risk == 0) & ints(structs["d3_valid"]))),
        "equal_target": int(
            np.count_nonzero((reward == 0) & ints(structs["d3_valid"]))
        ),
        "old_position_valid_new_invalid": int(np.count_nonzero(previous & ~following)),
        "old_position_invalid_new_valid": int(np.count_nonzero(~previous & following)),
        "changed": len(log),
        "structure_unchanged": len(struct) - len(log),
    }
    for name in ("d2", "d3"):
        old_valid = ints(struct[f"{name}_valid"])
        new_valid = ints(structs[f"{name}_valid"])
        stats[f"old_{name}_valid"] = int(old_valid.sum())
        stats[f"new_{name}_valid"] = int(new_valid.sum())
        stats[f"{name}_lost"] = int(np.count_nonzero(old_valid & ~new_valid))
        stats[f"{name}_gained"] = int(np.count_nonzero(~old_valid & new_valid))
    unchanged_mask = np.ones(len(old), dtype=bool)
    unchanged_mask[matrix[proposed]] = False
    if not corrected.filter(unchanged_mask).equals(old.filter(unchanged_mask)):
        raise ValueError("Correction altered an unselected row")
    return corrected, structs, log, stats, deltas


def audit_r(table, tick):
    r = ints(table["realized_r"])
    risk = ints(table["initial_risk"])
    valid = (
        ints(table["d3_valid"]) & pc.not_equal(table["method"], "forward").to_numpy()
    )
    good = valid & np.isfinite(r)
    present = pc.invert(pc.is_null(table["realized_r"])).to_numpy(zero_copy_only=False)
    result = {
        "rows": len(r),
        "valid": int(valid.sum()),
        "nonpositive": int(np.count_nonzero(np.isfinite(risk) & (risk <= 0))),
        "subtick": int(np.count_nonzero((risk > 0) & (risk < tick))),
        "nan": int(np.count_nonzero(np.isnan(r) & present)),
        "inf": int(np.count_nonzero(np.isinf(r))),
        "nonfinite_valid_r": int(np.count_nonzero(valid & ~np.isfinite(r))),
    }
    for amount in (10, 100, 1000, 10000):
        result[f"abs_r_gt{amount}"] = int(np.count_nonzero(good & (np.abs(r) > amount)))
    return result, (float(r[good].min()), float(r[good].max())) if good.any() else (
        None,
        None,
    )


def stage_partition(symbol, year, target, config, key):
    original = BASE / symbol / str(year)
    target.mkdir(parents=True, exist_ok=True)
    dest = target / "labels.parquet"
    changes = target / "corrections.parquet"
    stats = target / "quality.json"
    deltas = target / "eligibility_deltas.json"
    vectors = target / "structural_statistics.npz"
    marker = target / "correction.json"
    products = (dest, changes, stats, deltas, vectors)
    if cache_hit(marker, key, products) and (target / "labels.json").exists():
        return {**read_json(stats), "cached": True}
    for name in ("features.parquet", "structure_candidates.parquet", "features.json"):
        copy_verified(original / name, target / name, key["inputs"].get(name))
    tick = config["market"][symbol]["tick_size"]
    closures = config_intervals(config["market"][symbol].get("verified_closures", []))
    if closures:
        raise ValueError("Selective correction requires the registered empty closures")

    started = time.perf_counter()
    mins = {}
    last_day = None

    def minutes_for(at):
        nonlocal mins, last_day
        day = at - at % 86400
        if last_day != day:
            mins = price_path(
                BASE / symbol / "M1.parquet", day, min(day + 86400 + 7200, OOS)
            )
            last_day = day
        return mins

    old_path = original / "labels.parquet"
    old_counts = Counter()
    new_counts = Counter()
    tally = Counter()
    decisions = []
    parts = defaultdict(list)
    geometry_delta = []
    minimum, maximum = float("inf"), float("-inf")
    old_minimum, old_maximum = minimum, maximum
    bench_seconds = 0.0
    recalc_seconds = 0.0
    write_seconds = 0.0
    sample_rows = 0
    partial = dest.with_suffix(".partial")
    log_part = changes.with_suffix(".partial")
    with (
        pq.ParquetWriter(partial, LABEL_V2, compression="zstd") as sink,
        pq.ParquetWriter(log_part, LOG_SCHEMA, compression="zstd") as logs,
    ):
        for index, (feature, label) in enumerate(
            selected_batches(original / "features.parquet", old_path)
        ):
            previous = pa.Table.from_batches([label])
            start = time.perf_counter()
            corrected, sub, log, count, details = update_batch(
                feature, previous, tick, closures, minutes_for
            )
            recalc_seconds += time.perf_counter() - start
            if index == 0 or details:
                # Replay a bounded first sample plus every change in geometry status.
                sample_started = time.perf_counter()
                positions = set(range(min(20, len(feature)))) if index == 0 else set()
                if details:
                    affected = {
                        (
                            a["decision_time"],
                            a["direction"],
                            a["scenario"],
                            a["population"],
                        )
                        for a in details
                    }
                    positions.update(
                        i
                        for i, row in enumerate(
                            feature.select(
                                ["decision_time", "direction", "scenario", "population"]
                            ).to_pylist()
                        )
                        if tuple(row.values()) in affected
                    )
                for i in positions:
                    row = feature.slice(i, 1).to_pylist()[0]
                    comparison = corrected.slice(i * STRIDE, STRIDE).to_pylist()
                    normal = [
                        {name: r.get(name) for name in LABEL_V2.names}
                        for r in dual_labels(
                            row,
                            minutes_for(row["decision_time"]),
                            OOS,
                            closures,
                            tick_size=tick,
                        )
                    ]
                    if comparison != normal:
                        for old, new in zip(comparison, normal, strict=True):
                            if old != new:
                                diff = {
                                    k: (old[k], new[k]) for k in old if old[k] != new[k]
                                }
                                raise ValueError(
                                    f"Selective vs ordinary mismatch: {row['candidate_id']}: {diff}"
                                )
                    sample_rows += len(normal)
                bench_seconds += time.perf_counter() - sample_started
            tally.update(count)
            for arr, counts, prior in (
                (previous, old_counts, True),
                (corrected, new_counts, False),
            ):
                metrics, (low, high) = audit_r(arr, tick)
                counts.update(metrics)
                if low is not None:
                    if prior:
                        old_minimum, old_maximum = (
                            min(old_minimum, low),
                            max(old_maximum, high),
                        )
                    else:
                        minimum, maximum = min(minimum, low), max(maximum, high)
            if len(log):
                a = log["decision_time"].to_numpy()
                decisions.extend(np.unique(a).tolist())
                tally["candidate_keys_changed"] += len(np.unique(code(keys(log))))
                for row in pc.value_counts(log["correction_reason"]).to_pylist():
                    tally[row["values"]] += row["counts"]
            geometry_delta.extend(details)
            for name, val in zip(
                ("at", "side", "cost", "pop"), keys(feature), strict=True
            ):
                parts[name].append(val)
            parts["score"].append(ints(feature["m0_partial_score_normalized"]))
            has_pair = (
                pc.is_valid(sub["sl"]).to_numpy() & pc.is_valid(sub["tp"]).to_numpy()
            )
            geo_bad = pc.fill_null(
                pc.equal(sub["d3_reason"], "structure_invalid_at_open"), False
            ).to_numpy()
            parts["valid_sl_tp"].append((has_pair & ~geo_bad).reshape(-1, 4))
            for name in (
                "d2_valid",
                "d3_valid",
                "outcome_unknown",
                "post_exit_missing",
                "realized_r",
            ):
                parts[name].append(ints(sub[name]).reshape(-1, 4))
            start = time.perf_counter()
            sink.write_table(corrected)
            if len(log):
                logs.write_table(log)
            write_seconds += time.perf_counter() - start
    partial.replace(dest)
    log_part.replace(changes)
    if (
        pq.ParquetFile(dest).metadata.num_rows
        != pq.ParquetFile(old_path).metadata.num_rows
    ):
        raise ValueError("Correction changed row count")
    # Only an explicit replacement mask entered the output writer. Verify its
    # stored expansion and position counts against the immutable original.
    if tally["changed"] != pq.ParquetFile(changes).metadata.num_rows:
        raise ValueError("Correction history count mismatch")
    np.savez(vectors, **{k: np.concatenate(v) for k, v in parts.items()})
    result = {
        "symbol": symbol,
        "year": year,
        "cached": False,
        "peak_working_set_bytes_seen": peak_working_set(),
        "seconds": time.perf_counter() - started,
        "correction_compute_seconds": recalc_seconds,
        "write_seconds": write_seconds,
        "reference_replay_seconds": bench_seconds,
        "reference_replay_rows": sample_rows,
        "corrected_label_bytes": dest.stat().st_size,
        "correction_history_bytes": changes.stat().st_size,
        "candidate_times_changed": len(set(decisions)),
        "unchanged_all_rows": old_counts["rows"] - tally["changed"],
        "old": {**old_counts, "min_r": old_minimum, "max_r": old_maximum},
        "new": {**new_counts, "min_r": minimum, "max_r": maximum},
        **tally,
    }
    if (
        result["equal_stop"]
        or result["equal_target"]
        or any(new_counts[k] for k in ("nonpositive", "nan", "inf"))
    ):
        raise ValueError("Corrected data fails numerical checks")
    save_json(deltas, geometry_delta)
    save_json(stats, result)
    mark(marker, key, products)
    mark(target / "labels.json", key, (dest,))
    return result


def labels_dict(rows):
    names = (
        "symbol",
        "side",
        "scenario",
        "fold",
        "role",
        "mode",
        "method",
        "horizon",
        "target",
        "axis",
        "value",
        "label_mode",
        "outcome",
    )
    return names, {tuple(r[k] for k in names): int(r["count"]) for r in rows}


def merge_quality(out, config):
    names, old = labels_dict(read_csv(BASE / "label_selection.csv"))
    changes = Counter()
    for s in SYMBOLS:
        for y in YEARS:
            for row in read_json(out / s / str(y) / "eligibility_deltas.json"):
                at = row["decision_time"]
                stamp = datetime.fromtimestamp(at, UTC)
                atr, trend = regimes(row)
                axes = [("all", "all")]
                if row["scenario"] == "C2":
                    axes.extend(
                        [
                            ("month", stamp.strftime("%Y-%m")),
                            ("year", str(stamp.year)),
                            ("hour_jst", str((stamp.hour + 9) % 24)),
                            ("atr_group", atr),
                            ("trend_proxy", trend),
                        ]
                    )
                for fold in FOLDS:
                    role = quality_role(fold, at, row["label_end"], OOS)
                    if role not in ("train", "validation"):
                        continue
                    base = (
                        s,
                        row["direction"],
                        row["scenario"],
                        fold.name,
                        role,
                        row["population"],
                        "structure",
                        str(row["horizon"]),
                        "",
                    )
                    for axis, val in axes:
                        for mode in ("D2", "D3"):
                            old_reason = row[f"old_{mode.lower()}_reason"] or "observed"
                            new_reason = row[f"new_{mode.lower()}_reason"] or "observed"
                            if old_reason != new_reason:
                                changes[(*base, axis, val, mode, old_reason)] -= 1
                                changes[(*base, axis, val, mode, new_reason)] += 1
    for key, delta in changes.items():
        old[key] = old.get(key, 0) + delta
        if old[key] < 0:
            raise ValueError("Quality delta exceeds original aggregate")
    write_csv(
        out / "label_selection.csv",
        [
            {**dict(zip(names, key, strict=True)), "count": n}
            for key, n in old.items()
            if n
        ],
    )


def accumulate_cell(cell, score_mask, live, good, rows, p_s, h):
    counts = cell.counts
    counts["candidates"] += int(score_mask.sum())
    counts["purged"] += int(np.count_nonzero(score_mask & ~live))
    counts["eligible_denominator"] += int(good.sum())
    counts["features"] += int(np.count_nonzero(good & np.isfinite(rows["score"])))
    for idx, name in [
        ("valid_sl_tp", "valid_sl_tp"),
        ("d2_valid", "d2"),
        ("d3_valid", "d3"),
        ("outcome_unknown", "outcome_unknown"),
        ("post_exit_missing", "extra_post_exit"),
    ]:
        counts[name] += int(np.count_nonzero(good & rows[idx][:, h]))
    r = rows["realized_r"][:, h]
    observed = good & rows["d3_valid"][:, h]
    counts["observed_r"] += int(observed.sum())
    cell.sums["observed"] += float(np.sum(r[observed]))
    for name, mask in (
        ("d2_d3_common", rows["d2_valid"][:, h]),
        ("p_s_common", p_s[:, h]),
    ):
        mask = mask & observed
        counts[name] += int(mask.sum())
        cell.sums[name] += float(np.sum(r[mask]))
    weeks = (rows["at"][observed] + 3 * 86400) // (7 * 86400)
    if len(weeks):
        low = int(weeks.min())
        ii = weeks - low
        for n, (k, total, wins) in enumerate(
            zip(
                np.bincount(ii),
                np.bincount(ii, weights=r[observed]),
                np.bincount(ii, weights=r[observed] > 0),
                strict=True,
            )
        ):
            if k:
                week = cell.weeks[low + n]
                week[0] += int(k)
                week[1] += float(total)
                week[2] += int(wins)


def merge_scores(out, config):
    fields = (
        "symbol",
        "side",
        "scenario",
        "fold",
        "role",
        "mode",
        "method",
        "horizon",
        "target",
        "score_band",
    )
    scores = defaultdict(ScoreCell)
    for symbol in SYMBOLS:
        for year in YEARS:
            with np.load(
                out / symbol / str(year) / "structural_statistics.npz",
                allow_pickle=False,
            ) as file:
                raw = {n: file[n] for n in file.files}
            for side in (0, 1):
                for cost in range(5):
                    axes = (raw["side"] == side) & (raw["cost"] == cost)
                    pops = [
                        np.flatnonzero(axes & (raw["pop"] == mode)) for mode in (0, 1)
                    ]
                    if not np.array_equal(raw["at"][pops[0]], raw["at"][pops[1]]):
                        raise ValueError("Candidate-mode mismatch")
                    for mode, idx in enumerate(pops):
                        d = {k: v[idx] for k, v in raw.items()}
                        times = d["at"]
                        p_s = raw["d3_valid"][pops[1 - mode]]
                        bins = np.where(
                            np.isfinite(d["score"]),
                            np.searchsorted(
                                SCORE_BANDS[1:-1], d["score"], side="right"
                            ),
                            -1,
                        )
                        for f in FOLDS:
                            for h, horizon in enumerate(HORIZONS):
                                end = times + horizon * 60
                                # A's Fold.role skips final-OOS maturity across *all* folds.
                                possible = (
                                    (times >= f.start) & (times < f.end) & (end <= OOS)
                                )
                                train = possible & (times < f.split)
                                test = possible & (times >= f.split)
                                for role, mask in (
                                    ("train", train & (end <= f.split)),
                                    ("validation", test & (end <= f.end)),
                                    (
                                        "purged",
                                        (train & (end > f.split))
                                        | (test & (end > f.end)),
                                    ),
                                ):
                                    if not mask.any():
                                        continue
                                    for band in np.unique(bins[mask]):
                                        score_mask = mask & (bins == band)
                                        label = score_bucket(
                                            None if band < 0 else SCORE_BANDS[band]
                                        )
                                        cell = scores[
                                            symbol,
                                            ("BUY", "SELL")[side],
                                            f"C{cost}",
                                            f.name,
                                            role,
                                            ("P", "S")[mode],
                                            "structure",
                                            str(horizon),
                                            "",
                                            label,
                                        ]
                                        eligible = score_mask & (role != "purged")
                                        accumulate_cell(
                                            cell,
                                            score_mask,
                                            mask & (role != "purged"),
                                            eligible,
                                            d,
                                            p_s,
                                            h,
                                        )
    old = list(read_csv(BASE / "score_observation.csv"))
    rewritten = []
    for row in old:
        if row["method"] == "structure":
            key = tuple(row[n] for n in fields)
            new = scores.pop(key).export(config)
            if new["candidates"] != int(row["candidates"]):
                raise ValueError(f"A score denominator differs: {key}")
            row.update(new)
        rewritten.append(row)
    if scores:
        raise ValueError("Unmatched structural score groups")
    write_csv(out / "score_observation.csv", rewritten)
    keep = {tuple(row[k] for k in fields): row for row in rewritten}
    primary = [
        keep[tuple(row[k] for k in fields)]
        for row in read_csv(BASE / "primary_score_summary.csv")
    ]
    write_csv(out / "primary_score_summary.csv", primary)


def verify_fixed_tables(out):
    counts = {}
    for name in ("label_selection", "score_observation", "primary_score_summary"):

        def fixed(path):
            return {
                tuple(sorted((k, "" if v is None else str(v)) for k, v in row.items()))
                for row in read_csv(path)
                if row["method"] != "structure"
            }

        before = fixed(BASE / f"{name}.csv")
        if before != fixed(out / f"{name}.csv"):
            raise ValueError(f"Unrelated A results changed: {name}")
        counts[name] = len(before)
    for name in (
        "feature_availability.csv",
        "p_s_overlap.csv",
        "structure_summary.csv",
    ):
        if sha256(out / name) != sha256(BASE / name):
            raise ValueError(f"Unrelated A results changed: {name}")
    return counts


def corrected_archive(out, parameters, stats):
    archive = out / "ED-RUN-001-A-review.zip"
    if archive.exists():
        return
    chosen = [
        SOURCE_CONFIG,
        *(
            out / name
            for name in (
                "run.json",
                "research_report.md",
                "correction_summary.csv",
                "fixed_reconciliation.json",
                "label_selection.csv",
                "score_observation.csv",
                "primary_score_summary.csv",
                "feature_availability.csv",
                "p_s_overlap.csv",
                "structure_summary.csv",
            )
        ),
        *(
            out / s / str(y) / n
            for s in SYMBOLS
            for y in YEARS
            for n in ("features.json", "labels.json", "correction.json", "quality.json")
        ),
    ]
    manifest = out / "review_manifest.json"
    entries = {
        p.as_posix(): {"sha256": sha256(p), "bytes": p.stat().st_size} for p in chosen
    }
    save_json(
        manifest,
        {
            "files": entries,
            "holdout_evaluated": False,
            "input_review_sha256": SOURCE_SHA,
        },
    )
    with ZipFile(archive, "x", compression=ZIP_DEFLATED) as z:
        for p in (*chosen, manifest):
            z.write(p, p.as_posix())
    with ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError("Corrected A ZIP CRC failed")
        count = len(z.namelist())
    save_json(
        out / "zip_verification.json",
        {
            "sha256": sha256(archive),
            "bytes": archive.stat().st_size,
            "files": count,
            "crc": "ok",
        },
    )


def peak_working_set():
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t)
            for name in (
                "peak",
                "current",
                "peak_paged",
                "paged",
                "peak_nonpaged",
                "nonpaged",
                "page",
                "peak_page",
            )
        ]

    info = Counters()
    info.size = ctypes.sizeof(info)
    process = ctypes.windll.kernel32.GetCurrentProcess
    process.restype = wintypes.HANDLE
    api = ctypes.windll.psapi.GetProcessMemoryInfo
    api.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    if not api(process(), ctypes.byref(info), info.size):
        raise ctypes.WinError()
    return info.peak


def run(out, *, limit=None):
    start = time.perf_counter()
    parameters = tomllib.loads(SOURCE_CONFIG.read_text(encoding="utf-8"))
    verification = verify_inputs(BASE, SOURCE_SHA)
    source_run = read_json(BASE / "run.json")
    if source_run["holdout_evaluated"]:
        raise ValueError("Final OOS cannot be corrected with research data")
    key = {
        "code": {
            p.name: sha256(p)
            for p in (
                Path(__file__),
                Path(__file__).with_name("labels.py"),
                Path(__file__).with_name("full.py"),
            )
        },
        "configuration": sha256(SOURCE_CONFIG),
        "source_a_sha256": SOURCE_SHA,
    }
    out.mkdir(exist_ok=True)
    report = []
    for symbol in SYMBOLS:
        minute = BASE / symbol / "M1.parquet"
        hashes = read_json(BASE / symbol / "M1.json")["artifacts"]
        if sha256(minute) != hashes["M1.parquet"]:
            raise ValueError(f"Unverified M1 correction input: {symbol}")
        for year in YEARS:
            local = {
                **key,
                "symbol": symbol,
                "year": year,
                "m1_sha256": hashes["M1.parquet"],
                "inputs": verification["partitions"][f"{symbol}/{year}"],
            }
            info = stage_partition(
                symbol, year, out / symbol / str(year), parameters, local
            )
            report.append(info)
            print(
                f"corrected {symbol}/{year}: {info['changed']:,} changes; "
                f"loss={info.get('d3_lost', 0)} gains={info.get('d3_gained', 0)}; "
                f"{info['seconds']:.1f}s cached={info['cached']}",
                flush=True,
            )
            if limit and len(report) >= limit:
                return
    started = time.perf_counter()
    for name in (
        "feature_availability.csv",
        "p_s_overlap.csv",
        "structure_summary.csv",
    ):
        copy_verified(BASE / name, out / name)
    merge_quality(out, parameters)
    merge_scores(out, parameters)
    fixed = verify_fixed_tables(out)
    save_json(
        out / "fixed_reconciliation.json",
        {"matched_fixed_rows": fixed, "unchanged_feature_and_structure_tables": True},
    )
    write_csv(
        out / "correction_summary.csv",
        [
            {
                **{k: v for k, v in info.items() if k not in ("old", "new")},
                **{
                    f"{when}_{k}": v
                    for when in ("old", "new")
                    for k, v in info[when].items()
                },
            }
            for info in report
        ],
    )
    save_json(
        out / "run.json",
        {
            **source_run,
            "partitions": report,
            "correction_policy": key,
            "correction_analysis_seconds": time.perf_counter() - started,
            "correction_invocation_seconds": time.perf_counter() - start,
            "source_preparation": "immutable ED-RUN-001-A",
            "correction_peak_working_set_bytes": peak_working_set(),
        },
    )
    changed = sum(r["changed"] for r in report)
    loss = sum(r["d3_lost"] for r in report)
    gain = sum(r["d3_gained"] for r in report)
    (out / "research_report.md").write_text(
        "# ED-RUN-001-A 訂正版\n\n"
        f"全10パーティションの構造候補を価格条件で再判定。変更行 {changed:,}、"
        f"D3有効→無効 {loss:,}、D3無効→有効 {gain:,}。"
        "固定ATR・固定期間・特徴量・構造候補は従来成果物と照合した。"
        "2026年OOSは隔離。訂正行の旧・新値は各corrections.parquetを参照。\n",
        encoding="utf-8",
    )
    corrected_archive(out, parameters, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-only", action="store_true")
    args = parser.parse_args()
    run(OUT, limit=1 if args.first_only else None)


if __name__ == "__main__":
    main()
