"""Read-only annual projections from the qualified ED-RUN-001-A run."""

import json
import time
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .analysis import FEATURES, year_start
from .data import OOS, sha256
from .full import FEATURE_V2, LABEL_V2
from .labels import ATR_TARGETS, FORWARD_HORIZONS, TRADE_HORIZONS
from .structure_trace import TRACE_SCHEMA

SYMBOLS = ("US100", "JP225")
YEARS = range(2021, 2026)
KEYS = ("decision_time", "direction", "scenario", "population")
COMPONENTS = ("trend", "pullback", "stop", "reward", "market")
EVIDENCE_GROUPS = (
    ("trend_M5", "trend_M15", "trend_H1", "swing_progression"),
    ("retracement", "structure_touch", "closed_reversal"),
    ("structural_stop", "stop_atr"),
    ("net_rr", "target_distance", "target_path"),
    ("rsi", "atr_regime", "spread", "shock_and_range"),
)
EVIDENCE = sum(EVIDENCE_GROUPS, ())
NAME_ORDER = (*COMPONENTS, *EVIDENCE)
TRADE_FIELDS = (
    "d2_valid",
    "d3_valid",
    "outcome_unknown",
    "post_exit_missing",
    "realized_r",
    "tp_first_realized_r",
    "holding_minutes",
    "exit_reason",
)
FORWARD_FIELDS = ("d2_valid", "future_return", "directional_return", "mfe", "mae")
EXIT = ("", "tp", "sl", "timeout")
IDENTITIES = tuple(
    (method, h, target)
    for h in FORWARD_HORIZONS
    for method, target in (
        [("forward", None)]
        + (
            [("fixed_atr", t) for t in ATR_TARGETS] + [("structure", None)]
            if h in TRADE_HORIZONS
            else []
        )
    )
)
TRADE_SLOTS = [
    IDENTITIES.index(("fixed_atr", 60, 2)),
    IDENTITIES.index(("structure", 60, None)),
]
FORWARD_SLOTS = [IDENTITIES.index(("forward", h, None)) for h in FORWARD_HORIZONS]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_inputs(root, expected):
    archive = root / "ED-RUN-001-A-review.zip"
    if sha256(archive) != expected:
        raise ValueError("A review archive digest changed")
    with ZipFile(archive) as z:
        manifest = json.loads(
            z.read(next(n for n in z.namelist() if n.endswith("/review_manifest.json")))
        )
    base = Path("research/results/ed-run-001-full-run-v2")
    for name, info in manifest["files"].items():
        path = Path(name)
        if path.is_relative_to(base):
            path = root / path.relative_to(base)
        if path.stat().st_size != info["bytes"] or sha256(path) != info["sha256"]:
            raise ValueError(f"A manifest artifact differs: {path}")
    run = read_json(root / "run.json")
    if (
        run["holdout_evaluated"]
        or run["mode"] != "full"
        or len(run["partitions"]) != 10
    ):
        raise ValueError("Ineligible A run configuration")
    out = {}
    for symbol in SYMBOLS:
        for year in YEARS:
            folder = root / symbol / str(year)
            marks = {
                name: digest
                for kind in ("features", "labels")
                for name, digest in read_json(folder / f"{kind}.json")[
                    "artifacts"
                ].items()
            }
            for name, schema in (
                ("features", FEATURE_V2),
                ("labels", LABEL_V2),
                ("structure_candidates", TRACE_SCHEMA),
            ):
                file = folder / f"{name}.parquet"
                actual = pq.read_schema(file)
                if (
                    not actual.equals(schema)
                    or actual.metadata != schema.metadata
                    or sha256(file) != marks[file.name]
                ):
                    raise ValueError(f"A Parquet contract differs: {file}")
            out[f"{symbol}/{year}"] = marks
    return {"review_zip_sha256": expected, "partitions": out}


def ints(column):
    return column.to_numpy(zero_copy_only=False)


def enum(column, choices, *, nullable=False):
    default = 0 if nullable else -1
    values = np.full(len(column), default, dtype=np.int8)
    for index, text in enumerate(choices):
        values[ints(pc.fill_null(pc.equal(column, text), False))] = index
    if np.any(values < 0):
        raise ValueError(f"Unexpected or missing key in {choices}")
    return values


def keys(batch):
    time_values = ints(batch["decision_time"])
    side = enum(batch["direction"], ("BUY", "SELL"))
    cost = enum(batch["scenario"], ("C0", "C1", "C2", "C3", "C4"))
    pop = enum(batch["population"], ("P", "S"))
    return time_values, side, cost, pop


def code(parts):
    at, side, cost, pop = parts
    return at * 20 + side * 10 + cost * 2 + pop


def evidence_matrix(strings):
    points = np.full((len(strings), len(NAME_ORDER)), np.nan)
    maxima = points.copy()
    for i, value in enumerate(strings):
        if value is None:
            continue
        items = {e["code"]: e for e in json.loads(value)}
        for j, group in enumerate(EVIDENCE_GROUPS):
            points[i, j] = sum(items[name]["points"] for name in group)
            maxima[i, j] = sum(items[name]["maximum"] for name in group)
        for j, name in enumerate(EVIDENCE, len(COMPONENTS)):
            points[i, j] = items[name]["points"]
            maxima[i, j] = items[name]["maximum"]
    return points, maxima


def read_features(path, year):
    f = pq.ParquetFile(path)
    total = f.metadata.num_rows
    output = {
        name: np.empty(total, dtype=kind)
        for name, kind in (
            ("at", "i8"),
            ("side", "i1"),
            ("cost", "i1"),
            ("pop", "i1"),
            ("score", "f8"),
        )
    }
    raw, pts, maxs = [], [], []
    offset = 0
    for b in f.iter_batches(
        columns=[*KEYS, "m0_partial_score_normalized", *FEATURES, "m0_evidence"]
    ):
        vals = keys(b)
        at, _, cost, pop = vals
        if np.any((at < year_start(year)) | (at >= min(year_start(year + 1), OOS))):
            raise ValueError(f"Feature outside year or final OOS: {path}")
        sl = slice(offset, offset + len(b))
        for name, arr in zip(("at", "side", "cost", "pop"), vals, strict=True):
            output[name][sl] = arr
        output["score"][sl] = ints(b["m0_partial_score_normalized"])
        main = (cost == 2) & (pop == 0)
        raw.append(np.column_stack([ints(b[name])[main] for name in FEATURES]))
        points, maxima = evidence_matrix(pc.filter(b["m0_evidence"], main).to_pylist())
        pts.append(points)
        maxs.append(maxima)
        offset += len(b)
    k = code([output[name] for name in ("at", "side", "cost", "pop")])
    if len(np.unique(k)) != total:
        raise ValueError("Duplicate feature candidate/side/mode/cost")
    for name, parts in (("raw", raw), ("points", pts), ("maxima", maxs)):
        output[name] = np.concatenate(parts)
    return output, k


def read_labels(path, x, k):
    f = pq.ParquetFile(path)
    stride = len(IDENTITIES)
    if f.metadata.num_rows != len(k) * stride:
        raise ValueError("Unexpected label denominator")
    trades = np.empty((len(k), 2, len(TRADE_FIELDS)), dtype=np.float64)
    forward = []
    offset = 0
    cols = [
        *KEYS,
        "label_end",
        "method",
        "horizon",
        "target_atr",
        *dict.fromkeys((*TRADE_FIELDS, *FORWARD_FIELDS)),
    ]
    for b in f.iter_batches(batch_size=2048 * stride, columns=cols):
        count = len(b) // stride
        last = offset + count
        shape = count, stride
        label_keys = code(keys(b)).reshape(shape)
        if not np.all(label_keys == k[offset:last, None]):
            raise ValueError("Feature and label composite key differ")
        expected = np.array([h for _, h, _ in IDENTITIES])
        if not np.all(ints(b["horizon"]).reshape(shape) == expected):
            raise ValueError("Label horizon order differs")
        methods = enum(b["method"], ("forward", "fixed_atr", "structure")).reshape(
            shape
        )
        targets = ints(pc.fill_null(b["target_atr"], 0)).reshape(shape)
        if not np.all(
            methods
            == [
                (("forward", "fixed_atr", "structure").index(m))
                for m, _, _ in IDENTITIES
            ]
        ) or not np.all(targets == [t or 0 for _, _, t in IDENTITIES]):
            raise ValueError("Label method or target differs")
        expires = ints(b["label_end"]).reshape(shape)
        d2 = ints(b["d2_valid"]).reshape(shape)
        d3 = ints(b["d3_valid"]).reshape(shape)
        if (
            np.any(expires != (x["at"][offset:last, None] + expected * 60))
            or np.any((expires > OOS) & (d2 | d3))
            or np.any(d2 & ~d3)
        ):
            raise ValueError("Nominal maturity, D2/D3, or OOS contract violated")
        main = (x["cost"][offset:last] == 2) & (x["pop"][offset:last] == 0)
        for i, field in enumerate(TRADE_FIELDS):
            value = (
                enum(b[field], EXIT, nullable=True)
                if field == "exit_reason"
                else ints(pc.fill_null(b[field], False))
                if field in TRADE_FIELDS[:4]
                else ints(b[field])
            )
            trades[offset:last, :, i] = value.reshape(shape)[:, TRADE_SLOTS]
        forward.append(
            np.stack(
                [
                    ints(b[field]).reshape(shape)[main][:, FORWARD_SLOTS]
                    for field in FORWARD_FIELDS
                ],
                axis=-1,
            )
        )
        offset = last
    return trades, np.concatenate(forward)


def structure_summary(path, feature_keys):
    counts = Counter()
    start = 0
    columns = [
        *KEYS,
        "status",
        *(f"sl_trace.{f}" for f in ("status", "reason", "atr_ratio")),
        *(
            f"tp_trace.list.element.{f}"
            for f in (
                "status",
                "reason",
                "origin",
                "selected_rank",
                "atr_ratio",
                "rr_after_cost",
                "obstacle_strength",
            )
        ),
    ]
    p = pq.ParquetFile(path)
    for b in p.iter_batches(batch_size=4096, columns=columns):
        key_parts = keys(b)
        if not np.array_equal(code(key_parts), feature_keys[start : start + len(b)]):
            raise ValueError("Feature and structure composite key differ")
        start += len(b)
        _, side, cost, pop = key_parts
        # Numeric histogram bins are prespecified and include a missing bin.
        for name, arr, parent, fields in (
            ("SL", b["sl_trace"], np.arange(len(b)), {"atr_ratio": (0.75, 1, 2, 3, 5)}),
            (
                "TP",
                pc.list_flatten(b["tp_trace"]),
                ints(pc.list_parent_indices(b["tp_trace"])),
                {
                    "atr_ratio": (0, 0.75, 1, 2, 3, 5),
                    "rr_after_cost": (0, 1, 2, 3),
                    "obstacle_strength": (0.65,),
                    "selected_rank": (1.5, 2.5, 3.5),
                },
            ),
        ):
            cohort = (side[parent] * 10 + cost[parent] * 2 + pop[parent]).astype(
                np.int16
            )
            base = {"status": arr.field("status"), "reason": arr.field("reason")}
            if name == "TP":
                base["origin"] = arr.field("origin")
            for field, col in base.items():
                encoded = pc.dictionary_encode(col)
                codes = (
                    np.nan_to_num(ints(encoded.indices), nan=-1).astype(np.int16) + 1
                )
                output = np.bincount(cohort * 32 + codes, minlength=640).reshape(20, 32)
                captions = ["null", *encoded.dictionary.to_pylist()]
                for c, v in zip(*np.nonzero(output), strict=True):
                    counts[name, int(c), field, captions[v]] += int(output[c, v])
            for field, edges in fields.items():
                values = ints(arr.field(field))
                codes = np.where(
                    np.isfinite(values),
                    np.searchsorted(edges, values, side="right") + 1,
                    0,
                )
                width = len(edges) + 2
                output = np.bincount(
                    cohort * width + codes, minlength=20 * width
                ).reshape(20, width)
                for c, v in zip(*np.nonzero(output), strict=True):
                    bound = "null" if v == 0 else f"bin{v - 1} edges={edges}"
                    counts[name, int(c), field, bound] += int(output[c, v])
        for c, n in enumerate(np.bincount(side * 10 + cost * 2 + pop, minlength=20)):
            counts["row", c, "candidate_rows", "all"] += int(n)
        cohort = side * 10 + cost * 2 + pop
        lens = ints(pc.list_value_length(b["tp_trace"]))
        bins = np.searchsorted((1, 5, 10, 20, 40), lens, side="right")
        for c, v in zip(
            *np.nonzero(
                hist := np.bincount(cohort * 6 + bins, minlength=120).reshape(20, 6)
            ),
            strict=True,
        ):
            counts["row", int(c), "tp_count", f"bin{v} edges=(1,5,10,20,40)"] += int(
                hist[c, v]
            )
    if start != len(feature_keys):
        raise ValueError("Missing structural candidate rows")
    return [[*key, value] for key, value in sorted(counts.items())]


def prepare(folder, symbol, year, target):
    started = time.perf_counter()
    folder = folder / symbol / str(year)
    x, k = read_features(folder / "features.parquet", year)
    features_seconds = time.perf_counter() - started
    x["trade"], x["forward"] = read_labels(folder / "labels.parquet", x, k)
    label_seconds = time.perf_counter() - started - features_seconds
    stats_start = time.perf_counter()
    structure = structure_summary(folder / "structure_candidates.parquet", k)
    np.savez(target / "projection.npz", **x)
    return {
        "features_seconds": features_seconds,
        "labels_seconds": label_seconds,
        "structure_and_export_seconds": time.perf_counter() - stats_start,
        "rows": len(k),
        "structure": structure,
    }
