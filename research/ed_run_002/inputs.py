"""Qualified corrected inputs and annual projections."""

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from research.ed_run_001.analysis import year_start
from research.ed_run_001.data import OOS, sha256
from research.ed_run_001.detail_input import (
    IDENTITIES,
    KEYS,
    code,
    ints,
    keys,
    read_json,
    verify_inputs,
)

FEATURES = (
    "F01",
    "F02",
    "F03",
    "F04",
    "F05",
    "F06",
    "F07",
    "F08",
    "F09",
    "F10",
    "F11",
    "F12",
    "F13",
    "F15",
    "F16",
    "F17",
    "F19",
    "F20",
    "F21",
    "F22_1m",
    "F22_3m",
    "F22_5m",
    "F23",
    "decision_bid",
    "spread",
    "sl",
    "tp",
    "atr",
)


def qualified(config):
    a, b, direct = (Path(config[k]) for k in ("source_a", "source_b", "direct"))
    report = verify_inputs(a, config["a_zip_sha256"])
    if read_json(b / "input_verification.json") != report:
        raise ValueError("B does not attest to corrected A")
    with ZipFile(b / "ED-RUN-001-B-review.zip") as archive:
        if (
            sha256(b / "ED-RUN-001-B-review.zip") != config["b_zip_sha256"]
            or archive.testzip()
        ):
            raise ValueError("Corrected B archive failed validation")
        name = next(n for n in archive.namelist() if n.endswith("/run_manifest.json"))
        saved = json.loads(archive.read(name))
    if saved != read_json(b / "run_manifest.json") or saved["holdout_evaluated"]:
        raise ValueError("Invalid B run manifest")
    for name, expected in saved["artifacts"].items():
        if sha256(b / name) != expected:
            raise ValueError(f"Changed B output: {name}")
    direct_files = read_json(direct / "manifest.json")["files"]
    for name, record in direct_files.items():
        if sha256(direct / name) != record["sha256"]:
            raise ValueError(f"Changed direct input: {name}")
    report.update(
        b_zip_sha256=config["b_zip_sha256"],
        direct={k: v["sha256"] for k, v in direct_files.items()},
    )
    return report


def project(a, b, symbol, year, verified):
    source = a / symbol / str(year)
    cache = b / "cache" / symbol / str(year)
    marker = read_json(cache / "complete.json")
    for filename, expected in marker["artifacts"].items():
        if sha256(cache / filename) != expected:
            raise ValueError(
                f"Changed B projection artifact {symbol}/{year}/{filename}"
            )
    if marker["key"]["input"] != verified:
        raise ValueError(f"Projection is not from corrected A: {symbol}/{year}")
    with np.load(cache / "projection.npz") as npz:
        out = {
            n: npz[n]
            for n in ("at", "side", "cost", "pop", "score", "trade", "forward")
        }
    k = code([out[n] for n in ("at", "side", "cost", "pop")])
    if len(np.unique(k)) != len(k) or np.any(
        (out["at"] < year_start(year)) | (out["at"] >= min(OOS, year_start(year + 1)))
    ):
        raise ValueError("Duplicate key or evaluation date outside partition")
    feature_batches = pq.ParquetFile(source / "features.parquet").iter_batches(
        columns=[*KEYS, *FEATURES, "exclusion"],
    )
    feature_parts = {name: [] for name in (*FEATURES, "engine_exclusion")}
    offset = 0
    for batch in feature_batches:
        if not np.array_equal(code(keys(batch)), k[offset : offset + len(batch)]):
            raise ValueError("Feature keys differ from corrected B projection")
        offset += len(batch)
        for name in FEATURES:
            feature_parts[name].append(ints(batch[name]))
        feature_parts["engine_exclusion"].append(ints(pc.is_valid(batch["exclusion"])))
    if offset != len(k):
        raise ValueError("Unexpected feature count")
    out.update({name: np.concatenate(parts) for name, parts in feature_parts.items()})
    stride = len(IDENTITIES)
    slot = IDENTITIES.index(("structure", 60, None))
    batches = pq.ParquetFile(source / "labels.parquet").iter_batches(
        batch_size=stride * 8192,
        columns=[*KEYS, "method", "horizon", "invalid_reason", "sl", "tp"],
    )
    flags, geometry, offset = [], [], 0
    for batch in batches:
        subset = batch.take(np.arange(slot, len(batch), stride))
        if not np.array_equal(code(keys(subset)), k[offset : offset + len(subset)]):
            raise ValueError("Structure label keys differ")
        if not pc.all(pc.equal(subset["method"], "structure")).as_py() or not np.all(
            ints(subset["horizon"]) == 60
        ):
            raise ValueError("Unexpected structure label method or horizon")
        offset += len(subset)
        geometry.append(
            ints(
                pc.and_(
                    pc.and_(pc.is_valid(subset["sl"]), pc.is_valid(subset["tp"])),
                    pc.fill_null(
                        pc.not_equal(subset["invalid_reason"], "verified_closure"), True
                    ),
                )
            )
        )
        flags.append(
            ints(
                pc.fill_null(
                    pc.equal(subset["invalid_reason"], "structure_invalid_at_open"),
                    False,
                )
            )
        )
    if offset != len(k):
        raise ValueError("Unexpected structure label count")
    out["invalid_at_open"] = np.concatenate(flags)
    out["open_geometry_checked"] = np.concatenate(geometry)
    if np.any(out["invalid_at_open"] & ~out["open_geometry_checked"]):
        raise ValueError("Open-invalid label missing assessed geometry")
    return out
