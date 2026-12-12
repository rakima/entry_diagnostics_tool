"""Audited inputs and causal feature projection."""

import json
import tomllib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from research.ed_run_001.__main__ import reusable
from research.ed_run_001.analysis import year_start
from research.ed_run_001.data import OOS, sha256
from research.ed_run_001.detail_input import KEYS, code, ints, keys, read_json
from research.ed_run_002.strategy import conjunction, predicate, stages
from research.ed_run_003.__main__ import input_check

ROOT = Path("research/results")
A = ROOT / "ed-run-001-a-corrected"
E2 = ROOT / "ed-run-002"
E3 = ROOT / "ed-run-003"
OUTPUT = ROOT / "ed-run-004"
X1 = tuple(f"F{i:02}" for i in (*range(1, 10), 14, 15, 16, 19, 20, 21, 23)) + (
    "F22_1m",
    "F22_3m",
    "F22_5m",
)
FLAGS = (
    "B1",
    "B2",
    "B3",
    "B3-no-position",
    "K1",
    "K2",
    "K3",
    "R1",
    "R2",
    "R3",
    "prior_trend",
    "K2-no-market",
)
STATE2 = (
    "trend_start_bars",
    "pullback_start_bars",
    "b3_age",
    "b3_event",
    "gap",
    "start_unknown",
)
STATE3 = ("k_age", "r_age", "k_event", "r_event", "shock_age", "gap", "start_unknown")
X4 = (
    "B4",
    "K4",
    "R4",
    "feasible",
    "F10",
    "F11",
    "F12",
    "F13",
    "F17",
    "spread_atr",
    "stop_exists",
    "target_exists",
)
POINTS = (
    "トレンド",
    "押し目・戻りの形成",
    "SLの妥当性",
    "RR・TP到達可能性",
    "市場環境",
)
# Map JSON components by archived stable order, independent of JSON key ordering.
POINT_COLS = ("point_trend", "point_pullback", "point_sl", "point_rr", "point_market")
SETS = {
    "X1": X1,
    "X2": X1 + FLAGS,
    "X3": X1
    + FLAGS
    + tuple("e2_" + n for n in STATE2)
    + tuple("e3_" + n for n in STATE3),
}
SETS["X4"] = SETS["X3"] + X4
SETS.update(
    score=("score",),
    points=POINT_COLS,
    X1_points=X1 + POINT_COLS,
    X1_score=X1 + ("score",),
)
SETS["X3_shared"] = SETS["X3"] + ("side", "instrument")
STRINGS = {"e2_b3_age", "e2_b3_event", "e3_k_event", "e3_r_event"}


def verify():
    cfg = tomllib.loads(
        Path("research/config/ed-run-003.toml").read_text(encoding="utf-8")
    )
    base = tomllib.loads(Path(cfg["base_config"]).read_text(encoding="utf-8"))
    inputs = input_check(cfg, base)
    archive = E3 / "ED-RUN-003-review.zip"
    digest = sha256(archive)
    if digest != "7b56829cba7e422d94d041e57952cf18ea2e9906a01444c58fb8705a7dd23dcf":
        raise ValueError("ED003 archive differs")
    with ZipFile(archive) as z:
        if z.testzip():
            raise ValueError("CRC validation failed")
        run = json.loads(z.read(f"{E3.as_posix()}/manifest.json"))
    if run != read_json(E3 / "manifest.json") or run["holdout_evaluated"]:
        raise ValueError("ED003 provenance differs")
    if any(sha256(E3 / n) != v for n, v in run["outputs"].items()):
        raise ValueError("ED003 output hash differs")
    for symbol in ("US100", "JP225"):
        prev = None
        for year in range(2021, 2026):
            p = E3 / symbol / str(year)
            files = [p / n for n in ("episodes.parquet", "stats.json", "state.json")]
            if not reusable(
                p / "complete.json",
                {
                    "run": run["run_key"],
                    "symbol": symbol,
                    "year": year,
                    "previous_state": prev,
                },
                files,
            ):
                raise ValueError(f"ED003 partition differs: {symbol}/{year}")
            prev = sha256(files[-1])
    return {**inputs, "ed003_archive": digest}


def annual(symbol, year):
    if year not in range(2021, 2026):
        raise ValueError("Year enters final OOS or outside preregistration")
    file = E2 / symbol / str(year) / "projection.npz"
    a = A / symbol / str(year) / "features.parquet"
    cols = [*KEYS, "candidate_id", "F14", "m0_component_scores"]
    raw = pq.read_table(a, columns=cols)
    sub = raw.filter(pc.equal(raw["scenario"], "C2"))
    with np.load(file) as p:
        eligible = p["cost"] == 2
        full_at = p["at"]
        k = code([p[n][eligible] for n in ("at", "side", "cost", "pop")])
        if len(k) != len(np.unique(k)) or not np.array_equal(k, code(keys(sub))):
            raise ValueError("Corrected A and ED002 candidate keys differ")
        if np.any(
            (full_at < year_start(year)) | (full_at >= min(OOS, year_start(year + 1)))
        ):
            raise ValueError("Invalid time or OOS exposure")
        out = []
        for side, direction in enumerate(("BUY", "SELL")):
            for pop, mode in enumerate(("P", "S")):
                sel = (p["side"] == side) & (p["pop"] == pop)
                current = sel & eligible
                at = p["at"][current]
                cols0 = set(
                    X1
                    + (
                        "score",
                        "F10",
                        "F11",
                        "F12",
                        "F13",
                        "F17",
                        "sl",
                        "tp",
                        "atr",
                        "spread",
                        "decision_bid",
                        "F03",
                        "F04",
                    )
                )
                x = {n: p[n][current] for n in cols0 if n != "F14"}
                x["F14"] = ints(sub["F14"])[current[eligible]]
                x["at"] = at
                x["direction"] = np.full(len(at), side, dtype=np.int8)
                x["side"] = x["direction"]
                x["instrument"] = np.full(len(at), symbol == "JP225", dtype=np.int8)
                ids = np.asarray(sub["candidate_id"].to_pylist())[current[eligible]]
                if len(np.unique(ids)) != len(ids):
                    raise ValueError("Duplicate candidate ID within cohort")
                x["id"] = ids
                points = [
                    json.loads(q) if q else {}
                    for q in np.asarray(sub["m0_component_scores"].to_pylist())[
                        current[eligible]
                    ]
                ]
                for target, source in zip(POINT_COLS, POINTS, strict=True):
                    x[target] = np.array([q.get(source, np.nan) for q in points])
                for c in range(5):
                    mask = sel & (p["cost"] == c)
                    if not np.array_equal(p["at"][mask], at):
                        raise ValueError("Cost label keys differ")
                    x[f"trade{c}"] = p["trade"][mask]
                main = (p["cost"] == 2) & (p["pop"] == 0)
                x["forward"] = (
                    p["forward"][current[main]]
                    if pop == 0
                    else np.full((len(at), 5, 5), np.nan)
                )
                s = stages(x, side)
                x.update({n: v for n, v in s.items() if n in FLAGS or n in X4})
                filters = [("direction", "=", direction), ("population", "=", mode)]
                t2 = pq.read_table(
                    E2 / symbol / str(year) / "episodes.parquet", filters=filters
                )
                t3 = pq.read_table(
                    E3 / symbol / str(year) / "episodes.parquet", filters=filters
                )
                for prefix, t, columns in (("e2_", t2, STATE2), ("e3_", t3, STATE3)):
                    if not np.array_equal(t["decision_time"].to_numpy(), at):
                        raise ValueError("Episode candidate keys differ")
                    for n in columns:
                        if prefix + n in STRINGS:
                            x[prefix + n] = np.array(
                                [
                                    v if v is not None else "__missing__"
                                    for v in t[n].to_pylist()
                                ]
                            )
                        else:
                            x[prefix + n] = t[n].to_numpy(zero_copy_only=False)
                for n in ("K2", "R1", "R2"):
                    x[n] = t3[n.lower() + "_current"].to_numpy()
                atr = x["atr"]
                x["spread_atr"] = x["spread"] / atr
                x["stop_exists"] = np.isfinite(x["sl"])
                x["target_exists"] = np.isfinite(x["tp"])
                x["distance"] = t3["distance"].to_numpy()
                x["body"] = t3["body"].to_numpy()
                x["prior_distance"] = t3["prior_distance"].to_numpy()
                out.append((side, mode, x))
    return out


def complete_features(x):
    at = x["at"]

    def prev(n):
        return np.r_[np.nan, np.where(np.diff(at) == 300, x[n][:-1], np.nan)]

    arr, slope = prev("F01"), prev("F02")
    against = conjunction(
        predicate(arr, lambda v: v == -1), predicate(slope, lambda v: v < 0)
    )
    aligned = conjunction(
        predicate(arr, lambda v: v == 1), predicate(slope, lambda v: v > 0)
    )
    x["prior_trend"] = np.select(
        [against == 1, aligned == 1, (against == -1) | (aligned == -1)],
        [-2, 1, -1],
        default=0,
    )
    x["K1"] = np.where(against >= 0, 1 - against, -1)
    x["K2-no-market"] = conjunction(
        predicate(x["distance"], lambda v: v > 0),
        predicate(x["prior_distance"], lambda v: v >= 0),
    )
    expected = conjunction(x["K1"], x["K2-no-market"])
    if not np.array_equal(expected[1:], x["K2"][1:]):
        raise ValueError("Breakout projection differs from archived K2")
    x["K3"] = conjunction(
        x["K2"],
        predicate(x["distance"] / prev("atr"), lambda v: (v > 0) & (v <= 0.5)),
        predicate(x["body"], lambda v: v >= 0.5),
    )
    x["R3"] = conjunction(
        x["R2"],
        predicate(x["F22_3m"], lambda v: v > 0),
        predicate(x["F19"], lambda v: v <= 0),
    )
    x["R4"] = conjunction(x["R3"], x["feasible"])
    x["K4"] = conjunction(x["K3"], x["feasible"])
    return x
