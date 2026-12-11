"""Bounded ED-RUN-001-PILOT-02 comparison using the frozen D0 products."""

import json
import math
import os
import time
import tomllib
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from entry_diagnostics_tool.config import load_settings

from .__main__ import parquet_rows, save_json, write_csv
from .analysis import FOLDS, score_bucket
from .data import OHLC, PERIODS, Candle, read_minutes, sha256
from .features import FEATURE_IDS, BarBook, feature_rows
from .labels import label_rows

DATA = Path("research/data/processed")
RESULTS = Path("research/results")
D0 = RESULTS / "ed-run-001-pilot"
OUT = RESULTS / "ed-run-001-pilot-02" / "run"
DIRECT = DATA / "ed-run-001-pilot-02-direct"
CONFIG = RESULTS / "ed-run-001-preflight" / "pilot-proposal.toml"
D0_HASH = "f7c12a2590c7b6684ca1e1b64470d821beb4e0c4e69a88f17a9e83f3b97109c8"
SYMBOLS = ("US100", "JP225")
VARIANTS = ("D0", "D1-A", "D1-B", "D2-A", "D2-B", "D3-A", "D3-B")


def epoch(text):
    return int(datetime.fromisoformat(text).timestamp())


START = epoch("2022-12-01T00:00:00+00:00")
END = epoch("2023-02-01T00:00:00+00:00")
OBSERVED = tuple(
    (epoch(left), epoch(right))
    for left, right in (
        ("2022-12-24T07:00:00+09:00", "2022-12-27T08:00:00+09:00"),
        ("2022-12-31T07:00:00+09:00", "2023-01-03T08:00:00+09:00"),
    )
)


def load_direct(folder, symbol, manifest):
    result = {}
    for frame, width in PERIODS.items():
        name = f"{symbol}-{frame}.parquet"
        path = folder / name
        meta = manifest["files"][name]
        if (meta["symbol"], meta["frame"], meta["price_basis"], meta["sha256"]) != (
            symbol,
            frame,
            "Bid",
            sha256(path),
        ):
            raise ValueError(f"Direct data provenance mismatch: {name}")
        bars = []
        for row in parquet_rows(path):
            opened, closed = row["open_time"], row["close_time"]
            o, h, low, c = (row[key] for key in OHLC)
            if (
                opened % width
                or closed != opened + width
                or closed > END
                or (bars and bars[-1].bar_close_time > opened)
                or not all(math.isfinite(x) and x > 0 for x in (o, h, low, c))
                or not low <= min(o, c) <= max(o, c) <= h
            ):
                raise ValueError(f"Invalid direct interval or OHLC: {name} {opened}")
            # Coverage 1 means an accepted native bar. M1 coverage remains in the audit.
            bars.append(
                Candle(opened, closed, o, h, low, c, width // 60, 0, 1, 0, False)
            )
        if len(bars) != meta["rows"]:
            raise ValueError(f"Direct count mismatch: {name}")
        result[frame] = tuple(bars)
    return result


def agreement(native, generated, tick):
    counts = Counter()
    for frame in PERIODS:
        indexed = {bar.bar_open_time: bar for bar in generated[frame]}
        for bar in native[frame]:
            if not START <= bar.bar_open_time < END:
                continue
            other = indexed.pop(bar.bar_open_time, None)
            state = "no_m1_bar"
            coverage, gap = "", ""
            if other:
                state = (
                    "match"
                    if all(
                        abs(getattr(bar, key) - getattr(other, key)) <= tick * 1e-6
                        for key in OHLC
                    )
                    else "ohlc_mismatch"
                )
                coverage, gap = other.coverage_ratio, other.max_internal_gap
            counts[frame, coverage, gap, state] += 1
        counts[frame, "", "", "no_direct_bar"] += sum(
            START <= opened < END for opened in indexed
        )
    return [
        {
            "frame": frame,
            "m1_coverage": coverage,
            "internal_gap": gap,
            "outcome": state,
            "count": n,
        }
        for (frame, coverage, gap, state), n in counts.items()
    ]


def eligible(label):
    return label["label_end"] <= END and FOLDS[0].role(
        label["decision_time"], label["label_end"]
    ) in {"train", "validation"}


def baseline(label):
    if label["data_discontinuity"] and label.get("entry_time") is not None:
        return False, "missing_minute"
    return label["label_valid"], label.get("invalid_reason")


def regimes(row):
    atr = row.get("F15")
    trend, slope = row.get("F01"), row.get("F02")
    return (
        "missing"
        if atr is None
        else "low"
        if atr < 0.6
        else "high"
        if atr > 1.8
        else "normal",
        "missing"
        if trend is None or slope is None
        else "aligned"
        if trend * slope > 0
        else "unaligned_or_range",
    )


class Summary:
    def __init__(self, variant, symbol):
        self.variant, self.symbol = variant, symbol
        self.features, self.labels, self.regimes, self.exits = (
            Counter(),
            Counter(),
            Counter(),
            Counter(),
        )
        self.distribution = defaultdict(list)
        self.scored = defaultdict(set)

    def feature(self, row, period, hour, cohort):
        key = (
            row["population"],
            row["direction"],
            row["scenario"],
            period,
            hour,
            cohort,
        )
        score = row.get("m0_partial_score_normalized")
        outcome = row.get("exclusion") or "scored"
        self.features[(*key, outcome, score_bucket(score))] += 1
        if score is not None:
            self.scored[row["population"], row["direction"], row["scenario"]].add(
                row["decision_time"]
            )

    def label(self, label, feature, period, cohort, fixed, strata):
        is_eligible, nominal_valid, nominal_reason = fixed
        key = (
            label["population"],
            label["direction"],
            label["scenario"],
            period,
            cohort,
            label["horizon"],
            label["method"],
            label.get("target_atr"),
        )
        valid, reason = (label["label_valid"], label.get("invalid_reason"))
        if self.variant.startswith("D2"):
            valid, reason = nominal_valid, nominal_reason
        if not is_eligible:
            valid, reason = False, "purged"
        self.labels[(*key, "valid" if valid else reason)] += 1
        if label["scenario"] == "C2":
            self.regimes[(*key, *strata, "valid" if valid else "invalid")] += 1
            if label["method"] == "forward" and label["horizon"] == 60:
                for name in FEATURE_IDS:
                    if feature.get(name) is not None:
                        self.distribution[(*key[:5], name, "all")].append(feature[name])
                        if valid:
                            self.distribution[(*key[:5], name, "valid")].append(
                                feature[name]
                            )
        if label["method"] != "forward" and is_eligible:
            if valid:
                holding = label["holding_minutes"]
                bucket = bisect_right((5, 15, 30, 60), holding)
                self.exits[
                    (
                        *key,
                        label["exit_reason"],
                        bucket,
                        "common" if nominal_valid else "post_exit_missing",
                    )
                ] += 1
            else:
                self.exits[(*key, reason, None, "unresolved")] += 1

    def finish(self, folder):
        columns = ("population", "side", "scenario", "month", "cohort")
        label_cols = (*columns, "horizon", "method", "target")
        for name, counter, fields in (
            (
                "features",
                self.features,
                (*columns[:4], "hour_jst", "cohort", "outcome", "score_band"),
            ),
            ("labels", self.labels, (*label_cols, "outcome")),
            (
                "regimes",
                self.regimes,
                (*label_cols, "atr_group", "trend_proxy", "outcome"),
            ),
            (
                "exits",
                self.exits,
                (
                    *label_cols,
                    "exit_or_invalid_reason",
                    "holding_bucket",
                    "eligibility",
                ),
            ),
        ):
            write_csv(
                folder / f"{self.variant}-{self.symbol}-{name}.csv",
                [
                    dict(zip((*fields, "count"), (*key, value), strict=True))
                    for key, value in counter.items()
                ],
            )
        write_csv(
            folder / f"{self.variant}-{self.symbol}-distribution.csv",
            [
                dict(
                    zip((*columns, "feature", "sample"), key, strict=True),
                    count=len(values),
                    mean=math.fsum(values) / len(values),
                    minimum=min(values),
                    maximum=max(values),
                )
                for key, values in self.distribution.items()
            ],
        )
        return [[*key, sorted(values)] for key, values in self.scored.items()]


def d0_paths(symbol, kind):
    return tuple(
        D0 / f"{kind}.parquet" / f"{symbol}-{year}.parquet" for year in (2022, 2023)
    )


def utc_parts(at):
    moment = datetime.fromtimestamp(at, UTC)
    return moment.strftime("%Y-%m"), (moment.hour + 9) % 24


def prepared_minutes(cfg, symbol):
    periods = tuple(
        (epoch(row["start"]), epoch(row["end"]), row["offset_seconds"])
        for row in cfg["data"]["periods"]
    )
    return list(
        read_minutes(
            Path(cfg["inputs"][symbol]), cfg["data"]["time_basis"], periods, END
        )
    )


def worker(symbol, mode, key):
    start = time.perf_counter()
    folder = OUT / f"{symbol}-{mode}"
    folder.mkdir(exist_ok=True)
    done = folder / "done.json"
    if done.exists():
        cached = json.loads(done.read_text(encoding="utf-8"))
        if cached["key"] == key and all(
            (folder / name).is_file() and sha256(folder / name) == digest
            for name, digest in cached["files"].items()
        ):
            print(f"cached {symbol} {mode}", flush=True)
            return cached
    cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    columns = (
        ["decision_time"]
        if mode != "frozen"
        else [
            "decision_time",
            "population",
            "direction",
            "scenario",
            "exclusion",
            "m0_partial_score_normalized",
            *FEATURE_IDS,
        ]
    )
    frozen_rows = (
        row
        for path in d0_paths(symbol, "features")
        for row in parquet_rows(path, columns)
    )
    frozen = (
        {
            (
                row["decision_time"],
                row["population"],
                row["direction"],
                row["scenario"],
            ): row
            for row in frozen_rows
        }
        if mode == "frozen"
        else {}
    )
    times = (
        {at for at, *_ in frozen}
        if frozen
        else {row["decision_time"] for row in frozen_rows}
    )
    if not times or not all(START <= at < END for at in times):
        raise ValueError("D0 candidate scope mismatch")
    parts = {at: utc_parts(at) for at in times}
    variants = {
        "frozen": ("D0",),
        "m1": ("D1-B",),
        "direct-a": ("D2-A", "D3-A"),
        "direct-b": ("D2-B", "D3-B"),
    }[mode]
    summaries = [Summary(v, symbol) for v in variants]
    if mode == "frozen":
        summary = summaries[0]
        strata = {key: regimes(row) for key, row in frozen.items()}
        for (at, *_), row in frozen.items():
            summary.feature(row, *parts[at], "frozen")
        for path in d0_paths(symbol, "labels"):
            for label in parquet_rows(path, LABEL_COLUMNS):
                at = label["decision_time"]
                item = (at, label["population"], label["direction"], label["scenario"])
                fixed = eligible(label), label["label_valid"], label["invalid_reason"]
                summary.label(
                    label, frozen[item], parts[at][0], "frozen", fixed, strata[item]
                )
    else:
        minutes = prepared_minutes(cfg, symbol)
        direct = mode.startswith("direct")
        observed = OBSERVED if mode in {"m1", "direct-b"} else ()
        market = cfg["market"][symbol]
        verified = tuple(
            (epoch(g["start"]), epoch(g["end"]))
            for g in market.get("verified_closures", ())
        )
        native = (
            load_direct(
                DIRECT, symbol, json.loads((DIRECT / "manifest.json").read_text())
            )
            if direct
            else None
        )
        if direct and mode == "direct-a":
            generated = BarBook(minutes, cfg["data"]["long_gap_minutes"] * 60)
            write_csv(
                folder / "ohlc_audit.csv",
                agreement(native, generated.candles, market["tick_size"]),
            )
        book = BarBook(
            minutes,
            cfg["data"]["long_gap_minutes"] * 60,
            verified_closures=verified,
            observed_gaps=observed,
            direct_candles=native,
        )
        write_csv(
            folder / "gaps.csv",
            [
                {"resume_utc": at, "classification": state}
                for at, state in book.gaps.items()
            ],
        )
        settings = load_settings()
        exec_cfg = cfg["execution"]
        coverages = [1.0] if direct else cfg["data"]["coverage"]
        for coverage in coverages:
            features = feature_rows(
                book,
                symbol,
                settings,
                coverage,
                exec_cfg["spread_atr"],
                market["tick_size"],
                START,
                END,
            )
            for row in features:
                at = row["decision_time"]
                period, hour = parts.get(at) or utc_parts(at)
                cohort = "frozen" if at in times else "new_direct_time"
                strata = regimes(row)
                populations = (
                    [f"coverage_{value:.3f}" for value in cfg["data"]["coverage"]]
                    if direct
                    else [row["population"]]
                )
                for population in populations:
                    row["population"] = population
                    for summary in summaries:
                        summary.feature(row, period, hour, cohort)
                for label in label_rows(
                    row,
                    book.minutes,
                    exec_cfg["commission"],
                    exec_cfg["slippage"],
                    END,
                    until_exit=direct,
                    blocked_gaps=(*verified, *OBSERVED),
                ):
                    fixed = eligible(label), *baseline(label)
                    for population in populations:
                        label["population"] = population
                        for summary in summaries:
                            summary.label(label, row, period, cohort, fixed, strata)
    computed = time.perf_counter()
    scored = {summary.variant: summary.finish(folder) for summary in summaries}
    entry = {
        "key": key,
        "symbol": symbol,
        "mode": mode,
        "scored": scored,
        "compute_seconds": round(computed - start, 3),
        "export_seconds": round(time.perf_counter() - computed, 3),
        "files": {path.name: sha256(path) for path in sorted(folder.glob("*.csv"))},
    }
    save_json(done, entry)
    print(f"finished {symbol} {mode}: {entry['compute_seconds']:.1f}s", flush=True)
    return entry


LABEL_COLUMNS = [
    "decision_time",
    "population",
    "direction",
    "scenario",
    "label_end",
    "horizon",
    "method",
    "target_atr",
    "label_valid",
    "invalid_reason",
    "entry_time",
    "holding_minutes",
    "exit_reason",
    "data_discontinuity",
]


def main():
    started = time.perf_counter()
    if sha256(D0 / "ED-RUN-001-PILOT-review.zip") != D0_HASH:
        raise ValueError("Frozen D0 ZIP digest mismatch")
    OUT.mkdir(exist_ok=True)
    sources = [CONFIG, DIRECT / "manifest.json", *(DIRECT.glob("*.parquet"))]
    for symbol in SYMBOLS:
        sources += [
            Path(frozen)
            for kind in ("features", "labels")
            for frozen in d0_paths(symbol, kind)
        ]
    cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    sources += [Path(cfg["inputs"][symbol]) for symbol in SYMBOLS]
    sources += list(Path(__file__).parent.glob("*.py"))
    sources += list(Path("src/entry_diagnostics_tool").glob("*.py"))
    sources += [Path("src/entry_diagnostics_tool/default.toml")]
    key = {path.as_posix(): sha256(path) for path in sorted(sources)}
    for symbol in SYMBOLS:
        for year in (2022, 2023):
            marker = json.loads(
                (D0 / f"{symbol}-{year}.json").read_text(encoding="utf-8")
            )
            for name, digest in marker["artifacts"].items():
                if key[(D0 / name).as_posix()] != digest:
                    raise ValueError(f"Frozen D0 partition digest mismatch: {name}")
        if cfg["market"][symbol].get("verified_closures"):
            raise ValueError(
                "D1-A alias requires the frozen pilot with no verified closures"
            )
    jobs = [
        (symbol, mode)
        for mode in ("direct-b", "m1", "direct-a", "frozen")
        for symbol in SYMBOLS
    ]
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        measured = [pool.submit(worker, symbol, mode, key) for symbol, mode in jobs]
        entries = [result.result() for result in measured]
    overlap = []
    for symbol in SYMBOLS:
        sets = {
            variant: {tuple(row[:3]): set(row[3]) for row in records}
            for item in entries
            if item["symbol"] == symbol
            for variant, records in item["scored"].items()
        }
        sets["D1-A"] = sets["D0"]
        for group in sorted(set().union(*(items.keys() for items in sets.values()))):
            subsets = {variant: sets[variant].get(group, set()) for variant in VARIANTS}
            common = set.intersection(*subsets.values())
            for variant, candidates in subsets.items():
                overlap.append(
                    {
                        "symbol": symbol,
                        "population": group[0],
                        "side": group[1],
                        "scenario": group[2],
                        "variant": variant,
                        "scored": len(candidates),
                        "common_all": len(common),
                        "common_d0": len(candidates & subsets["D0"]),
                        "new_vs_d0": len(candidates - subsets["D0"]),
                        "lost_vs_d0": len(subsets["D0"] - candidates),
                    }
                )
    write_csv(OUT / "scored_overlap.csv", overlap)
    save_json(
        OUT / "execution.json",
        {
            "run": "ED-RUN-001-PILOT-02",
            "window": [START, END],
            "observed_gaps": OBSERVED,
            "D0_zip_sha256": D0_HASH,
            "D1-A": "D0 alias, confirmed coverage of the two gaps absent",
            "inputs_and_code": key,
            "wall_seconds": round(time.perf_counter() - started, 3),
            "tasks": [
                {k: v for k, v in item.items() if k not in {"scored", "key"}}
                for item in entries
            ],
        },
    )


if __name__ == "__main__":
    main()
