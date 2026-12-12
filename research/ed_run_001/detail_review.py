"""Review the completed ED-RUN-001-B outputs and package aggregate artifacts."""

import argparse
import math
import time
import tomllib
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .__main__ import get_git_commit, save_json, write_csv
from .data import sha256
from .detail_analysis import RAW_TO_SCORE, load_project, read_csv
from .detail_input import (
    FEATURES,
    KEYS,
    NAME_ORDER,
    SYMBOLS,
    YEARS,
    ints,
    keys,
    read_json,
)
from .detail_report import assessment, number
from .detail_stats import distribution

SPEC = Path("docs/research/ed-run-001-detail.md")
CONFIG = Path("research/config/ed-run-001-detail.toml")


def grouped_structure(root, out):
    started = time.perf_counter()
    table = []
    columns = [
        *KEYS,
        *(
            f"sl_trace.{name}"
            for name in ("status", "distance", "atr_ratio", "risk_atr_after_cost")
        ),
        *(
            f"tp_trace.list.element.{name}"
            for name in (
                "status",
                "origin",
                "distance",
                "atr_ratio",
                "rr_after_cost",
                "obstacle_strength",
            )
        ),
    ]
    for symbol in SYMBOLS:
        for year in YEARS:
            counts = Counter()
            path = root / symbol / str(year) / "structure_candidates.parquet"
            for b in pq.ParquetFile(path).iter_batches(
                batch_size=4096, columns=columns
            ):
                _, side, cost, mode = keys(b)
                group = side * 10 + cost * 2 + mode
                for kind, rows, cohorts, specifications in (
                    (
                        "SL",
                        b["sl_trace"],
                        group,
                        {
                            "distance": (0, 5, 10, 25, 50, 100, 250),
                            "atr_ratio": (0, 0.75, 1, 2, 3, 5),
                            "risk_atr_after_cost": (0, 0.75, 1, 2, 3, 5),
                        },
                    ),
                    (
                        "TP",
                        pc.list_flatten(b["tp_trace"]),
                        group[ints(pc.list_parent_indices(b["tp_trace"]))],
                        {
                            "distance": (0, 5, 10, 25, 50, 100, 250),
                            "atr_ratio": (0, 0.75, 1, 2, 3, 5),
                            "rr_after_cost": (0, 1, 2, 3),
                            "obstacle_strength": (0.65,),
                        },
                    ),
                ):
                    statuses = ("adopted", "rejected", "absent")
                    status = np.zeros(len(rows), dtype=np.int16)
                    for i, v in enumerate(statuses, 1):
                        status[
                            ints(pc.fill_null(pc.equal(rows.field("status"), v), False))
                        ] = i
                    origin = (
                        ints(
                            pc.fill_null(
                                pc.equal(rows.field("origin"), "research_only_no_sl"),
                                False,
                            )
                        )
                        if kind == "TP"
                        else np.zeros(len(rows), dtype=bool)
                    )
                    for field, edges in specifications.items():
                        values = ints(rows.field(field))
                        target = np.where(
                            np.isfinite(values),
                            np.searchsorted(edges, values, side="right") + 1,
                            0,
                        )
                        length = len(edges) + 2
                        flat = (
                            (cohorts.astype(np.int32) * 4 + status) * 2 + origin
                        ) * length + target
                        hist = np.bincount(flat, minlength=20 * 8 * length).reshape(
                            20, 4, 2, length
                        )
                        for c, st, orig, i in zip(*np.nonzero(hist), strict=True):
                            counts[
                                kind, int(c), int(st), int(orig), field, int(i), edges
                            ] += int(hist[c, st, orig, i])
            table.extend(
                {
                    "symbol": symbol,
                    "year": year,
                    "kind": kind,
                    "side": ("BUY", "SELL")[c // 10],
                    "scenario": f"C{c % 10 // 2}",
                    "mode": ("P", "S")[c % 2],
                    "status": ("not_evaluated", "adopted", "rejected", "absent")[st],
                    "origin": "research_only_no_sl"
                    if orig
                    else "engine_rules_or_unavailable",
                    "field": field,
                    "bucket": "missing" if not i else i - 1,
                    "edges": str(edges),
                    "count": n,
                }
                for (kind, c, st, orig, field, i, edges), n in sorted(counts.items())
            )
            print(f"structure subgroups {symbol}/{year}", flush=True)
    write_csv(out / "structure_candidate_conditioned.csv", table)
    return time.perf_counter() - started


def check_structure(root, out):
    keys_ = ("symbol", "year", "mode", "kind", "status")
    expected = Counter()
    for r in read_csv(root / "structure_summary.csv"):
        expected[tuple(r[n] for n in keys_)] += int(r["count"])
    actual = Counter()
    for r in read_csv(out / "structure_candidate_summary.csv"):
        if (
            r["field"] == "status"
            and r["bucket"] != "null"
            and r["kind"] in ("SL", "TP")
        ):
            key = tuple(r[n] if n != "status" else r["bucket"] for n in keys_)
            actual[key] += int(r["count"])
    if actual != expected:
        raise ValueError("Structure counts differ from qualified A aggregates")
    save_json(
        out / "a_structure_reconciliation.json",
        {"groups": len(actual), "matches": True},
    )


def evidence_index(out):
    effects = list(read_csv(out / "effect_sizes.csv"))
    features = list(read_csv(out / "feature_bucket_summary.csv"))
    correlations = list(read_csv(out / "feature_correlation_spearman.csv"))
    selection = []
    links = []
    for symbol in SYMBOLS:
        for side in ("BUY", "SELL"):
            cohort = [r for r in effects if (r["symbol"], r["side"]) == (symbol, side)]
            x = [r for r in correlations if (r["symbol"], r["side"]) == (symbol, side)]
            for name in sorted({r["feature"] for r in features}):
                standalone = [
                    r for r in cohort if r["comparison"] == f"{name}:top_vs_bottom"
                ]
                conditional = [
                    r
                    for r in cohort
                    if r["comparison"].startswith(name + ":")
                    and r["trend_layer"]
                    and r["hypothesis"]
                ]
                stand = assessment("H03", standalone)
                cond = assessment("H03", conditional)
                neighbors = defaultdict(set)
                for r in x:
                    if (
                        name not in (r["left"], r["right"])
                        or abs(number(r, "correlation")) < 0.7
                    ):
                        continue
                    if not math.isfinite(number(r, "correlation")):
                        continue
                    neighbor = r["left"] if r["right"] == name else r["right"]
                    if neighbor.startswith("F"):
                        neighbors[neighbor].add(r["fold"])
                recurrent = ";".join(
                    sorted(n for n, found in neighbors.items() if len(found) >= 2)
                )
                selection.append(
                    {
                        "symbol": symbol,
                        "side": side,
                        "feature": name,
                        "single_screen": stand["decision"],
                        "same_trend_screen": cond["decision"],
                        "overlap_candidates_abs_rho_0_7": recurrent,
                        "single_adequate_cells": stand["adequate_cells"],
                        "conditional_adequate_cells": cond["adequate_cells"],
                        "f18_unassessed": name == "F18",
                    }
                )
            for r in cohort:
                if r["hypothesis"]:
                    links.append(r)
    write_csv(out / "feature_evidence_screen.csv", selection)
    write_csv(out / "hypothesis_effect_detail.csv", links)
    return selection


def csv_counts(path):
    return sum(1 for _ in read_csv(path))


def exact_score_groups(out):
    rows = []
    from .analysis import FOLDS
    from .features import utc

    for symbol in SYMBOLS:
        for fold in FOLDS:
            with load_project(out, symbol, utc(fold.split).year) as source:
                main = (source["pop"] == 0) & (source["cost"] == 2)
                at, side = source["at"][main], source["side"][main]
                raw, points, maxima = source["raw"], source["points"], source["maxima"]
            for direction in (0, 1):
                fold_mask = (at + 3600 <= fold.end) & (side == direction)
                for feature, links in RAW_TO_SCORE.items():
                    values = raw[:, FEATURES.index(feature)]
                    for name in links:
                        j = NAME_ORDER.index(name)
                        scores = points[:, j]
                        counts = Counter(scores[fold_mask & np.isfinite(scores)])
                        # Preserve zero, maximum, and the eight most frequent exact point values.
                        tie_values = {
                            0.0,
                            *maxima[fold_mask & np.isfinite(maxima[:, j]), j],
                        }
                        ordered = sorted(
                            counts, key=lambda value: (-counts[value], value)
                        )
                        for value in sorted(tie_values | set(ordered[:8])):
                            if counts[value] > 1:
                                rows.append(
                                    {
                                        "symbol": symbol,
                                        "side": ("BUY", "SELL")[direction],
                                        "fold": fold.name,
                                        "feature": feature,
                                        "item": name,
                                        "exact_points": value,
                                        "point_group_n": counts[value],
                                        **distribution(
                                            values[fold_mask & (scores == value)]
                                        ),
                                    }
                                )
    write_csv(out / "same_exact_score_feature.csv", rows)


def observed_report(out):
    rows = list(read_csv(out / "effect_sizes.csv"))
    sect = ["", "## 結果の要点", ""]
    split = [r for r in rows if r["comparison"] == "55-65_vs_75-100"]
    good = [r for r in split if r["common_support"] == "adequate_weeks"]
    pos = sum(number(r, "mean_r_diff_low") > 0 for r in good)
    neg = sum(number(r, "mean_r_diff_high") < 0 for r in good)
    sect.append(
        f"- 55–65対75–100では共通観測週20以上の比較が{len(good)}/{len(split)}セル。"
        f"区間が0を除いた方向は55–65側{pos}セル、75–100側{neg}セル。"
        "全体の差と同一相場環境内の差を別に評価した。"
    )
    for item in ("closed_reversal", "retracement", "rsi"):
        c = [
            r
            for r in read_csv(out / "score_component_summary.csv")
            if r["item"] == item and r["point_band"] == "0"
        ]
        if c:
            z = [number(r, "zero_rate") for r in c]
            f = [number(r, "full_rate") for r in c]
            sect.append(
                f"- {item} のFold別0点率は{min(z):.1%}～{max(z):.1%}、満点率は"
                f"{min(f):.1%}～{max(f):.1%}。同一点内の生値幅を same_exact_score_feature.csv に保存。"
            )
    correlated = defaultdict(list)
    for r in read_csv(out / "feature_correlation_spearman.csv"):
        if (r["left"], r["right"]) == ("trend", "pullback"):
            correlated[r["symbol"], r["side"]].append(number(r, "correlation"))
    for (symbol, side), values in sorted(correlated.items()):
        sect.append(
            f"- {symbol} {side} のトレンド点と押し目点のSpearmanはFold間で"
            f"{min(values):.3f}～{max(values):.3f}。"
        )
    h03 = [
        r
        for r in rows
        if r["hypothesis"] == "H03" and r["common_support"] == "adequate_weeks"
    ]
    sect.append(
        f"- H03で共通観測週が足りる比較は{len(h03)}件。"
        "局所的な効果はあるが、事前登録の支持判定を満たす反復はなかった。"
    )
    return sect


def package(out, root, rebuild_structure, *, config_path=CONFIG):
    measured = out / "review_performance.json"
    mark = out / "structure_candidate_conditioned.csv"
    if rebuild_structure or not (mark.exists() and measured.exists()):
        duration = grouped_structure(root, out)
        save_json(
            measured,
            {
                "conditioned_structure_seconds": duration,
                "artifact_sha256": sha256(mark),
            },
        )
    elif read_json(measured)["artifact_sha256"] != sha256(mark):
        raise ValueError("Conditional structure output hash differs")
    check_structure(root, out)
    screened = evidence_index(out)
    exact_score_groups(out)
    resources = list(read_csv(out / "resource_samples.csv"))
    run = read_json(out / "run_manifest.json")
    runtime = {
        "projection_seconds": sum(
            sum(v for k, v in r.items() if k.endswith("_seconds"))
            for r in read_json(out / "projection_performance.json")
        ),
        "full_detail_invocation_seconds": run["run_seconds"],
        "unit_seconds": sum(x["seconds"] for x in run["units"]),
        "merge_and_report_seconds": run["merge_and_report_seconds"],
        "analysis_peak_working_set_bytes_observed": max(
            (int(r["peak_working_set_bytes"]) for r in resources), default=None
        ),
        **read_json(measured),
        "projection_memory_probe": read_json(out / "projection_memory_probe.json")
        if (out / "projection_memory_probe.json").exists()
        else None,
    }
    save_json(out / "runtime_summary.json", runtime)
    report = (out / "research_report.md").read_text(encoding="utf-8")
    additions = [
        "",
        "## 探索的な特徴量スクリーニング",
        "",
        "単独と同一トレンド層の反復方向を別々に記録。相関による重複候補は独立列。",
        "反復比較の候補一覧は feature_evidence_screen.csv を参照。",
        "",
    ]
    for symbol in SYMBOLS:
        for side in ("BUY", "SELL"):
            rows = [r for r in screened if (r["symbol"], r["side"]) == (symbol, side)]
            only = [
                r["feature"] for r in rows if r["single_screen"] == "支持する証拠あり"
            ]
            given = [
                r["feature"]
                for r in rows
                if r["same_trend_screen"] == "支持する証拠あり"
            ]
            additions.append(
                f"- {symbol} {side}。単独の正方向反復 {'、'.join(only) or '該当なし'}。"
                f"同一トレンド層の正方向反復 {'、'.join(given) or '該当なし'}。"
            )
    additions.extend(
        [
            "",
            "両側で有意方向が異なる場合や観測率差がある場合、配点採用判断には使えない。",
            "同一支持領域での追加価値は後続アブレーションで評価する。",
            "",
            f"Aの主比較と候補数・観測数・平均R・区間を照合したセル数 {csv_counts(out / 'a_reconciliation.csv')}。",
            f"Aの構造種別・採否件数と一致した群数 {read_json(out / 'a_structure_reconciliation.json')['groups']}。",
        ]
    )
    report_path = out / "review_report.md"
    report_path.write_text(
        report + "\n".join(additions + observed_report(out)) + "\n", encoding="utf-8"
    )
    source = Path(__file__).parent
    files = sorted(
        [
            *(
                p
                for p in out.iterdir()
                if p.is_file()
                and p.suffix in (".csv", ".md", ".json", ".txt")
                and p.name not in ("review_manifest.json", "zip_verification.json")
            ),
            config_path,
            SPEC,
            Path("docs/research/ed-run-001-detail-usage.md"),
            Path("research/tests/test_detail.py"),
            *(
                source / name
                for name in (
                    "detail.py",
                    "detail_input.py",
                    "detail_stats.py",
                    "detail_analysis.py",
                    "detail_report.py",
                    "detail_review.py",
                )
            ),
        ]
    )
    manifest = out / "review_manifest.json"
    file_ids = {
        p.resolve().relative_to(Path.cwd().resolve()).as_posix(): {
            "sha256": sha256(p),
            "bytes": p.stat().st_size,
        }
        for p in files
    }
    save_json(
        manifest,
        {
            "git_commit": get_git_commit(),
            "files": file_ids,
            "holdout_evaluated": False,
            "a_regenerated": False,
        },
    )
    archive = out / "ED-RUN-001-B-review.zip"
    with ZipFile(archive, "x", compression=ZIP_DEFLATED) as zip_file:
        for p in [*files, manifest]:
            zip_file.write(p, p.resolve().relative_to(Path.cwd().resolve()).as_posix())
    import hashlib

    with ZipFile(archive) as zip_file:
        if zip_file.testzip() is not None:
            raise ValueError("Invalid archive CRC")
        for name, info in file_ids.items():
            member = zip_file.read(name)
            if (
                len(member) != info["bytes"]
                or hashlib.sha256(member).hexdigest() != info["sha256"]
            ):
                raise ValueError(f"Invalid archive member: {name}")
        count = len(zip_file.namelist())
    result = {
        "files": count,
        "bytes": archive.stat().st_size,
        "crc": "ok",
        "sha256": sha256(archive),
        "member_hashes": "ok",
    }
    save_json(out / "zip_verification.json", result)
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, default=Path("research/results/ed-run-001-b")
    )
    parser.add_argument("--structure-only", action="store_true")
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    out = args.results.resolve()
    root = Path(
        tomllib.loads(args.config.read_text(encoding="utf-8"))["input"]
    ).resolve()
    if out.parent != root.parent or not out.name.startswith("ed-run-001-b"):
        raise ValueError("Expected separate B output")
    if not (out / "run_manifest.json").is_file():
        raise ValueError("Complete ED-RUN-001-B analysis before creating the review")
    if args.structure_only:
        seconds = grouped_structure(root, out)
        save_json(
            out / "review_performance.json",
            {
                "conditioned_structure_seconds": seconds,
                "artifact_sha256": sha256(out / "structure_candidate_conditioned.csv"),
            },
        )
    else:
        package(out, root, False, config_path=args.config)


if __name__ == "__main__":
    main()
