"""Audit ED-RUN-006 run artifacts and package the review bundle."""

import csv
import hashlib
import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pyarrow.parquet as pq

from entry_diagnostics_tool.config import load_settings
from entry_diagnostics_tool.indicators import calculate
from entry_diagnostics_tool.model import Bar
from research.ed_run_001.__main__ import reusable, save_json, write_csv
from research.ed_run_001.analysis import year_start
from research.ed_run_001.data import OOS, sha256
from research.ed_run_001.detail_stats import IDX, divide
from research.ed_run_006.core import OUT, load, read, sample_keys


def rows(name):
    with (OUT / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def audit():
    run = read(OUT / "manifest.json")
    if run["holdout_evaluated"] or len(run["markers"]) != 12:
        raise ValueError("Incomplete units or final OOS")
    for n, h in run["outputs"].items():
        if sha256(OUT / n) != h:
            raise ValueError("Changed aggregation output")
    index = []
    summary = {}
    ps = []
    samples = []
    risks = rows("risk_groups")
    for n, h in run["markers"].items():
        p = OUT / n
        marker = read(p)
        files = [p.parent / name for name in marker["artifacts"]]
        if sha256(p) != h or not reusable(p, marker["key"], files):
            raise ValueError("Unit changed")
        symbol, direction, year, _ = Path(n).parts
        side = ("BUY", "SELL").index(direction)
        year = int(year)
        pred = pq.ParquetFile(p.parent / "probability.parquet")
        expected = {}
        for b in pred.iter_batches(
            columns=["decision_time", "minutes", "model", "level", "forecast", "raw"]
        ):
            at = b["decision_time"].to_numpy()
            minutes = b["minutes"].to_numpy()
            if np.any(
                (at < year_start(year))
                | (at >= OOS)
                | (at + minutes * 60 > year_start(year + 1))
            ):
                raise ValueError("Candidate maturity bounds differ")
            model = np.asarray(b["model"].to_pylist())
            levels = b["level"].to_numpy()
            for k in set(zip(model, minutes, levels, strict=True)):
                key = model == k[0]
                mask = key & (minutes == k[1]) & (levels == k[2])
                dates = at[mask]
                if np.any(np.diff(dates) <= 0) or dates[0] <= expected.get(k, -1):
                    raise ValueError("Duplicate or unordered prediction key")
                expected[k] = dates[-1]
            for col in ("forecast", "raw"):
                q = b[col].to_numpy()
                if not np.all(np.isfinite(q) & (q >= -1e-12) & (q <= 1 + 1e-12)):
                    raise ValueError("Invalid probabilities")
        if len(expected) != 75:
            raise ValueError("Missing horizon or threshold group")
        for a in files:
            if a.suffix in (".joblib", ".parquet"):
                index.append(
                    {
                        "path": a.relative_to(OUT).as_posix(),
                        "bytes": a.stat().st_size,
                        "sha256": marker["artifacts"][a.name],
                    }
                )
        summary[f"{symbol}/{direction}/{year}"] = {
            "probability_rows": pred.metadata.num_rows,
            "bytes": sum(a.stat().st_size for a in files),
        }
        train = load(symbol, side, range(year - 2, year))
        train_mask = train["at"] + 3600 <= year_start(year)
        obs_train = train_mask & np.isfinite(train["mae"][:, 3])
        sample = sample_keys(train["at"], train_mask, train["mae"][:, 3])
        with (p.parent / "quantile_sample_keys.csv").open(
            encoding="utf-8", newline=""
        ) as f:
            recorded = list(csv.DictReader(f))
        if [r["candidate_id"] for r in recorded] != train["ids"][sample].tolist():
            raise ValueError("Quantile sampling keys changed")
        for scope, at_sample in (
            ("full", train["at"][obs_train]),
            ("sample", train["at"][sample]),
        ):
            samples.append(
                {
                    "symbol": symbol,
                    "side": side,
                    "year": year,
                    "scope": scope,
                    "candidates": len(at_sample),
                    "observed_weeks": len(np.unique((at_sample + 3 * 86400) // 604800)),
                }
            )
        del train
        q = pq.read_table(
            p.parent / "probability.parquet",
            filters=[
                ("minutes", "=", 60),
                ("level", "=", 1.0),
                ("model", "in", ["V1", "V2"]),
            ],
            columns=["decision_time", "model", "observed", "forecast"],
        )
        s = load(symbol, side, [year], "S")
        for variant in ("V1", "V2"):
            g = q.filter(
                __import__("pyarrow.compute", fromlist=["equal"]).equal(
                    q["model"], variant
                )
            )
            at = g["decision_time"].to_numpy()
            idx = np.searchsorted(s["at"], at)
            if not np.array_equal(at, s["at"][idx]):
                raise ValueError("Risk audit P/S key mismatch")
            prior = next(
                r
                for r in risks
                if r["symbol"] == symbol
                and r["side"] == str(side)
                and r["year"] == str(year)
                and r["model"] == variant
                and r["risk"] == "low"
            )
            lo, hi = float(prior["threshold_low"]), float(prior["threshold_high"])
            obs = g["observed"].to_numpy()
            p_pred = g["forecast"].to_numpy()
            y = s["mae"][idx, 3]
            for mode, mask in (("low", p_pred <= lo), ("high", p_pred >= hi)):
                mask = mask & (lo < hi)
                n0 = int(mask.sum())
                pc = mask & np.isfinite(obs)
                sc = mask & np.isfinite(y)
                ps.append(
                    {
                        "symbol": symbol,
                        "side": side,
                        "year": year,
                        "model": variant,
                        "risk": mode,
                        "candidates": n0,
                        "p_path": int(pc.sum()),
                        "s_path": int(sc.sum()),
                        "common": int((pc & sc).sum()),
                        "p_rate": divide(pc.sum(), n0),
                        "s_rate": divide(sc.sum(), n0),
                        "s_d2": int(
                            (mask & (s["trade"][idx, 2, IDX["d2_valid"]] == 1)).sum()
                        ),
                        "s_d3": int(
                            (mask & (s["trade"][idx, 2, IDX["d3_valid"]] == 1)).sum()
                        ),
                        "p_excess_rate": divide((obs[pc] == 1).sum(), pc.sum()),
                        "s_excess_rate": divide((y[sc] >= 1).sum(), sc.sum()),
                    }
                )
    save_json(
        OUT / "output_audit.json",
        {"units": summary, "status": "ok", "holdout": "sealed"},
    )
    write_csv(OUT / "artifact_index.csv", index)
    write_csv(OUT / "p_s_risk.csv", ps)
    write_csv(OUT / "sample_totals.csv", samples)


def production_parity():
    rules = load_settings().rules
    results = []
    for symbol in ("US100", "JP225"):
        file = Path(
            f"research/data/processed/ed-run-001-full-direct/{symbol}-M5.parquet"
        )
        table = pq.read_table(file)
        a = {name: table[name].to_numpy() for name in table.column_names}
        for year in (2023, 2024, 2025):
            with np.load(
                OUT.parent / "ed-run-005" / "projection" / f"{symbol}-0-P-{year}.npz"
            ) as f:
                raw = {n: f[n] for n in ("at", "atr", "F15", "F16")}
            j = np.searchsorted(a["close_time"], raw["at"], side="right")
            ok = np.flatnonzero(
                (j >= rules.warmup) & np.isfinite(raw["F15"]) & np.isfinite(raw["F16"])
            )
            for k in ok[np.linspace(0, len(ok) - 1, 16, dtype=int)]:
                history = tuple(
                    Bar(
                        datetime.fromtimestamp(int(a["open_time"][i]), UTC),
                        *(float(a[n][i]) for n in ("open", "high", "low", "close")),
                    )
                    for i in range(j[k] - rules.warmup, j[k])
                )
                actual = calculate(history, rules)
                checks = {
                    name: abs(value - raw[name][k])
                    for name, value in (
                        ("atr", actual.atr),
                        ("F15", actual.atr_ratio),
                        ("F16", actual.shock),
                    )
                }
                if max(checks.values()) > 1e-12:
                    raise ValueError(
                        "Indicator parity differs on fixed direct M5 history"
                    )
                results.append(
                    {
                        "symbol": symbol,
                        "year": year,
                        "decision_time": int(raw["at"][k]),
                        "history_bars": rules.warmup,
                        **checks,
                    }
                )
    write_csv(OUT / "production_parity.csv", results)


def report():
    qual = rows("qualification")
    axes = rows("diagnostic_axes")
    risk = rows("risk_groups")
    q = rows("quantile")
    qs = []
    for symbol in ("US100", "JP225"):
        for side in ("0", "1"):
            for model in ("V1", "V2"):
                for u in ("0.5", "0.8", "0.9"):
                    group = [
                        r
                        for r in q
                        if (
                            r["symbol"],
                            r["side"],
                            r["model"],
                            r["quantile"],
                            r["axis"],
                        )
                        == (symbol, side, model, u, "all")
                    ]
                    n = sum(int(r["observed"]) for r in group)
                    p = sum(float(r["pinball"]) * int(r["observed"]) for r in group) / n
                    b = (
                        sum(float(r["baseline"]) * int(r["observed"]) for r in group)
                        / n
                    )
                    improve = 1 - p / b
                    coverage = sum(
                        abs(float(r["coverage_error"])) <= 0.05 for r in group
                    )
                    positive = sum(float(r["delta"]) > 0 for r in group)
                    qs.append(
                        {
                            "symbol": symbol,
                            "side": side,
                            "model": model,
                            "quantile": u,
                            "pinball": p,
                            "baseline": b,
                            "improvement": improve,
                            "coverage_folds": coverage,
                            "positive_folds": positive,
                            "passed": improve >= 0.005
                            and coverage >= 2
                            and positive >= 2,
                        }
                    )
    write_csv(OUT / "quantile_qualification.csv", qs)
    choices = []
    for side in ("0", "1"):
        candidates = [
            a["model"]
            for a in axes
            if a["symbol"] == "US100" and a["side"] == side and a["eligible"] == "True"
        ]
        choices.append(
            {
                "side": side,
                "eligible_models": "/".join(candidates),
                "candidate": "V2"
                if "V2" in candidates
                else "V1"
                if "V1" in candidates
                else "none",
            }
        )
    write_csv(OUT / "follow_up.csv", choices)
    lines = [
        "# ED-RUN-006 研究レポート",
        "",
        "P/C2、固定期間MAE。2023～2025年は既参照の探索的検証。2026年は隔離した。",
        "固定期間の逆行確率、決済クラス確率、取引の収益性を分けて評価した。",
        "",
        "|方向|基準→モデル|Brier相対改善|正方向Fold|Holm p|A通過|",
        "|---|---|---:|---:|---:|---|",
    ]
    for r in qual:
        lines.append(
            f"|{('BUY', 'SELL')[int(r['side'])]}|{r['baseline']}→{r['model']}|"
            f"{float(r['improvement']):+.2%}|{r['positive_folds']}|{float(r['adjusted_p']):.5f}|{r['passed']}|"
        )
    lines += [
        "",
        "|方向|モデル|A|B|C|D|E|観測内の高−低|欠損識別範囲|診断候補|",
        "|---|---|---|---|---|---|---|---:|---|---|",
    ]
    for r in axes:
        if r["symbol"] == "US100":
            lines.append(
                f"|{('BUY', 'SELL')[int(r['side'])]}|{r['model']}|"
                f"{'|'.join(r[k] for k in 'ABCDE')}|{float(r['difference']):+.2%}|"
                f"{float(r['identified_lower']):+.2%}～{float(r['identified_upper']):+.2%}|{r['eligible']}|"
            )
    lines += [
        "",
        "Aは予測、Bはリスク区分、Cは校正、Dは観測率、Eは欠損識別範囲。",
        "観測済みの超過率差と欠損後に識別できる範囲は別の集計。",
        "分位点採否は quantile_qualification.csv、分位点と確率の整合性は quantile_probability.csv。",
        "PAVAによる確率変化は probability.csv、水準・期間の逆転は pava_violations.csv と horizon_violations.csv。",
        "総変動余地は room.csv。現行入力照合は事前登録と別の仕様書を参照。",
        "コスト表は60分の低・高リスク候補キーをC2から固定。正の期待値による運用判断に使わない。",
        "",
        "|US100・2023|モデル|群|経路観測率|D3観測率|観測超過率|",
        "|---|---|---|---:|---:|---:|",
    ]
    for r in risk:
        if (
            r["symbol"] == "US100"
            and r["year"] == "2023"
            and r["model"] != "V0"
            and r["risk"] in ("low", "high")
        ):
            lines.append(
                f"|{('BUY', 'SELL')[int(r['side'])]}|{r['model']}|{r['risk']}|"
                f"{float(r['path_rate']):.2%}|{float(r['d3_rate']):.2%}|{float(r['observed_exceedance_rate']):.2%}|"
            )
    lines += [
        "",
        "## 分位点・総変動余地・整合性",
        "",
        "|銘柄|方向|モデル|分位点|Pinball改善|改善Fold|カバレッジ適合Fold|補助通過|",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for r in qs:
        lines.append(
            f"|{r['symbol']}|{('BUY', 'SELL')[int(r['side'])]}|{r['model']}|"
            f"{float(r['quantile']):.0%}|{r['improvement']:+.2%}|{r['positive_folds']}|"
            f"{r['coverage_folds']}|{r['passed']}|"
        )
    lines += [
        "",
        "|銘柄|方向|総変動余地の統合RMSE（平均／V1／V2／ED005和）|",
        "|---|---|---|",
    ]
    room = rows("room")
    for symbol in ("US100", "JP225"):
        for side in ("0", "1"):
            value = []
            for name in ("V0", "V1", "V2", "ED005_sum"):
                rr = [
                    r
                    for r in room
                    if (r["symbol"], r["side"], r["model"]) == (symbol, side, name)
                ]
                n = sum(int(r["observed"]) for r in rr)
                value.append(
                    f"{np.sqrt(sum(float(r['rmse']) ** 2 * int(r['observed']) for r in rr) / n):.5f}"
                    if n
                    else "—"
                )
            lines.append(f"|{symbol}|{('BUY', 'SELL')[int(side)]}|{' / '.join(value)}|")
    probs = rows("pava_violations")
    horizon = rows("horizon_violations")
    before = max(float(r["max_gap"]) for r in probs if r["stage"] == "raw")
    after = max(float(r["max_gap"]) for r in probs if r["stage"] == "PAVA")
    after_period = max(
        float(r["max_gap"]) for r in horizon if r["population"] == "all_observed"
    )
    lines += [
        "",
        (
            f"水準方向の最大逆転幅は生確率で{before:.5g}、PAVA後は{after:.5g}。"
            f"期間方向は全期間共通観測で最大{after_period:.5g}。期間方向の修正は適用していない。"
        ),
        "同一足窓の数字は比較母集団を共有するため、独立した再現試験に数えない。",
        "現行指標との再計算は production_parity.csv の確定M5 96時点。V2の研究用M1特徴量は現行Snapshotから取得できない。",
    ]
    (OUT / "research_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def bundle():
    audit()
    production_parity()
    report()
    save_json(
        OUT / "execution_environment.json",
        {
            "python": platform.python_version(),
            "os": platform.system(),
            "architecture": platform.machine(),
            "threads_per_process": 1,
            "maximum_concurrent_unit_workers": 4,
            "execution_note": "US100 BUY 2023 measured alone. Independent JP225 cohorts and final US100 SELL years used separate workers.",
            "command": "python -m research.ed_run_006",
            "review_command": "python -m research.ed_run_006_review",
        },
    )
    files = [
        Path("docs/research/ed-run-006.md"),
        Path("docs/research/ed-run-006-production-inputs.md"),
        Path("research/config/ed-run-004-requirements.txt"),
        Path("research/tests/test_ed_run_006.py"),
        Path(__file__).resolve().relative_to(Path.cwd().resolve()),
        *sorted(Path("research/ed_run_006").glob("*.py")),
        *sorted(OUT.glob("*.csv")),
        *[
            OUT / n
            for n in (
                "manifest.json",
                "execution_environment.json",
                "input_verification.json",
                "tests.txt",
                "research_report.md",
                "run_performance.json",
                "output_audit.json",
            )
        ],
        *sorted(OUT.glob("*/*/*/performance.json")),
        *sorted(OUT.glob("*/*/*/complete.json")),
    ]
    metadata = {
        p.as_posix(): {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in files
    }
    marker = OUT / "review_manifest.json"
    save_json(marker, {"files": metadata})
    files.append(marker)
    archive = OUT / "ED-RUN-006-review.zip"
    temp = archive.with_suffix(".partial")
    with ZipFile(temp, "w", ZIP_DEFLATED, compresslevel=6) as z:
        for p in files:
            z.write(p, p.as_posix())
    with ZipFile(temp) as z:
        if z.testzip() or len(z.namelist()) != len(files):
            raise ValueError("ZIP CRC or count")
        for n, v in metadata.items():
            b = z.read(n)
            if len(b) != v["bytes"] or hashlib.sha256(b).hexdigest() != v["sha256"]:
                raise ValueError("Archive member hash")
    temp.replace(archive)
    artifact = {
        "files": len(files),
        "bytes": archive.stat().st_size,
        "sha256": sha256(archive),
        "crc": "ok",
        "member_hashes": "ok",
    }
    save_json(OUT / "zip_verification.json", artifact)
    print(json.dumps(artifact))


if __name__ == "__main__":
    bundle()
