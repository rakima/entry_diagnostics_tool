"""Read-only checks and compact ED-RUN-005 review ZIP."""

import csv
import hashlib
import json
import platform
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pyarrow.parquet as pq

from research.ed_run_001.__main__ import reusable, save_json, write_csv
from research.ed_run_001.analysis import year_start
from research.ed_run_001.data import OOS, sha256
from research.ed_run_005.data import FI, OUT, SYMBOLS, TRADE_HORIZONS, label, read


def rows(n):
    with (OUT / f"{n}.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def audit():
    m = read(OUT / "manifest.json")
    if m["holdout_evaluated"] or len(m["markers"]) != 12:
        raise ValueError("Missing units or OOS violation")
    for name, digest in m["outputs"].items():
        if sha256(OUT / name) != digest:
            raise ValueError(f"Changed output: {name}")
    for row in rows("distributions"):
        if (
            row["target"] in ("T3", "T4", "T3_price", "T4_price")
            and row["p0"]
            and float(row["p0"]) < 0
        ):
            raise ValueError("Negative observed excursion")
    index = []
    units = {}
    for name, digest in m["markers"].items():
        marker = OUT / name
        payload = read(marker)
        artifacts = [marker.parent / n for n in payload["artifacts"]]
        if sha256(marker) != digest or not reusable(marker, payload["key"], artifacts):
            raise ValueError(f"Changed unit: {name}")
        symbol, side, y, _ = Path(name).parts
        year = int(y)
        stream = pq.ParquetFile(marker.parent / "predictions.parquet")
        chronology = {}
        for b in stream.iter_batches(
            columns=["at", "minutes", "target", "variant", "pred0", "pred1", "pred2"]
        ):
            at = b["at"].to_numpy()
            minutes = b["minutes"].to_numpy()
            if np.any(
                (at < year_start(year))
                | (at >= OOS)
                | (at + minutes * 60 > year_start(year + 1))
            ):
                raise ValueError("Prediction time/purge mismatch")
            t = np.array(b["target"].to_pylist())
            v = np.array(b["variant"].to_pylist())
            for target, variant, maturity in set(zip(t, v, minutes, strict=True)):
                group = target, variant, maturity
                times = at[(t == target) & (v == variant) & (minutes == maturity)]
                if np.any(np.diff(times) <= 0) or times[0] <= chronology.get(group, -1):
                    raise ValueError("Duplicate or unordered forecast key")
                chronology[group] = times[-1]
            probability = np.column_stack([b[f"pred{i}"].to_numpy() for i in range(3)])
            selected = np.isin(t, ["T2", "T2_C2", "T5"])
            if np.any(
                (probability[selected] < 0) | (probability[selected] > 1)
            ) or not np.allclose(np.nansum(probability[selected], axis=1), 1):
                raise ValueError("Probabilities do not sum to one")
        for file in artifacts:
            if file.suffix in (".joblib", ".parquet"):
                index.append(
                    {
                        "path": file.relative_to(OUT).as_posix(),
                        "bytes": file.stat().st_size,
                        "sha256": payload["artifacts"][file.name],
                    }
                )
        units[f"{symbol}/{side}/{year}"] = {
            "prediction_rows": stream.metadata.num_rows,
            "bytes": sum(a.stat().st_size for a in artifacts),
            "model_bytes": sum(
                a.stat().st_size for a in artifacts if a.suffix == ".joblib"
            ),
            "forecast_bytes": sum(
                a.stat().st_size for a in artifacts if a.suffix == ".parquet"
            ),
        }
    write_csv(OUT / "artifact_index.csv", index)
    save_json(OUT / "output_audit.json", {"units": units, "status": "ok"})


def trade_distribution():
    distribution = []
    for symbol in SYMBOLS:
        for side in (0, 1):
            for year in range(2021, 2026):
                file = OUT / "projection" / f"{symbol}-{side}-P-{year}.npz"
                with np.load(file) as q:
                    x = {"at": q["at"], "labels": q["labels"]}
                for h in TRADE_HORIZONS:
                    t = label(x, h, True)
                    eligible = x["at"] + h * 60 <= year_start(year + 1)
                    valid = eligible & (t[:, FI["d3_valid"]] == 1)
                    classes = t[:, FI["exit_reason"]]
                    counts = [int((valid & (classes == k)).sum()) for k in (1, 2, 3)]
                    if sum(counts) != valid.sum():
                        raise ValueError("Missing trade class")
                    distribution.append(
                        {
                            "symbol": symbol,
                            "side": side,
                            "year": year,
                            "minutes": h,
                            "eligible": int(eligible.sum()),
                            "observed": int(valid.sum()),
                            "tp_first": counts[0],
                            "sl_first": counts[1],
                            "timeout": counts[2],
                            "not_observed": int((eligible & ~valid).sum()),
                        }
                    )
    write_csv(OUT / "trade_class_distribution.csv", distribution)


def render():
    trade_distribution()
    qualifications = rows("qualification")
    primary = [r for r in qualifications if r["primary"] == "True"]
    passing = [r for r in primary if r["passed"] == "True"]
    selected = rows("selection")
    forecasts = rows("performance")
    compare = {}
    for row in forecasts:
        if (
            row["minutes"] == "60"
            and row["population"] == "all"
            and row["target"] in ("T3", "T4")
            and row["variant"] in ("Fixed_X1", "Vol")
        ):
            ident = tuple(row[n] for n in ("symbol", "side", "year", "target"))
            compare.setdefault(ident, {})[row["variant"]] = row
    volatility = []
    for ident, variants in sorted(compare.items()):
        x, v = (variants[n] for n in ("Fixed_X1", "Vol"))
        if x["observed"] != v["observed"] or x["candidates"] != v["candidates"]:
            raise ValueError("Volatility comparison has different coverage")
        volatility.append(
            {
                **dict(zip(("symbol", "side", "year", "target"), ident, strict=True)),
                "common_observed": int(x["observed"]),
                "X1_RMSE": float(x["model_loss"]),
                "Vol_RMSE": float(v["model_loss"]),
                "X1_gain_over_Vol": float(v["model_loss"]) - float(x["model_loss"]),
            }
        )
    write_csv(OUT / "volatility_comparison.csv", volatility)
    lines = [
        "# ED-RUN-005 研究レポート",
        "",
        "2023～2025年は既参照の探索的期間。2026年最終OOSは隔離。新規ラベル生成・T6再学習は実施していない。",
        "",
        f"US100の主要10比較では{len(passing)}比較が、補正後統計基準、相対0.5%以上、2 Fold以上改善のすべてを満たした。",
        "",
        "|方向|指標|基準|モデル|相対改善|正方向Fold|Holm p|通過|",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in primary:
        lines.append(
            f"|{('BUY', 'SELL')[int(r['side'])]}|{r['target']}|{float(r['baseline_loss']):.6f}|"
            f"{float(r['model_loss']):.6f}|{float(r['improvement']):+.4%}|{r['positive_folds']}|"
            f"{float(r['adjusted_p']):.5f}|{r['passed']}|"
        )
    lines += [
        "",
        "## 用途別の結果",
        "",
        "固定閾値の選別結果はselection.csv、C2選択を固定した感度はcost.csv、非重複はnonoverlap.csv。",
        "MFE・MAEの量は満期までの価格変動。実際に取得した利益・損失やSL/TPの到達順は表さない。",
        "波幅の和・差・割合はexcursions.csv。予測比率は二つの点推定から得た指標で、割合の条件付き期待値ではない。",
        "T5の確率加重Rはクラス内平均Rを一定とする近似。expected_r.csvでは観測可能な共通候補上でT6と比較した。",
        "",
        "|銘柄|方向|目的変数|区分|60分候補数|固定ATR観測率|平均実現R|1 ATR以上の逆行率|",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]

    def rate(n, d):
        return f"{n / d:.2%}" if d else "—"

    for k in sorted(
        {
            (r["symbol"], r["side"], r["target"], r["class"], r["tail"])
            for r in selected
            if r["minutes"] == "60"
        }
    ):
        s, d, target, c, tail = k
        g = [
            r
            for r in selected
            if r["minutes"] == "60"
            and (r["symbol"], r["side"], r["target"], r["class"], r["tail"]) == k
        ]
        obs = sum(int(r["observed"]) for r in g)
        n = sum(int(r["candidates"]) for r in g)
        path = sum(int(r["path_observed"]) for r in g)
        rsum = sum(float(r["sum_r"]) for r in g)
        average = f"{rsum / obs:+.4f}" if obs else "—"
        adverse = sum(
            float(r["mae_ge1"]) * int(r["path_observed"]) for r in g if r["mae_ge1"]
        )
        lines.append(
            f"|{s}|{('BUY', 'SELL')[int(d)]}|{target}|{tail} {c}|{n}|{rate(obs, n)}|{average}|{rate(adverse, path)}|"
        )
    lines += [
        "",
        "## 結論と制約",
        "",
        "判定は各目的変数の予測情報に限定する。選別用途は実現Rと観測率・コストの結果を合わせて検討する。",
        "方向対称性のため同一時刻のBUYとSELLは独立な再現試験として数えない。JP225の長期間ラベルは観測できた候補に偏る。",
        "予測率の低い領域、補助比較の小差、期間間の観測母集団の違いを運用条件の決定に使わない。",
    ]
    lines += [
        "",
        "## ボラティリティ基準とT5からのR換算",
        "",
        "|銘柄|指標|X1がF15/F16を上回ったFold・方向数|RMSE差の平均（限定基準−X1）|",
        "|---|---|---:|---:|",
    ]
    for symbol in ("US100", "JP225"):
        for target in ("T3", "T4"):
            g = [
                r["X1_gain_over_Vol"]
                for r in volatility
                if r["symbol"] == symbol and r["target"] == target
            ]
            lines.append(
                f"|{symbol}|{target}|{sum(x > 0 for x in g)}/{len(g)}|{np.mean(g):+.6f}|"
            )
    linked = rows("expected_r")
    lines += [
        "",
        "|銘柄|方向|T5と直接予測の共通RMSE（T5／Ridge X1／定数）|",
        "|---|---|---|",
    ]
    for symbol in ("US100", "JP225"):
        for side in ("0", "1"):
            metrics = []
            for name in ("T5_mixture", "Ridge_X1", "Constant"):
                g = [
                    r
                    for r in linked
                    if (r["symbol"], r["side"], r["model"]) == (symbol, side, name)
                ]
                denom = sum(int(r["common"]) for r in g)
                squared = sum(
                    float(r["common_rmse"]) ** 2 * int(r["common"])
                    for r in g
                    if r["common_rmse"]
                )
                metrics.append(f"{np.sqrt(squared / denom):.5f}" if denom else "—")
            lines.append(
                f"|{symbol}|{('BUY', 'SELL')[int(side)]}|{' / '.join(metrics)}|"
            )
    if passing and all(r["target"] in ("T3", "T4") for r in passing):
        lines += [
            "",
            "主要基準を通過したのは値幅系だけ。後続用途は値幅・逆行リスク診断とし、エントリー推奨は保留する。",
        ]
    elif not passing:
        lines += ["", "主要基準の通過なし。終了判断では補助比較の一貫性も確認する。"]
    write_csv(OUT / "follow_up.csv", passing)
    (OUT / "research_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def bundle():
    audit()
    render()
    save_json(
        OUT / "execution_environment.json",
        {
            "python": platform.python_version(),
            "os": platform.system(),
            "architecture": platform.machine(),
            "threads_per_process": 1,
            "max_concurrent_processes_observed": 3,
            "execution_note": "First US100 unit was serial; subsequent JP225 BUY/SELL cohorts ran independently in two additional workers.",
            "command": "python -m research.ed_run_005",
            "review_command": "python -m research.ed_run_005_review",
        },
    )
    files = [
        Path("docs/research/ed-run-005.md"),
        Path("docs/research/ed-run-005-ed004-audit.md"),
        Path("research/config/ed-run-004-requirements.txt"),
        Path("research/tests/test_ed_run_005.py"),
        Path(__file__).resolve().relative_to(Path.cwd().resolve()),
        *sorted(Path("research/ed_run_005").glob("*.py")),
        *sorted(OUT.glob("*.csv")),
        *[
            OUT / n
            for n in (
                "manifest.json",
                "tests.txt",
                "input_verification.json",
                "output_audit.json",
                "research_report.md",
                "run_performance.json",
                "distribution_performance.json",
                "execution_environment.json",
            )
        ],
        *sorted(OUT.glob("*/*/*/performance.json")),
        *sorted(OUT.glob("*/*/*/complete.json")),
        *sorted((OUT / "projection").glob("*performance.json")),
        *sorted((OUT / "projection").glob("*performance-cold.json")),
    ]
    checks = {
        p.as_posix(): {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in files
    }
    manifest = OUT / "review_manifest.json"
    save_json(manifest, {"files": checks})
    files.append(manifest)
    archive = OUT / "ED-RUN-005-review.zip"
    temp = archive.with_suffix(".partial")
    with ZipFile(temp, "w", ZIP_DEFLATED, compresslevel=6) as h:
        for p in files:
            h.write(p, p.as_posix())
    with ZipFile(temp) as h:
        if h.testzip() or len(h.namelist()) != len(files):
            raise ValueError("ZIP CRC or count")
        for n, expected in checks.items():
            b = h.read(n)
            if {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()} != expected:
                raise ValueError("Packaged file does not match")
    temp.replace(archive)
    info = {
        "files": len(files),
        "bytes": archive.stat().st_size,
        "sha256": sha256(archive),
        "crc": "ok",
        "member_hashes": "ok",
    }
    save_json(OUT / "zip_verification.json", info)
    print(json.dumps(info))


if __name__ == "__main__":
    bundle()
