"""Audit and package the ED-RUN-003 research outputs."""

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pyarrow.parquet as pq

from research.ed_run_001.__main__ import reusable, save_json, write_csv
from research.ed_run_001.analysis import year_start
from research.ed_run_001.data import sha256
from research.ed_run_001.detail_input import SYMBOLS, YEARS, enum, read_json
from research.ed_run_003.__main__ import SCHEMA

OUT = Path("research/results/ed-run-003")


def csv_rows(root, name):
    with (root / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def verify(out):
    run = read_json(out / "manifest.json")
    if run["holdout_evaluated"] or run["analysis_units"] != 12:
        raise ValueError("Holdout used or missing unit")
    for name, digest in run["outputs"].items():
        if sha256(out / name) != digest:
            raise ValueError(f"Changed analysis: {name}")
    details = {}
    for symbol in SYMBOLS:
        previous = None
        for year in YEARS:
            d = out / symbol / str(year)
            names = [d / n for n in ("episodes.parquet", "stats.json", "state.json")]
            if not reusable(
                d / "complete.json",
                {
                    "run": run["run_key"],
                    "symbol": symbol,
                    "year": year,
                    "previous_state": previous,
                },
                names,
            ):
                raise ValueError("Invalid completion marker")
            previous = sha256(names[-1])
            t = pq.read_table(names[0])
            at = t["decision_time"].to_numpy()
            k = (
                at * 4
                + 2 * enum(t["direction"], ("BUY", "SELL"))
                + enum(t["population"], ("P", "S"))
            )
            if not t.schema.equals(SCHEMA, check_metadata=True) or len(
                np.unique(k)
            ) != len(k):
                raise ValueError("Invalid timeline schema or duplicate candidates")
            if np.any((at < year_start(year)) | (at >= year_start(year + 1))):
                raise ValueError("Out-of-year candidate")
            swing = t["swing_confirmed"].to_numpy()
            if np.any(np.isfinite(swing) & (swing >= at)):
                raise ValueError("Current or future swing used as breakout reference")
            for strategy in "kr":
                origin = t[f"{strategy}_start"].to_numpy()
                age = t[f"{strategy}_age"].to_numpy()
                if np.any(
                    np.isfinite(origin) & ((origin > at) | (age > 12) | (age < 0))
                ):
                    raise ValueError("Episode chronology or expiry mismatch")
            details[f"{symbol}/{year}"] = {
                "rows": len(at),
                "parquet_bytes": names[0].stat().st_size,
            }
    for row in csv_rows(out, "stages"):
        if sum(int(row[n]) for n in ("failed", "undetermined", "candidates")) != int(
            row["all_candidates"]
        ):
            raise ValueError("Stage denominator mismatch")
    save_json(out / "output_audit.json", {"status": "ok", "partitions": details})


def report(out):
    rows = csv_rows(out, "stages")
    contrasts = csv_rows(out, "ablations")
    horizons = csv_rows(out, "forward")
    pairs = csv_rows(out, "episode_pairs")
    strat = (
        "K0",
        "K1",
        "K2",
        "K3",
        "K4",
        "R1",
        "R2",
        "R3",
        "R4",
        "R-structure",
        "B3",
        "B3-no-position",
    )
    lines = [
        "# ED-RUN-003 研究レポート",
        "",
        "訂正版Aの固定ATR・60分（P/C2/D3）を主評価に使用。訂正版B・ED-RUN-002と全候補を照合した。",
        "既参照の2023～2025年は探索的検証期間。2026年は隔離した。",
        "平均RとPFは観測群の記述統計。未観測の取引結果は補完していない。",
        "候補を跨ぐ重複や選別の影響は、重複表・観測率・非重複系列の感度分析で確認する。",
        "",
        "|銘柄|方向|条件|成立|成立率|観測率|結果不明率|平均R|PF|勝率|",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def rate(n, d):
        return f"{100 * n / d:.2f}%" if d else "—"

    def value(n, d):
        return f"{n / d:+.4f}" if d else "—"

    follow = []
    for symbol in SYMBOLS:
        for side in ("BUY", "SELL"):
            cohort = [
                r for r in rows if r["symbol"] == symbol and r["direction"] == side
            ]
            for name in strat:
                group = [r for r in cohort if r["condition"] == name]
                if not group:
                    continue
                n = sum(int(r["candidates"]) for r in group)
                obs = sum(int(r["observed"]) for r in group)
                total = sum(int(r["all_candidates"]) for r in group)
                pnl = sum(float(r["sum_r"]) for r in group)
                wins = sum(int(r["wins"]) for r in group)
                unknown = sum(int(r["unknown"]) for r in group)
                pf = " / ".join(
                    f"{float(r['pf']):.3f}" if r["pf"] else "—" for r in group
                )
                lines.append(
                    f"|{symbol}|{side}|{name}|{n:,}|{rate(n, total)}|{rate(obs, n)}|"
                    f"{rate(unknown, n)}|{value(pnl, obs)}|{pf}|{rate(wins, obs)}|"
                )
    lines += [
        "",
        "PFはFold 1／2／3の順。",
        "",
        "|銘柄|方向|比較|観測平均R差が正のFold|95%区間が正のFold|95%区間が負のFold|",
        "|---|---|---|---:|---:|---:|",
    ]
    for symbol in SYMBOLS:
        for side in ("BUY", "SELL"):
            for name in sorted({r["condition"] for r in contrasts}):
                group = [
                    r
                    for r in contrasts
                    if (r["symbol"], r["direction"], r["condition"])
                    == (symbol, side, name)
                ]
                positive = sum(r["mean_r_direction"] == "positive" for r in group)
                ci_positive = sum(
                    bool(r["mean_r_diff_low"]) and float(r["mean_r_diff_low"]) > 0
                    for r in group
                )
                ci_negative = sum(
                    bool(r["mean_r_diff_high"]) and float(r["mean_r_diff_high"]) < 0
                    for r in group
                )
                lines.append(
                    f"|{symbol}|{side}|{name}|{positive}|{ci_positive}|{ci_negative}|"
                )
                follow.append(
                    {
                        "symbol": symbol,
                        "direction": side,
                        "contrast": name,
                        "folds_positive": positive,
                        "folds_ci_positive": ci_positive,
                        "folds_ci_negative": ci_negative,
                        "interpretation": "consistent_positive_exploratory"
                        if ci_positive == 3
                        else "consistent_negative_exploratory"
                        if ci_negative == 3
                        else "inconclusive_or_heterogeneous",
                    }
                )
    lines += [
        "",
        "## 反転と固定期間後の値動き",
        "",
        "|銘柄|方向|条件|観測平均の方向付きリターン（5／15／30／60／120分）|",
        "|---|---|---|---|",
    ]
    for symbol in SYMBOLS:
        for side in ("BUY", "SELL"):
            for name in ("R2", "R3", "R-structure"):
                periods = []
                for h in (5, 15, 30, 60, 120):
                    g = [
                        r
                        for r in horizons
                        if (
                            r["symbol"],
                            r["direction"],
                            r["condition"],
                            int(r["minutes"]),
                        )
                        == (symbol, side, name, h)
                    ]
                    obs = sum(int(r["observed"]) for r in g)
                    frac = sum(
                        float(r["directional_return"]) * int(r["observed"])
                        for r in g
                        if r["observed"] != "0"
                    )
                    periods.append(f"{100 * frac / obs:+.4f}%" if obs else "—")
                lines.append(f"|{symbol}|{side}|{name}|{' / '.join(periods)}|")
    lines += [
        "",
        "構造確認は後続候補のその時点で評価。R2と母集団が異なる。最適保有時間は選定していない。",
        "同一区間の再成立は初回の一部に限られるため、初回全件と対応差を分けて読む。",
        "K4/R4は診断時成立性。固定方式と構造方式の差にはSL・TP双方の変更を含む。",
        "観測率の差がある条件、週数が不足した条件、Foldで方向が変わる条件は追加検証の候補とする。",
    ]
    lines += [
        "",
        "## 検証結果の要点",
        "",
        (
            "K2の観測平均Rは4群すべて負だった。K3の距離と実体を合わせた条件は、"
            "US100のBUY・SELLで親条件内の効果が3 Foldとも負方向だった。いずれの区間もゼロを含む。"
        ),
        (
            "R2はUS100 SELLとJP225 SELLで親条件内の効果が3 Foldとも正方向だった。"
            "どちらも正の95%区間は1 Foldで、R2の観測平均R自体は負だった。"
            "R3やEMA乖離条件についてはFold間の一貫した効果を確認できなかった。"
        ),
        (
            "US100 BUYのR4は3 Foldを合算した観測平均Rが約+0.001Rだった。"
            "全Foldで95%区間がゼロを含み、安定したプラスを確認できない。"
        ),
        (
            "固定期間のR2はUS100・JP225のBUYで長い期間側の平均方向付きリターンが正に転じた。"
            "SELLは5～120分を通じて両銘柄とも負だった。期間によって観測母集団が変わる。"
        ),
        (
            "構造転換確認は各銘柄・方向で200件未満だった。"
            "後続まで観測できる対象の性質と、R2の短期反発とは分けて検証する。"
        ),
        (
            "K2とR2の重複はゼロで、直前トレンドのゲートが相互排他的なため。"
            "予測情報の独立性はこの件数だけで判断できない。K2とED-RUN-002のB3は4群とも重複した。"
        ),
        (
            "全候補の低ATR層の観測率はUS100で約59%、JP225で約25%。"
            "JP225の観測群から全候補の期待値は推定しない。"
        ),
        (
            "後続比較ではSELLのR2、ゲートなしの突破とM5トレンド状態を検証候補に残す。"
            "成立条件を採用または最適化する判断は行っていない。"
        ),
    ]
    lines += [
        "",
        "## 区間内の対応比較",
        "",
        "|戦略|対応区間数|共通観測ありの比較|95%区間が正|95%区間が負|",
        "|---|---:|---:|---:|---:|",
    ]
    for strategy in ("k", "r"):
        groups = [r for r in pairs if r["strategy"] == strategy]
        positive = sum(
            bool(r["mean_r_diff_low"]) and float(r["mean_r_diff_low"]) > 0
            for r in groups
        )
        negative = sum(
            bool(r["mean_r_diff_high"]) and float(r["mean_r_diff_high"]) < 0
            for r in groups
        )
        lines.append(
            f"|{strategy}|{sum(int(r['pairs']) for r in groups)}|"
            f"{sum(int(r['left_observed']) > 0 for r in groups)}|{positive}|{negative}|"
        )
    lines += [
        "",
        "差は後続候補から初回を引いた値。同じ区間が後続イベントまで続いたことと両結果の観測が比較に必要で、初回全件の母集団差とは区別する。",
    ]
    write_csv(out / "follow_up_candidates.csv", follow)
    (out / "research_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def check_resume(out):
    """Replay the registered CLI and preserve the original cold-run timings."""
    timings = [*sorted(out.glob("*/*/performance.json")), out / "run_performance.json"]
    cold = {p: p.read_bytes() for p in timings}
    expected = read_json(out / "manifest.json")
    try:
        subprocess.run([sys.executable, "-m", "research.ed_run_003"], check=True)
        result = {
            "performance": read_json(timings[-1]),
            "partitions_reused": sum(
                read_json(path)["reused"] for path in timings[:-1]
            ),
            "outputs_byte_identical": expected == read_json(out / "manifest.json"),
        }
        save_json(out / "resume_verification.json", result)
    finally:
        for path, data in cold.items():
            path.write_bytes(data)


def bundle(out=OUT):
    verify(out)
    if not (out / "resume_verification.json").exists():
        check_resume(out)
    restart = read_json(out / "resume_verification.json")
    if restart["partitions_reused"] != 10 or not restart["outputs_byte_identical"]:
        raise ValueError("Unverified cache restore")
    report(out)
    files = [
        Path("docs/research/ed-run-003.md"),
        Path("research/config/ed-run-003.toml"),
        Path("research/config/ed-run-002.toml"),
        Path("research/tests/test_ed_run_003.py"),
        Path(__file__).resolve().relative_to(Path.cwd().resolve()),
        *sorted(Path("research/ed_run_003").glob("*.py")),
        *sorted(out.glob("*.csv")),
        *(
            out / n
            for n in (
                "research_report.md",
                "manifest.json",
                "input_verification.json",
                "output_audit.json",
                "run_performance.json",
                "resume_verification.json",
                "tests.txt",
            )
        ),
        *sorted(out.glob("*/*/complete.json")),
        *sorted(out.glob("*/*/performance.json")),
        *sorted(out.glob("*/*/*-analysis.json")),
    ]
    manifest = out / "review_manifest.json"
    checks = {
        p.as_posix(): {"sha256": sha256(p), "bytes": p.stat().st_size} for p in files
    }
    save_json(manifest, {"files": checks})
    files.append(manifest)
    archive = out / "ED-RUN-003-review.zip"
    temporary = archive.with_suffix(".partial")
    with ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=6) as z:
        for p in files:
            z.write(p, p.as_posix())
    with ZipFile(temporary) as z:
        if z.testzip() or len(z.namelist()) != len(files):
            raise ValueError("Review ZIP CRC or file count")
        for n, expected in checks.items():
            data = z.read(n)
            if {
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            } != expected:
                raise ValueError(f"Changed ZIP member {n}")
    temporary.replace(archive)
    info = {
        "files": len(files),
        "bytes": archive.stat().st_size,
        "crc": "ok",
        "member_hashes": "ok",
        "sha256": sha256(archive),
    }
    save_json(out / "zip_verification.json", info)
    print(json.dumps(info))


if __name__ == "__main__":
    bundle()
