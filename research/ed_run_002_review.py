"""Produce the small ED-RUN-002 review bundle and its independent manifest."""

import csv
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pyarrow.parquet as pq

from research.ed_run_001.__main__ import reusable, save_json, write_csv
from research.ed_run_001.analysis import year_start
from research.ed_run_001.data import sha256
from research.ed_run_001.detail_input import SYMBOLS, YEARS, enum, read_json
from research.ed_run_002.__main__ import SCHEMA, TIMES

OUTPUT = Path("research/results/ed-run-002")
SOURCE = Path("research/ed_run_002")
SPEC = Path("docs/research/ed-run-002.md")
CONFIG = Path("research/config/ed-run-002.toml")
TEST = Path("research/tests/test_ed_run_002.py")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def pct(value):
    return f"{float(value) * 100:.1f}%" if value else "—"


def scalar(value):
    return f"{float(value):+.3f}" if value else "—"


def report(output):
    stages = read_csv(output / "strategy_stages.csv")
    ablations = read_csv(output / "ablations.csv")
    delay = read_csv(output / "entry_delay.csv")
    b0 = read_csv(output / "b0_reconciliation.csv")
    feasibility = read_csv(output / "trade_feasibility.csv")
    delay_pairs = read_csv(output / "delay_paired.csv")
    if len(b0) != 12 or any(r["status"] != "matched_corrected_B" for r in b0):
        raise ValueError("Expected 12 corrected-B reconciliations")
    lines = [
        "# ED-RUN-002 研究レポート",
        "",
        "訂正版Aの候補・約定・固定期間ラベルを使用。訂正版BのB0と12検証単位で照合した。",
        "2021～2022年を含む各Foldの学習側は層の境界決定に使用。主結果は2023～2025年の検証側。",
        "検証期間は探索的に参照済み。2026年の最終OOSは隔離した。",
        "平均Rは観測群の記述値。候補全体の期待値はこの比較から推定していない。",
        "",
        "## 戦略段階",
        "",
        "|銘柄|方向|Fold|条件|成立数|成立率|観測率|結果不明率|平均R|PF|勝率|",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in stages:
        if r["condition"] not in ("B0", "B1", "B2-R", "B2-T", "B2", "B3", "B4"):
            continue
        lines.append(
            f"|{r['symbol']}|{r['direction']}|{r['fold']}|{r['condition']}|"
            f"{r['formed']}|{pct(r['formation_rate'])}|{pct(r['observed_rate'])}|"
            f"{pct(r['unknown_rate'])}|{scalar(r['mean_r'])}|{scalar(r['pf'])}|"
            f"{pct(r['win_rate'])}|"
        )
    lines += [
        "",
        "## アブレーション",
        "",
        "差は親条件内の成立群と不成立群の観測平均R。判定不能群は別計上した。",
        "同じ週を両群で再抽出した。共通観測週20未満の信頼区間は空欄。",
        "全比較のFold別効果量、件数、信頼区間は ablations.csv に保存した。",
        "",
        "|銘柄|方向|比較|正方向のFold|負方向のFold|95%区間が全て正|95%区間が全て負|",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    follow = []
    for symbol in ("US100", "JP225"):
        for side in ("BUY", "SELL"):
            for condition in sorted({r["child"] for r in ablations}):
                group = [
                    r
                    for r in ablations
                    if (r["symbol"], r["direction"], r["child"])
                    == (symbol, side, condition)
                ]
                pos = sum(r["mean_r_direction"] == "positive" for r in group)
                neg = sum(r["mean_r_direction"] == "negative" for r in group)
                ci_pos = sum(
                    bool(r["mean_r_diff_low"]) and float(r["mean_r_diff_low"]) > 0
                    for r in group
                )
                ci_neg = sum(
                    bool(r["mean_r_diff_high"]) and float(r["mean_r_diff_high"]) < 0
                    for r in group
                )
                lines.append(
                    f"|{symbol}|{side}|{condition}|{pos}|{neg}|{ci_pos}|{ci_neg}|"
                )
                follow.append(
                    {
                        "symbol": symbol,
                        "direction": side,
                        "comparison": condition,
                        "folds_positive": pos,
                        "folds_negative": neg,
                        "intervals_positive": ci_pos,
                        "intervals_negative": ci_neg,
                        "interpretation": (
                            "exploratory_consistent_positive"
                            if ci_pos == len(group)
                            else "exploratory_consistent_negative"
                            if ci_neg == len(group)
                            else "inconclusive_or_heterogeneous"
                        ),
                    }
                )
    lines += [
        "",
        "## 時系列と取引成立性",
        "",
        "経過別成績は entry_delay.csv、同一区間で両結果が観測された比較は delay_paired.csv。",
        "後続候補はその時点まで状態が継続した区間に偏る。初回群は将来の継続を条件にしていない。",
        "開始不明は別区分。B3が連続成立した候補と、一度不成立を挟んだ再成立を区別した。",
        "初回B3との区間内対応差を比較し、成立タイミングの追加検証候補を評価した。",
        "B4は診断時点の取引成立性。固定方式と構造方式の差は決済方式全体の差。",
        "次のM1始値による構造不成立を、診断時の構造未成立から分離した。",
        "",
        "|銘柄|方向|初回B3観測|初回B3うち開始不明|B3診断時構造あり|うち約定時不成立|",
        "|---|---|---:|---:|---:|---:|",
    ]
    for symbol in ("US100", "JP225"):
        for side in ("BUY", "SELL"):
            initial = [
                r
                for r in delay
                if r["symbol"] == symbol
                and r["direction"] == side
                and r["event"] == "first_observed"
            ]
            fills = [
                r
                for r in feasibility
                if r["symbol"] == symbol
                and r["direction"] == side
                and r["condition"] == "B3"
                and r["axis"] == "all"
                and r["method"] == "fixed"
            ]
            lines.append(
                f"|{symbol}|{side}|{sum(int(r['candidates']) for r in initial)}|"
                f"{sum(int(r['candidates']) for r in initial if r['age_bars'] == 'unknown')}|"
                f"{sum(int(r['diagnosis_structure']) for r in fills)}|"
                f"{sum(int(r['invalid_at_open']) for r in fills)}|"
            )
    lines += [
        "",
        "|後続イベント|比較単位|95%区間が全て負|95%区間がゼロを含む|",
        "|---|---:|---:|---:|",
    ]
    for event in ("continuation", "reestablished"):
        rows = [r for r in delay_pairs if r["later_event"] == event]
        lower = sum(
            bool(r["mean_r_diff_high"]) and float(r["mean_r_diff_high"]) < 0
            for r in rows
        )
        includes_zero = sum(
            bool(r["mean_r_diff_low"])
            and float(r["mean_r_diff_low"]) <= 0 <= float(r["mean_r_diff_high"])
            for r in rows
        )
        lines.append(f"|{event}|{len(rows)}|{lower}|{includes_zero}|")
    lines += [
        "",
        (
            "再成立の対応差は、後続候補まで状態が続き、かつ両結果が観測された区間に限定する。"
            "初回と後続の60分窓は重なる場合がある。経過時間の閾値の決定には使わない。"
        ),
    ]
    lines += [
        "",
        "## 解釈と後続研究",
        "",
        (
            "戻し25～75%を単独で加えたB2-Rの効果はUS100 BUYとJP225 BUYで3 Foldとも負方向だった。"
            "US100 BUYは全区間がゼロを含み、JP225 BUYは2 Foldで負方向の95%区間となった。"
            "接近条件B2-TはBUY・SELLともにFoldで方向が変わるため、共通の有効性は確認できない。"
        ),
        (
            "確定反転B3はJP225の両方向で3 Foldとも正方向だったが、全Foldで区間が正に収まった組はない。"
            "US100では方向が揃わず、強い採用根拠にはならない。"
        ),
        (
            "B4の固定ATR平均Rは、銘柄・方向別に3 Foldの観測値を合わせると全4群でB3を下回る。"
            "取引成立性で異なる候補が選ばれるため、方向予測の劣化やSL/TP単独効果としては解釈できない。"
        ),
        "上位足の傾き一致を必須にした比較もFoldによって方向が変わった。方向を分けた検証を維持する。",
        (
            "位置とタイミングの条件付き集計は position_timing_conditions.csv。層内効果の方向、"
            "共通週、観測率を合わせて確認する。B2-R、B2-T、B2の包含関係から生じる情報重複は後続アブレーションの対象。"
        ),
        (
            "上位足や市場構造のフィルターについてFoldと方向をまたいだ再現性を確認する。"
            "一部のFoldや観測群の結果から閾値・方式を選定しない。"
        ),
        "JP225は観測率が相場環境に依存するため、 selection_bias.csv と併読する。US100にも同じ監査を適用。",
        "ブレイクアウト・反転は今回のラベルと戦略入り口から直接評価できないため、別の事前登録が必要。",
    ]
    write_csv(output / "follow_up_candidates.csv", follow)
    (output / "research_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def audit(output):
    run = read_json(output / "manifest.json")
    if run["holdout_evaluated"] or run["analysis_units"] != 12:
        raise ValueError("Unexpected run boundary or incomplete analysis")
    for name, expected in run["outputs"].items():
        if sha256(output / name) != expected:
            raise ValueError(f"Changed analysis output: {name}")
    details = {}
    for symbol in SYMBOLS:
        prior = None
        for year in YEARS:
            directory = output / symbol / str(year)
            projection, timeline, checkpoint = (
                directory / name
                for name in ("projection.npz", "episodes.parquet", "state.json")
            )
            key = {
                "run": run["run_key"],
                "symbol": symbol,
                "year": year,
                "previous_state": prior,
            }
            if not reusable(
                directory / "complete.json", key, (projection, timeline, checkpoint)
            ):
                raise ValueError(f"Unusable partition checkpoint {symbol}/{year}")
            prior = sha256(checkpoint)
            if year >= 2023:
                for direction in ("BUY", "SELL"):
                    if not reusable(
                        directory / f"{direction}-complete.json",
                        {**key, "direction": direction},
                        (directory / f"{direction}.json",),
                    ):
                        raise ValueError(
                            f"Unusable analysis checkpoint {symbol}/{year}/{direction}"
                        )
            actual = pq.read_schema(timeline)
            if not actual.equals(SCHEMA, check_metadata=True):
                raise ValueError(f"Timeline schema differs at {symbol}/{year}")
            table = pq.read_table(timeline)
            at = table["decision_time"].to_numpy()
            k = (
                at * 4
                + enum(table["direction"], ("BUY", "SELL")) * 2
                + enum(table["population"], ("P", "S"))
            )
            with np.load(projection) as data:
                mask = data["cost"] == 2
                expected = (
                    data["at"][mask] * 4 + data["side"][mask] * 2 + data["pop"][mask]
                )
            if len(k) != len(np.unique(k)) or not np.array_equal(
                np.sort(k), np.sort(expected)
            ):
                raise ValueError(f"Invalid episode keys for {symbol}/{year}")
            if np.any((at < year_start(year)) | (at >= year_start(year + 1))):
                raise ValueError("Episode outside its research year")
            for name in TIMES:
                ts = table[f"{name}_time"].to_numpy()
                elapsed = table[f"{name}_seconds"].to_numpy()
                if np.any(np.isfinite(ts) & ((ts > at) | (elapsed != at - ts))):
                    raise ValueError(f"Invalid episode timing: {name}")
            for name in ("base", "tip"):
                opened = table[f"{name}_open"].to_numpy()
                confirmed = table[f"{name}_confirmed"].to_numpy()
                if np.any(
                    np.isfinite(confirmed) & ((confirmed > at) | (confirmed <= opened))
                ):
                    raise ValueError("Unconfirmed swing entered a candidate")
            details[f"{symbol}/{year}"] = {
                "rows": len(k),
                "largest_decision_time": int(at.max()),
                "parquet_bytes": timeline.stat().st_size,
            }
    save_json(output / "output_audit.json", {"status": "ok", "partitions": details})


def bundle(output):
    audit(output)
    report(output)
    files = [
        SPEC,
        CONFIG,
        TEST,
        Path(__file__).resolve().relative_to(Path.cwd().resolve()),
        *sorted(SOURCE.glob("*.py")),
        *sorted(output.glob("*.csv")),
        output / "research_report.md",
        output / "tests.txt",
        output / "input_verification.json",
        output / "manifest.json",
        output / "run_performance.json",
        output / "output_audit.json",
        *sorted(output.glob("*/*/*performance.json")),
        *sorted(output.glob("*/*/*complete.json")),
    ]
    review_manifest = output / "review_manifest.json"
    save_json(
        review_manifest,
        {
            "files": {
                p.as_posix(): {"sha256": sha256(p), "bytes": p.stat().st_size}
                for p in files
            }
        },
    )
    files.append(review_manifest)
    archive = output / "ED-RUN-002-review.zip"
    temp = archive.with_suffix(".partial")
    with ZipFile(temp, "w", ZIP_DEFLATED, compresslevel=6) as handle:
        for path in files:
            handle.write(path, path.as_posix())
    with ZipFile(temp) as handle:
        if handle.testzip() or len(handle.namelist()) != len(files):
            raise ValueError("Review ZIP CRC or file count mismatch")
        from hashlib import sha256 as digest

        manifest = json.loads(handle.read(review_manifest.as_posix()))["files"]
        for name, expected in manifest.items():
            content = handle.read(name)
            if {
                "bytes": len(content),
                "sha256": digest(content).hexdigest(),
            } != expected:
                raise ValueError(f"Archive member mismatch: {name}")
    temp.replace(archive)
    info = {
        "files": len(files),
        "bytes": archive.stat().st_size,
        "crc": "ok",
        "member_hashes": "ok",
        "sha256": sha256(archive),
    }
    save_json(output / "zip_verification.json", info)
    print(json.dumps(info))


if __name__ == "__main__":
    bundle(OUTPUT)
