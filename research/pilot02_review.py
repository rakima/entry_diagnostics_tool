"""Create the review bundle from the completed, fixed-scope pilot run."""

import csv
import json
from bisect import bisect_right
from collections import Counter
from datetime import timedelta
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pyarrow.parquet as pq

from entry_diagnostics_tool import engine, indicators
from entry_diagnostics_tool.config import load_settings
from entry_diagnostics_tool.model import Bar, DataError, Quote, Snapshot
from research.ed_run_001.__main__ import save_json, write_csv
from research.ed_run_001.data import PERIODS, sha256
from research.ed_run_001.features import FEATURE_SCHEMA, BarBook, feature_rows, utc
from research.ed_run_001.labels import LABEL_SCHEMA, label_rows
from research.ed_run_001.pilot02 import (
    CONFIG,
    D0,
    DIRECT,
    END,
    OUT,
    START,
    SYMBOLS,
    VARIANTS,
    epoch,
    load_direct,
    prepared_minutes,
)

ROOT = OUT.parent


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def replay(cfg, direct_manifest):
    settings = load_settings()
    rules = settings.rules
    rows = []
    for symbol in SYMBOLS:
        minutes = prepared_minutes(cfg, symbol)
        native = load_direct(DIRECT, symbol, direct_manifest)
        book = BarBook(
            minutes, cfg["data"]["long_gap_minutes"] * 60, direct_candles=native
        )
        frames = {
            frame: ([c.bar_open_time for c in candles], candles)
            for frame, candles in native.items()
        }
        canonical = "USTEC" if symbol == "US100" else symbol
        for minute in (
            "23:02",
            "23:05",
            "23:15",
            "23:30",
            "23:55",
            "00:00",
            "00:05",
            "01:00",
        ):
            day = "02" if minute.startswith("23:") else "03"
            at = epoch(f"2023-01-{day}T{minute}:00+00:00")
            observed = book.minutes.get(at)
            if observed is None:
                continue
            stamp = utc(at)
            bars = {}
            for frame, (opens, candles) in frames.items():
                # Emulate position 0 by dropping the most recent observed bar.
                end = bisect_right(opens, at)
                bars[frame] = tuple(
                    Bar(utc(c.bar_open_time), c.open, c.high, c.low, c.close)
                    for c in candles[max(0, end - rules.warmup - 1) : max(0, end - 1)]
                )
            m5 = indicators.calculate(bars["M5"], rules)
            bid = observed.open
            snap = Snapshot(
                canonical,
                settings.symbols[canonical].broker_symbol,
                "mt5",
                stamp,
                Quote(stamp, bid, bid + 0.05 * m5.atr),
                bars,
                cfg["market"][symbol]["tick_size"],
                oanda_japan_daily_break=True,
            )
            diagnosis = engine.diagnose(snap, settings)
            try:
                accepted, _ = engine.closed_bars(snap, rules)
                failure = ""
            except DataError as error:
                accepted = {}
                failure = str(error)
            for frame, history in bars.items():
                values = indicators.calculate(history, rules)
                same_input = frame in accepted and accepted[frame] == history
                pre_resume = sum(
                    bar.opened < utc(epoch("2023-01-02T23:00:00+00:00"))
                    for bar in history
                )
                closed = history[-1].opened + timedelta(seconds=PERIODS[frame])
                rows.append(
                    {
                        "symbol": symbol,
                        "time_utc": stamp.isoformat(),
                        "frame": frame,
                        "bars": len(history),
                        "pre_resume_bars": pre_resume,
                        "first_open_utc": history[0].opened.isoformat(),
                        "last_close_utc": closed.isoformat(),
                        "engine_indicator_inputs_equal": same_input,
                        "ema20": values.averages[0],
                        "ema50": values.averages[1],
                        "ema200": values.averages[2],
                        "atr14": values.atr,
                        "rsi14": values.rsi,
                        "status": diagnosis.status,
                        "buy_score": diagnosis.buy.score,
                        "sell_score": diagnosis.sell.score,
                        "frame_gate": failure,
                        "warnings": " / ".join(diagnosis.warnings),
                    }
                )
    write_csv(OUT / "production_replay.csv", rows)


def verify_frozen_samples(cfg):
    """Rerun deterministic D0 slices and compare every persisted field."""
    settings = load_settings()
    spread = cfg["execution"]["spread_atr"]
    commission = cfg["execution"]["commission"]
    slippage = cfg["execution"]["slippage"]
    output = []
    for symbol in SYMBOLS:
        book = BarBook(
            prepared_minutes(cfg, symbol), cfg["data"]["long_gap_minutes"] * 60
        )
        for year in (2022, 2023):
            path = f"{symbol}-{year}.parquet"
            feature_path = D0 / "features.parquet" / path
            epochs = sorted(
                set(
                    pq.read_table(feature_path, columns=["decision_time"])
                    .column("decision_time")
                    .to_pylist()
                )
            )
            indices = {0, len(epochs) - 1, *(i * len(epochs) // 20 for i in range(20))}
            times = sorted(epochs[index] for index in indices)
            select = [("decision_time", "in", times)]
            actual = []
            for coverage in cfg["data"]["coverage"]:
                actual.extend(
                    feature_rows(
                        book,
                        symbol,
                        settings,
                        coverage,
                        spread,
                        cfg["market"][symbol]["tick_size"],
                        START,
                        END,
                        candidate_times=set(times),
                    )
                )
            expected = pq.read_table(feature_path, filters=select).to_pylist()
            fields = FEATURE_SCHEMA.names
            if [{name: row.get(name) for name in fields} for row in actual] != expected:
                raise ValueError(f"D0 feature sample differs: {path}")
            expected_labels = pq.read_table(
                D0 / "labels.parquet" / path, filters=select
            ).to_pylist()
            fields = LABEL_SCHEMA.names
            actual_labels = [
                {name: label.get(name) for name in fields}
                for row in actual
                for label in label_rows(row, book.minutes, commission, slippage, END)
            ]
            if actual_labels != expected_labels:
                raise ValueError(f"D0 label sample differs: {path}")
            output.append(
                {
                    "symbol": symbol,
                    "year": year,
                    "timestamps": len(times),
                    "feature_rows": len(actual),
                    "label_rows": len(actual_labels),
                    "identical": True,
                }
            )
    write_csv(OUT / "d0_replay_check.csv", output)


def summaries():
    month = Counter()
    forward = Counter()
    early = Counter()
    for variant in VARIANTS:
        for symbol in SYMBOLS:
            source = "D0" if variant == "D1-A" else variant
            for kind in ("features", "labels", "exits"):
                (path,) = OUT.glob(f"{symbol}-*/{source}-{symbol}-{kind}.csv")
                for row in read_csv(path):
                    if row["scenario"] != "C2" or row["cohort"] != "frozen":
                        continue
                    key = (variant, symbol, row["population"], row["month"])
                    if kind == "features":
                        month[(*key, "all")] += int(row["count"])
                        if row["outcome"] == "scored":
                            month[(*key, "scored")] += int(row["count"])
                    elif (
                        kind == "labels"
                        and row["method"] == "forward"
                        and row["outcome"] != "purged"
                    ):
                        forward[(*key, row["horizon"], "all")] += int(row["count"])
                        if row["outcome"] == "valid":
                            forward[(*key, row["horizon"], "valid")] += int(
                                row["count"]
                            )
                    elif kind == "exits":
                        flag = row["eligibility"]
                        cause = row["exit_or_invalid_reason"]
                        if (
                            flag == "post_exit_missing"
                            or cause == "missing_before_exit"
                        ):
                            early[(*key, cause, flag)] += int(row["count"])
    monthly = [
        {
            "variant": variant,
            "symbol": symbol,
            "population": pop,
            "month_utc": stamp,
            "scored": month[variant, symbol, pop, stamp, "scored"],
            "candidates": n,
            "rate": month[variant, symbol, pop, stamp, "scored"] / n,
        }
        for (variant, symbol, pop, stamp, kind), n in month.items()
        if kind == "all"
    ]
    write_csv(OUT / "monthly_scoring_C2.csv", monthly)
    write_csv(
        OUT / "forward_validity_C2.csv",
        [
            {
                "variant": variant,
                "symbol": symbol,
                "population": pop,
                "month_utc": stamp,
                "horizon": h,
                "valid": forward[variant, symbol, pop, stamp, h, "valid"],
                "candidates": n,
                "rate": forward[variant, symbol, pop, stamp, h, "valid"] / n,
            }
            for (variant, symbol, pop, stamp, h, kind), n in forward.items()
            if kind == "all"
        ],
    )
    write_csv(
        OUT / "early_exit_delta_C2.csv",
        [
            {
                "variant": variant,
                "symbol": symbol,
                "population": pop,
                "month_utc": stamp,
                "exit_or_invalid_reason": cause,
                "eligibility": status,
                "count": n,
            }
            for (variant, symbol, pop, stamp, cause, status), n in early.items()
        ],
    )
    return monthly, forward, early


def trade_retention():
    """Use observable D3 exits as the retention denominator for D2."""
    rows = []
    for arm in ("A", "B"):
        for symbol in SYMBOLS:
            folder = OUT / f"{symbol}-direct-{arm.lower()}"
            strict = folder / f"D2-{arm}-{symbol}-labels.csv"
            adaptive = folder / f"D3-{arm}-{symbol}-labels.csv"
            strict_forward = [
                row for row in read_csv(strict) if row["method"] == "forward"
            ]
            adaptive_forward = [
                row for row in read_csv(adaptive) if row["method"] == "forward"
            ]
            if strict_forward != adaptive_forward:
                raise ValueError(f"D3 changed fixed-horizon labels: {arm} {symbol}")
            counts = Counter()
            exits = folder / f"D3-{arm}-{symbol}-exits.csv"
            for row in read_csv(exits):
                if row["eligibility"] == "unresolved":
                    continue
                key = tuple(
                    row[name]
                    for name in (
                        "population",
                        "side",
                        "scenario",
                        "month",
                        "method",
                        "cohort",
                        "horizon",
                        "target",
                        "exit_or_invalid_reason",
                        "holding_bucket",
                    )
                )
                counts[key, "d3_observable"] += int(row["count"])
                if row["eligibility"] == "common":
                    counts[key, "d2_common"] += int(row["count"])
            for (key, flag), count in counts.items():
                if flag != "d3_observable":
                    continue
                common = counts[key, "d2_common"]
                row = dict(
                    zip(
                        (
                            "population",
                            "side",
                            "scenario",
                            "month",
                            "method",
                            "cohort",
                            "horizon",
                            "target",
                            "observed_exit",
                            "holding_bucket",
                        ),
                        key,
                        strict=True,
                    )
                )
                row.update(
                    symbol=symbol,
                    arm=arm,
                    d3_observable=count,
                    d2_common=common,
                    d2_retention=common / count,
                )
                rows.append(row)
    write_csv(OUT / "trade_retention_by_observed_exit.csv", rows)


def report(execution, cfg):
    monthly, forward, early = summaries()
    trade_retention()
    memory_file = OUT / "working-set.csv"
    peak = (
        max(
            (int(row["working_set_sum_bytes"]) for row in read_csv(memory_file)),
            default=0,
        )
        if memory_file.exists()
        else 0
    )
    product_bytes = sum(
        path.stat().st_size for path in OUT.rglob("*") if path.is_file()
    )
    wall = execution["wall_seconds"]
    headers = ["| 条件 | US100 1月 | JP225 1月 |", "| --- | ---: | ---: |"]
    for variant in VARIANTS:
        found = [
            row
            for row in monthly
            if row["variant"] == variant
            and row["population"] == "coverage_1.000"
            and row["month_utc"] == "2023-01"
        ]
        cells = " | ".join(
            f"{row['scored']:,}/{row['candidates']:,} ({row['rate']:.1%})"
            for row in found
        )
        headers.append(f"| {variant} | {cells} |")
    rescue = Counter()
    for (variant, symbol, pop, _, reason, flag), value in early.items():
        if pop == "coverage_1.000" and flag == "post_exit_missing":
            rescue[variant, symbol, reason] += value
    rescue_table = "\n".join(
        f"| {variant} | {symbol} | {rescue[variant, symbol, 'sl']:,} | {rescue[variant, symbol, 'tp']:,} |"
        for variant in ("D3-A", "D3-B")
        for symbol in SYMBOLS
    )
    validity = []
    for symbol in SYMBOLS:
        cells = []
        for horizon in (5, 15, 30, 60, 120):
            key = "D3-B", symbol, "coverage_1.000", "2023-01", str(horizon)
            cells.append(f"{forward[*key, 'valid'] / forward[*key, 'all']:.1%}")
        validity.append(f"| {symbol} | {' | '.join(cells)} |")
    regime_files = OUT.glob("JP225-direct-b/D3-B-JP225-regimes.csv")
    regime = Counter()
    for path in regime_files:
        for row in read_csv(path):
            if (
                row["population"],
                row["method"],
                row["horizon"],
                row["month"],
                row["cohort"],
            ) == ("coverage_1.000", "forward", "60", "2023-01", "frozen"):
                regime[row["atr_group"], row["outcome"]] += int(row["count"])
    atr_groups = []
    for group in ("low", "normal", "high"):
        valid, invalid = regime[group, "valid"], regime[group, "invalid"]
        atr_groups.append(
            f"{group} {valid:,}/{valid + invalid:,} ({valid / (valid + invalid):.1%})"
        )
    text = f"""# ED-RUN-001-PILOT-02

実行範囲は UTC の2022年12月および2023年1月。両銘柄・BUY/SELL・C0〜C4・固定ATRと構造方式。候補上限なし。2026年のデータは入力に含まれない。2021〜2025年の全期間は未実行。採点ロジック、約定価格モデル、配点、閾値を固定した。

## 比較仕様と休場根拠

D0のZIPと8本のParquetは既存ハッシュに照合した。候補時刻の等間隔サンプルを再計算して、全永続化項目が既存D0と一致することを d0_replay_check.csv に記録した。D1-Aは確認済み休場リストが空のためD0と同じ処理であり、D0集計を参照する。D1-Bは事前指定の2区間について、再開を含まない欠損分の区間が完全一致した場合にのみ400足履歴を継続する。各区間は観測空白として保存した。

OANDAの2022年末年始告知の訂正版は公開されているが、銘柄別のリンク先時間表を取得できず、空白全体の根拠を確認できなかった。2023年1月17日03:00 JSTの早仕舞いは別のOANDA告知で確認済みで、空白全体の立証には使用していない。M1再取得調査で同じ空白を確認した事実と、その間にティックが無かったことの立証は区別した。
[年末年始告知](https://www.oanda.jp/info/975)・[1月早仕舞い告知](https://www.oanda.jp/info/979)

D2-A/BはそれぞれD1-A/Bの空白条件を用い、ネイティブM5/M15/H1を採用する。M1由来の品質90%と100%をそのまま比較軸として維持し、ネイティブ足における両行は同じ計算を共有する。M5のM1生成ではどちらの条件も5本必要。D0時点に対応する集計は候補IDの時点を固定した。新規時点は別コホート、既存時点で新たに採点可能になったものは scored_overlap.csv に出力した。

D3-A/BはD2の特徴量を共有する。SL/TP確定までM1連続を要求し、決済後欠損を別集計した。事前登録の観測空白・確認済み休場を予定保有区間がまたぐ場合は対象外。時間切れ・将来リターン・固定期間MFE/MAEは全区間M1連続。一足内両到達はSL優先。決済が早まってもFoldと終了時点のpurgeは予定保有期間で判定した。保有時間が不明の未決済行は不明区分で、結果別の率には観測できた分母を使う。

## 採点可能率

C2・構成率100%・D0時点固定、BUY/SELL合計。時刻別・月別・除外理由・スコア帯の内訳は各 features CSV。

{chr(10).join(headers)}

## ラベル適格性と選択バイアス

各 labels CSV にシナリオ・方向・保有期間・方式・ATRターゲット別の分母および理由を保存した。固定期間の成績評価対象は5・15・30・60・120分。取引ラベルは従来通り15・30・60・120分。60分の分布集計はC2の特徴量ごとに、欠損を除く全候補と有効ラベル群で測定した。ATR群は既存ルール準拠の0.6/1.8、トレンド代理区分はEMA順序と傾きの符号一致を使用した。欠損で評価対象が偏るため、特徴量・ラベル適格性は分けて解釈する。

C2・ネイティブ足100%行・2か月合計の追加決済ラベル。保有期間と複数固定ATRターゲットを含むラベル単位の合計。

| 条件 | 銘柄 | SL追加 | TP追加 |
| --- | --- | ---: | ---: |
{rescue_table}

共通母集団、実現Rを復活させた決済、決済前の不明は各 exits CSV。未観測の市場経路を復元できないため、早期決済が残りやすい選択は引き続き存在する。保有時間区分は [0,5)、[5,15)、[15,30)、[30,60)、[60,120] 分の順。trade_retention_by_observed_exit.csv はD3で観測できた決済を分母とし、D2の共通件数と割合を示す。結果不明の候補は元の exits CSV に記録した。データ処理条件の判断には損益やPFを使用していない。

1月・D3-B・C2・D0固定時点の固定期間ラベル有効率。Fold/終了purgeを分母から除いた。

| 銘柄 | 5分 | 15分 | 30分 | 60分 | 120分 |
| --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(validity)}

JP225の60分ラベルをATR相対水準別に見ると、{", ".join(atr_groups)}。この下位集計にはpurgeも無効として含め、特徴量が取得できた水準を表示した。ATR群の構成が有効群に偏ることを示す探索的結果で、ATRの因果効果は測定していない。

## 現行v1.4.0の再現

本番データ取得は足ごとに401本を要求し、位置0の最新1本を外す。エンジンは評価時点までに確定した400足を検証する。休場による履歴リセットは無く、最新確定足の鮮度検査は別に存在する。EMAは窓の最初の終値から再帰、ATR/RSIは初期平均からWilder平滑化。休場明けの前の終値との差は真の値幅に反映される。production_replay.csv は過去直接足とM1始値BidにC2の想定スプレッドを加えた気配値でエンジンを呼び出した。実際の過去気配値は未再現。両銘柄は400本の確保後も最新足の鮮度で再開直後に診断不可となり、確認した時点では1月3日09:00 JSTに採点できた。

## 負荷と全期間に向けた対応

各工程は execution.json を参照。実測の並列実行壁時計 {wall:.1f} 秒、測定開始後の並列ワーキングセット最大 {peak / 2**20:,.1f} MiB、計測時点に存在するラン成果物 {product_bytes:,} バイト。ワーキングセット合計には各プロセスの共有ページの重複を含む。
同じ並列構成の単純日数比例では {wall * 1826 / 62 / 3600:.2f} 時間程度。連続性、評価可能時点、ディスク・並列競合で変動し、全期間の統計処理・上位足取得時間は別途必要。短縮実行のため、2,000回/最低20週の統計設定を記録し、信頼区間算出や損益の比較はしていない。

全期間は銘柄・暦年のパーティションで足とラベルを生成できる。各年冒頭に直前の有効400本と直近の未確認長期空白を引き継ぎ、年末に後続最大120分のM1を確保する。Foldまたは評価終了をまたぐ予定保有は後続データがあってもpurgeを維持する。現行パイロット用キャッシュは銘柄・処理別の集計CSV、入力とコードハッシュ、完了マーカーで再利用する。全期間では既存の年別Parquetを活用し、特徴量・ラベルの全行辞書化と集計間のメモリ共有を避ける設計が必要。銘柄ごとの履歴を一括展開する現行BarBookと、集計での母集団照合・週ブロック単位の保持が確認対象。2021・2023・2025の1日照合では6系列とも取得できた。全期間の連続取得と銘柄別履歴上限は未検証。
"""
    (OUT / "research_report.md").write_text(text, encoding="utf-8")
    save_json(OUT / "run_configuration.json", cfg)


def main():
    import tomllib

    direct = json.loads((DIRECT / "manifest.json").read_text(encoding="utf-8"))
    execution = json.loads((OUT / "execution.json").read_text(encoding="utf-8"))
    cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    replay(cfg, direct)
    verify_frozen_samples(cfg)
    report(execution, cfg)
    files = [
        CONFIG,
        DIRECT / "manifest.json",
        D0 / "data_specification.md",
        Path("docs/research/ed-run-001-pilot-02.md"),
        Path("research/pilot02_review.py"),
        Path("research/tests/test_pilot02.py"),
        *(
            Path(f"research/ed_run_001/{name}.py")
            for name in ("data", "features", "labels", "pilot02")
        ),
        *sorted((ROOT / "inspection").glob("*.csv")),
        ROOT / "inspection" / "summary.json",
        *sorted(
            path
            for path in OUT.rglob("*")
            if path.is_file()
            and path.suffix in {".csv", ".json", ".md", ".txt"}
            and path.name not in {"done.json", "review_manifest.json"}
        ),
    ]
    manifest = OUT / "review_manifest.json"
    save_json(
        manifest,
        {
            "files": {
                p.as_posix(): {"bytes": p.stat().st_size, "sha256": sha256(p)}
                for p in files
            }
        },
    )
    zip_path = ROOT / "ED-RUN-001-PILOT-02-review.zip"
    with ZipFile(zip_path, "x", compression=ZIP_DEFLATED) as archive:
        for path in (*files, manifest):
            archive.write(path, path.as_posix())
    with ZipFile(zip_path) as archive:
        bad_file = archive.testzip()
        if bad_file is not None:
            raise ValueError(f"ZIP CRC failed: {bad_file}")
        count = len(archive.namelist())
    checks = {
        "archive": zip_path.as_posix(),
        "files": count,
        "bytes": zip_path.stat().st_size,
        "crc": "ok",
        "sha256": sha256(zip_path),
    }
    save_json(ROOT / "zip_verification.json", checks)
    print(json.dumps(checks))


if __name__ == "__main__":
    main()
