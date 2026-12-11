# ED-RUN-001-PILOT-02 再現手順

研究対象は UTC の 2022-12-01 以上 2023-02-01 未満。学習と検証の境界は
2023-01-01 UTC。最長120分の予定保有期間を使って境界を purge する。
US100・JP225、BUY・SELL、C0〜C4、M1生成足の構成率90%・100%を比較する。

## 入力と実行

- 前回の ED-RUN-001-PILOT のレビューZIP、年別特徴量／ラベルParquet、完了マーカーを所定位置に置く。
- 前回の切り出し済みM1と `pilot-proposal.toml` を使う。全期間の元CSVは不要。
- MT5直接足は `research/data/processed/ed-run-001-pilot-02-direct/` に置く。
  ファイル名は `{symbol}-{frame}.parquet`、列はUTC秒の `open_time` と
  `close_time` およびBid OHLC。銘柄・時間足・行数・SHA-256などを
  `manifest.json` の `files` に記録する。再取得はMT5の読み取り専用APIで行う。
- 観測空白・指標照合などの検証CSVは `research/results/ed-run-001-pilot-02/inspection/` に置く。

依存関係は既存の研究用環境を使う。実行先は子リポジトリのルート。

```powershell
.\.venv\Scripts\python.exe -m research.ed_run_001.pilot02
.\.venv\Scripts\python.exe -m pytest -q -rs -p no:cacheprovider tests research/tests
.\.venv\Scripts\python.exe -m research.pilot02_review
```

結果は `research/results/ed-run-001-pilot-02/run/`。テスト結果を
`tests.txt` としてこのディレクトリに保存すると、レビューZIPに収録される。
同じ入力・コードのハッシュを持つ完了済み銘柄／処理の集計を再利用する。
キャッシュされた工程のタイムは初回処理時間、壁時計は今回の実行時間。
再梱包は出力ZIPを別途保存してから行う。ZIP作成は同名上書きを拒否する。

## 比較軸

| 条件 | 指標履歴 | 特徴量用上位足 | 取引ラベル |
| --- | --- | --- | --- |
| D0 | 前回の保存済み条件 | M1生成 | 全保有期間連続 |
| D1-A | 検証済み休場のみ継続。今回は該当なし | M1生成 | 全保有期間連続 |
| D1-B | D1-Aと事前登録した2つの観測空白で継続 | M1生成 | 全保有期間連続 |
| D2-A/B | D1-A/Bに対応 | MT5直接足 | 全保有期間連続 |
| D3-A/B | D1-A/Bに対応 | MT5直接足 | SL/TP決済確定まで連続 |

D0候補時点は同じ銘柄・UTC時刻を用いて固定する。直接足だけに現れる時点は別コホートで集計し、
D0と同じ時点で新たに採点可能になる事象とは区別する。両方向と5種類のコストは同じ足を使用する。
直接足を採用しても、M1経路なしに約定・評価価格を計算しない。D3の固定期間リターン・MFE・MAEの
連続性は維持する。各取引ラベルの決済までの経路を観測できた場合も、登録済み空白をまたぐ
予定保有区間は無効とする。C2の補助集計は保有期間と利確幅ごとに1件を数える。

現行エンジン再生の気配値はM1始値をBidおよびC2スプレッドの基準にする。実際の過去の
Bid/Askティック履歴は再現条件に含まれない。収録する品質集計は損益による採否判断を目的にしない。
