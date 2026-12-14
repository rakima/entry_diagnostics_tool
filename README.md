# 市場診断（MT5 / CSV）

現行パッケージは **0.1.0** です。標準画面の変更に合わせ、次回の配布版を **0.2.0** とする案です。客観診断エンジンは **1.0.0**、客観診断DBスキーマは **1** です。

USTEC（US100）とJP225の観測情報を表示する裁量判断補助ツールです。銘柄選択、手動更新、接続設定への移動は全タブで使えます。

- **市場診断**ではBid/Ask、コスト、各時間足のEMA配列・ATR・RSI、確定スイング・支持抵抗帯を比較できます。BUY/SELL別にSL・TPを選ぶと、対応する損失幅、利益幅、RR、理論損益分岐勝率を表示します。候補順は価格距離順です。
- **診断詳細**では指標値、構造帯の根拠、価格換算と丸め、適用設定、更新ログを確認できます。
- **設定**ではMT5端末、照合情報、銘柄、時計設定を管理します。接続は読取専用です。

評価点と売買推奨は標準画面の対象外です。損益分岐勝率は選択価格と追加コストから計算した値です。 [設計・計算仕様](docs/objective-market-diagnostics.md)

## Windowsで起動

このディレクトリを作業ディレクトリにして、CPython 3.12 x64で実行します。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[mt5,dev]"
.\.venv\Scripts\python.exe -m pytest
```

CSVだけ使う場合のインストールは `pip install -e ".[dev]"` です。既定の設定は [default.toml](src/entry_diagnostics_tool/default.toml) にあります。変更する値だけを `local.toml` に書き、起動時に `--config .\local.toml` で指定します。

```toml
[symbols.USTEC]
broker_symbol = "USTEC"
```

| 設定 | 意味 |
|---|---|
| `broker_symbol` | 気配値一覧の完全一致シンボル名。既定はUS100とJP225 |
| `timezone` と `preferred_start/end` | 旧採点履歴の再現に使う優先時間帯 |
| `extra_cost` | 価格幅に換算した往復手数料・スリッページ等の見積もり。既定ゼロ |
| `spread_max_price` | 任意の銘柄別スプレッド上限。価格単位。ATRベース上限も適用 |
| `scoring` | 旧設定形式。客観診断では指標期間、構造・バッファ・鮮度・スプレッドに関する項目を使用 |

### MT5で起動

引数を付けずに起動すると、入力検証を通過した保存済みの設定で診断を開始します。保存済みの設定がないか不正な場合は「設定」タブを開きます。画面上部の「MT5接続設定」からも同じタブに移動できます。

```powershell
.\.venv\Scripts\entry-diagnostics.exe
```

1. 対象端末にMT5画面からログインし、対象銘柄を気配値一覧に表示します。動作確認には検証用端末を使います。
2. 診断GUIで `terminal64.exe` を選択し、口座番号、サーバー名、USTECとJP225の実際のMT5シンボル名を入力します。
3. 確認済みの時計設定を1期間につき1行、`開始UTC,終了UTC,オフセット秒` の形式で入力します。開始を含み終了を除きます。複数期間は改行して指定し、取得する履歴すべてをカバーしてください。
4. 「接続して診断」を押します。設定を変更する場合は画面上の「MT5接続設定」を開きます。

OANDA証券では米国夏時間中がUTC+3、標準時間中がUTC+2です。米国東部時間の切替規則をUTCに換算した入力例を示します。各行は開始を含み終了を除きます。取得する最古の足が最初の開始より前なら、さらに前の期間も追加してください。 [OANDA証券のサーバー時刻仕様](https://www.oanda.jp/lab-education/dictionary/gmt/) · [NISTの米国夏時間規則](https://www.nist.gov/pml/time-and-frequency-division/popular-links/daylight-saving-time-dst)

```text
2026-03-08T07:00:00Z,2026-11-01T06:00:00Z,10800
2026-11-01T06:00:00Z,2027-03-14T07:00:00Z,7200
2027-03-14T07:00:00Z,2027-11-07T06:00:00Z,10800
2027-11-07T06:00:00Z,2028-03-12T07:00:00Z,7200
```

「接続して診断」を押して入力検証を通過すると、端末、照合用の口座番号・サーバー名、銘柄、時計設定をWindowsのユーザー別設定ファイル `%LOCALAPPDATA%\entry_diagnostics_tool\connection.json` に保存します。次回の引数なし起動で自動的に使用します。口座番号とサーバー名はこのローカルファイルで保持し、ログや診断履歴には保存しません。パスワードは入力・保存しません。

#### コマンドラインで接続先を指定する場合

対象端末にMT5画面からログインし、対象銘柄を気配値一覧に表示します。実運用と切り離した検証用端末を使用してください。`ENTRY_DIAGNOSTICS_MT5_ACCOUNT` と `ENTRY_DIAGNOSTICS_MT5_SERVER` を起動するプロセスの環境に設定します。照合のみに使い、ログや履歴には保存しません。端末側のヒストリーで各時間足のウォームアップ本数（既定400）に形成中の1本を加えた数が必要です。

```powershell
.\.venv\Scripts\entry-diagnostics.exe --terminal '<terminal64.exeのパス>' --clock-profile .\runtime\clock.toml
```

時計プロファイルには、端末時刻が実UTCと比較して何秒進んでいるかを、確認済み期間ごとに定義します。以下は **UTCのオフセットがゼロと確認できた場合だけ** の構文例です。

```toml
[[periods]]
start = "2026-11-01T00:00:00Z"
end = "2027-01-01T00:00:00Z"
offset_seconds = 0
```

開始は包含、終了は除外です。取得する全履歴と気配値をカバーし、オフセット変更前後の期間は別々の連続区間で指定します。気配時刻が一意に定まらない場合は診断不可です。古い気配は参考時点を表示し、上位足の一部が未取得の場合は利用できる情報を表示します。MT5が提供する足がBid以外を基準とする場合も診断不可です。 [MT5のチャート価格基準](https://www.mql5.com/en/book/automation/symbols/symbols_chart_mode)

### 保存済みCSVで起動

以下の例では、`sample-data/USTEC/` と `sample-data/JP225/` の下に、それぞれ `M5.csv`、`M15.csv`、`H1.csv`、`snapshot.json` を置きます。CSVのヘッダーは `time,open,high,low,close` で、`time` は足の開始時刻をISO 8601とタイムゾーン付きで指定します。評価時刻以前に確定した足が各時間足で既定400本必要です。

```json
{
  "broker_symbol": "US100",
  "evaluated_at": "2026-12-09T15:00:05Z",
  "quote_time": "2026-12-09T15:00:04Z",
  "bid": 20000.0,
  "ask": 20000.8,
  "tick_size": 0.1,
  "price_basis": "bid"
}
```

```powershell
.\.venv\Scripts\entry-diagnostics.exe --csv .\sample-data
```

CSVの気配値は保存時点のスナップショットです。比較表の全項目を表示するには各時間足で必要な確定足本数を用意します。空の時間足を表すときは列ヘッダーだけのCSVを置きます。足の終値による気配の補間は行いません。

## 表示更新と履歴

- 自動更新は5秒ごとです。同じM5足内の気配変化や状態変化も画面に反映します。取得はワーカーで行い、GUIには選択中の銘柄・接続先の結果だけを反映します。
- 取得エラー時は最新の失敗時刻・理由を表示します。同じ銘柄・接続先の前回結果を保持する場合は、表示中の気配と診断の時刻をヘッダーで確認できます。新しい銘柄・接続先を選ぶと前回の表示をクリアします。
- 古い気配の参考時点、日次休場前の確定足を使用した時間足・足時刻、過大スプレッド、足不足を別々に表示します。過大スプレッド時は観測値を残し、参考取引条件を算出対象外にします。空白の原因は追加根拠がない限り特定しません。
- 新規M5確定足、利用状態・参考時点の変化、手動更新、新しい取得失敗状態を保存します。価格だけの変化では保存しません。保存に失敗しても利用可能な診断は表示します。
- 客観診断履歴は既定で `runtime/market_diagnostics.sqlite3` に保存します。変更には `--market-db` を使います。画面の「直近保存」は最後に保存した行であり、画面更新のたびに新しい行が生成されるわけではありません。

```powershell
.\.venv\Scripts\python.exe -m entry_diagnostics_tool --csv .\sample-data --config .\local.toml --market-db .\runtime\market_diagnostics.sqlite3
```

旧採点の `--db` は旧履歴の指定に使います。旧SQLiteを客観診断に転用すると書き込みを拒否します。旧履歴再計算はPythonの `History.replay(record_id)` と次のオフラインコマンドから利用できます。

```powershell
.\.venv\Scripts\entry-diagnostics.exe --db .\runtime\diagnostics.sqlite3 --replay 1
```
