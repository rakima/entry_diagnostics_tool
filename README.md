# MT5 エントリー診断

USTEC（US100）とJP225について、現在のAskでのBUYとBidでのSELLをそれぞれ0〜100点で評価する裁量判断補助ツールです。点数はルールへの適合度です。MT5から読み取るのは端末・セッション照合情報、銘柄メタデータ、気配・足データです。注文機能はありません。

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
| `timezone` と `preferred_start/end` | 指定時刻帯を市場環境点に反映。既定は平日のNY時間09:30〜16:00と東京時間09:00〜15:30。ブローカーの営業日カレンダーとは別の設定 |
| `extra_cost` | 価格幅に換算した往復手数料・スリッページ等の見積もり。既定ゼロ |
| `spread_max_price` | 任意の銘柄別スプレッド上限。価格単位。ATRベース上限も適用 |
| `scoring` | 配点、指標期間、スイング、SL・TP、スプレッド、急変等の閾値 |

### MT5で起動

引数を付けずに起動すると、入力検証を通過した保存済みの設定で診断を開始します。保存済みの設定がないか不正な場合は、GUIに「MT5接続設定」が表示されます。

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

開始は包含、終了は除外です。取得する全履歴と気配値をカバーし、オフセット変更前後の期間は別々の連続区間で指定します。時刻が一意に決まらない、気配が古い、足が不足している場合には診断不可を表示します。MT5が提供する足がBid以外を基準とする場合も診断不可です。 [MT5のチャート価格基準](https://www.mql5.com/en/book/automation/symbols/symbols_chart_mode)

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

CSVの気配値は評価時点のスナップショットを使います。足の終値から気配値を補完する処理はありません。同じ足のCSVを更新して採点したい場合は手動更新を使います。

## 採点と履歴

更新時に気配値や足を取得できなかった場合は、最新の診断不可の時刻と理由を表示します。同じ銘柄・接続設定で前回の診断詳細があれば、前回の気配値と採点根拠を画面に残します。銘柄または接続設定を切り替えると、表示は新しい診断の取得を待ちます。

更新エラーや注意事項の詳細は下部の「更新ログ」に表示します。同じ注意が継続している間は繰り返し追加しません。BUY・SELL欄は更新前のスクロール位置を維持し、銘柄や接続設定の変更時は先頭に戻します。

起動時からM5・M15・H1の直近の履歴を取得し、既定では各400本の確定足を計算に使用します。最新のBid/Askが古い場合でも、その気配と当時の確定足が揃えば、最終気配の時刻を評価時刻とする「参考診断」を表示します。Bid/Ask自体が取得できない場合や、時刻が未来になる場合は診断できません。新しい気配が取得できると現在の診断に切り替わります。

EMAは取得窓の最初の終値で初期化します。ATR14とRSI14には最初の期間の平均を初期値とするWilder平滑を使います。右側の確認本数が確定してからスイングを利用します。OHLCの重複と不正値は診断不可とし、休場とデータ欠損を区別できない足間隔は警告に残します。方向別に有効なSLが見つからない場合は総合点を欠損として返します。

BUYのSL・TPはBidでの出口、SELLはAskでの出口として表示します。SELLでは現在スプレッドをBidの構造価格に足して出口価格を推定します。RRは構造価格をティックサイズに丸めてから計算し、追加コストも反映します。約定時に変動するスプレッドやスリッページは将来値として予測しません。経済イベントは初期状態で未確認です。検証済みデータがある場合に限り、入力の `event_risk` に `clear` または `risk` を指定できます。

選択中の銘柄を表示し、新しいM5確定足と手動更新を履歴化します。同じM5内でも診断可否・状態の変化は記録します。履歴は既定で `runtime/diagnostics.sqlite3` に保存し、`--db` で変更できます。SQLiteの `diagnoses` には診断ID、時刻、銘柄、BUY/SELLスコア、内訳、理由の差分、ロジック版、設定、気配値があり、`bar_sets` に正規化済みOHLCを保存します。設定ハッシュと足セットのハッシュはSHA-256です。入力取得に失敗した診断も履歴に残り、再計算には入力が保存された診断IDを使用します。

```python
from pathlib import Path
from entry_diagnostics_tool.storage import History

result = History(Path("runtime/diagnostics.sqlite3")).replay(record_id=1)
print(result.buy.score, result.sell.score)
```

`engine.diagnose(snapshot, settings)` はMT5・GUI・現在時刻から独立しています。将来の検証では同じエンジンを呼び、約定・保有期限・TP/SL判定や最大DDの集計規則は別途定義します。
