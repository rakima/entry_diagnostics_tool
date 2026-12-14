# 客観診断の設計・Phase 2仕様

ツールは、確定足の市場環境・価格構造と、観測した取引条件を裁量判断のために提示する。ED-RUN-001～011の判断は[研究終了記録](research/ed-research-closure.md)に従う。現行V1を標準機能に導入せず、2026年最終OOSの隔離を維持する。

## Phase 1で承認した構成

`MT5Source / CSVSource → Snapshot → 市場データ検証 → 客観診断 → 標準画面・客観診断履歴` とする。今後の標準画面は一覧＋詳細タブとし、上部に銘柄、接続、気配鮮度、手動更新を配置する。メインには時間足比較、価格構造、ボラティリティ、取引コスト、方向別参考価格を置く。詳細タブには計算根拠と更新ログを置き、既存の接続設定フォームを維持する。長い結果はスクロールに対応する。

Phase 2は結果型、純粋計算、保存APIを追加する。Phase 3は標準画面とサービスの接続、Phase 4は手動SL/TP画面、Phase 5は確定足チャート、Phase 6は承認済みデモ環境での統合確認を扱う。Phase 3では気配の変化を表示へ反映し、SQLiteへの自動保存は新M5・状態遷移・参考時点の更新を基準に分離する。エラー時は同一銘柄の前回結果を日時付きで保持し、銘柄・接続先変更時は表示を切り替える。手動シミュレーターはユーザー操作で参考値を取り込み、編集中の値を自動更新から保護する。

Phase 3の標準GUIとCLIは客観診断経路を使用する。旧 `engine.diagnose`、`engine.evaluate`、`VERSION = "1.4.0"`、`scoring.py`、旧結果型、研究のインポート先、旧 `History.replay` を保つ。旧採点履歴は旧Python APIと明示指定のオフラインreplayから参照する。

## 使用例

```python
from pathlib import Path

from entry_diagnostics_tool.config import load_settings
from entry_diagnostics_tool.csv_source import CSVSource
from entry_diagnostics_tool.market_diagnosis import MarketSettings, diagnose_market
from entry_diagnostics_tool.market_history import MarketHistory

settings = load_settings()
config = MarketSettings.from_settings(settings, "USTEC")
snapshot = CSVSource(Path("fixtures")).read(config.symbol, settings.symbols[config.symbol])
result = diagnose_market(snapshot, config)

history = MarketHistory()
record = history.save(snapshot, config)
assert history.replay(record) == result
```

## 結果の読み方

- `MarketDiagnosis` は観測気配、気配経過秒、元の評価時刻、実際に使った基準時刻 `as_of`、価格基準、結果と規則のバージョン、適用設定を保持する。状態コードは `available`、`reference`、`partial`、`unavailable`。セクションごとの理由と方向別の未算出理由も保持する。未知・不正・未来時刻の気配は計算で使わない。接続先照合失敗は入力取得失敗としてサービス側で扱う。
- 有効な古い気配は気配時点へ切り戻し、その時点までに確定した足だけを用いる。MT5の1秒の時計許容差は確定足の締切を進めない。MT5側で検証済みのOANDA日次休場持ち越しを含め、各時間足の確定時刻と足の空白件数を保持する。空白原因の推定や価格補間は行わない。
- 非Bid足は構造・指標・参考価格に使わない。OHLC異常・重複・不足・鮮度不足は当該足種を無効化する。他の足種の計算は継続する。M5 ATRが利用できない場合はATR基準の帯と参考価格を算出しない。過大スプレッド・不正ティックサイズは観測情報を残し、参考価格を抑止する。
- `FrameAnalysis` は厳密なEMA配列（昇順／降順／混在）、全EMAの期間差、Bid−EMA、Wilder RSI/ATR、構造窓の高安、ATRの確定時刻付き履歴、1・3・5確定足の終値差を保持する。F15相当は最新ATR÷直前30 ATRの中央値、F16相当は最新TR÷直前ATR。非有限の計算値は理由付き未算出。取得元の気配や足の時刻はUTCで扱う。
- スイングは右側参照足が閉じた時点で確定する。極値足の開始時刻と確認時刻を別々に保持する。帯のメンバーは集約に使用したピボットそのもの。帯からの価格差はBidから帯内の最も近い点を引いた値で、帯内では0。距離のATR正規化は時間足別スイングで当該足のATR、集約帯でM5 ATRを用いる。高値・安値更新は直近2個の同種スイングを比較する。

## 参考価格と損益

BUYの入口はAsk、出口はBid。SELLの入口はBid、出口はAskで、構造価格にバッファを適用した後に現在スプレッドを一度加える。将来出口のスプレッドが現在値と等しいという仮定を、SELL結果の `assumed_exit_spread` に記録する。実際の約定はモデル化しない。

SLの基準はM5の方向別確定スイングで、スイングが帯に含まれる場合は外側の端を使う。TPは各帯の手前側の端を使う。SLは構造から外側へ、TPは帯の手前へATR倍率のバッファを適用する。各候補に構造価格・由来・バッファ・適用後価格・出口側換算後価格・丸め後価格を記録する。丸めはティックを単位にBUYは切り下げ、SELLは切り上げ。入力価格を十進座標で比較し、入口気配は丸めない。同値と逆位置は理由付き棄却、正のサブティック差は保持する。適格候補を価格距離で並べる。旧採点のSL距離制限、TP距離上限、障害強度順位、件数上限は適用しない。候補IDは同じ方向・結果の中で一意。SL候補がない場合でもTP候補を保持する。

`payoff(side, entry, stop, target, cost)` は手動シミュレーターから再利用できる純粋計算。追加往復コストを価格幅 C、方向を BUY +1／SELL −1 とすると、損失幅は s×(入口−SL)+C、利益幅は s×(TP−入口)−C。価格順序が妥当で両幅が正なら RR は利益幅÷損失幅、損益分岐勝率は損失幅÷両幅の合計。利益幅が0以下の場合は幅と理由を残し、RR・損益分岐勝率は未算出。価格側の換算で使ったスプレッドを損益式にもう一度加えない。各計算はSL・TP候補IDで追跡できる。

## 設定互換

既存のTOML既定値と上書き順を維持する。客観診断はロード済み設定から以下だけを投影し、設定ファイルを自動で編集しない。

| 設定 | 型・単位 | 既定値 |
|---|---|---|
| `ema_periods`, `warmup`, `atr_period`, `rsi_period`, `slope_bars` | 整数・確定足本数 | 20/50/200、400、14、14、5 |
| `pivot_radius`, `structure_bars` | 整数・確定足本数 | 2、65 |
| `zone_atr`, `stop_buffer_atr`, `target_buffer_atr`, `spread_max_atr` | 数値・ATR倍率 | 0.30、0.25、0.10、0.25 |
| `quote_age_seconds`, `bar_delay_seconds` | 正の整数・秒 | 30、90 |
| `broker_symbol`, `spread_max_price`, `extra_cost` | 銘柄名、任意の正の価格幅、非負の価格幅 | US100/JP225、未設定、0 |

不正値は設定ロード時、または客観診断設定の構築時に拒否する。EMAの表示には結果内の実設定を使用する。採点配点、評価区分、売買方向のRSI閾値は投影しない。

## SQLite

既定は `runtime/market_diagnostics.sqlite3`。旧DBの移行は不要。SQLiteの識別子とスキーマバージョンで新旧を判別し、取り違え時に書き込みを拒否する。新スキーマは **1**、エンジンは **1.0.0**、計算規則は **1**。

| テーブル | 保存内容 |
|---|---|
| `bar_sets` | 足セットJSONとSHA-256。重複する足セットを共有 |
| `market_diagnoses` | 3種のバージョン、評価・気配時刻、取得元、銘柄、設定とSHA-256、足セット参照、Snapshotのその他の入力とSHA-256、理由コード付き結果JSON |

明示的な `save` がSnapshotから計算して保存し、`replay` は読取専用でハッシュ・バージョンを確認したうえで再計算して保存結果と照合する。入力取得失敗は `save_failure` で既知の理由コードを記録し、`read_result` で参照できる。入力のない行は再計算を拒否する。NaNやInfinityを含むSnapshotは厳密なJSON契約で保存を拒否するため、必要な場合は入力なしの失敗履歴を明示的に保存する。口座情報や認証情報を履歴や理由コードに渡さない。

## 検証

変更前の `origin/main` のモジュールから、上昇・下降・混在の合成3ケースの旧診断結果JSON全体のSHA-256を採取し、新しい固定テストで比較する。新エンジンと旧系統のテストは、同一入力、未来足遮断、部分結果、データ品質、価格境界、コスト、DB取り違え、再計算、CSV、MT5モック、既存GUIを対象とする。実MT5接続はPhase 6で検証する。

## Phase 3の接続

`MarketService` は取得・計算・保存判定をワーカーで行い、Tkは結果のみ描画する。保存判定は接続インスタンス内のデータソース・銘柄別に保持する。同一状態の価格更新は画面へ反映する。入力取得失敗と保存失敗は別に伝える。Snapshotを厳密JSONに保存できない場合は `snapshot_not_serializable` を入力なしの履歴として保存し、部分結果は画面に残す。保存が失敗した場合は次の更新で再試行する。

`MarketView` は1件のSLと1件のTPを選び、同じ診断のIDで対応する損益計算を表示する。次の診断で選択を維持するのは、構造価格、確認時刻を含む候補の由来、帯を構成するスイングが一致する場合だけ。対応が消えた選択は解除し、再選択を促す。最初の表示順に採用上の優先順位は付けない。

`--market-db` は客観診断履歴専用。旧 `--db` は旧 `--replay ID` で使用する。現パッケージは0.1.0。次回配布時の更新案を0.2.0とする。診断エンジンとDBのバージョンはPhase 2と同じ。
