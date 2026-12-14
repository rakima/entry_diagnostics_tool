# ED-RUN-001～011 研究資産一覧

パスは子リポジトリ直下からの相対パス。以下は元の保存場所を参照する台帳であり、終了整理では生成・移動・削除を行わない。ローカルの価格・生成物はGit管理対象外。再現には当時のコミット、固定依存、入力ハッシュ、時計規則、Foldとpurge、既存の出力契約が必要。実行手順の参照は、新規実行の承認を意味しない。

## データ、ラベル、モデル

| 資産 | 所在 | 生成方法・ハッシュ・再現条件 |
|---|---|---|
| 公式US100ティック36か月 | `research/data/raw/oanda_ticks/US100/ticks_US100_YYYY-MM.zip` の2023-01～2025-12 | OANDA公式ZIP。各月SHA-256はED011 `input_manifest.json` の `source_sha256`、ZIP内情報は `input`。JST収録月、サーバー壁時計、米国DSTを区別。2024-11の対照取得はED008-B/009にも記録 |
| 正規化ティック・M1/M5 | `research/data/processed/ed-run-010-oanda-ticks/<月>/`（2023）、`research/data/processed/ed-run-011-oanda-ticks/<月>/`（2024～2025） | `<月>-ticks.parquet`、`<月>-M1.parquet`、`<月>-M5.parquet`。同時刻・同値行を保持。入力・出力ハッシュは `complete.json` とED011入力台帳の `output_sha256`、`bars`。ED011側の2023-12は越年参照用の検証済みコピー。 [ED010](../../research/ed_run_010/README.md)・[ED011](../../research/ed_run_011/README.md) |
| 既存MT5系列と訂正版ラベル | `research/results/ed-run-001-full-run-v2/<銘柄>/M1.parquet`、`research/data/processed/ed-run-001-full-direct/`、`research/results/ed-run-001-a-corrected/<銘柄>/<年>/` | 訂正版の `features.parquet`、`labels.parquet`、`structure_candidates.parquet`、`corrections.parquet`。入力M1と出力のハッシュは `correction.json`、`features.json`、`labels.json`、直接足は取得マニフェスト。2021～2025、銘柄・年、Fold、予定満期purge、P/S・D2/D3・C0～C4を保つ。 [全期間](ed-run-001-full.md)・[訂正](ed-run-001-correction.md) |
| 公式ティック研究用ラベル | `research/results/ed-run-011/<年>/<JST月>/labels.parquet`、ED010の `<月>/candidate_labels.parquet` | A/B/C/D、入口、予定満期、MAE/MFE、超過証拠、結果不明を区別。ED011の各 `complete.json` で候補出力と価格・モデル依存ハッシュを固定。BUY/SELLとUTC年、60秒主基準、15/300秒感度を保持 |
| 保存済みモデル・固定予測 | `research/results/ed-run-006/US100/{BUY,SELL}/<年>/models.joblib`、`probability.parquet`、`excursions.parquet`。前段の保存出力は `ed-run-004/`、`ed-run-005/` | ED006の `complete.json` と `manifest.json` が個別ハッシュの根拠。年・方向別のモデル、前処理、5水準、PAVA、リスク閾値・校正区分を固定。V0は保存確率の元精度。ED011の `<年>/replay.json` が再現と参照ハッシュを記録。旧特徴量の投影は `research/results/ed-run-005/projection/` |
| 観測品質・境界・休場 | ED011の `month_boundaries.csv`、`end_boundary.json`、`observation_strata.csv`、年別 `environment_quality.csv`・`history.csv`・`boundary_audit.csv`、`closure_evidence_*.csv` | 月別正規化とED010規則で生成。パーティション依存は `manifest.json` と `complete.json`。台帳は主比較に適用していない |
| スプレッド・欠損識別範囲 | ED011の `<年>/<JST月>/tick_spreads.csv`、年別 `spread.csv`・`flip.csv`、`identification.csv`・`integrated_metrics.csv`・`cohort_contributions.csv` | 全ティック／候補直前／入口／経路内を区別。時計・価格経路・ATR・候補キーを固定。未観測の二値結果を共有する対応損失差は [ED007仕様](../../research/ed_run_007/README.md) を参照 |
| 実行マニフェスト・テスト | 各レビューZIP内のマニフェスト、ED011の `manifest.json`・`input_manifest.json`・`2023/reproduction.json`・`tests.txt`、`research/tests/` | ED001～006の実行方法は総括からリンクした各仕様と [ED001詳細実行手順](ed-run-001-detail-usage.md)。ED007～011は各READMEを参照。ED008/008-Bは試験フォルダ内の取得・照合スクリプトと記録を参照。単体テストは `research/tests/test_ed_run_*.py` に加えてED001関連の研究テスト。ED011の保存ログは186件成功、スキップ0件 |

ED011の入力マニフェスト SHA-256 は `8d3386bae8d548f654c4b1b5149c58a370df4a9e3b0e78c8a54be657cf9efd7e`、実行マニフェスト SHA-256 は `421542fe6ef1b51236b9c34ae2a43645eb575e5f3aa7952f8042920fc606b4c4`。終了整理では36か月の元ZIPとティック・OHLC、36候補パーティションのファイルハッシュを照合した。実行マニフェストには再開時に再利用した完了マーカーも含まれる。

## 主要レビューZIP

下表のファイルは `research/results/` 配下。CRCとSHA-256を今回の整理で確認した。ED011は収録175ファイルのうちマニフェストが列挙する各ファイルのサイズ・ハッシュも照合した。

| ディレクトリ | ファイル | SHA-256 |
|---|---|---|
| ed-run-001-pilot | ED-RUN-001-PILOT-review.zip | `f7c12a2590c7b6684ca1e1b64470d821beb4e0c4e69a88f17a9e83f3b97109c8` |
| ed-run-001-pilot-02 | ED-RUN-001-PILOT-02-review.zip | `e179c7cb713a540f0b36652fcab9b785e63c1855d1f542b6e2477a194d985580` |
| ed-run-001-a-corrected | ED-RUN-001-A-review.zip | `cfdeed0b2f3811693adf1bf8bdba55ac48ec06445711f3962b58870ed69ebe32` |
| ed-run-001-b-corrected | ED-RUN-001-B-review.zip | `a9964feb86c5aa9edcde5878682fc9f6555a62fc25b35288b2b74df5f4feb375` |
| ed-run-002 | ED-RUN-002-review.zip | `5911d2e189728b62ecaf5d7f9969aaeb7ebb2c62cc8d5be59335dd720fc4ffa4` |
| ed-run-003 | ED-RUN-003-review.zip | `7b56829cba7e422d94d041e57952cf18ea2e9906a01444c58fb8705a7dd23dcf` |
| ed-run-004 | ED-RUN-004-review.zip | `74d4362f0edb09ff30501e9ec4859663c4dfcbcf884a0f6fc5a754ffa579e764` |
| ed-run-005 | ED-RUN-005-review.zip | `251cf309fb3caad99409bafbe49f6683629505f21bf7956b6211d84159e814cd` |
| ed-run-006 | ED-RUN-006-review.zip | `89056093d8977ca1812572766ae82f87bd165ae5042a0a92a9638832cb59a7b4` |
| ed-run-007-final | ED-RUN-007-review.zip | `22db808445dc6b34d3d9ed74c2c09526028d91d9fbabd3a767583f980addd47d` |
| ed-run-008-b | ED-RUN-008-B-review.zip | `aae9c0f0b0d4b11ff6760e733222b535fb2e1e80178d230638c82b7d0e9dac2f` |
| ed-run-009 | ED-RUN-009-review.zip | `9668f2fd3df5ba1b08d3a1bc33044bef2e3c5705b0d149489a950ee3bf17728c` |
| ed-run-010 | ED-RUN-010-review.zip | `f6cd1a680d0d7f47b811234ea339c35333610098a7d5fa0f71e327656d9be51b` |
| ed-run-011 | ED-RUN-011-review.zip | `967fe0c33fae3e0fece126cfcf1be5cd44a0872f4231cdb7c25556a3302a1617` |

ED008本体は `ed-run-008-trial/` の `research_report.md`、`acquisition.json`、`comparison.json`、`tick_probe.json` を参照する。ED001の旧A/B、境界試験、smoke ZIPは各実行フォルダに保持し、基準集計には訂正版を使用する。
