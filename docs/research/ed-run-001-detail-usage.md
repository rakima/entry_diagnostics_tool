# ED-RUN-001-B 実行・レビュー

分析条件・判定基準は [事前登録](ed-run-001-detail.md) を参照。

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -m research.ed_run_001.detail
.\.venv\Scripts\python.exe -m pytest -q -rs -p no:cacheprovider tests research/tests | Tee-Object research/results/ed-run-001-b/tests.txt
.\.venv\Scripts\python.exe -m research.ed_run_001.detail_review
```

既定出力先は `research/results/ed-run-001-b/`。ED-RUN-001-Aの生成済み
Parquetは読取専用。実行前にAレビューZIPとマニフェスト、Parquet30本の
ハッシュ・版・結合契約を確認する。

`cache/<銘柄>/<年>/` には年別の必要列投影と完了情報を置く。
`units/<銘柄>/<Fold>/<方向>/` には分析単位の集計と完了情報を置く。
再開時は同じ引数を使用する。入力・コード・設定または成果物のハッシュが一致した
単位を再利用する。完了マーカーが無い単位は処理し直す。
Aの特徴量やラベルの再生成は行わない。手元のリソースログが無ければレビュー上の
ピーク値は空欄になる。レビューZIP作成は同名上書きを拒否する。

## 表の読み方

- `forward_horizon_summary.csv` は期間ごとのpurge後の候補から集計。
  主比較の得点・特徴量・条件付き表に付く固定期間列は、取引側の60分比較候補に
  限定した補助列。120分の固定期間ラベルも各Foldの終了時刻を越える候補を評価しない。
- `score_information_loss.csv` は0点、満点比区分、満点における生値分布。
  `same_exact_score_feature.csv` は完全一致する得点のうち、0点・満点・
  頻度上位8点を扱う。得点の選択には件数のみを使う。
- `effect_sizes.csv` は群間の効果量と同時週再標本化区間。
  `cross_population_effects.csv` はBUY/SELL差および銘柄差。
  市場や方向を混ぜた期待値は算出しない。
- `structure_candidate_summary.csv` は構造候補の全体分布。
  `structure_candidate_conditioned.csv` は採否・研究専用区分別の構造候補分布。
  `rr_outcome_summary.csv` の観測成績は現行採用候補に対応するラベルを使用。
- `trade_horizon_sensitivity.csv` はAで検証済みの他の保有上限、
  固定ATR利確幅とコストを含む検証側の基本集計を転記した表。
- `hypothesis_assessment.csv` の判定は探索的。対応する効果量・相関・
  選択バイアス表で方向、区間、Foldの反復、観測率、適用可能な比較範囲を確認する。
