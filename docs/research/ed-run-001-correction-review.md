
## 訂正版Bとレビュー

A訂正を完了してから次の順で実行する。連続1時間の通常生成再生は読み取り専用。

```powershell
.\.venv\Scripts\python.exe -m research.ed_run_001.correction_review qualify
.\.venv\Scripts\python.exe -m research.ed_run_001.correction_review run
.\.venv\Scripts\python.exe -m research.ed_run_001.correction_review review
```

`run` は訂正版AのレビューZIPをハッシュで固定してBを実行する。既存のB事前登録、
分割、乱数、母集団定義を使用する。`review` は固定系集計と他13仮説の結果が旧Bと
一致することを検証し、H06/H07/H13のFold別差分とレビューZIPを作成する。
A/Bとも完了済み成果物はハッシュで再開し、訂正前の成果物を書き換えない。
