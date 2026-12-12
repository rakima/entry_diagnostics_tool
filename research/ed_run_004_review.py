"""Verify completed ED-RUN-004 units and assemble the small review archive."""

import csv
import hashlib
import json
import platform
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import joblib
import numpy as np
import pyarrow.parquet as pq

from research.ed_run_001.__main__ import reusable, save_json, write_csv
from research.ed_run_001.data import OOS, sha256
from research.ed_run_001.detail_input import read_json
from research.ed_run_001.detail_stats import divide
from research.ed_run_002.__main__ import baseline
from research.ed_run_004.data import OUTPUT, SETS
from research.ed_run_004.evaluate import observed
from research.ed_run_004.models import FIXED_SPECS, GRIDS, PRIMARY


def load(name):
    with (OUTPUT / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def audit():
    manifest = read_json(OUTPUT / "manifest.json")
    if manifest["holdout_evaluated"] or len(manifest["markers"]) != 12:
        raise ValueError("Incomplete validation run or OOS use")
    out = {}
    calibration = []
    artifact_index = []
    solver_checks = []
    coverage = []
    population_pairs = []
    benchmark = baseline(
        OUTPUT.parent / "ed-run-001-b-corrected" / "weekly_principal.csv"
    )
    for name, digest in manifest["outputs"].items():
        if sha256(OUTPUT / name) != digest:
            raise ValueError(f"Output hash differs: {name}")
    for marker, digest in manifest["markers"].items():
        path = OUTPUT / marker
        attested = read_json(path)
        paths = [path.parent / n for n in attested["artifacts"]]
        if sha256(path) != digest or not reusable(path, attested["key"], paths):
            raise ValueError("Unit marker failed")
        pq_path = path.parent / "predictions.parquet"
        data = pq.read_table(
            pq_path, columns=["decision_time", "candidate_id", "observed", "realized_r"]
        )
        at = data["decision_time"].to_numpy()
        if np.any(at >= OOS) or len(np.unique(data["candidate_id"].to_numpy())) != len(
            at
        ):
            raise ValueError("Holdout or duplicate keys in predictions")
        symbol, direction, year, _ = Path(marker).parts
        y = data["realized_r"].to_numpy()
        observed_mask = data["observed"].to_numpy()
        actual = [
            len(y),
            observed_mask.sum(),
            y[observed_mask].sum(),
            (y[observed_mask] > 0).sum(),
        ]
        expected = benchmark[symbol, f"FOLD{int(year) - 2022}", direction][:4]
        if not np.allclose(actual, expected, atol=1e-9, rtol=1e-10):
            raise ValueError(f"B0 mismatch: {symbol}/{direction}/{year}")
        for artifact in paths:
            if artifact.suffix in (".joblib", ".parquet"):
                artifact_index.append(
                    {
                        "symbol": symbol,
                        "direction": direction,
                        "year": int(year),
                        "path": artifact.relative_to(OUTPUT).as_posix(),
                        "bytes": artifact.stat().st_size,
                        "sha256": attested["artifacts"][
                            artifact.relative_to(path.parent).as_posix()
                        ],
                    }
                )
        unit_info = read_json(path.parent / "model_info.json")
        for model_name, metadata in unit_info.items():
            coverage.append(
                {
                    "symbol": symbol,
                    "direction": direction,
                    "year": int(year),
                    "model": model_name,
                    "training_n": metadata["training_candidates"],
                    "training_observed": metadata["observed_training"],
                    "training_observed_rate": metadata["observed_training"]
                    / metadata["training_candidates"],
                    "validation_n": len(at),
                    "validation_observed": int(observed_mask.sum()),
                    "validation_observed_rate": float(observed_mask.mean()),
                }
            )
            if metadata["params"][0] == "elastic":
                trained = joblib.load(path.parent / f"{model_name}.joblib").model
                solver_checks.append(
                    {
                        "symbol": symbol,
                        "direction": direction,
                        "year": int(year),
                        "model": model_name,
                        "parameters": str(metadata["params"]),
                        "iterations": trained.n_iter_,
                        "maximum": trained.max_iter,
                        "dual_gap": float(trained.dual_gap_),
                        "iteration_limit_reached": trained.n_iter_ >= trained.max_iter,
                    }
                )
        forecasts = pq.read_table(pq_path, columns=list(unit_info))
        selections = pq.read_table(
            pq_path, columns=[f"{n}_selected" for n in unit_info]
        )
        source = OUTPUT.parent / "ed-run-002" / symbol / year / "projection.npz"
        with np.load(source) as saved:
            s_mask = (
                (saved["side"] == ("BUY", "SELL").index(direction))
                & (saved["pop"] == 1)
                & (saved["cost"] == 2)
            )
            s_times = saved["at"][s_mask]
            idx = np.searchsorted(s_times, at)
            if np.any(idx >= len(s_times)) or not np.array_equal(s_times[idx], at):
                raise ValueError("P/S sensitivity keys differ")
            y_s = observed(saved["trade"][s_mask][idx])
        for name in unit_info:
            selected = selections[f"{name}_selected"].to_numpy()
            s_observed = np.isfinite(y_s)
            common = selected & observed_mask & s_observed
            population_pairs.append(
                {
                    "symbol": symbol,
                    "direction": direction,
                    "year": int(year),
                    "model": name,
                    "fixed_P_candidates": int(selected.sum()),
                    "observed_in_P": int((selected & observed_mask).sum()),
                    "observed_in_S": int((selected & s_observed).sum()),
                    "both_observed": int(common.sum()),
                    "P_observed_only": int(
                        (selected & observed_mask & ~s_observed).sum()
                    ),
                    "S_observed_only": int(
                        (selected & ~observed_mask & s_observed).sum()
                    ),
                    "mean_R_P_common": divide(y[common].sum(), common.sum()),
                    "mean_R_S_common": divide(y_s[common].sum(), common.sum()),
                    "paired_S_minus_P": divide(
                        (y_s[common] - y[common]).sum(), common.sum()
                    ),
                }
            )
        for name, column in zip(forecasts.column_names, forecasts.columns, strict=True):
            if name == "M0_raw":
                continue
            p = column.to_numpy()
            good = observed_mask & np.isfinite(p)
            value = p[good]
            actual_y = y[good]
            span = float(np.ptp(value)) if len(value) else 0.0
            slope = intercept = None
            if span > 0:
                delta = (value - value.mean()) / span
                slope = float(
                    np.dot(delta, actual_y - actual_y.mean())
                    / np.dot(delta, delta)
                    / span
                )
                intercept = float(actual_y.mean() - slope * value.mean())
            calibration.append(
                {
                    "symbol": symbol,
                    "direction": direction,
                    "year": int(year),
                    "model": name,
                    "observed": int(good.sum()),
                    "outer_slope": slope,
                    "outer_intercept": intercept,
                    "status": "ok"
                    if slope is not None
                    else "constant_or_no_observations",
                }
            )
        out[str(path.parent.relative_to(OUTPUT))] = {
            "parquet_rows": len(at),
            "observed": int(observed_mask.sum()),
            "bytes": sum(p.stat().st_size for p in paths),
            "model_bytes": sum(
                p.stat().st_size for p in paths if p.suffix == ".joblib"
            ),
        }
    write_csv(OUTPUT / "calibration_diagnostics.csv", calibration)
    diagnostic = {
        (r["symbol"], r["direction"], str(r["year"]), r["model"]): r
        for r in calibration
    }
    metrics = []
    for row in load("prediction"):
        k = tuple(row[n] for n in ("symbol", "direction", "year", "model"))
        fixed = diagnostic.get(k, {})
        metrics.append(
            {
                **row,
                "outer_slope": fixed.get("outer_slope"),
                "outer_intercept": fixed.get("outer_intercept"),
                "calibration_status": fixed.get("status", "raw_score"),
            }
        )
    write_csv(OUTPUT / "prediction_review.csv", metrics)
    write_csv(OUTPUT / "model_artifacts.csv", artifact_index)
    write_csv(OUTPUT / "elastic_solver_audit.csv", solver_checks)
    write_csv(OUTPUT / "observed_coverage.csv", coverage)
    write_csv(OUTPUT / "population_paired.csv", population_pairs)
    save_json(
        OUTPUT / "output_audit.json",
        {"status": "ok", "units": out, "b0": "matched corrected B"},
    )


def report():
    groups = load("qualification")
    comparisons = load("feature_comparison")
    forecasts = load("prediction_review")
    selections = load("selection")
    costs = load("cost")
    solver = load("elastic_solver_audit")
    limit = sum(row["iteration_limit_reached"] == "True" for row in solver)
    coefficient_groups = {}
    for row in load("coefficients"):
        key = tuple(
            row[n] for n in ("symbol", "direction", "model", "strategy", "feature")
        )
        coefficient_groups.setdefault(key, []).append(float(row["coefficient"]))
    write_csv(
        OUTPUT / "coefficient_stability.csv",
        [
            {
                **dict(
                    zip(
                        ("symbol", "direction", "model", "strategy", "feature"),
                        key,
                        strict=True,
                    )
                ),
                "folds": len(values),
                "positive": sum(v > 0 for v in values),
                "negative": sum(v < 0 for v in values),
                "zero": sum(v == 0 for v in values),
                "minimum": min(values),
                "maximum": max(values),
            }
            for key, values in sorted(coefficient_groups.items())
        ],
    )
    lines = [
        "# ED-RUN-004 研究レポート",
        "",
        (
            "P/C2/D3、固定1:2 ATR、60分。US100を主研究、JP225はデータ制約付き比較。"
            "2023～2025年は既参照の探索的検証で、2026年最終OOSは隔離。"
        ),
        (
            "回帰の対象は観測可能な候補の条件付き期待R。選択はラベル観測可否に依存しない。"
            "結果不明のRは補完していない。C2は合成コスト。"
        ),
        "",
        "## 予測性能と選別性能の独立判定",
        "",
        "|銘柄|方向|モデル|A|B|区分|",
        "|---|---|---|---|---|---|",
    ]
    for r in groups:
        if r["primary_family"] == "True" or r["A"] == "True" or r["B"] == "True":
            lines.append(
                f"|{r['symbol']}|{r['direction']}|{r['model']}|{r['A']}|{r['B']}|{r['classification']}|"
            )
    lines += [
        "",
        "## 共通観測候補のアブレーション",
        "",
        "件数が共通の行でのRMSEの差を、旧モデルから新モデルを引いて示す。正値は改善。",
        "",
        "|銘柄|方向|比較|改善Fold数|Fold別RMSE差|",
        "|---|---|---|---:|---|",
    ]
    identities = sorted(
        {(r["symbol"], r["direction"], r["baseline"], r["model"]) for r in comparisons}
    )
    for s, d, a, b in identities:
        g = [
            r
            for r in comparisons
            if (r["symbol"], r["direction"], r["baseline"], r["model"]) == (s, d, a, b)
        ]
        h = [
            float(r["rmse_baseline"]) - float(r["rmse_model"])
            for r in g
            if r["rmse_model"]
        ]
        lines.append(
            f"|{s}|{d}|{a} → {b}|{sum(v > 0 for v in h)}|{' / '.join(f'{v:+.6f}' for v in h)}|"
        )
    lines += [
        "",
        "## 観測と適用範囲",
        f"Elastic Netの再適合で反復上限に達した件数は{limit}/{len(solver)}。内部探索で一部収束警告が出たため、正則化による比較の解釈には収束記録を併記する。",
        "",
        (
            "bias.csvとcalibration.csvに予測区分・ATR・時間帯・戦略別の観測制約を保存した。"
            "population_sensitivity.csvにP/Sの比較、sensitivity.csvにD2/D3および構造方式の比較を収録。"
        ),
        "cost.csvでは同じC2候補でコストのみを変えた。実コストの検証は含まない。",
        "外側の校正傾き・切片は calibration_diagnostics.csv を参照。定数の傾きは未定義として空欄。",
        "prediction.csvの暫定校正列は、定数の浮動小数点分散で数値警告が出たため、監査済みの校正表で置き換える。",
        (
            "内部未学習区間を設定選択と閾値設定で共有しており、独立した校正期間ではない。"
            "外側の校正傾きは診断指標。合格は後続研究の候補を表す。"
        ),
        "coefficients.csvの係数は標準化後の関連を示す。同時入力される特徴量の相関の影響を受ける。",
    ]
    lines += [
        "",
        "## 事前指定したモデル別の観測結果",
        "",
        "|銘柄|方向|モデル|RMSE（Fold順）|固定10%条件の成立数|観測率|観測平均R|C3・C4平均R|",
        "|---|---|---|---|---:|---:|---:|---|",
    ]
    for symbol, side in sorted({(r["symbol"], r["direction"]) for r in forecasts}):
        for name in (
            "Constant",
            "M0",
            "M1",
            "M2",
            "M3",
            "Ridge_X1",
            "Ridge_X3",
            "Ridge_X4",
            "HGB_X3",
        ):
            k = (symbol, side, name)
            f = [r for r in forecasts if (r["symbol"], r["direction"], r["model"]) == k]
            sel = [
                r
                for r in selections
                if (r["symbol"], r["direction"], r["model"]) == k
                and r["rule"] == "fixed_10"
            ]
            rmse = " / ".join(f"{float(r['rmse']):.5f}" for r in f if r["rmse"])
            observed = sum(int(r["observed"]) for r in sel)
            candidates = sum(int(r["candidates"]) for r in sel)
            mean = sum(float(r["sum_r"]) for r in sel)
            scenarios = []
            for cost in ("C3", "C4"):
                rows = [
                    r
                    for r in costs
                    if (r["symbol"], r["direction"], r["model"]) == k
                    and r["cost"] == cost
                ]
                n = sum(int(r["observed"]) for r in rows)
                scenarios.append(
                    f"{sum(float(r['sum_r']) for r in rows) / n:+.5f}" if n else "—"
                )
            ratio = f"{observed / candidates:.1%}" if candidates else "—"
            average = f"{mean / observed:+.5f}" if observed else "—"
            lines.append(
                f"|{symbol}|{side}|{name}|{rmse}|{candidates}|{ratio}|{average}|{' / '.join(scenarios)}|"
            )
    lines += [
        "",
        "定数の同点は全件通過し得るため、固定閾値の選択率を併記する。方向共有・銘柄共有は共通候補のアブレーションで確認する。",
    ]
    (OUTPUT / "research_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def bundle():
    audit()
    report()
    save_json(
        OUTPUT / "execution_settings.json",
        {
            "command": "python -m research.ed_run_004",
            "review_command": "python -m research.ed_run_004_review",
            "platform": platform.system(),
            "architecture": platform.machine(),
            "threads": 1,
            "base_commit": "d8284d610f6a875e3259408bc4e84efb95781262",
            "code_sha256": read_json(OUTPUT / "manifest.json")["run_key"]["code"],
            "main": {
                "scenario": "C2",
                "population": "P",
                "qualification": "D3",
                "exit": "fixed ATR",
                "stop_atr": 1,
                "target_atr": 2,
                "max_minutes": 60,
            },
            "data_years": [2021, 2022, 2023, 2024, 2025],
            "holdout_year": 2026,
            "inner_months": [[12, 6], [18, 6]],
            "bootstrap": {"seed": 104729, "draws": 2000, "minimum_weeks": 20},
            "threshold_quantiles": [0.8, 0.9, 0.95],
            "main_threshold_quantile": 0.9,
            "feature_sets": SETS,
            "fixed": FIXED_SPECS,
            "grid": GRIDS,
            "primary_family": PRIMARY,
        },
    )
    files = [
        Path("docs/research/ed-run-004.md"),
        Path("research/config/ed-run-004-requirements.txt"),
        Path("research/tests/test_ed_run_004.py"),
        Path(__file__).resolve().relative_to(Path.cwd().resolve()),
        *sorted(Path("research/ed_run_004").glob("*.py")),
        *sorted(p for p in OUTPUT.glob("*.csv") if p.name != "prediction.csv"),
        *(
            OUTPUT / n
            for n in (
                "manifest.json",
                "tests.txt",
                "feature_contract.json",
                "input_verification.json",
                "output_audit.json",
                "projection.json",
                "run_performance.json",
                "research_report.md",
                "execution_settings.json",
            )
        ),
        *sorted(OUTPUT.glob("*/*/*/performance.json")),
        *sorted(OUTPUT.glob("*/*/*/complete.json")),
        *sorted(OUTPUT.glob("*/*/*/model_info.json")),
    ]
    entries = {
        p.as_posix(): {"sha256": sha256(p), "bytes": p.stat().st_size} for p in files
    }
    review = OUTPUT / "review_manifest.json"
    save_json(review, {"files": entries})
    files.append(review)
    archive = OUTPUT / "ED-RUN-004-review.zip"
    partial = archive.with_suffix(".partial")
    with ZipFile(partial, "w", ZIP_DEFLATED, compresslevel=6) as z:
        for p in files:
            z.write(p, p.as_posix())
    with ZipFile(partial) as z:
        if z.testzip() or len(z.namelist()) != len(files):
            raise ValueError("ZIP count or CRC")
        for name, metadata in entries.items():
            data = z.read(name)
            if metadata != {
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }:
                raise ValueError(f"ZIP member differs: {name}")
    partial.replace(archive)
    info = {
        "files": len(files),
        "bytes": archive.stat().st_size,
        "crc": "ok",
        "member_hashes": "ok",
        "sha256": sha256(archive),
    }
    save_json(OUTPUT / "zip_verification.json", info)
    print(json.dumps(info))


if __name__ == "__main__":
    bundle()
