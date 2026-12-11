from datetime import UTC, datetime

import numpy as np
import pytest

from research.ed_run_001.__main__ import mark, package, protect_outputs, reusable
from research.ed_run_001.analysis import (
    FOLDS,
    Metrics,
    analyze,
    correlation,
    interval,
    score_bucket,
)
from research.ed_run_001.data import OOS, Minute
from research.ed_run_001.labels import label_rows


def epoch(year, month=1, day=1):
    return int(datetime(year, month, day, tzinfo=UTC).timestamp())


def test_boundary_purge_and_final_holdout():
    fold = FOLDS[0]
    end_train = epoch(2023)
    assert fold.role(end_train - 60, end_train) == "train"
    assert fold.role(end_train - 60, end_train + 60) == "purged"
    assert fold.role(end_train, end_train + 60) == "validation"
    assert fold.role(epoch(2024) - 60, epoch(2024) + 60) == "purged"
    assert all(item.role(OOS, OOS + 60) is None for item in FOLDS)


def test_reproducible_block_intervals_and_pairwise_missing():
    blocks = {1: [8, 1, 5], 2: [7, -2, 4], 3: [3, 3, 2]}
    assert interval(blocks, 31, 123, 2) == interval(
        dict(reversed(list(blocks.items()))), 31, 123, 2
    )
    assert interval(blocks, 31, 123, 4) == (None,) * 4
    assert correlation(
        np.array([1, np.nan, 2, 2]), np.array([2, 0, 4, 4])
    ) == pytest.approx((3, 1, 1))
    assert [score_bucket(i) for i in (0, 40, 50, 55, 65, 75, 100, None)] == [
        "0-40",
        "40-50",
        "50-55",
        "55-65",
        "65-75",
        "75-100",
        "75-100",
        "missing",
    ]
    assert Metrics().summary(10, 1, 2)["mean_r_ci_low"] is None


def synthetic_feature(at, val):
    return {
        "candidate_id": f"US100:{at}",
        "symbol": "US100",
        "direction": "BUY",
        "decision_time": at,
        "population": "coverage_1.000",
        "scenario": "C2",
        "decision_bid": 100.0,
        "atr": 2.0,
        "spread": 0.1,
        "sl": 97.0,
        "tp": 105.0,
        "m0_partial_score_normalized": 70.0,
        "F02": val,
    }


def test_training_quantiles_and_common_cohort_are_fold_local():
    train = [synthetic_feature(epoch(2022) + i * 300, float(i)) for i in range(10)]
    val = synthetic_feature(epoch(2023), 999.0)
    minutes = {
        val["decision_time"] + i * 60: Minute(
            val["decision_time"] + i * 60, 100, 100.3, 99.7, 100.0
        )
        for i in range(120)
    }
    labels = list(label_rows(val, minutes, 0, 0, OOS))
    tables, hashes = analyze(
        [(val, labels)],
        [*train, val],
        {"bootstrap_draws": 5, "seed": 7, "minimum_blocks": 2},
    )
    q = next(
        row
        for row in tables["training_quantiles"]
        if row["fold"] == "FOLD1" and row["feature"] == "F02"
    )
    assert max(map(float, q["edges"].split("|"))) < 10
    matched = [
        row
        for row in tables["structure_comparison_summary"]
        if row["cohort"] == "common"
    ]
    assert {row["method"] for row in matched} == {"fixed_atr", "structure"}
    assert all(row["valid"] == 1 for row in matched)
    assert len(hashes) == 1

    invalid = {**val, "sl": None}
    tables, _ = analyze(
        [(invalid, list(label_rows(invalid, minutes, 0, 0, OOS)))],
        train,
        {"bootstrap_draws": 5, "seed": 7, "minimum_blocks": 2},
    )
    comparison = tables["structure_comparison_summary"]
    assert not any(row["cohort"] == "common" for row in comparison)
    assert max(row["candidates"] for row in comparison) == 1


def test_cache_checks_both_same_name_files_and_review_excludes_raw(tmp_path):
    from zipfile import ZipFile

    a, b = (tmp_path / part / "same.parquet" for part in ("features", "labels"))
    for path in (a, b):
        path.parent.mkdir()
        path.write_text(path.parent.name, encoding="utf-8")
    marker = tmp_path / "cache.json"
    mark(marker, {"input": "fixture"}, (a, b))
    assert reusable(marker, {"input": "fixture"}, (a, b))
    a.write_text("corrupt", encoding="utf-8")
    assert not reusable(marker, {"input": "fixture"}, (a, b))
    for name in (
        "research_report.md",
        "run_manifest.json",
        "US100_M1_clean.csv",
        "data_gaps.csv",
    ):
        (tmp_path / name).write_text("fixture", encoding="utf-8")
    with ZipFile(package(tmp_path)) as archive:
        assert set(archive.namelist()) == {"research_report.md", "run_manifest.json"}
    with pytest.raises(ValueError, match="contain"):
        protect_outputs(
            {"US100": tmp_path / "US100_M1_clean.csv"}, tmp_path, tmp_path / "other"
        )
