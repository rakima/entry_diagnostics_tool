"""Prepare corrected B inputs and reconcile formal A/B results against the prior runs."""

import argparse
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .__main__ import save_json, write_csv
from .correct import BASE, copy_verified, peak_working_set
from .correct import OUT as A
from .data import OOS, sha256
from .detail_analysis import read_csv
from .detail_review import evidence_index, package
from .detail_stats import IDX
from .full import LABEL_V2, dual_labels, price_path

OLD_B = Path("research/results/ed-run-001-b")
NEW_B = Path("research/results/ed-run-001-b-corrected")
PATH = NEW_B / "ed-run-001-detail-corrected.toml"
POLICY = Path("research/config/ed-run-001-detail.toml")


def prepare():
    archive = A / "ED-RUN-001-A-review.zip"
    NEW_B.mkdir(exist_ok=True)
    original = POLICY.read_text(encoding="utf-8")
    settings = [
        f'input = "{A.as_posix()}"',
        f'review_sha256 = "{sha256(archive)}"',
        *(
            line
            for line in original.splitlines()
            if not line.startswith(("input = ", "review_sha256 = "))
        ),
    ]
    content = "\n".join(settings) + "\n"
    if PATH.exists() and PATH.read_text(encoding="utf-8") != content:
        raise ValueError(
            "Corrected B config was already generated for distinct A inputs"
        )
    PATH.write_text(content, encoding="utf-8")


def qualification():
    """Read back one uninterrupted hour of corrected data and replay it normally."""
    directory = A / "US100" / "2021"
    start, end = 1623765600, 1623769200
    criteria = [("decision_time", ">=", start), ("decision_time", "<", end)]
    features = pq.read_table(
        directory / "features.parquet", filters=criteria
    ).to_pylist()
    minutes = price_path(BASE / "US100" / "M1.parquet", start, end + 7200)
    corrected = pq.read_table(directory / "labels.parquet", filters=criteria)
    records = [
        r for f in features for r in dual_labels(f, minutes, OOS, (), tick_size=0.1)
    ]
    expected = pa.Table.from_pylist(records, schema=LABEL_V2)
    if not features or not expected.equals(corrected):
        raise ValueError("Contiguous one-hour ordinary generation comparison failed")
    save_json(
        A / "qualification.json",
        {
            "symbol": "US100",
            "year": 2021,
            "start_utc_epoch": start,
            "end_utc_epoch": end,
            "feature_rows": len(features),
            "labels": len(records),
            "fully_equal": True,
        },
    )


def run_b():
    import sys

    from . import detail

    prepare()
    started = time.perf_counter()
    sys.argv = ["detail", "--config", str(PATH), "--output", str(NEW_B)]
    detail.main()
    write_csv(
        NEW_B / "resource_samples.csv",
        [
            {
                "peak_working_set_bytes": peak_working_set() or 0,
                "wall_seconds": time.perf_counter() - started,
            }
        ],
    )


def diff_a_score():
    dimensions = (
        "symbol",
        "side",
        "scenario",
        "fold",
        "role",
        "mode",
        "horizon",
        "score_band",
    )
    metrics = (
        "d2",
        "d3",
        "outcome_unknown",
        "extra_post_exit",
        "mean_r_observed",
        "mean_r_d2_d3_common",
        "mean_r_p_s_common",
        "mean_r_ci_low",
        "mean_r_ci_high",
    )

    def rows(directory):
        return {
            tuple(r[k] for k in dimensions): r
            for r in read_csv(directory / "score_observation.csv")
            if r["method"] == "structure"
        }

    before, after = rows(BASE), rows(A)
    if before.keys() != after.keys():
        raise ValueError("Structural aggregate dimensions changed")
    material = []
    for key, old in before.items():
        new = after[key]
        if not any(old[m] != new[m] for m in metrics):
            continue
        material.append(
            {
                **dict(zip(dimensions, key, strict=True)),
                **{
                    f"{phase}_{m}": row[m]
                    for phase, row in (("old", old), ("corrected", new))
                    for m in metrics
                },
            }
        )
    write_csv(NEW_B / "a_structural_score_differences.csv", material)


def compare():
    diff_a_score()
    evidence_index(NEW_B)
    unaffected = (
        "m0_score_summary.csv",
        "score_component_summary.csv",
        "feature_bucket_summary.csv",
        "feature_correlation_pearson.csv",
        "feature_correlation_spearman.csv",
        "feature_conditional_summary.csv",
        "mid_high_score_comparison.csv",
        "nonoverlap_sensitivity_summary.csv",
        "monthly_summary.csv",
        "score_information_loss.csv",
        "forward_horizon_summary.csv",
        "selection_bias_summary.csv",
        "structure_candidate_summary.csv",
        "training_quantiles.csv",
        "a_reconciliation.csv",
        "cross_population_effects.csv",
    )
    checked = {}
    for name in unaffected:
        digest = sha256(OLD_B / name)
        if sha256(NEW_B / name) != digest:
            raise ValueError(f"Unrelated B output changed: {name}")
        checked[name] = digest
    update_only = {"H06", "H07", "H13"}
    for filename in (
        "hypothesis_assessment.csv",
        "hypothesis_effect_detail.csv",
        "effect_sizes.csv",
    ):
        a = [
            r for r in read_csv(OLD_B / filename) if r["hypothesis"] not in update_only
        ]
        b = [
            r for r in read_csv(NEW_B / filename) if r["hypothesis"] not in update_only
        ]
        if a != b:
            raise ValueError(f"Unrelated B hypothesis changed: {filename}")
    old = {r["hypothesis"]: r for r in read_csv(OLD_B / "hypothesis_assessment.csv")}
    current = {
        r["hypothesis"]: r for r in read_csv(NEW_B / "hypothesis_assessment.csv")
    }
    write_csv(
        NEW_B / "hypotheses_before_after.csv",
        [
            {
                "hypothesis": h,
                "old_decision": old[h]["decision"],
                "new_decision": current[h]["decision"],
                "old_effect_min": old[h]["effect_min"],
                "old_effect_max": old[h]["effect_max"],
                "new_effect_min": current[h]["effect_min"],
                "new_effect_max": current[h]["effect_max"],
                "unchanged": old[h] == current[h],
            }
            for h in old
        ],
    )
    details = tuple(
        r
        for r in read_csv(NEW_B / "effect_sizes.csv")
        if r["hypothesis"] in update_only
    )
    key = lambda r: (
        r["hypothesis"],
        r["symbol"],
        r["side"],
        r["fold"],
        r["comparison"],
    )
    by_key = {
        key(r): r
        for r in read_csv(OLD_B / "effect_sizes.csv")
        if r["hypothesis"] in update_only
    }
    metrics = (
        "mean_r_diff",
        "mean_r_diff_low",
        "mean_r_diff_high",
        "tp_rate_diff_pp",
        "observed_rate_diff_pp",
        "left_observed",
        "right_observed",
        "observed_common_weeks",
    )
    write_csv(
        NEW_B / "formal_effect_differences.csv",
        [
            {
                **{
                    k: r[k]
                    for k in ("hypothesis", "symbol", "side", "fold", "comparison")
                },
                **{
                    f"{phase}_{name}": row[name]
                    for phase, row in (("old", by_key[key(r)]), ("corrected", r))
                    for name in metrics
                },
            }
            for r in details
        ],
    )
    save_json(
        NEW_B / "unaffected_reconciliation.json",
        {
            "unchanged_csv_sha256": checked,
            "unchanged_hypotheses": sorted(set(old) - update_only),
            "projection_columns": list(IDX),
        },
    )
    (NEW_B / "correction_context.md").write_text(
        "# ED-RUN-001-B 訂正版\n\n"
        "訂正版Aのラベルを使用。構造系のH06/H07/H13を再計算した。"
        "残る13仮説の入力集計・判定の同一性を検証した。\n"
        "構造方式比較はSLとTPの双方を含む。新規戦略・2026年OOSは対象外。\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "qualify", "run", "review"))
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "qualify":
        qualification()
    elif args.stage == "run":
        run_b()
    else:
        compare()
        if (A / "qualification.json").is_file():
            copy_verified(A / "qualification.json", NEW_B / "qualification.json")
        package(NEW_B, A, False, config_path=PATH)


if __name__ == "__main__":
    main()
