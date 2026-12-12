from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from research.ed_run_001.__main__ import mark
from research.ed_run_001.analysis import FOLDS, interval
from research.ed_run_001.data import OOS
from research.ed_run_001.detail_analysis import fit, score_bins
from research.ed_run_001.detail_input import FEATURES, KEYS, code, enum, keys
from research.ed_run_001.detail_report import assessment
from research.ed_run_001.detail_stats import (
    IDX,
    Bootstrap,
    Population,
    assign,
    edges,
    nonoverlap,
    point_bins,
    weekly,
)
from research.ed_run_001.full import cache_hit

CONFIG = {"draws": 2000, "minimum_weeks": 20, "seed": 104729}


def test_training_quantiles_are_fold_local_and_validation_cannot_move_them(tmp_path):
    fold = FOLDS[0]
    for year in (2021, 2022, 2023):
        path = tmp_path / "cache" / "US100" / str(year)
        path.mkdir(parents=True)
        a = np.arange(5.0, dtype=float) + (0 if year < 2023 else 1e6)
        np.savez(
            path / "projection.npz",
            at=np.array([fold.split - 7200] * 4 + [fold.split - 60]),
            side=np.zeros(5),
            pop=np.zeros(5),
            cost=np.full(5, 2),
            raw=np.repeat(a[:, None], len(FEATURES), axis=1),
        )
    q = fit(tmp_path, "US100", fold, 0)
    assert all(np.isclose(q["F01"][0], (0.4, 1, 2, 2.6)))
    assert assign(np.array([np.nan, -1, 999.0]), q["F01"][0]).tolist() == [-1, 0, 4]
    assert edges(np.array([1.0, 1.0, 1.0]), (0.2, 0.8)) == ()


def test_composite_key_and_enums_are_distinct_and_order_sensitive():
    data = pa.record_batch(
        [[1672531200] * 3, ["BUY", "SELL", "BUY"], ["C2", "C2", "C2"], ["P", "P", "S"]],
        names=KEYS,
    )
    encoded = code(keys(data))
    assert len(np.unique(encoded)) == 3
    assert encoded.tolist() != encoded[::-1].tolist()
    with pytest.raises(ValueError, match="Unexpected"):
        enum(pa.array(["C2", "C8"]), ("C0", "C2"))
    assert score_bins(np.array([0, 40, 55, 75, 100, np.nan])).tolist() == [
        0,
        1,
        3,
        5,
        5,
        -1,
    ]


def test_observed_unknown_and_forward_denominators():
    trade = np.zeros((4, len(IDX)))
    trade[:, IDX["realized_r"]] = np.nan
    trade[0:2, IDX["realized_r"]] = [2, -1]
    trade[0:2, IDX["d3_valid"]] = 1
    trade[:2, IDX["exit_reason"]] = [1, 2]
    trade[0, IDX["d2_valid"]] = 1
    trade[1, IDX["post_exit_missing"]] = 1
    trade[2, IDX["outcome_unknown"]] = 1
    times = np.arange(4) * 300 + FOLDS[0].split
    forward = np.zeros((4, 5, 5))
    forward[0, :, 0] = 1
    forward[0, :, 2] = 1.25
    forward[-1, -1, 0] = np.nan  # 120-minute outcome crosses the fold boundary
    m = Population(times, trade).summary(np.ones(4, bool), forward=forward)
    assert (m["candidates"], m["observed"], m["unknown"]) == (4, 2, 1)
    assert (m["mean_r"], m["pf"], m["win_rate"], m["timeout_rate"]) == (0.5, 2, 0.5, 0)
    assert (m["forward_60_n"], m["directional_return_60"]) == (1, 1.25)
    assert (m["forward_120_candidates"], m["forward_120_valid_rate"]) == (3, 1 / 3)
    d2 = Population(times, trade, "d2_valid").summary(np.ones(4, bool))
    assert (d2["observed"], d2["unknown"], d2["mean_r"]) == (1, 2, 2)


def test_week_alignment_paired_effects_and_partition_refs():
    days = np.arange(32) * 7 * 86400 + FOLDS[0].split
    valid = np.ones(len(days), bool)
    r = np.linspace(-1, 2, len(days))
    tp = np.ones(len(days))
    a = weekly(days, valid, r, tp)
    b = weekly(days, valid, r - 0.25, tp)
    q = Bootstrap(CONFIG)
    paired = q.contrast(a, b)
    assert paired["observed_common_weeks"] == 32
    assert paired["mean_r_diff"] == pytest.approx(0.25)
    assert paired["mean_r_diff_low"] == pytest.approx(0.25)
    assert paired["mean_r_diff_high"] == pytest.approx(0.25)
    assert paired["tp_rate_diff_pp"] == 0
    fragments = weekly(days[:15], valid[:15], r[:15], tp[:15]) + weekly(
        days[15:], valid[15:], r[15:], tp[15:]
    )
    assert np.array_equal(fragments, a)
    assert np.array_equal(q.single(a), q.single(fragments))
    old = {i: [row[1], row[2], row[3]] for i, row in enumerate(a) if row[1]}
    assert q.single(a)[:, :2].ravel().tolist() == pytest.approx(
        list(np.array(interval(old, 2000, 104729, 20))[[0, 2, 1, 3]])
    )
    limited = q.contrast(a, weekly(days[:5], valid[:5], r[:5], tp[:5]))
    assert np.isnan(limited["mean_r_diff_low"])


def test_frozen_nonoverlap_offsets_are_independent_of_outcomes_and_purge():
    times = np.arange(30) * 300 + FOLDS[0].split
    assert np.flatnonzero(nonoverlap(times, 0)).tolist() == [0, 12, 24]
    assert np.flatnonzero(nonoverlap(times, 3)).tolist() == [3, 15, 27]
    assert np.flatnonzero(nonoverlap(times, 6)).tolist() == [6, 18]
    fold = FOLDS[-1]
    assert fold.role(OOS - 3600, OOS) == "validation"
    assert fold.role(OOS - 60, OOS + 3600) is None
    assert fold.role(fold.split - 60, fold.split + 3600) == "purged"
    with pytest.raises(ValueError, match="study"):
        weekly(
            np.array([OOS + 30 * 86400]), np.array([False]), np.array([]), np.array([])
        )


def test_saturation_and_hypothesis_criteria():
    assert point_bins(
        np.array([np.nan, 0, 2, 8]), np.array([np.nan, 8, 8, 8])
    ).tolist() == [-1, 0, 1, 5]
    obs = lambda fold, d, low, high: {
        "fold": fold,
        "observed_common_weeks": 30,
        "mean_r_diff": d,
        "mean_r_diff_low": low,
        "mean_r_diff_high": high,
        "left_observed": 10,
        "right_observed": 10,
    }
    rows = [obs("FOLD1", 1, 0.1, 2), obs("FOLD2", 2, 0.1, 3)]
    assert assessment("H03", rows)["decision"] == "支持する証拠あり"
    assert assessment("H12", rows)["decision"] == "追加研究が必要"
    assert assessment("H03", rows[:1])["decision"] == "支持する証拠なし"


def test_cache_reuse_checks_config_and_content(tmp_path):
    output = Path(tmp_path) / "scores.csv"
    marker = Path(tmp_path) / "complete.json"
    digest = {"config": "1", "input": "unchanged"}
    output.write_text("value\n1\n", encoding="utf-8")
    mark(marker, digest, (output,))
    assert cache_hit(marker, digest, (output,))
    assert not cache_hit(marker, {"config": "2", "input": "unchanged"}, (output,))
    output.write_text("value\n2\n", encoding="utf-8")
    assert not cache_hit(marker, digest, (output,))


def test_projected_label_join_validates_method_target_and_maturity(tmp_path):
    import pyarrow.parquet as pq

    from research.ed_run_001.data import Minute
    from research.ed_run_001.detail_input import read_labels
    from research.ed_run_001.full import LABEL_V2, dual_labels

    at = FOLDS[0].split
    feature = {
        "candidate_id": f"US100:{at}",
        "symbol": "US100",
        "decision_time": at,
        "direction": "BUY",
        "population": "P",
        "scenario": "C2",
        "decision_bid": 100,
        "atr": 1,
        "spread": 0,
        "sl": 99,
        "tp": 102,
    }
    minutes = {
        at + i * 60: Minute(at + i * 60, 100, 102, 99.5, 101) for i in range(120)
    }
    rows = list(dual_labels(feature, minutes, OOS, ()))
    p = tmp_path / "labels.parquet"
    x = {"at": np.array([at]), "pop": np.array([0]), "cost": np.array([2])}
    key = code((x["at"], np.array([0]), x["cost"], x["pop"]))
    pq.write_table(pa.Table.from_pylist(rows, schema=LABEL_V2), p)
    trades, forward = read_labels(p, x, key)
    assert trades[0, 0, IDX["realized_r"]] == 2
    assert forward.shape == (1, 5, 5)
    for field, value, message in [
        ("population", "S", "composite key"),
        ("target_atr", 9, "method or target"),
        ("label_end", OOS + 60, "OOS"),
    ]:
        changed = [{**rows[0], field: value}, *rows[1:]]
        pq.write_table(pa.Table.from_pylist(changed, schema=LABEL_V2), p)
        with pytest.raises(ValueError, match=message):
            read_labels(p, x, key)
