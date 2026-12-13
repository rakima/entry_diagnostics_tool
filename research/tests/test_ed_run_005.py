import numpy as np
import pytest

from research.ed_run_001.analysis import year_start
from research.ed_run_001.data import OOS
from research.ed_run_001.labels import forward_stats
from research.ed_run_005.data import FI, SLOTS, targets
from research.ed_run_005.models import fit, score_models
from research.ed_run_005.statistics import (
    holm,
    inference,
    losses,
    period,
    ratios,
    splits,
)


def test_target_signs_cost_and_missing():
    x = {
        "side": np.array([0, 1, 0]),
        "atr": np.array([2.0, 2.0, 2.0]),
        "labels": np.full((3, len(SLOTS), len(FI)), np.nan),
    }
    for h in (5, 15, 30, 60, 120):
        panel = x["labels"][:, SLOTS["forward", h]]
        panel[:, FI["d3_valid"]] = [1, 1, 0]
        panel[:, FI["future_return"]] = 0.02
        panel[:, FI["directional_return"]] = [0.018, -0.022, 0.018]
        panel[:, FI["entry_bid"]] = 100
        panel[:, FI["mfe_atr"]] = [1.0, 0.2, 1.0]
        panel[:, FI["mae_atr"]] = [0.2, 1.0, 0.2]
    out = targets(x, 5)
    np.testing.assert_equal(out["T1"], [1, -1, np.nan])
    np.testing.assert_equal(out["T2"], [1, 0, np.nan])
    assert out["T2_C2"][1] == 0


def test_purge_common_and_outer_seal():
    at = np.array([year_start(2024) - 7200, year_start(2024) - 3600])
    assert period(at, year_start(2023), year_start(2024), 120).tolist() == [True, False]
    assert splits(at, 2023, 60)[-1][1].all()
    with pytest.raises(ValueError, match="sealed"):
        period(np.array([OOS]), year_start(2025), OOS, 5)


def test_excursion_ratios_do_not_clip_or_divide_zero():
    a, b, c = ratios(np.array([2.0, 0.0, -1.0]), np.array([1.0, 0.0, 3.0]))
    np.testing.assert_equal(a, [3.0, 0.0, 2.0])
    np.testing.assert_equal(b, [1.0, 0.0, -4.0])
    np.testing.assert_equal(c, [2 / 3, np.nan, np.nan])


def test_holm_reserved_family_and_centered_inference():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03, 1]), [0.04, 0.09, 0.09, 1])
    base = np.tile([10.0, 25.0, 16.0], (20, 1))
    r = inference([base] * 3, "rmse")
    assert r["defined"] and r["p"] == 1 / 2001 and r["positive_folds"] == 3
    assert r["improvement"] == pytest.approx(0.2)
    assert not inference([base[:19], base, base], "rmse")["defined"]
    assert losses(np.array([1]), np.array([[0.1, 0.7, 0.2]]), "log")[
        0
    ] == pytest.approx(-np.log(0.7))


def test_multiclass_and_class_shortage():
    x = {"at": np.arange(9), "F15": np.arange(9, dtype=float)}
    y = np.array([0, 1, 2, 0, 1, 2, 0, 1, np.nan])
    back, _, _ = fit(x, y, x["at"] < 2, ("F15",), 0.01, 3)
    assert back.reason == "missing_classes"
    np.testing.assert_allclose(back.predict(x, "model").sum(axis=1), 1)
    regular, _, _ = fit(x, y, np.ones(9, dtype=bool), ("F15",), 0.01, 3)
    assert regular.model is not None
    np.testing.assert_allclose(regular.predict(x, "model").sum(axis=1), 1)


def test_outer_label_changes_leave_predictions_and_oof_threshold_fixed():
    at = np.arange(year_start(2021), year_start(2024), 86400)
    x = {"at": at, "F15": np.sin(at / 864000)}
    y = x["F15"] + 0.02
    first = score_models(x, y, 2023, 120, ("F15",), 0, "X1")
    altered = y.copy()
    altered[at >= year_start(2023)] += 900
    second = score_models(x, altered, 2023, 120, ("F15",), 0, "X1")
    np.testing.assert_allclose(first[1], second[1])
    assert np.quantile(first[3], 0.9) == np.quantile(second[3], 0.9)


def test_t6_join_rejects_mismatched_key(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from research.ed_run_005 import data

    monkeypatch.setattr(data, "OLD", tmp_path)
    folder = tmp_path / "US100" / "BUY" / "2023"
    folder.mkdir(parents=True)
    at = np.array([1, 2, 3])
    ids = np.array(["US100:1", "US100:2", "US100:3"])
    pq.write_table(
        pa.table(
            {
                "decision_time": at,
                "candidate_id": ids,
                **{
                    n: [1.0, 2.0, 3.0]
                    for n in ("Constant", "M0", "Ridge_X1", "realized_r")
                },
            }
        ),
        folder / "predictions.parquet",
    )
    assert data.prediction_004("US100", "BUY", 2023, at[1:], ids[1:])[
        "M0"
    ].tolist() == [2.0, 3.0]
    with pytest.raises(ValueError, match="keys differ"):
        data.prediction_004("US100", "BUY", 2023, at[1:], ids[:2])


def test_forward_buy_sell_symmetry():
    from types import SimpleNamespace

    bars = [SimpleNamespace(open=100, high=102, low=99, close=101)]
    a, b = (forward_stats(bars, sign, 2, 0) for sign in (1, -1))
    assert a["directional_return"] == -b["directional_return"]
    assert a["mfe"] == b["mae"] and a["mae"] == b["mfe"]
    assert min(a["mfe"], a["mae"], b["mfe"], b["mae"]) >= 0
