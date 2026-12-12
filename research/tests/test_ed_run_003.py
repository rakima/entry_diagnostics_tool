import json
from dataclasses import asdict

import numpy as np
import pytest

from research.ed_run_001.__main__ import mark, reusable
from research.ed_run_001.data import OOS
from research.ed_run_003.strategy import breakout, geometry, lag, strategy, ticks
from research.ed_run_003.timeline import Tracker


def test_resume_rejects_changed_parent_or_partition(tmp_path):
    output = tmp_path / "episodes.parquet"
    marker = tmp_path / "complete.json"
    output.write_bytes(b"checked partition data")
    key = {"year": 2023, "previous_state": "jan-boundary"}
    assert not reusable(marker, key, (output,))
    mark(marker, key, (output,))
    assert reusable(marker, key, (output,))
    assert not reusable(marker, {**key, "previous_state": "alternate"}, (output,))
    output.write_bytes(b"interrupted partition data")
    assert not reusable(marker, key, (output,))


def test_breakout_tick_boundary_and_symmetric_coordinates():
    assert ticks(np.array([100.3, 1003 * 0.1])).tolist() == [1003, 1003]
    with pytest.raises(ValueError, match="tick grid"):
        ticks(np.array([100.31]))
    level = np.array([1003, 1003, 1003, 1003])
    assert breakout(
        np.array([1004, 1003, 1004, 1004]), np.array([1003, 1002, 1004, np.nan]), level
    ).tolist() == [1, 0, 0, -1]
    at = np.arange(1, 16) * 300
    close = np.full(15, 100.0)
    high = np.full(15, 101.0)
    low = np.full(15, 99.0)
    close[12], high[12] = 102.0, 150.0
    buy = geometry(at, np.full(15, 100.0), high, low, close, 0)
    sell = geometry(at, 200 - np.full(15, 100.0), 200 - low, 200 - high, 200 - close, 1)
    assert buy["level"][12] == 1010
    for prop in ("distance", "prior_distance", "body", "wick"):
        np.testing.assert_allclose(buy[prop], sell[prop])


def test_confirmation_cutoff_and_future_invariance():
    at = np.arange(1, 16) * 300
    high = np.r_[10.0, 10.0, 15.0, 12.0, 11.0, np.full(10, 10.0)]
    low = np.full(15, 8.0)
    close = np.full(15, 9.0)
    x = geometry(at, close, high, low, close, 0)
    assert np.isnan(x["swing"][4])
    assert x["swing"][5] == 150 and x["swing_confirmed"][5] == at[4]
    altered = high.copy()
    altered[-1] = 40
    y = geometry(at, close, altered, low, close, 0)
    np.testing.assert_equal(x["level"][:-1], y["level"][:-1])
    with pytest.raises(ValueError, match="OOS"):
        geometry(at + OOS, close, high, low, close, 0)


def test_r1_uses_previous_inputs_and_both_families_are_nested():
    f = {f"F{i:02}": np.ones(3) for i in range(1, 24)}
    f.update(
        F22_3m=np.ones(3),
        F19=np.array([-0.1, 0, 1.0]),
        atr=np.ones(3),
        decision_bid=np.full(3, 100.0),
        spread=np.full(3, 0.1),
        sl=np.full(3, 99.0),
        tp=np.full(3, 102.0),
    )
    f["F17"][:] = 0.25
    f["F06"][:] = 0.5
    f["F07"][:] = 0.5
    prior = {
        "F01": np.array([-1.0, -1.0, 1.0]),
        "F02": np.array([-1.0, -1.0, 1.0]),
        "F19": np.array([-1.0, -0.99, -2.0]),
        "atr": np.ones(3),
    }
    g = {
        "close": np.full(3, 1005.0),
        "prior_close": np.full(3, 1000.0),
        "level": np.full(3, 1000.0),
        "distance": np.full(3, 0.5),
        "body": np.full(3, 0.5),
        "previous_level": np.full(3, 1000.0),
        "swing": np.full(3, 1000.0),
    }
    s, regime = strategy(f, g, 0, prior)
    assert regime.tolist() == ["against", "against", "aligned"]
    assert s["R2"].tolist() == [1, 0, 0]
    assert s["R4"].tolist() == [1, 0, 0]
    assert s["K4"].tolist() == [0, 0, 1]
    for prefix in "KR":
        for j in range(1, 5):
            assert np.all((s[f"{prefix}{j}"] != 1) | (s[f"{prefix}{j - 1}"] == 1))
    assert np.isnan(lag(np.array([300, 600, 1200]), np.arange(3.0))[-1])


def step(
    tracker,
    i,
    *,
    k=0,
    level=100,
    close=101,
    r1=0,
    r2=0,
    rev=0,
    ema=-1,
    adverse=96,
    prior=95,
    structure=0,
):
    return tracker.step(
        1640995200 - 600 + 300 * i,
        k,
        level,
        close,
        r1,
        r2,
        rev,
        ema,
        adverse,
        prior,
        structure,
    )


def test_breakout_episode_rebreak_new_level_and_twelve_bars():
    t = Tracker()
    assert step(t, 0, k=1)["k_event"] == "initial"
    assert step(t, 1, close=100)["k_event"] == "continuation"
    assert step(t, 2)["k_event"] == "rebreak"
    assert step(t, 3, k=1, level=102, close=103)["k_event"] == "new_level"
    for i in range(4, 15):
        step(t, i)
    assert step(t, 15)["k_age"] == 12
    assert step(t, 16)["k_reason"] == "expiry"
    assert step(t, 18)["gap"]


def test_reversal_end_order_and_state_serialization_at_year_boundary():
    whole = Tracker()
    args = [
        {"r1": 1},
        {"r1": 1, "r2": 1, "rev": 1},
        {},
        {"rev": 1, "structure": 1},
        {"rev": 1, "ema": 0, "adverse": 94},
        {"r1": 1, "r2": 1, "rev": 1, "ema": 0},
    ]
    expected = [step(whole, i, **n) for i, n in enumerate(args)]
    split = Tracker()
    actual = [step(split, i, **n) for i, n in enumerate(args[:2])]
    split = Tracker(**json.loads(json.dumps(asdict(split))))
    actual.extend(step(split, i, **args[i]) for i in range(2, len(args)))
    assert actual == expected
    assert expected[0]["r_event"] == "setup"
    assert expected[1]["r_event"] == "initial"
    assert (
        expected[3]["r_event"] == "reversal_again"
        and expected[3]["structure_transfer"] == 1
    )
    assert expected[4]["r_reason"] == "adverse_extreme"
    assert (
        expected[5]["r_event"] == "initial" and expected[5]["r_reason"] == "ema_return"
    )
    with pytest.raises(ValueError, match="outside"):
        split.step(OOS, 0, 100, 100, 0, 0, 0, 0, 95, 95, 0)
