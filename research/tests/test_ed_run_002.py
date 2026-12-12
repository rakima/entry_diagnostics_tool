import json
from dataclasses import asdict

import numpy as np
import pytest

from research.ed_run_001.analysis import FOLDS
from research.ed_run_001.data import OOS
from research.ed_run_001.detail_stats import Bootstrap, Population, nonoverlap
from research.ed_run_002.__main__ import learn
from research.ed_run_002.inputs import FEATURES
from research.ed_run_002.strategy import FAIL, PARENTS, PASS, UNKNOWN, stages
from research.ed_run_002.timeline import Episodes, Swing, age_band, waves


def feature_fixture():
    f = {name: np.ones(6) for name in FEATURES}
    f["F06"] = np.array([0.25, 0.75, 0.74, 0.751, np.nan, np.nan])
    f["F07"] = np.array([0.5, 0.45, 0.501, 0.45, 0.45, 0.6])
    f["F17"] = np.full(6, 0.25)
    f["decision_bid"] = np.full(6, 100.0)
    f["spread"] = np.full(6, 0.1)
    f["sl"] = np.full(6, 99.0)
    f["tp"] = np.full(6, 102.0)
    return f


def test_stages_missing_ranges_and_inclusion():
    f = feature_fixture()
    result = stages(f, 0)
    assert list(result["B2-R"]) == [PASS, PASS, PASS, FAIL, UNKNOWN, UNKNOWN]
    assert list(result["B2-T"]) == [PASS, PASS, FAIL, PASS, PASS, FAIL]
    assert list(result["B2"]) == [PASS, PASS, FAIL, FAIL, UNKNOWN, FAIL]
    assert np.array_equal(result["B3"], result["B4"])
    for child, parent in PARENTS.items():
        assert np.all((result[child] != PASS) | (result[parent] == PASS))
    f["sl"][0] = np.nan
    f["F08"][0] = 0
    assert stages(f, 0)["B4"][0] == FAIL
    f["F08"][0] = 1
    assert stages(f, 0)["B4"][0] == FAIL


def test_buy_synthetic_ask_on_target_does_not_pass():
    f = feature_fixture()
    f["tp"][:] = 100.3
    f["spread"][:] = 0.3
    assert stages(f, 0)["B4"][0] == FAIL
    f["spread"][:] = 0.2999
    assert stages(f, 0)["B4"][0] == PASS
    f["tp"][:] = 100.301
    with pytest.raises(ValueError, match="tick grid"):
        stages(f, 0)


def test_direction_normalized_conditions():
    buy = feature_fixture()
    sell = {**buy, "sl": np.full(6, 101.1), "tp": np.full(6, 98.1)}
    for name, values in stages(buy, 0).items():
        np.testing.assert_array_equal(values, stages(sell, 1)[name])


BASE = (Swing(600, 1500, 100), Swing(1500, 2400, 105))
NEW = (Swing(900, 1800, 102), Swing(2100, 3000, 109))


def path(start=3000):
    return [
        (start, FAIL, 0, 0, FAIL, BASE, False),
        (start + 300, PASS, 0.2, 0, FAIL, BASE, False),
        (start + 600, PASS, 0.3, 1, PASS, BASE, False),
        (start + 900, PASS, 0.4, 0, FAIL, BASE, False),
        (start + 1200, PASS, 0.4, 1, PASS, BASE, False),
        (start + 1500, PASS, 0.5, 0, FAIL, NEW, False),
        (start + 1800, PASS, 1.1, 0, FAIL, NEW, True),
        (start + 2100, PASS, 0.4, 1, PASS, NEW, False),
        (start + 2700, PASS, 0.4, 1, PASS, NEW, False),
        (start + 3000, FAIL, 0.2, 0, FAIL, NEW, False),
        (start + 3300, PASS, 0.0, 0, FAIL, NEW, False),
    ]


def test_timeline_causality_events_and_gap():
    state = Episodes()
    rows = [state.step(*args) for args in path()]
    assert rows[1]["trend_start_time"] == 3300
    assert rows[2]["first_b3_time"] == 3600
    assert rows[3]["first_b3_time"] == 3600
    assert rows[3]["b3_event"] == "continuation"
    assert rows[4]["b3_event"] == "reestablished"
    assert rows[4]["b3_age"] == "2-3"
    assert rows[5]["reason"] == "swing_update"
    assert rows[5]["first_b3_time"] is None
    assert rows[6]["reason"] == "structure_break"
    assert rows[7]["pullback_episode_id"] is None
    assert rows[8]["gap"] and rows[8]["start_unknown"]
    assert rows[8]["b3_age"] == "unknown"
    assert rows[9]["trend_episode_id"] is None
    assert rows[10]["trend_start_time"] == 6300
    truncated = Episodes()
    assert rows[:5] == [truncated.step(*row) for row in path()[:5]]
    assert Episodes().step(*path()[2])["start_unknown"]
    with pytest.raises(ValueError, match="outside"):
        state.step(OOS, PASS, 0.4, 1, PASS, NEW, False)


def test_year_state_serialization():
    sequence = path(1640995200 - 1200)
    one, split = Episodes(), Episodes()
    expected = [one.step(*row) for row in sequence]
    actual = [split.step(*row) for row in sequence[:4]]
    fields = json.loads(json.dumps(asdict(split)))
    fields["wave"] = tuple(Swing(**swing) for swing in fields["wave"])
    split = Episodes(**fields)
    actual.extend(split.step(*row) for row in sequence[4:])
    assert expected == actual


def test_swings_visible_only_at_confirmation():
    opened = np.arange(300, 2700, 300)
    high = np.array([10, 10, 10, 10, 15, 12, 11, 30])
    low = np.array([8, 7, 4, 6, 7, 9, 9, 9])
    args = (opened, opened + 300, high, low, np.full(8, 10))
    series = list(waves(*args, "BUY"))
    assert series[5][1] is None
    assert series[6][1][1] == Swing(opened[4], opened[6] + 300, 15)
    assert list(waves(*(a[:7] for a in args), "BUY")) == series[:7]
    assert [age_band(i) for i in (0, 1, 2, 4, 7, 13, None)] == [
        "0",
        "1",
        "2-3",
        "4-6",
        "7-12",
        "13+",
        "unknown",
    ]


def test_train_quantiles_input_rejects_purge_and_validation(tmp_path):
    fold = FOLDS[0]
    path = tmp_path / "small.npz"
    values = {name: np.array([1.0, 100.0, 999.0, 9999.0]) for name in FEATURES}
    np.savez(
        path,
        **values,
        side=np.zeros(4),
        cost=np.full(4, 2),
        pop=np.zeros(4),
        at=np.array(
            [fold.split - 3600, fold.split - 300, fold.split, fold.split + 300]
        ),
    )
    assert learn(path, 0, fold)["F02"].tolist() == [1.0]


def test_outcome_independent_schedule_and_low_week_review():
    at = 1672531200 + np.arange(16) * 300
    assert np.flatnonzero(nonoverlap(at, 3)).tolist() == [3, 15]
    trade = np.zeros((len(at), 8))
    trade[:1, 1] = 1
    trade[0, 4] = 2
    trade[0, 7] = 1
    pop = Population(at, trade)
    r = pop.summary(
        np.ones(len(at), dtype=bool),
        bootstrap=Bootstrap({"draws": 2000, "minimum_weeks": 20, "seed": 104729}),
    )
    assert r["mean_r"] == 2
    assert r["observed"] == 1 and r["candidates"] == 16
    assert np.isnan(r["mean_r_ci_low"])
