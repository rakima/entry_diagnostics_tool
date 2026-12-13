import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from research.ed_run_009.data import make_bars
from research.ed_run_009.labels import HORIZON_MS, Paths
from research.ed_run_009.model import features
from research.ed_run_010.annual import candidate_indices, file, quote_window
from research.ed_run_010.ingest import MONTHS, YEAR, bounds, inventory
from research.ed_run_010.metrics import paired_week_ci
from research.ed_run_010.sensitivity import sensitivity


def test_input_inventory_complete_2023_only(tmp_path):
    for month in MONTHS[:-1]:
        (tmp_path / f"ticks_US100_{month}.zip").touch()
    with pytest.raises(FileNotFoundError, match="2023-12"):
        inventory(tmp_path)
    (tmp_path / "ticks_US100_2023-12.zip").touch()
    (tmp_path / "ticks_US100_2026-01.zip").touch()
    assert tuple(inventory(tmp_path)) == MONTHS
    with pytest.raises(ValueError, match="2023"):
        bounds("2026-01")


def test_archive_jst_edges_and_utc_candidate_ownership():
    assert bounds("2023-01")[0] == YEAR[0] - 9 * 3600 * 1000
    assert bounds("2023-12")[1] == YEAR[1] - 9 * 3600 * 1000
    edge = bounds("2023-12")[0] // 1000
    at = np.array([edge - 300, edge, YEAR[1] // 1000 - 300])
    assert candidate_indices(at, "2023-11").tolist() == [0]
    assert candidate_indices(at, "2023-12").tolist() == [1, 2]


def write_quotes(root, month, ticks, series=b"OANDA_OFFICIAL_US100"):
    path = file(month, "ticks", root)
    path.parent.mkdir(exist_ok=True)
    quotes = np.array(ticks)
    pq.write_table(
        pa.table(
            {"utc_ms": quotes[:, 0], "bid_tick": quotes[:, 1], "ask_tick": quotes[:, 2]}
        ).replace_schema_metadata({b"series": series}),
        path,
    )


def test_monthly_horizon_matches_single_quote_path(tmp_path):
    edge = bounds("2023-12")[0]
    t = np.arange(edge - 7200000, edge + 7200000, 15000, dtype=np.int64)
    bid = np.arange(len(t), dtype=np.int64) % 100 + 1000
    full = Paths(t, bid, bid + 1)
    write_quotes(tmp_path, "2023-10", [(bounds("2023-10")[0], 1000, 1001)])
    for month, bucket in (("2023-11", t < edge), ("2023-12", t >= edge)):
        write_quotes(
            tmp_path, month, np.column_stack((t[bucket], bid[bucket], bid[bucket] + 1))
        )
    part = Paths(*quote_window("2023-11", tmp_path))
    at = edge // 1000 - 1800
    assert part.labels(at, 1, False, edge + HORIZON_MS) == full.labels(
        at, 1, False, edge + HORIZON_MS
    )
    assert part.window(at, edge + HORIZON_MS)[-1] == 15000


def test_series_mixing_and_missing_successor_fail(tmp_path):
    write_quotes(tmp_path, "2023-10", [(bounds("2023-10")[0], 1000, 1001)])
    write_quotes(tmp_path, "2023-11", [(bounds("2023-11")[0], 1000, 1001)])
    with pytest.raises(FileNotFoundError):
        quote_window("2023-11", tmp_path)
    write_quotes(tmp_path, "2023-12", [(bounds("2023-12")[0], 1000, 1001)], b"other")
    with pytest.raises(ValueError, match="series"):
        quote_window("2023-11", tmp_path)


def test_history_dependency_across_boundary_matches_combined():
    t = np.arange(1000, dtype=np.int64) * 300000
    b = 1000 + np.arange(len(t)) % 21
    combined, _ = make_bars(t, b, 300)
    p, _ = make_bars(t[:600], b[:600], 300)
    q, _ = make_bars(t[600:], b[600:], 300)
    inherited = {k: np.r_[p[k], q[k]] for k in p}
    positions = np.array([600, 601, 750]) * 300
    full = features(combined, positions)
    split = features(inherited, positions)
    for key in full:
        np.testing.assert_equal(full[key], split[key])
    assert np.isnan(features(q, positions)["atr"]).all()


def test_entry_middle_price_and_exact_expiry_change():
    p = Paths(
        np.array([0, 0, 0, 3599999, 3600000, 3600001]),
        np.array([1000, 1010, 1000, 1000, 990, 900]),
        np.array([1000, 1010, 1000, 1000, 990, 900]),
    )
    _, c, d = p.labels(0, 1, False, HORIZON_MS)
    a = sensitivity(p, 0, 1, False, HORIZON_MS, c, d)
    assert a["entry_millisecond_distinct"] == 2
    assert a["entry_bid_last_delta_ticks"] == 0
    assert a["entry_bid_max_tick"] == 1010
    assert a["exact_expiry"] and d["hit"]
    assert not a["D_expiry_excluded_hit"]
    q = Paths(
        np.array([0, 0, 0, 1000, 3600000]),
        np.array([1000, 1010, 1000, 1000, 1000]),
        np.array([1000, 1010, 1000, 1000, 1000]),
    )
    _, c, d = q.labels(0, 1, False, HORIZON_MS)
    audit = sensitivity(q, 0, 1, False, HORIZON_MS, c, d)
    assert audit["D_entry_flip_possible"]
    assert not audit["D_entry_last_hit"]


def test_block_interval_retains_pairing_and_requires_twenty_weeks():
    at = np.arange(20, dtype=np.int64) * 7 * 86400
    assert paired_week_ci(at[:-1], np.zeros(19)) == (19, None, None)
    assert paired_week_ci(at, np.full(20, -0.125)) == (20, -0.125, -0.125)
