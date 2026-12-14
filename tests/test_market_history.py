import sqlite3
from contextlib import closing
from dataclasses import asdict, replace

import pytest

from entry_diagnostics_tool.engine import diagnose
from entry_diagnostics_tool.market_diagnosis import MarketSettings, diagnose_market
from entry_diagnostics_tool.market_history import MarketHistory
from entry_diagnostics_tool.storage import History, serialize


def test_history_round_trip_and_deduplication(tmp_path, market, settings):
    sample = market()
    config = MarketSettings.from_settings(settings, sample.symbol)
    history = MarketHistory(tmp_path / "new.sqlite3")
    first = history.save(sample, config)
    second_sample = replace(
        sample, quote=replace(sample.quote, ask=sample.quote.ask + 0.01)
    )
    second = history.save(second_sample, config)
    assert history.replay(first) == diagnose_market(sample, config)
    assert history.replay(second) == diagnose_market(second_sample, config)
    assert serialize(history.read_result(second)) == serialize(
        asdict(history.replay(second))
    )
    failure = history.save_failure(
        evaluated_at=sample.at,
        source="mt5",
        settings=config,
        reason="identity_mismatch",
    )
    assert history.read_result(failure) == {
        "state": "unavailable",
        "reasons": ["identity_mismatch"],
    }
    with pytest.raises(ValueError, match="Snapshot"):
        history.replay(failure)
    with closing(sqlite3.connect(history.path)) as db:
        assert db.execute("SELECT count(*) FROM bar_sets").fetchone() == (1,)


def test_history_formats_are_protected(tmp_path, market, settings):
    sample = market()
    config = MarketSettings.from_settings(settings, sample.symbol)
    original = diagnose(sample, settings)
    legacy = History(tmp_path / "old.sqlite3")
    record_id = legacy.save(original, sample, settings)
    before = legacy.path.read_bytes()
    with pytest.raises(ValueError, match="識別子"):
        MarketHistory(legacy.path).save(sample, config)
    assert legacy.path.read_bytes() == before and legacy.replay(record_id) == original
    objective = MarketHistory(tmp_path / "new.sqlite3")
    objective_id = objective.save(sample, config)
    before = objective.path.read_bytes()
    with pytest.raises(ValueError, match="objective market history"):
        History(objective.path).save(original, sample, settings)
    assert objective.path.read_bytes() == before
    assert objective.replay(objective_id) == diagnose_market(sample, config)


@pytest.mark.parametrize(
    ("sql", "message"),
    [
        ("PRAGMA user_version = 99", "スキーマ"),
        ("UPDATE market_diagnoses SET engine_version='99'", "バージョン"),
        ("UPDATE market_diagnoses SET rules_version='99'", "バージョン"),
        ("UPDATE market_diagnoses SET config_hash='bad'", "ハッシュ"),
        ("UPDATE bar_sets SET payload='{}'", "ハッシュ"),
        ("UPDATE market_diagnoses SET result='{}'", "一致しません"),
    ],
)
def test_history_fails_closed_on_unsupported_or_corrupt_records(
    tmp_path, market, settings, sql, message
):
    sample = market()
    config = MarketSettings.from_settings(settings, sample.symbol)
    history = MarketHistory(tmp_path / "new.sqlite3")
    key = history.save(sample, config)
    with closing(sqlite3.connect(history.path)) as db, db:
        db.execute(sql)
    with pytest.raises(ValueError, match=message):
        history.replay(key)
