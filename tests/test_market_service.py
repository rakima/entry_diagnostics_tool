import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import timedelta

import pytest
from test_integration import Gateway, fake_source

from entry_diagnostics_tool.market_history import MarketHistory
from entry_diagnostics_tool.market_service import MarketService
from entry_diagnostics_tool.model import DataError


class Source:
    name = "csv"

    def __init__(self, sample):
        self.sample = sample
        self.error = None

    def read(self, symbol, config):
        if self.error:
            raise self.error
        return replace(self.sample, symbol=symbol, broker_symbol=config.broker_symbol)


def test_same_m5_updates_quote_without_saving_again(market, settings, tmp_path):
    sample = market()
    source = Source(sample)
    history = MarketHistory(tmp_path / "market.sqlite3")
    service = MarketService(source, settings, history, clock=lambda: sample.at)
    first = service.update(sample.symbol, manual=False)
    source.sample = replace(
        sample, quote=replace(sample.quote, ask=sample.quote.ask + 0.01)
    )
    updated = service.update(sample.symbol, manual=False)
    assert updated.result.quote.ask > first.result.quote.ask
    assert updated.history_id == first.history_id
    assert history.replay(first.history_id) == first.result
    assert service.update(sample.symbol, manual=True).history_id == first.history_id + 1
    assert service.update("JP225", manual=False).history_id == first.history_id + 2
    assert (
        MarketService(source, settings, history)
        .update(sample.symbol, manual=False)
        .history_id
        == first.history_id + 3
    )


def test_reference_spread_and_failure_transitions(market, settings, tmp_path):
    sample = market()
    source = Source(sample)
    history = MarketHistory(tmp_path / "market.sqlite3")
    service = MarketService(source, settings, history)
    first = service.update(sample.symbol, manual=False)
    source.sample = replace(
        sample, quote=replace(sample.quote, ask=sample.quote.ask + 50)
    )
    wide = service.update(sample.symbol, manual=False)
    assert wide.history_id != first.history_id
    assert all(
        "excessive_spread" in side.reasons and not side.pairs
        for side in wide.result.directions
    )
    assert wide.result.costs.spread > 50
    source.sample = replace(sample, at=sample.at + timedelta(minutes=20))
    reference = service.update(sample.symbol, manual=False)
    assert reference.result.reference and reference.result.as_of == sample.quote.time
    assert reference.history_id > wide.history_id
    source.error = DataError("気配値を取得できません")
    error = service.update(sample.symbol, manual=False)
    repeated = service.update(sample.symbol, manual=False)
    assert error.result is None and error.error
    assert repeated.history_id == error.history_id
    assert history.read_result(error.history_id)["reasons"] == ["source_read_failed"]
    source.error = None
    source.sample = sample
    assert service.update(sample.symbol, manual=False).history_id > error.history_id


def test_nonfinite_input_saves_failure_only(market, settings, tmp_path):
    sample = market()
    rows = sample.bars["M15"]
    source = Source(
        replace(
            sample,
            bars={
                **sample.bars,
                "M15": (*rows[:-1], replace(rows[-1], high=float("nan"))),
            },
        )
    )
    history = MarketHistory(tmp_path / "market.sqlite3")
    service = MarketService(source, settings, history)
    update = service.update(sample.symbol, manual=False)
    assert update.result.frames[0].atr > 0
    assert update.result.frames[1].availability.reasons == ("invalid_ohlc",)
    assert update.storage_warning and history.read_result(update.history_id)[
        "reasons"
    ] == ["snapshot_not_serializable"]
    with pytest.raises(ValueError, match="Snapshot"):
        history.replay(update.history_id)
    with closing(sqlite3.connect(history.path)) as db:
        assert db.execute("SELECT COUNT(*) FROM bar_sets").fetchone()[0] == 0


def test_sqlite_lock_error_does_not_discard_diagnosis(
    market, settings, tmp_path, monkeypatch
):
    sample = market()
    history = MarketHistory(tmp_path / "market.sqlite3")

    def locked(*_args):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(history, "save", locked)
    result = MarketService(Source(sample), settings, history).update(
        sample.symbol, manual=False
    )
    assert result.result.quote == sample.quote
    assert result.storage_warning and result.history_id is None and result.error is None


def test_mt5_partial_source_keeps_other_frames(market, settings, tmp_path):
    sample = market()

    class PartialGateway(Gateway):
        def copy_rates_from_pos(self, symbol, timeframe, start, count):
            if timeframe == "M15":
                return None
            return super().copy_rates_from_pos(symbol, timeframe, start, count)

    source = fake_source(sample, settings, gateway=PartialGateway(sample))
    source.allow_partial = True
    result = (
        MarketService(source, settings, MarketHistory(tmp_path / "market.sqlite3"))
        .update(sample.symbol, manual=False)
        .result
    )
    assert result.quote == sample.quote
    assert [frame.atr is not None for frame in result.frames] == [True, False, True]
    assert result.frames[1].availability.reasons == ("insufficient_bars",)


@pytest.mark.parametrize("frame", ("M15", "H1"))
def test_late_timeframe_close_with_same_m5_is_saved(market, settings, tmp_path, frame):
    sample = market()
    rows = sample.bars[frame]
    shift = rows[-1].opened - rows[-2].opened
    lagged = tuple(replace(row, opened=row.opened - shift) for row in rows)
    source = Source(replace(sample, bars={**sample.bars, frame: lagged}))
    history = MarketHistory(tmp_path / "market.sqlite3")
    service = MarketService(source, settings, history, clock=lambda: sample.at)
    first = service.update(sample.symbol, manual=False)
    source.sample = sample
    second = service.update(sample.symbol, manual=False)
    assert first.result.availability == second.result.availability
    assert [item.availability for item in first.result.frames] == [
        item.availability for item in second.result.frames
    ]
    assert first.result.frames[0].closed_at == second.result.frames[0].closed_at
    assert second.history_id == first.history_id + 1
    assert service.update(sample.symbol, manual=False).history_id == second.history_id
