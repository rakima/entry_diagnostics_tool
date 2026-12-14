import csv
import json
import sqlite3
from contextlib import closing
from dataclasses import asdict, replace
from datetime import timedelta
from types import SimpleNamespace

import pytest

from entry_diagnostics_tool.csv_source import CSVSource
from entry_diagnostics_tool.engine import diagnose
from entry_diagnostics_tool.gui import direction_text
from entry_diagnostics_tool.market_diagnosis import MarketSettings, diagnose_market
from entry_diagnostics_tool.model import FRAMES, DataError
from entry_diagnostics_tool.mt5_source import ClockPeriod, MT5Source, normalize
from entry_diagnostics_tool.service import DiagnosticService
from entry_diagnostics_tool.storage import History, serialize


class Gateway:
    TIMEFRAME_M5 = "M5"
    TIMEFRAME_M15 = "M15"
    TIMEFRAME_H1 = "H1"

    def __init__(self, sample, *, fail=False, offset=0):
        self.sample = sample
        self.fail = fail
        self.offset = offset
        self.closed = 0

    def initialize(self, *, path, timeout):
        assert path == "explicit-terminal.exe" and timeout == 5000
        return not self.fail

    def shutdown(self):
        self.closed += 1

    def terminal_info(self):
        return SimpleNamespace(connected=True)

    def account_info(self):
        return SimpleNamespace(login=123, server="fixture")

    def symbol_info(self, symbol):
        assert symbol == self.sample.broker_symbol
        return SimpleNamespace(
            name=symbol,
            visible=True,
            chart_mode=0,
            trade_tick_size=self.sample.tick_size,
        )

    def symbol_info_tick(self, symbol):
        quote = self.sample.quote
        return SimpleNamespace(
            bid=quote.bid,
            ask=quote.ask,
            time_msc=int((quote.time.timestamp() + self.offset) * 1000),
        )

    def copy_rates_from_pos(self, symbol, timeframe, start, count):
        rows = self.sample.bars[timeframe]
        assert start == 0 and count == len(rows) + 1
        raw = [
            dict(asdict(bar), time=int(bar.opened.timestamp()) + self.offset)
            for bar in rows
        ]
        return [*raw, dict(raw[-1], time=raw[-1]["time"] + FRAMES[timeframe], high=1e7)]


def fake_source(sample, settings, *, gateway, periods=None, expected=123):
    return MT5Source(
        "explicit-terminal.exe",
        expected,
        "fixture",
        periods
        or (
            ClockPeriod(
                sample.at - timedelta(days=30),
                sample.at + timedelta(days=30),
                gateway.offset,
            ),
        ),
        settings.rules,
        gateway=gateway,
        clock=lambda: sample.at,
    )


def test_mt5_failure_fails_closed_and_is_saved(market, settings, tmp_path):
    sample = market()
    gateway = Gateway(sample, fail=True)
    source = fake_source(sample, settings, gateway=gateway)
    history = History(tmp_path / "history.sqlite3")
    service = DiagnosticService(source, settings, history, clock=lambda: sample.at)
    update = service.update("USTEC", manual=True)
    assert update.result.status == "unavailable"
    assert update.result.buy.score is None and "接続に失敗" in update.result.warnings[0]
    assert gateway.closed == 1 and update.record_id == 1
    assert service.update("USTEC", manual=False) is None


def test_mt5_normalizes_timestamps_ignores_forming_and_checks_identity(
    market, settings
):
    sample = market()
    gateway = Gateway(sample, offset=7200)
    source = fake_source(sample, settings, gateway=gateway)
    normalized = source.read("USTEC", settings.symbols["USTEC"])
    assert normalized.bars == sample.bars and normalized.quote == sample.quote
    assert not normalized.oanda_japan_daily_break
    assert gateway.closed == 1
    wrong_account = fake_source(sample, settings, gateway=gateway, expected=456)
    with pytest.raises(DataError, match="照合"):
        wrong_account.read("USTEC", settings.symbols["USTEC"])
    assert gateway.closed == 2


def test_mt5_verified_oanda_server_marks_daily_break_profile(market, settings):
    sample = market()
    gateway = Gateway(sample)
    server = "OANDA-Japan MT5 fixture"
    gateway.account_info = lambda: SimpleNamespace(login=123, server=server)
    source = MT5Source(
        "explicit-terminal.exe",
        123,
        server,
        (
            ClockPeriod(
                sample.at - timedelta(days=30), sample.at + timedelta(days=1), 0
            ),
        ),
        settings.rules,
        gateway=gateway,
        clock=lambda: sample.at,
    )
    assert source.read("USTEC", settings.symbols["USTEC"]).oanda_japan_daily_break


def test_mt5_stale_quote_returns_as_of_reference_then_recovers(
    market, settings, tmp_path
):
    sample = market()
    gateway = Gateway(sample)
    source = fake_source(sample, settings, gateway=gateway)
    source.clock = lambda: sample.at + timedelta(hours=2)
    history = History(tmp_path / "history.sqlite3")
    service = DiagnosticService(source, settings, history)
    stale = service.update("USTEC", manual=True)
    assert stale.result.reference
    assert stale.result.at == sample.quote.time
    assert stale.result.closed_at["M5"] < stale.result.at
    assert history.replay(stale.record_id) == stale.result
    assert service.update("USTEC", manual=False) is None

    source.clock = lambda: sample.at
    live = service.update("USTEC", manual=False)
    assert live is not None and not live.result.reference


@pytest.mark.parametrize("future_us", [168182, 1000000])
def test_mt5_small_clock_skew_allows_current_diagnosis(
    market, settings, tmp_path, future_us
):
    sample = market()
    gateway = Gateway(sample, offset=7200)
    source = fake_source(sample, settings, gateway=gateway)
    pc_at = sample.at - timedelta(microseconds=future_us)
    source.clock = lambda: pc_at
    service = DiagnosticService(source, settings, History(tmp_path / "history.sqlite3"))
    update = service.update("USTEC", manual=True)
    assert update.result.at == pc_at
    assert update.result.quote.time == sample.at
    assert not update.result.reference
    assert update.result.buy.score is not None
    assert update.result.sell.score is not None


def test_mt5_future_quote_details_and_deduplication(market, settings, tmp_path):
    sample = market()
    gateway = Gateway(sample, offset=7200)
    source = fake_source(sample, settings, gateway=gateway)
    source.clock = lambda: sample.at - timedelta(milliseconds=1125)
    history = History(tmp_path / "history.sqlite3")
    service = DiagnosticService(source, settings, history)
    first = service.update("USTEC", manual=False)
    assert first.result.status == "unavailable"
    (warning,) = first.result.warnings
    assert "未来時刻" in warning
    assert "MT5受信時刻（未補正）=2026-12-09T17:00:05.000" in warning
    assert "適用オフセット=+7200秒" in warning
    assert "補正後の気配UTC=2026-12-09T15:00:05.000000+00:00" in warning
    assert "PC UTC=2026-12-09T15:00:03.875000+00:00" in warning
    assert "差分（気配−PC）=+1.125000秒" in warning
    assert "許容差=1秒" in warning
    source.clock = lambda: sample.at - timedelta(milliseconds=1250)
    assert service.update("USTEC", manual=False) is None
    manual = service.update("USTEC", manual=True)
    assert "差分（気配−PC）=+1.250000秒" in manual.result.warnings[0]


def test_clock_overlap_fails_closed(market):
    split = market().at
    periods = (
        ClockPeriod(split - timedelta(days=1), split, 7200),
        ClockPeriod(split, split + timedelta(days=1), 3600),
    )
    ambiguous = (split + timedelta(minutes=90)).timestamp()
    with pytest.raises(DataError, match="一意"):
        normalize(ambiguous, periods)


def test_csv_gui_model_persistence_and_replay(market, settings, tmp_path):
    snapshot = market()
    directory = tmp_path / "USTEC"
    directory.mkdir()
    meta = {
        "broker_symbol": "US100",
        "evaluated_at": snapshot.at,
        "quote_time": snapshot.quote.time,
        "bid": snapshot.quote.bid,
        "ask": snapshot.quote.ask,
        "tick_size": snapshot.tick_size,
        "price_basis": "bid",
    }
    (directory / "snapshot.json").write_text(serialize(meta), encoding="utf-8")
    for frame, rows in snapshot.bars.items():
        with (directory / f"{frame}.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(("time", "open", "high", "low", "close"))
            writer.writerows(
                (row.opened.isoformat(), row.open, row.high, row.low, row.close)
                for row in rows
            )
    history = History(tmp_path / "db.sqlite3")
    source = CSVSource(tmp_path)
    objective = MarketSettings.from_settings(settings, snapshot.symbol)
    loaded = source.read(snapshot.symbol, settings.symbols[snapshot.symbol])
    assert diagnose_market(loaded, objective) == diagnose_market(snapshot, objective)
    service = DiagnosticService(source, settings, history)
    first = service.update("USTEC", manual=False)
    assert first.result == diagnose(snapshot, settings)
    assert "トレンド" in direction_text(first.result.buy)
    assert service.update("USTEC", manual=False) is None
    meta["ask"] += 0.10
    (directory / "snapshot.json").write_text(serialize(meta), encoding="utf-8")
    second = service.update("USTEC", manual=True)
    assert history.replay(first.record_id) == first.result
    assert history.replay(second.record_id) == second.result
    with closing(sqlite3.connect(history.path)) as db:
        assert db.execute("SELECT count(*) FROM bar_sets").fetchone() == (1,)
        changes = json.loads(
            db.execute(
                "SELECT changes FROM diagnoses WHERE id=?", (second.record_id,)
            ).fetchone()[0]
        )
        assert any(
            item["code"] == "spread" for item in changes["buy"]["changed_evidence"]
        )


def test_invalid_settings(settings):
    with pytest.raises(ValueError, match="配点"):
        replace(settings.rules, weights=(1, 2, 3, 4, 5))
    with pytest.raises(ValueError, match="閾値"):
        replace(settings.rules, stop_min_atr=9)


def test_automatic_refresh_records_new_m5_only(market, settings, tmp_path):
    sample = market()
    source = SimpleNamespace(name="csv", read=lambda *_: sample)
    service = DiagnosticService(source, settings, History(tmp_path / "series.sqlite3"))
    first = service.update("USTEC", manual=False)
    assert first.record_id == 1
    assert service.update("USTEC", manual=False) is None
    increment = timedelta(minutes=5)
    rows = sample.bars["M5"]
    sample = replace(
        sample,
        at=sample.at + increment,
        quote=replace(sample.quote, time=sample.at + increment),
        bars={
            **sample.bars,
            "M5": (*rows, replace(rows[-1], opened=rows[-1].opened + increment)),
        },
    )
    second = service.update("USTEC", manual=False)
    assert second.record_id == 2
    assert second.result.closed_at["M5"] - first.result.closed_at["M5"] == increment


def test_nonfinite_csv_input_is_saved_as_data_failure(market, settings, tmp_path):
    sample = market()
    directory = tmp_path / "USTEC"
    directory.mkdir()
    (directory / "snapshot.json").write_text(
        '{"broker_symbol":"US100"}', encoding="utf-8"
    )
    (directory / "M5.csv").write_text(
        f"time,open,high,low,close\n{sample.at.isoformat()},NaN,100,95,98\n",
        encoding="utf-8",
    )
    service = DiagnosticService(
        CSVSource(tmp_path), settings, History(tmp_path / "invalid.sqlite3")
    )
    update = service.update("USTEC", manual=True)
    assert update.result.status == "unavailable" and update.record_id == 1
    assert "CSV診断データ" in update.result.warnings[0]
