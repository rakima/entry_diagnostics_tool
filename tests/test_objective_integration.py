import csv
import sqlite3
from contextlib import closing
from dataclasses import asdict, replace
from datetime import timedelta
from math import isclose

import pytest
from test_integration import Gateway, fake_source

from entry_diagnostics_tool.csv_source import CSVSource
from entry_diagnostics_tool.gui import Dashboard
from entry_diagnostics_tool.indicators import calculate
from entry_diagnostics_tool.market_history import MarketHistory
from entry_diagnostics_tool.market_service import MarketService
from entry_diagnostics_tool.model import FRAMES
from entry_diagnostics_tool.storage import fingerprint, serialize


def write_snapshot(root, snapshot):
    folder = root / snapshot.symbol
    folder.mkdir(parents=True, exist_ok=True)
    payload = {
        "broker_symbol": snapshot.broker_symbol,
        "evaluated_at": snapshot.at,
        "quote_time": snapshot.quote.time,
        "bid": snapshot.quote.bid,
        "ask": snapshot.quote.ask,
        "tick_size": snapshot.tick_size,
        "price_basis": snapshot.price_basis,
    }
    (folder / "snapshot.json").write_text(serialize(payload), encoding="utf-8")
    for frame, bars in snapshot.bars.items():
        with (folder / f"{frame}.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(("time", "open", "high", "low", "close"))
            writer.writerows(
                (bar.opened.isoformat(), bar.open, bar.high, bar.low, bar.close)
                for bar in bars
            )


def complete_refresh(view, rendered):
    if view.pending is not None:
        view.pending.result(timeout=5)
    # Drive the same scheduled completion callback as production.
    for _ in range(15):
        if view.pending is None:
            break
        view.root.after(10, view.root.quit)
        view.root.mainloop()
    assert view.pending is None
    return rendered.pop()


def test_csv_worker_chart_simulator_and_sqlite(tk_root, market, settings, tmp_path):
    us = market(0)
    jp = replace(us, symbol="JP225", broker_symbol="JP225")
    write_snapshot(tmp_path, us)
    write_snapshot(tmp_path, jp)
    history = MarketHistory(tmp_path / "integration.sqlite3")
    view = Dashboard(tk_root, MarketService(CSVSource(tmp_path), settings, history))
    rendered = []
    render_update = view.render_update

    def record(update):
        render_update(update)
        rendered.append(update)

    view.render_update = record
    tk_root.update()
    try:
        first = complete_refresh(view, rendered)
        result = first.result
        assert "CSV評価時点" in view.summary.get()
        assert result.quote == us.quote
        assert isclose(result.costs.spread, us.quote.ask - us.quote.bid)
        assert history.replay(first.history_id) == result
        view.tabs.select(view.chart)
        tk_root.update()
        for frame in result.frames:
            plot = first.charts[frame.frame]
            assert plot.bars == us.bars[frame.frame]
            expected = calculate(plot.bars, settings.rules)
            assert (
                tuple(line[-1] for line in plot.ema) == frame.ema == expected.averages
            )
            assert frame.atr_history[-1] == (frame.closed_at, expected.atr)
            assert (frame.rsi, frame.atr_ratio, frame.tr_ratio) == (
                expected.rsi,
                expected.atr_ratio,
                expected.shock,
            )
            span = timedelta(seconds=FRAMES[frame.frame])
            assert plot.bars[-1].opened + span == frame.closed_at <= result.as_of
            assert all(s.opened < s.confirmed <= result.as_of for s in frame.swings)
            view.chart.frame.set(frame.frame)
            for count in (50, 100, 200, 400):
                view.chart.count.set(str(count))
                view.chart.render()
                assert len(view.chart.price_canvas.find_withtag("candle")) == count * 2
        assert result.bands and all(band.members for band in result.bands)
        assert "支持抵抗帯" in view.detail.get("1.0", "end")

        view.tabs.select(view.simulator)
        for direction in result.directions:
            panel = view.realtime.panels[direction.side]
            selected = panel.selected_levels()
            pair = next(
                pair
                for pair in direction.pairs
                if (pair.stop_id, pair.target_id)
                == (selected["SL"].id, selected["TP"].id)
            )
            sim = view.simulator
            sim.side.set(direction.side)
            sim.import_reference()
            assert sim.metrics.metrics["RR"].get() == f"{pair.payoff.rr:.8g}"
            assert sim.values["stop"].get() == str(selected["SL"].exit_price)
            assert sim.values["target"].get() == str(selected["TP"].exit_price)
            assert "CSV" in sim.field_source.get()

        manual = view.simulator.values["cost"]
        manual.set("0.17")
        refreshed = replace(us, quote=replace(us.quote, ask=us.quote.ask + 0.01))
        write_snapshot(tmp_path, refreshed)
        view.refresh(False)
        second = complete_refresh(view, rendered)
        assert (
            second.result.quote == refreshed.quote
            and second.history_id == first.history_id
        )
        assert (
            manual.get() == "0.17"
            and "追加往復コスト  手動入力" in view.simulator.field_source.get()
        )

        view.symbol.set("JP225")
        view.switch(None)
        third = complete_refresh(view, rendered)
        assert third.result.symbol == view.displayed.symbol == "JP225"
        assert "異なります" in view.simulator.mismatch.get()
        with closing(sqlite3.connect(history.path)) as db:
            assert db.execute("SELECT count(*) FROM bar_sets").fetchone() == (1,)
            assert db.execute("SELECT count(*) FROM market_diagnoses").fetchone() == (
                2,
            )
            config, config_hash, market_data, market_hash, result_data = db.execute(
                "SELECT config, config_hash, market, market_hash, result FROM market_diagnoses WHERE id=?",
                (first.history_id,),
            ).fetchone()
            assert (
                fingerprint(config) == config_hash
                and fingerprint(market_data) == market_hash
            )
            assert result_data == serialize(asdict(result))
    finally:
        view.executor.shutdown(wait=True)


@pytest.mark.parametrize(
    "outage", ["initialize", "identity", "symbol", "basis", "future"]
)
def test_mock_outage_and_recovery_in_objective_service(
    outage, market, settings, tmp_path
):
    sample = market()
    gateway = Gateway(sample, offset=7200)
    source = fake_source(sample, settings, gateway=gateway)
    history = MarketHistory(tmp_path / "mock.sqlite3")
    service = MarketService(source, settings, history, clock=lambda: sample.at)
    normal = service.update("USTEC", manual=False)
    assert normal.result.quote == sample.quote
    assert normal.charts["M5"].bars == sample.bars["M5"]
    with pytest.MonkeyPatch.context() as patch:
        if outage == "initialize":
            patch.setattr(gateway, "fail", True)
        elif outage == "identity":
            patch.setattr(gateway, "account_info", lambda: None)
        elif outage == "symbol":
            patch.setattr(gateway, "symbol_info", lambda _: None)
        elif outage == "basis":
            symbol = gateway.symbol_info("US100")
            symbol.chart_mode = 1
            patch.setattr(gateway, "symbol_info", lambda _: symbol)
        else:
            patch.setattr(
                gateway,
                "sample",
                replace(
                    sample,
                    quote=replace(sample.quote, time=sample.at + timedelta(seconds=2)),
                ),
            )
        failure = service.update("USTEC", manual=False)
        assert failure.error and not failure.result and not failure.charts
        assert service.update("USTEC", manual=False).history_id == failure.history_id
        assert history.read_result(failure.history_id)["reasons"] == [
            "source_read_failed"
        ]
    recovered = service.update("USTEC", manual=False)
    assert (
        recovered.result == normal.result and recovered.history_id > failure.history_id
    )
    assert gateway.closed == 4
