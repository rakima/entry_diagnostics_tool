from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

import pytest

from entry_diagnostics_tool.chart_model import gap_indices, reference_lines
from entry_diagnostics_tool.display_numbers import price_label
from entry_diagnostics_tool.gui import Dashboard
from entry_diagnostics_tool.market_diagnosis import MarketSettings, diagnose_market
from entry_diagnostics_tool.market_service import MarketUpdate
from entry_diagnostics_tool.model import FRAMES


def projected(snapshot, settings):
    charts = {}
    result = diagnose_market(
        snapshot,
        MarketSettings.from_settings(settings, snapshot.symbol),
        chart_frames=charts,
    )
    return result, charts


def test_exact_diagnosis_series_reuse_and_cutoff(market, settings):
    sample = market()
    bars = {
        frame: (
            *rows,
            replace(
                rows[-1],
                opened=rows[-1].opened + timedelta(seconds=FRAMES[frame]),
                high=1e7,
            ),
        )
        for frame, rows in sample.bars.items()
    }
    result, series = projected(replace(sample, bars=bars), settings)
    assert result == diagnose_market(
        sample, MarketSettings.from_settings(settings, sample.symbol)
    )
    for frame in result.frames:
        data = series[frame.frame]
        assert data.bars == sample.bars[frame.frame]
        assert tuple(line[-1] for line in data.ema) == frame.ema
        assert frame.atr_history[-1] == (frame.closed_at, frame.atr)
        assert all(
            s.confirmed > s.opened and s.confirmed <= result.as_of for s in frame.swings
        )
        assert all(
            s.confirmed <= result.as_of for band in result.bands for s in band.members
        )
    updated = replace(sample, quote=replace(sample.quote, bid=sample.quote.bid + 0.01))
    _, changed = projected(updated, settings)
    assert all(changed[frame] is series[frame] for frame in FRAMES)


def test_reference_and_gaps_are_not_filled(market, settings):
    sample = market()
    delayed = replace(
        sample, at=sample.at + timedelta(minutes=20), bars={**sample.bars, "H1": ()}
    )
    result, frames = projected(delayed, settings)
    assert result.reference and "H1" not in frames
    assert all(
        bar.opened + timedelta(minutes=5) <= result.as_of for bar in frames["M5"].bars
    )
    bars = frames["M5"].bars
    shortened = (
        *bars[:399],
        replace(bars[-1], opened=bars[-1].opened + timedelta(minutes=30)),
    )
    assert gap_indices(shortened, "M5") == (399,)


def test_price_text_keeps_subtick_information():
    assert price_label(102.5, 0.01) == "102.50"
    assert price_label(0.00000001, 0.01) != "0.00"
    assert price_label(None, 0.01) == "―"


def test_sell_price_fields_are_independent(market, settings):
    result, _ = projected(market(0), settings)
    sell = result.directions[1]
    stop = next(item for item in sell.stops if item.reason is None)
    assert reference_lines(sell, {"SL": stop}) == (
        ("SELL 入口 Bid", sell.entry, "entry"),
        ("SL 構造 Bid", stop.structure_price, "structure"),
        ("SL 出口 Ask参考", stop.exit_price, "SL"),
    )


@pytest.fixture
def dashboard(tk_root, monkeypatch):
    view = Dashboard(tk_root, SimpleNamespace(update=lambda *_args, **_kwargs: None))
    monkeypatch.setattr(view, "refresh", lambda _manual: None)
    view.tabs.select(view.chart)
    tk_root.update()
    yield view
    view.executor.shutdown(wait=True)


def display(view, snapshot, settings):
    result, charts = projected(snapshot, settings)
    view.render_update(
        MarketUpdate(result.source, result.symbol, snapshot.at, result, charts=charts)
    )
    view.root.update()
    return result


@pytest.mark.parametrize("scale", [1.33, 2.0])
def test_chart_updates_switches_and_preserves_view(dashboard, market, settings, scale):
    view = dashboard
    root = view.root
    chart = view.chart
    root.tk.call("tk", "scaling", scale)
    root.geometry("1000x720")
    sample = market(0)
    result = display(view, sample, settings)
    for name in FRAMES:
        chart.frame.set(name)
        chart.render()
        assert len(chart.price_canvas.find_withtag("candle")) == 200
        assert chart.atr_canvas.find_withtag("curve")
        assert name in chart.heading.get()
    chart.count.set("50")
    chart.render()
    root.geometry("720x475")
    root.update()
    old = chart.static_redraws
    chart.canvas.yview_moveto(0.2)
    scroll = chart.canvas.yview()[0]
    view.root.update()
    old = chart.static_redraws
    quote = replace(sample.quote, ask=sample.quote.ask + 0.02)
    display(view, replace(sample, quote=quote), settings)
    assert (
        chart.static_redraws == old
        and chart.count.get() == "50"
        and chart.frame.get() == "H1"
    )
    assert len(chart.price_canvas.find_withtag("candle")) == 100
    assert chart.canvas.yview()[0] == pytest.approx(scroll, abs=0.02)
    assert str(quote.ask)[:7] in chart.bands_summary.get()
    assert chart.price_canvas.find_withtag("swing")
    point, _, *_ = chart.layers["geo"]
    index = next(
        i
        for i, bar in enumerate(chart.layers["bars"])
        if bar.opened in chart.layers["swings"]
    )
    chart.inspect(SimpleNamespace(x=point(index)))
    assert "確認" in chart.readout.get()
    assert result.bands and chart.price_canvas.find_withtag("band")


def test_overlay_and_missing_reference_previous_clear(dashboard, market, settings):
    view, sample = dashboard, market(0)
    chart = view.chart
    display(view, sample, settings)
    chart.overlay.set("SELL")
    chart.render()
    assert "SL 出口 Ask参考" in chart.bands_summary.get()
    panel = view.realtime.panels["SELL"]
    panel.selectors["SL"].set("")
    panel.choose("SL")
    assert "SL 出口" not in chart.bands_summary.get()
    partial = replace(
        sample, at=sample.at + timedelta(minutes=20), bars={**sample.bars, "M15": ()}
    )
    display(view, partial, settings)
    assert "参考時点" in chart.heading.get()
    chart.frame.set("M15")
    chart.render()
    assert "確定足不足" in chart.heading.get() and not chart.price_canvas.find_withtag(
        "candle"
    )
    chart.frame.set("M5")
    chart.render()
    view.render_update(
        MarketUpdate(sample.source, sample.symbol, partial.at, error="fixture")
    )
    assert "前回結果" in chart.heading.get() and chart.price_canvas.find_withtag(
        "candle"
    )
    view.symbol.set("JP225")
    view.switch(None)
    assert chart.result is None and not chart.price_canvas.find_withtag("candle")
    view.activate_connection(object())
    assert chart.result is None and chart.frame.get() == "M5"
