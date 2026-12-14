from dataclasses import replace
from types import SimpleNamespace

import pytest

from entry_diagnostics_tool.gui import Dashboard
from entry_diagnostics_tool.market_diagnosis import MarketSettings, diagnose_market
from entry_diagnostics_tool.market_service import MarketUpdate
from entry_diagnostics_tool.price_position_map import PriceMark, price_bounds, price_y
from entry_diagnostics_tool.reference_comparison import comparison_rows
from entry_diagnostics_tool.reference_heatmap import cell_style, page_offset


def test_price_axis_and_remote_candidate():
    marks = (
        PriceMark("Bid", 100, "quote"),
        PriceMark("Ask", 101, "quote"),
        *(PriceMark(f"SL{i}", 100 - i, "SL", str(i)) for i in range(1, 9)),
        PriceMark("TP1", 150, "TP", "t"),
    )
    near = price_bounds(marks, 100, True)
    full = price_bounds(marks, 100, False)
    assert near[0] < 100 < near[1] < 150 < full[1]
    assert price_y(102, 100, 110, 10, 110) - price_y(
        104, 100, 110, 10, 110
    ) == pytest.approx(20)
    assert price_y(110, 100, 110, 10, 110) == 10


def test_scale_is_fixed_and_page_offsets_clamp():
    assert cell_style(4, "rr")[0] == cell_style(12, "rr")[0]
    assert not cell_style(4, "rr")[2] and cell_style(12, "rr")[2]
    assert cell_style(0, "break_even")[0] == cell_style(4, "rr")[0]
    assert page_offset(3, 5, 70, ("scroll", "1", "pages")) == 8
    assert page_offset(0, 5, 70, ("moveto", "1")) == 65
    assert page_offset(100, 5, 2, ()) == 0


@pytest.fixture
def dashboard(tk_root):
    view = Dashboard(tk_root, SimpleNamespace(update=lambda *_args, **_kwargs: None))
    view.refresh = lambda _manual: None
    tk_root.update()
    yield view
    view.executor.shutdown(wait=True)


def show(view, sample, settings):
    config = MarketSettings.from_settings(settings, sample.symbol)
    result = diagnose_market(sample, config)
    view.render_update(MarketUpdate(sample.source, sample.symbol, sample.at, result))
    return result


def test_price_map_click_switch_and_previous(dashboard, market, settings):
    sample = market(0)
    show(dashboard, sample, settings)
    map_view = dashboard.realtime.price_map
    assert "入口 Ask・SL/TP出口 Bid" in map_view.caption.get()
    map_view.side.set("SELL")
    map_view.range.set("全候補")
    map_view.render()
    assert "入口 Bid・SL/TP出口 参考Ask" in map_view.caption.get()
    panel = dashboard.realtime.panels["SELL"]
    level = panel.options["SL"][-1]
    map_view.choose("SL", level.id)
    assert panel.selected_levels()["SL"].id == level.id
    show(
        dashboard,
        replace(sample, quote=replace(sample.quote, ask=sample.quote.ask + 0.01)),
        settings,
    )
    assert map_view.side.get() == "SELL" and map_view.range.get() == "全候補"
    assert panel.selected_levels()["SL"].id == level.id
    dashboard.render_update(
        MarketUpdate(sample.source, sample.symbol, sample.at, error="fixture")
    )
    assert "現在値ではありません" in map_view.caption.get()
    old = panel.selected_levels()["SL"].id
    map_view.choose("SL", panel.options["SL"][0].id)
    assert panel.selected_levels()["SL"].id == old
    wide = replace(sample, quote=replace(sample.quote, ask=sample.quote.ask + 100))
    show(dashboard, wide, settings)
    assert not panel.selected_levels() and map_view.summary.metrics["RR"].get() == "―"


def test_heatmap_matrix_selection_filter_and_import(dashboard, market, settings):
    sample = market(0)
    result = show(dashboard, sample, settings)
    compare = dashboard.comparison
    dashboard.tabs.select(compare)
    dashboard.root.update()
    heat = compare.heatmap
    assert (
        compare.presentation.get() == "ヒートマップ" and heat.values.get() == "色のみ"
    )
    compare.side.set("SELL")
    compare.render()
    rows, _ = comparison_rows(result.directions[1], result.frames[0].atr)
    assert {row.identity for row in heat.rows.values()} == {
        row.identity for row in rows
    }
    assert heat.stops[0] == "SL1" and heat.targets[0] == "TP1"
    pos = next(iter(heat.rows))
    row = heat.rows[pos]
    heat.choose(*pos)
    assert heat.selected == row.identity
    assert heat.metrics.metrics["RR"].get() == f"{row.value('rr'):.6g}"
    heat.metric.set("理論損益分岐勝率")
    heat.values.set("色＋数値")
    heat.draw()
    assert any(
        "%" in heat.canvas.itemcget(item, "text")
        for item in heat.canvas.find_all()
        if heat.canvas.type(item) == "text"
    )
    compare.purpose.set("条件内のRR最大")
    compare.controls_changed(compare.purpose)
    extreme = max(item.value("rr") for item in rows)
    assert heat.winners == {
        item.identity for item in rows if item.value("rr") == extreme
    }
    assert compare.selected_row.identity == row.identity
    compare.import_selected()
    assert dashboard.tabs.select() == str(dashboard.simulator)
    assert dashboard.simulator.values["stop"].get() == str(row.stop.exit_price)
    dashboard.tabs.select(compare)
    dashboard.root.update()
    original = heat.stops, heat.targets
    compare.filters["rr"].set("999")
    compare.apply_filters()
    assert (heat.stops, heat.targets) == original
    assert compare.selected_row is None and "解除" in compare.notice.get()
    heat.choose(*pos)
    assert compare.selected_row is None


def test_large_heatmap_draws_visible_window_only(dashboard):
    view = dashboard.comparison
    dashboard.tabs.select(view)
    dashboard.root.geometry("720x475")
    dashboard.root.tk.call("tk", "scaling", 2.0)
    dashboard.root.update()
    heat = view.heatmap
    assert heat.metrics.winfo_ismapped() and heat.metrics.winfo_height() > 1
    assert heat.canvas.winfo_height() > 35
    axis = tuple(f"SL{i}" for i in range(1, 101))
    targets = tuple(f"TP{i}" for i in range(1, 101))
    heat.set_data(axis, targets, (), (), (), None, None)
    assert len(heat.canvas.find_all()) < 500
    heat.scroll(True, ("moveto", "1"))
    heat.scroll(False, ("moveto", "1"))
    assert heat.x > 0 and heat.y > 0
    assert any(
        heat.canvas.itemcget(item, "text") == "SL100"
        for item in heat.canvas.find_all()
        if heat.canvas.type(item) == "text"
    )
