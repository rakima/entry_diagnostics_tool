import tkinter as tk
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from entry_diagnostics_tool.engine import diagnose
from entry_diagnostics_tool.gui import Dashboard
from entry_diagnostics_tool.market_diagnosis import MarketSettings, diagnose_market
from entry_diagnostics_tool.market_history import MarketHistory
from entry_diagnostics_tool.market_service import MarketService, MarketUpdate
from entry_diagnostics_tool.market_view import level_key, number
from entry_diagnostics_tool.model import (
    Component,
    DataError,
    Diagnosis,
    Direction,
    Evidence,
    Quote,
    Target,
)
from entry_diagnostics_tool.realtime_view import (
    AXES,
    attainment,
    level_text,
    meter_extent,
    radar_points,
)

AT = datetime(2026, 12, 10, 12, 30, tzinfo=UTC)
CAPS = (20, 20, 15, 25, 20)


@pytest.fixture
def display_sample():
    evidence = Evidence("fixture", 3, 4, "ATR=1.70", "確定足と支持帯")
    buy_points = (17, 8, 9, 6, 10)
    components = tuple(
        Component(name, points, maximum, (evidence,))
        for name, points, maximum in zip(AXES, buy_points, CAPS, strict=True)
    )
    target = Target(104, 2, 1 / 3, (103,), 0.5)
    buy = Direction(
        "BUY",
        "warning",
        50,
        "境界領域",
        components,
        102,
        101,
        (target,),
        ("BUYの注意事項",),
    )
    sell = Direction(
        "SELL",
        "ok",
        100,
        "強い条件一致",
        tuple(replace(item, points=item.maximum) for item in components),
        101,
        103,
        (),
        (),
    )
    return Diagnosis(
        "USTEC",
        "US100",
        "fixture",
        AT,
        "warning",
        Quote(AT, 101, 102),
        {"M5": AT, "M15": AT, "H1": AT - timedelta(minutes=30)},
        buy,
        sell,
        ("足間隔の空き",),
        "fixture",
    )


@pytest.fixture(scope="module")
def tk_app():
    try:
        root = tk.Tk()
    except tk.TclError as error:
        pytest.skip(f"Tkディスプレイを利用できません: {error}")
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def tk_root(tk_app):
    scale = tk_app.tk.call("tk", "scaling")
    root = tk.Toplevel(tk_app)
    yield root
    for identifier in root.tk.splitlist(root.tk.call("after", "info")):
        root.after_cancel(identifier)
    root.destroy()
    tk_app.tk.call("tk", "scaling", scale)


def test_meter_and_radar_normalization(display_sample):
    assert [meter_extent(score) for score in (None, 0, 50, 100)] == [0, 0, -90, -180]
    points = [attainment(component) for component in display_sample.buy.components]
    assert points == [85, 40, 60, 24, 50]
    assert attainment(Component("x", 0, 0, ())) is None
    vertices = radar_points((85, None, 60, 24, 50), 100, 100, 50)
    assert vertices[0] == pytest.approx((100, 57.5))
    assert vertices[1] is None
    assert "TP ―" in level_text(display_sample.sell)
    assert "RR ―" in level_text(display_sample.sell)
    assert "RR 0" not in level_text(display_sample.sell)


def test_engine_baseline_scores_and_trade_levels(market, settings):
    results = [diagnose(market(sign), settings) for sign in (1, -1, 0)]
    assert [(item.buy.score, item.sell.score) for item in results] == [
        (55, 11),
        (11, 55),
        (15, 53),
    ]
    sell = results[-1].sell
    assert sell.stop == pytest.approx(1006.62)
    assert sell.targets[0].price == pytest.approx(994.89)
    assert sell.targets[0].rr == pytest.approx(2.2782294683250015)


def test_market_view_and_candidate_correspondence(
    tk_root, market, settings, monkeypatch
):
    service = SimpleNamespace(update=lambda *_args, **_kwargs: None)
    view = Dashboard(tk_root, service)
    monkeypatch.setattr(view, "refresh", lambda _manual: None)
    tk_root.update()
    assert [view.tabs.tab(index, "text") for index in range(3)] == [
        "市場診断",
        "診断詳細",
        "設定",
    ]
    from entry_diagnostics_tool import engine

    monkeypatch.setattr(
        engine, "diagnose", lambda *_: pytest.fail("legacy scoring invoked")
    )
    sample = market(0)
    result = diagnose_market(
        sample, MarketSettings.from_settings(settings, sample.symbol)
    )
    view.render_update(
        MarketUpdate(sample.source, sample.symbol, sample.at, result, history_id=7)
    )
    tk_root.update()
    assert "直近保存 #7" in view.summary.get()
    assert "Bid" in view.realtime.prices.get()
    assert "計算規則 1" in view.detail.get("1.0", "end")
    assert not hasattr(view.realtime, "meters")
    panel = next(
        panel for panel in view.realtime.panels.values() if panel.direction.pairs
    )
    stop = panel.selectors["SL"]
    target = panel.selectors["TP"]
    stop.current(len(panel.options["SL"]) - 1)
    panel.choose("SL")
    target.current(len(panel.options["TP"]) - 1)
    panel.choose("TP")
    stop_id = panel.options["SL"][stop.current()].id
    target_id = panel.options["TP"][target.current()].id
    expected = next(
        pair.payoff
        for pair in panel.direction.pairs
        if (pair.stop_id, pair.target_id) == (stop_id, target_id)
    )
    assert f"RR {number(expected.rr)}" in panel.output.get()

    key = panel.keys["SL"]
    updated = replace(
        panel.direction,
        stops=tuple(
            replace(level, id=f"new-{level.id}") for level in panel.direction.stops
        ),
    )
    panel.show(updated, result.bands, result.costs.extra_cost)
    assert panel.keys["SL"] == key and stop.get().startswith("new-")
    changed = replace(
        updated,
        stops=tuple(
            level for level in updated.stops if level_key(level, result.bands) != key
        ),
    )
    panel.show(changed, result.bands, result.costs.extra_cost)
    assert stop.get() == "" and "選択し直してください" in panel.notice.get()
    assert "RR ―" in panel.output.get()
    view.executor.shutdown(wait=True)


@pytest.mark.parametrize("scale", [1.33, 1.75, 2.0])
def test_window_resizes_and_displays_fetch_failure(
    tk_root, market, settings, monkeypatch, scale
):
    tk_root.tk.call("tk", "scaling", scale)
    service = SimpleNamespace(update=lambda *_args, **_kwargs: None)
    view = Dashboard(tk_root, service)
    monkeypatch.setattr(view, "refresh", lambda _manual: None)
    sample = market()
    result = diagnose_market(
        sample, MarketSettings.from_settings(settings, sample.symbol)
    )
    update = MarketUpdate(sample.source, sample.symbol, sample.at, result)
    view.render_update(update)
    for size in ("1110x820", "720x475"):
        tk_root.geometry(size)
        tk_root.update()
        canvas = view.realtime.canvas
        canvas.yview_moveto(0.25)
        start = canvas.yview()[0]
        view.render_update(update)
        tk_root.update()
        assert canvas.yview()[0] == pytest.approx(start, abs=0.015)
        canvas.yview_moveto(1)
        assert canvas.yview()[1] == 1
    failure = MarketUpdate(
        sample.source,
        sample.symbol,
        sample.at + timedelta(seconds=5),
        error="MT5接続に失敗",
    )
    view.render_update(failure)
    assert view.realtime.result is result
    assert "現在値ではありません" in view.summary.get()
    assert "MT5接続に失敗" in view.update_notice.get()
    view.clear_diagnosis("銘柄の診断を更新中")
    view.render_update(failure)
    assert view.realtime.result is None and "診断不可" in view.summary.get()
    assert "MT5接続に失敗" in view.logs.get("1.0", "end")
    view.executor.shutdown(wait=True)


def test_settings_form_saved_values_and_async_failure(
    tk_root, settings, tmp_path, monkeypatch
):
    import threading

    from entry_diagnostics_tool.connection_preferences import save_preferences

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    terminal = tmp_path / "terminal64.exe"
    terminal.touch()
    history = MarketHistory(tmp_path / "gui.sqlite3")
    clock = "2026-11-01T06:00:00Z,2027-03-14T07:00:00Z,7200"
    values = {
        "terminal": str(terminal),
        "account": "123",
        "server": "fixture",
        "USTEC": "USTEC.fixture",
        "JP225": "JP225.fixture",
    }
    save_preferences(
        tmp_path / "entry_diagnostics_tool" / "connection.json", values, clock
    )
    thread_ids = []

    class BrokenMT5:
        name = "mt5"

        def read(self, _symbol, _config):
            thread_ids.append(threading.get_ident())
            raise DataError("MT5接続に失敗しました")

    service = MarketService(BrokenMT5(), settings, history, clock=lambda: AT)
    view = Dashboard(tk_root, service, settings=settings, history=history)
    try:
        view.configure_connection()
        assert view.tabs.select() == str(view.settings_tab)
        assert view.connection_form.values["USTEC"].get() == "USTEC.fixture"
        assert view.connection_form.clock.get("1.0", "end-1c") == clock
        tk_root.update()
        if view.pending is not None:
            view.pending.result(timeout=5)
            tk_root.after(100, tk_root.quit)
            tk_root.mainloop()
        assert thread_ids and thread_ids[0] != threading.get_ident()
        assert "診断不可" in view.summary.get()
        assert "MT5接続に失敗" in view.logs.get("1.0", "end")
        assert view.tabs.select() == str(view.settings_tab)
    finally:
        view.executor.shutdown(wait=True)
