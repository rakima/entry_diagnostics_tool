import tkinter as tk
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from entry_diagnostics_tool.engine import diagnose, unavailable
from entry_diagnostics_tool.gui import Dashboard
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
from entry_diagnostics_tool.service import DiagnosticService, Update
from entry_diagnostics_tool.storage import History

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


def test_realtime_canvas_and_details_stay_synchronized(
    tk_root, display_sample, monkeypatch
):
    errors = []
    monkeypatch.setattr(
        tk_root._root(),
        "report_callback_exception",
        lambda *args: errors.append(args[1]),
    )
    service = SimpleNamespace(update=lambda *_args, **_kwargs: None)
    view = Dashboard(tk_root, service)
    monkeypatch.setattr(view, "refresh", lambda _manual: None)
    tk_root.update()
    max_width, max_height = tk_root.maxsize()
    assert tk_root.winfo_width() == min(1440, max_width)
    assert tk_root.winfo_height() == min(960, max_height)
    assert view.tabs.tab(0, "text") == "リアルタイム診断"
    assert view.tabs.tab(1, "text") == "診断詳細"
    assert view.tabs.tab(2, "text") == "設定"
    assert view.realtime.meters["BUY"].itemcget("score_value", "text") == "―"
    assert "データ未取得" in view.summary.get()
    view.render_update(Update(display_sample, 7, None))
    tk_root.update()
    buy, sell = (view.realtime.meters[side] for side in ("BUY", "SELL"))
    assert buy.itemcget("score_value", "text") == "50 / 100"
    assert float(buy.itemcget("score_arc", "extent")) == -90
    assert sell.itemcget("score_value", "text") == "100 / 100"
    assert abs(float(sell.itemcget("score_arc", "extent"))) == 180
    assert view.realtime.cells["BUY", 0].get() == "17/20"
    assert "RR 2.00" in view.realtime.levels["BUY"].get()
    assert "TP ―" in view.realtime.levels["SELL"].get()
    assert "足間隔の空き" in view.realtime.warnings.get()
    assert "履歴 #7" in view.summary.get()
    details = view.views[0].get("1.0", "end")
    for text in (
        "50 / 100",
        "ATR=1.70",
        "RR 2.00",
        "途中の支持抵抗帯",
        "BUYの注意事項",
    ):
        assert text in details
    radar = view.realtime.radar
    for mode, sides in (
        ("BUYのみ", {"BUY"}),
        ("SELLのみ", {"SELL"}),
        ("重ね合わせ", {"BUY", "SELL"}),
    ):
        view.realtime.mode.set(mode)
        view.realtime.update_radar()
        assert set(radar.series) == sides
        assert {side for side in ("BUY", "SELL") if radar.find_withtag(side)} == sides
    zero_buy = replace(display_sample.buy, score=0, grade="根拠が弱い")
    view.render_update(Update(replace(display_sample, buy=zero_buy), 8, None))
    assert buy.itemcget("score_value", "text") == "0 / 100"
    assert not buy.find_withtag("score_arc")
    assert sell.itemcget("score_value", "text") == "100 / 100"
    assert not errors
    view.executor.shutdown(wait=True)


@pytest.mark.parametrize("scale", [1.33, 1.75, 2.0])
def test_window_resizes_and_displays_fetch_failure(
    tk_root, display_sample, monkeypatch, scale
):
    errors = []
    monkeypatch.setattr(
        tk_root._root(),
        "report_callback_exception",
        lambda *args: errors.append(args[1]),
    )
    tk_root.tk.call("tk", "scaling", scale)
    service = SimpleNamespace(update=lambda *_args, **_kwargs: None)
    view = Dashboard(tk_root, service)
    monkeypatch.setattr(view, "refresh", lambda _manual: None)
    view.render_update(Update(display_sample, 7, None))
    for size in ("1110x820", "720x475"):
        tk_root.geometry(size)
        tk_root.update()
        radar = view.realtime.radar
        assert len(radar.find_withtag("axis_label")) == 5
        for label in radar.find_withtag("axis_label"):
            left, top, right, bottom = radar.bbox(label)
            assert 0 <= left < right <= radar.winfo_width()
            assert 0 <= top < bottom <= radar.winfo_height()
        view.realtime.canvas.yview_moveto(1)
        assert view.realtime.canvas.yview()[1] == 1
        view.realtime.canvas.yview_moveto(0)
    failure = unavailable(
        "USTEC", "US100", "mt5", AT + timedelta(seconds=5), "MT5接続に失敗"
    )
    view.render_update(Update(failure, 8, None))
    assert view.realtime.result is display_sample
    assert "前回の診断" in view.update_notice.get()
    assert "MT5接続に失敗" in view.realtime.warnings.get()
    view.clear_diagnosis("銘柄の診断を更新中")
    view.render_update(Update(failure, 8, None))
    assert view.realtime.meters["BUY"].itemcget("score_value", "text") == "―"
    assert "診断不可" in view.summary.get()
    assert "MT5接続に失敗" in view.logs.get("1.0", "end")
    assert not errors
    view.executor.shutdown(wait=True)


def test_settings_form_saved_values_and_async_failure(
    tk_root, settings, tmp_path, monkeypatch
):
    import threading

    from entry_diagnostics_tool.connection_preferences import save_preferences

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    terminal = tmp_path / "terminal64.exe"
    terminal.touch()
    history = History(tmp_path / "gui.sqlite3")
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

    service = DiagnosticService(BrokenMT5(), settings, history, clock=lambda: AT)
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
