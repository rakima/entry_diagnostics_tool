from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

from entry_diagnostics_tool.engine import diagnose, unavailable
from entry_diagnostics_tool.gui import Dashboard
from entry_diagnostics_tool.service import Update


class Display:
    def __init__(self):
        self.value = ""

    def set(self, value):
        self.value = value


def dashboard():
    view = Dashboard.__new__(Dashboard)
    view.has_diagnosis = False
    view.active_warnings = set()
    view.summary = Display()
    view.update_notice = Display()
    view.views = [Display(), Display()]
    view.set_text = lambda panel, value: panel.set(value)
    view.logs = []
    view.append_log = view.logs.append
    view.realtime = SimpleNamespace(
        show=lambda *_: None,
        show_warnings=lambda *_: None,
        canvas=SimpleNamespace(yview_moveto=lambda *_: None),
    )
    return view


def test_refresh_error_keeps_previous_details_until_recovery(market, settings):
    source = market()
    result = diagnose(source, settings)
    view = dashboard()
    view.render_update(Update(result, 1, None))
    panels = tuple(panel.value for panel in view.views)
    previous = view.summary.value
    failed_at = source.at + timedelta(seconds=30)
    failure = unavailable(
        source.symbol, source.broker_symbol, source.source, failed_at, "気配値が古い"
    )
    view.render_update(Update(failure, 2, None))
    assert view.summary.value == previous
    assert tuple(panel.value for panel in view.views) == panels
    assert "最新の診断不可" in view.update_notice.value
    assert "気配値が古い" in view.logs[-1]
    assert "前回の診断" in view.update_notice.value
    count = len(view.logs)
    view.render_update(Update(failure, 2, None))
    assert len(view.logs) == count

    view.render_update(Update(replace(result, at=failed_at), 3, None))
    assert view.update_notice.value == ""
    assert "履歴 #3" in view.summary.value


def test_clearing_diagnosis_prevents_displaying_other_symbol_details(market, settings):
    source = market()
    view = dashboard()
    view.render_update(Update(diagnose(source, settings), 1, None))
    view.clear_diagnosis("銘柄の診断を更新中")
    failure = unavailable("JP225", "JP225", source.source, source.at, "気配値なし")
    view.render_update(Update(failure, 2, None))
    assert view.update_notice.value == ""
    assert "JP225" in view.summary.value
    assert all("トレンド" not in panel.value for panel in view.views)
    assert "気配値なし" in view.logs[-1]
