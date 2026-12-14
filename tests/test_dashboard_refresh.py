from concurrent.futures import Future
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

from entry_diagnostics_tool.gui import Dashboard
from entry_diagnostics_tool.market_diagnosis import MarketSettings, diagnose_market
from entry_diagnostics_tool.market_service import MarketUpdate


class Display:
    def __init__(self):
        self.value = ""

    def set(self, value):
        self.value = value


class MarketDisplay:
    def show(self, result, **_options):
        self.result = result

    def mark_previous(self):
        pass

    @property
    def canvas(self):
        return self

    def yview_moveto(self, position):
        pass


def dashboard():
    view = Dashboard.__new__(Dashboard)
    view.displayed = None
    view.connection_generation = 1
    view.symbol = Display()
    view.symbol.get = lambda: view.symbol.value

    class Simulator:
        def set_market(self, scope, result):
            self.scope, self.result = scope, result

    view.simulator = Simulator()
    view.comparison = SimpleNamespace(show=lambda *_: None)
    view.active_warnings = set()
    view.summary = Display()
    view.update_notice = Display()
    view.detail = Display()
    view.set_text = lambda panel, value: panel.set(value)
    view.logs = []
    view.append_log = view.logs.append
    view.realtime = MarketDisplay()

    class Chart:
        def __init__(self):
            self.frames = {}

        def show(self, result, frames, *, previous=False):
            self.result, self.frames, self.previous = result, frames, previous

    view.chart = Chart()
    return view


def test_refresh_error_keeps_previous_details_until_recovery(market, settings):
    source = market()
    result = diagnose_market(
        source, MarketSettings.from_settings(settings, source.symbol)
    )
    view = dashboard()
    view.render_update(
        MarketUpdate(source.source, source.symbol, source.at, result, history_id=1)
    )
    details = view.detail.value
    failed_at = source.at + timedelta(seconds=30)
    failure = MarketUpdate(source.source, source.symbol, failed_at, error="気配値なし")
    view.render_update(failure)
    assert "現在値ではありません" in view.summary.value
    assert view.detail.value == details
    assert "最新の取得・診断失敗" in view.update_notice.value
    assert "気配値なし" in view.logs[-1]
    count = len(view.logs)
    view.render_update(failure)
    assert len(view.logs) == count

    view.render_update(
        MarketUpdate(source.source, source.symbol, failed_at, result, history_id=3)
    )
    assert view.update_notice.value == ""
    assert "直近保存 #3" in view.summary.value


def test_clearing_diagnosis_prevents_displaying_other_symbol_details(market, settings):
    source = market()
    view = dashboard()
    view.render_update(
        MarketUpdate(
            source.source,
            source.symbol,
            source.at,
            diagnose_market(
                source, MarketSettings.from_settings(settings, source.symbol)
            ),
        )
    )
    view.clear_diagnosis("銘柄の診断を更新中")
    view.render_update(
        MarketUpdate(source.source, "JP225", source.at, error="気配値なし")
    )
    assert "JP225" in view.summary.value
    assert view.detail.value == ""
    assert "気配値なし" in view.logs[-1]


def test_old_connection_generation_is_discarded():
    view = dashboard()

    class Button:
        def state(self, flags):
            pass

    class Tabs:
        def select(self, index):
            pass

    requested = []
    view.tabs = Tabs()
    view.refresh = requested.append
    view.button = Button()
    view.connection_form = None
    view.generation = 1
    view.pending = Future()
    view.pending.set_result("obsolete data")
    view.activate_connection(object())
    assert view.generation == 2
    view.finish(1)
    assert requested == [True, True]
    assert "接続して診断中" in view.summary.value
    assert view.displayed is None


def test_partial_reference_and_storage_warning_leave_result_visible(market, settings):
    sample = market()
    delayed = replace(
        sample, at=sample.at + timedelta(minutes=15), bars={**sample.bars, "M15": ()}
    )
    result = diagnose_market(
        delayed, MarketSettings.from_settings(settings, delayed.symbol)
    )
    view = dashboard()
    view.render_update(
        MarketUpdate(
            delayed.source,
            delayed.symbol,
            delayed.at,
            result,
            storage_warning="DBロック",
        )
    )
    assert "参考時点" in view.summary.value
    assert "M15" in view.detail.value and "確定足不足" in view.detail.value
    assert "DBロック" in view.update_notice.value and view.displayed is result


def test_daily_break_exposes_frame_and_its_close(market, settings):
    from test_daily_break import WINTER, reopened_snapshot

    source = reopened_snapshot(
        market(),
        WINTER + timedelta(minutes=42),
        {
            "M5": WINTER + timedelta(minutes=40),
            "M15": WINTER + timedelta(minutes=30),
            "H1": WINTER - timedelta(hours=1),
        },
    )
    result = diagnose_market(
        source, MarketSettings.from_settings(settings, source.symbol)
    )
    view = dashboard()
    view.render_update(MarketUpdate(source.source, source.symbol, source.at, result))
    assert "H1  12/11 07:00:00 JST" in view.detail.value
    assert "日次休場前の確定足を使用" in view.detail.value
