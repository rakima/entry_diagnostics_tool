from dataclasses import replace
from datetime import timedelta
from decimal import Decimal

import pytest

from entry_diagnostics_tool.gui import Dashboard
from entry_diagnostics_tool.market_diagnosis import MarketSettings, diagnose_market
from entry_diagnostics_tool.market_service import MarketUpdate
from entry_diagnostics_tool.reference_levels import payoff
from entry_diagnostics_tool.simulator import import_mode, simulate


def inputs(entry="100", stop="99", target="102", cost="0"):
    return {"entry": entry, "stop": stop, "target": target, "cost": cost}


@pytest.mark.parametrize(
    ("side", "stop", "target"), [("BUY", "99", "102"), ("SELL", "101", "98")]
)
def test_pure_payoff_and_atr(side, stop, target):
    result = simulate(
        side, inputs(stop=stop, target=target, cost="0.25"), tick=0.1, atr=0.5
    )
    assert result.payoff == payoff(side, 100, float(stop), float(target), 0.25)
    assert result.atr_distances == (2, 4, Decimal("2.5"), Decimal("3.5"))
    assert result.cost == Decimal("0.25") and not result.off_tick


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("entry", "", "empty"),
        ("entry", "abc", "invalid_number"),
        ("entry", "NaN", "invalid_number"),
        ("target", "Infinity", "invalid_number"),
        ("entry", "1e999", "out_of_range"),
        ("stop", "1e-400", "out_of_range"),
        ("target", "1.9e308", "out_of_range"),
        ("cost", "-0.001", "negative_cost"),
        ("entry", "0", "nonpositive_price"),
    ],
)
def test_bad_input(field, value, reason):
    result = simulate("BUY", {**inputs(), field: value})
    assert result.errors == ((field, reason),)
    assert result.payoff is None


@pytest.mark.parametrize(
    ("side", "stop", "target"),
    [
        ("BUY", "100", "102"),
        ("BUY", "101", "102"),
        ("BUY", "99", "100"),
        ("SELL", "100", "98"),
        ("SELL", "99", "98"),
        ("SELL", "101", "102"),
    ],
)
def test_equal_or_reversed_prices(side, stop, target):
    result = simulate(side, inputs(stop=stop, target=target))
    assert result.payoff.reason == "invalid_price_order"
    assert result.payoff.rr is None


def test_subtick_distance_is_not_rounded():
    result = simulate(
        "BUY",
        inputs(entry="100.000000000000000001", target="101", stop="100"),
        tick=0.1,
    )
    assert result.off_tick == ("entry",)
    assert result.payoff.loss == 1e-18 and result.payoff.rr > 0
    assert result.atr_distances is None
    no_tick = simulate("BUY", inputs())
    assert not no_tick.tick_known and no_tick.payoff.rr == 2


@pytest.mark.parametrize("cost", ["2", "2.25"])
def test_nonpositive_reward(cost):
    result = simulate("BUY", inputs(cost=cost), atr=1)
    assert result.payoff.reward <= 0
    assert result.payoff.reason == "nonpositive_reward"
    assert result.payoff.rr is None and result.payoff.break_even is None
    assert result.atr_distances[-1] == Decimal(2) - Decimal(cost)


def test_large_calculation_returns_reason_instead_of_infinity():
    result = simulate(
        "BUY", inputs(entry="1e308", stop="1", target="1.7e308", cost="1e308")
    )
    assert result.payoff.reason == "nonfinite_payoff" and result.payoff.loss is None


def test_live_mode_at_click_checks_staleness_and_source(market, settings):
    sample = replace(market(), source="mt5")
    result = diagnose_market(
        sample, MarketSettings.from_settings(settings, sample.symbol)
    )
    assert import_mode(result, sample.quote.time) == "live"
    assert import_mode(result, sample.quote.time + timedelta(minutes=1)) == "historical"
    assert (
        import_mode(replace(result, reference=True), sample.quote.time) == "historical"
    )
    assert import_mode(replace(result, source="csv"), sample.quote.time) == "historical"


@pytest.fixture
def dashboard(tk_root, monkeypatch):
    view = Dashboard(tk_root, object())
    monkeypatch.setattr(view, "refresh", lambda _manual: None)
    tk_root.update()
    yield view
    view.executor.shutdown(wait=True)


def display(view, sample, settings):
    result = diagnose_market(
        sample, MarketSettings.from_settings(settings, sample.symbol)
    )
    view.render_update(MarketUpdate(sample.source, sample.symbol, sample.at, result))
    return result


@pytest.mark.parametrize("side", ("BUY", "SELL"))
def test_live_price_import_and_automatic_refresh(dashboard, market, settings, side):
    sample = replace(market(), source="mt5")
    view = dashboard
    sim = view.simulator
    sim.clock = lambda: sample.at
    sim.side.set(side)
    result = display(view, sample, settings)
    sim.import_live()
    expected = result.quote.ask if side == "BUY" else result.quote.bid
    assert sim.values["entry"].get() == str(expected)
    source = sim.provenance
    sim.values["stop"].set("123")
    updated = replace(sample, quote=replace(sample.quote, ask=sample.quote.ask + 0.05))
    display(view, updated, settings)
    assert (
        sim.values["entry"].get() == str(expected) and sim.values["stop"].get() == "123"
    )
    assert sim.provenance is source
    assert "ATR確定時刻" in sim.origin.get()


def test_reference_copies_current_selection_and_blocks_previous(
    dashboard, market, settings
):
    sample = market(0)
    result = display(dashboard, sample, settings)
    sim = dashboard.simulator
    panel = next(
        panel
        for panel in dashboard.realtime.panels.values()
        if panel.direction.pairs and panel.direction.side == "SELL"
    )
    sim.side.set("SELL")
    panel.selectors["TP"].set("")
    sim.import_reference()
    assert "TPを市場診断で選択" in sim.notice.get() and not sim.values["entry"].get()
    panel.selectors["TP"].current(0)
    panel.choose("TP")
    sim.import_reference()
    selected = panel.selected_levels()
    assert sim.values["entry"].get() == str(result.quote.bid)
    assert sim.values["stop"].get() == str(selected["SL"].exit_price)
    assert sim.values["target"].get() == str(selected["TP"].exit_price)
    assert sim.values["cost"].get() == str(result.costs.extra_cost)
    expected = next(
        pair.payoff
        for pair in panel.direction.pairs
        if (pair.stop_id, pair.target_id) == (selected["SL"].id, selected["TP"].id)
    )
    assert sim.metrics.metrics["RR"].get() == f"{expected.rr:.8g}"
    assert "CSV" in sim.origin.get() and "表示時点の仮想条件" in sim.origin.get()
    original = sim.values["target"].get()
    if len(panel.options["TP"]) > 1:
        panel.selectors["TP"].current(1)
        panel.choose("TP")
        assert sim.values["target"].get() == original
    dashboard.render_update(
        MarketUpdate(sample.source, sample.symbol, sample.at, error="取得失敗")
    )
    assert dashboard.displayed is result and sim.latest is None
    sim.import_reference()
    assert "前回表示" in sim.notice.get() and sim.values["target"].get() == original


def test_symbol_connection_and_side_changes_preserve_inputs(
    dashboard, market, settings
):
    sample = market(0)
    display(dashboard, sample, settings)
    sim = dashboard.simulator
    sim.import_historical()
    sim.values["stop"].set("900")
    sim.values["target"].set("1100")
    sim.side.set("SELL")
    assert "再入力" in sim.validation.get() and sim.values["stop"].get() == "900"
    dashboard.symbol.set("JP225")
    dashboard.switch(None)
    assert "異なります" in sim.mismatch.get()
    assert (
        sim.provenance.scope.symbol == "USTEC" and sim.values["target"].get() == "1100"
    )
    other = replace(sample, symbol="JP225", broker_symbol="JP225")
    display(dashboard, other, settings)
    sim.import_historical()
    assert "他の銘柄・接続" in sim.notice.get()
    dashboard.symbol.set("USTEC")
    dashboard.activate_connection(object())
    display(dashboard, sample, settings)
    sim.import_historical()
    assert "他の銘柄・接続" in sim.notice.get()
    assert sim.provenance.scope.connection != dashboard.connection_generation
    sim.clear_input()
    assert (
        sim.values["stop"].get() == ""
        and sim.provenance is None
        and not sim.mismatch.get()
    )


def test_reference_and_wide_spread_import_policy(dashboard, market, settings):
    sample = replace(market(), source="mt5")
    sim = dashboard.simulator
    sim.clock = lambda: sample.at + timedelta(minutes=5)
    stale = replace(sample, at=sim.clock())
    display(dashboard, stale, settings)
    sim.import_live()
    assert not sim.values["entry"].get()
    sim.import_historical()
    assert sim.values["entry"].get() == str(sample.quote.ask)
    assert sim.provenance.reference and "参考時点 あり" in sim.origin.get()
    wide = replace(sample, quote=replace(sample.quote, ask=sample.quote.ask + 50))
    display(dashboard, wide, settings)
    sim.import_reference()
    assert "許容範囲を超過" in sim.notice.get()
    assert not sim.values["stop"].get()


@pytest.mark.parametrize("scale", (1.33, 2.0))
def test_simulator_resizes_and_scrolls(dashboard, tk_root, scale):
    tk_root.tk.call("tk", "scaling", scale)
    tk_root.geometry("720x475")
    dashboard.tabs.select(dashboard.simulator)
    tk_root.update()
    sim = dashboard.simulator
    sim.values["entry"].set("100")
    sim.values["stop"].set("99")
    sim.values["target"].set("102")
    tk_root.update()
    assert sim.metrics.metrics["RR"].get() == "2"
    sim.canvas.yview_moveto(1)
    assert sim.canvas.yview()[1] == 1


def test_field_provenance_survives_entry_only_copy_and_manual_edit(
    dashboard, market, settings
):
    sample = market(0)
    result = display(dashboard, sample, settings)
    sim = dashboard.simulator
    assert result.directions[1].pairs
    sim.side.set("SELL")
    sim.import_reference()
    original_sl = sim.field_origins["stop"]
    assert sim.field_origins["entry"][1].quote_time == sample.quote.time
    next_sample = replace(
        sample,
        quote=replace(sample.quote, time=sample.quote.time + timedelta(seconds=1)),
        at=sample.at + timedelta(seconds=1),
    )
    display(dashboard, next_sample, settings)
    sim.import_historical()
    assert sim.field_origins["entry"][1].quote_time == next_sample.quote.time
    assert sim.field_origins["stop"] == original_sl
    sim.values["stop"].set("1030")
    assert "stop" not in sim.field_origins and "SL  手動入力" in sim.field_source.get()
    assert sim.field_origins["target"][1].quote_time == sample.quote.time
    assert sim.provenance.quote_time == next_sample.quote.time
