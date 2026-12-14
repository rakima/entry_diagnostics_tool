import itertools
from dataclasses import replace
from types import SimpleNamespace

import pytest

from entry_diagnostics_tool.chart_model import place_labels
from entry_diagnostics_tool.gui import Dashboard
from entry_diagnostics_tool.market_diagnosis import MarketSettings, diagnose_market
from entry_diagnostics_tool.market_service import MarketUpdate
from entry_diagnostics_tool.reference_comparison import comparison_rows, filter_sort
from entry_diagnostics_tool.reference_display import numbered_levels


def diagnostic(market, settings):
    sample = market(0)
    return diagnose_market(
        sample, MarketSettings.from_settings(settings, sample.symbol)
    )


def test_number_order_is_side_and_type_local_and_stable(market, settings):
    result = diagnostic(market, settings)
    for direction in result.directions:
        for kind in ("SL", "TP"):
            chosen = numbered_levels(direction, kind)
            assert [label for label, _ in chosen] == [
                f"{kind}{idx}" for idx in range(1, len(chosen) + 1)
            ]
            assert [level.distance for _, level in chosen] == sorted(
                level.distance for _, level in chosen
            )
            assert all(label != level.id for label, level in chosen)
    original = result.directions[0]
    first = numbered_levels(original, "SL")[0][1]
    tie = replace(first, id="AAAA")
    assert numbered_levels(
        replace(original, stops=(first, tie)), "SL"
    ) == numbered_levels(replace(original, stops=(tie, first)), "SL")


def test_layout_packs_equal_prices_and_prioritizes_overflow():
    labels = [(11, 1), (11, 0), (11, 2), (98, 0), (99, 1), (99, 4)]
    packed = place_labels(labels, 10, 90, 20)
    assert {index for index, _, _ in packed} == {0, 1, 2, 3, 4}
    assert all(y == labels[index][0] for index, y, _ in packed)
    actual = [position for _, _, position in packed]
    assert actual[0] >= 10 and actual[-1] <= 90
    assert all(b - a >= 20 for a, b in itertools.pairwise(actual))


def test_filters_sort_and_reject(market, settings):
    result = diagnostic(market, settings)
    for direction in result.directions:
        rows, rejected = comparison_rows(direction, result.frames[0].atr)
        assert len(rows) + rejected == len(direction.pairs)
        assert rows
        for row in rows:
            p = row.pair.payoff
            assert p.break_even == pytest.approx(1 / (1 + p.rr))
        highest = max(rows, key=lambda row: row.value("rr"))
        assert filter_sort(rows, (("rr", False, highest.value("rr")),), "rr", True)[
            0
        ].value("rr") == highest.value("rr")
        assert not filter_sort(
            rows, (("rr", False, highest.value("rr") + 1),), None, False
        )
        assert all(
            row.value("loss") <= highest.value("loss")
            for row in filter_sort(
                rows,
                (
                    ("loss", True, highest.value("loss")),
                    ("rr", False, highest.value("rr")),
                ),
                "loss",
                False,
            )
        )
        assert filter_sort(rows, (), "loss", False)[0].value("loss") == min(
            row.value("loss") for row in rows
        )
        invalid = replace(
            highest.pair,
            payoff=replace(highest.pair.payoff, reason="nonpositive_reward"),
        )
        assert comparison_rows(replace(direction, pairs=(invalid,)), None) == ((), 1)


def test_comparison_import_preserves_then_clears_selection(tk_root, market, settings):
    view = Dashboard(tk_root, SimpleNamespace(update=lambda *_args, **_kwargs: None))
    tk_root.update()
    try:
        result = diagnostic(market, settings)
        update = MarketUpdate(result.source, result.symbol, result.evaluated_at, result)
        view.render_update(update)
        comparison = view.comparison
        comparison.presentation.set("詳細テーブル")
        comparison.change_presentation()
        view.tabs.select(comparison)
        tk_root.update()
        comparison.render()
        first = comparison.tree.get_children()[0]
        row = comparison.visible[first]
        comparison.tree.selection_set(first)
        comparison.select(None)
        selection = comparison.selection_key
        view.render_update(update)
        assert comparison.selection_key == selection
        comparison.import_selected()
        assert view.tabs.select() == str(view.simulator)
        assert view.simulator.values["stop"].get() == str(row.stop.exit_price)
        assert view.simulator.metrics.metrics["RR"].get() == f"{row.pair.payoff.rr:.8g}"
        view.tabs.select(comparison)
        tk_root.update()
        comparison.filters["rr"].set("999999")
        comparison.apply_filters()
        assert not comparison.tree.selection() and "解除" in comparison.notice.get()
        assert "一致する候補なし" in comparison.status.get()
        view.render_update(
            MarketUpdate(
                result.source, result.symbol, result.evaluated_at, error="fixture"
            )
        )
        assert comparison.result is None and view.displayed is result
        assert view.simulator.values["stop"].get() == str(row.stop.exit_price)
    finally:
        view.executor.shutdown(wait=True)


def test_chart_guides_keep_price_y_and_label_bounds(tk_root, market, settings):
    view = Dashboard(tk_root, SimpleNamespace(update=lambda *_args, **_kwargs: None))
    try:
        sample = market(0)
        settings = MarketSettings.from_settings(settings, sample.symbol)
        frames = {}
        result = diagnose_market(sample, settings, chart_frames=frames)
        view.render_update(
            MarketUpdate(sample.source, sample.symbol, sample.at, result, charts=frames)
        )
        view.tabs.select(view.chart)
        tk_root.geometry("720x475")
        tk_root.update()
        chart = view.chart
        chart.overlay.set("SELL")
        chart.render()
        canvas = chart.price_canvas
        prices = canvas.find_withtag("price_line")
        guides = canvas.find_withtag("label_guide")
        labels = canvas.find_withtag("price_label")
        assert prices and guides and len(guides) == len(labels)
        assert all(
            any(canvas.coords(line)[1] == canvas.coords(item)[1] for line in prices)
            for item in guides
        )
        bounds = sorted(
            (canvas.bbox(label) for label in labels), key=lambda box: box[1]
        )
        assert all(
            first[3] <= second[1] for first, second in itertools.pairwise(bounds)
        )
        outside = replace(result, quote=replace(result.quote, ask=999999))
        chart.show(outside, frames)
        assert "表示範囲外" in chart.bands_summary.get()
        assert not any(
            "999999" in canvas.itemcget(label, "text")
            for label in canvas.find_withtag("price_label")
        )
    finally:
        view.executor.shutdown(wait=True)
