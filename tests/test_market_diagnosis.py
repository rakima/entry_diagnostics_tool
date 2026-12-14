from dataclasses import asdict, replace
from datetime import timedelta

import pytest
from test_integration import Gateway, fake_source

from entry_diagnostics_tool import engine, scoring
from entry_diagnostics_tool.indicators import calculate
from entry_diagnostics_tool.market_diagnosis import (
    MarketSettings,
    arrangement,
    diagnose_market,
)
from entry_diagnostics_tool.model import FRAMES, DataError
from entry_diagnostics_tool.reference_levels import payoff, reference_level
from entry_diagnostics_tool.storage import fingerprint, serialize


def test_legacy_full_payload_baseline(market, settings):
    assert engine.VERSION == "1.4.0"
    assert [
        fingerprint(serialize(asdict(engine.diagnose(market(sign), settings))))
        for sign in (1, -1, 0)
    ] == [
        "60008dd78e20592ddb98d94ef4c89b590d9107ff31d890c385a74bc8c6f2b66e",
        "66ef6fb1889f5e113e74010033e1295bff896c941455878dfc165a6092e76920",
        "656d88746747be00afa4ca9720a12738f22a897bb58663052547b79f49c07e5c",
    ]


def test_deterministic_without_legacy_engine(monkeypatch, market, settings):
    def fail(*args, **kwargs):
        pytest.fail("called legacy scoring")

    monkeypatch.setattr(engine, "diagnose", fail)
    monkeypatch.setattr(scoring, "trend", fail)
    sample = market()
    config = MarketSettings.from_settings(settings, sample.symbol)
    result = diagnose_market(sample, config)
    assert result == diagnose_market(sample, config)
    for frame in result.frames:
        expected = calculate(sample.bars[frame.frame], settings.rules)
        assert (frame.ema, frame.atr, frame.rsi, frame.atr_ratio, frame.tr_ratio) == (
            expected.averages,
            expected.atr,
            expected.rsi,
            expected.atr_ratio,
            expected.shock,
        )
        assert frame.ema_change[0] == expected.slope
        assert frame.atr_history[-1] == (frame.closed_at, frame.atr)
    assert result.availability.state != "unavailable"
    assert result.directions[0].entry == sample.quote.ask
    assert result.directions[1].entry == sample.quote.bid


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ((3, 2, 1), "ascending"),
        ((1, 2, 3), "descending"),
        ((3, 3, 2), "mixed"),
        ((1, 2, 2), "mixed"),
    ],
)
def test_arrangement(values, expected):
    assert arrangement(values) == expected


def test_future_bars_and_unconfirmed_swing(market, settings):
    sample = market()
    config = MarketSettings.from_settings(settings, sample.symbol)
    original = diagnose_market(sample, config)
    modified = {}
    for name, bars in sample.bars.items():
        last = bars[-1]
        modified[name] = (
            *bars,
            replace(
                last, opened=last.opened + timedelta(seconds=FRAMES[name]), high=1e8
            ),
        )
    assert diagnose_market(replace(sample, bars=modified), config) == original
    for frame in original.frames:
        span = timedelta(seconds=FRAMES[frame.frame])
        for swing in frame.swings:
            assert swing.confirmed == swing.opened + (config.pivot_radius + 1) * span
            assert swing.confirmed <= frame.closed_at
    last = sample.bars["M5"][-1]
    modified["M5"] = (*sample.bars["M5"][:-1], replace(last, high=1e8))
    result = diagnose_market(replace(sample, bars=modified), config)
    assert all(swing.price != 1e8 for swing in result.frames[0].swings)


def test_partial_inputs_and_spread(market, settings):
    sample = market()
    config = MarketSettings.from_settings(settings, sample.symbol)
    bars = dict(sample.bars)
    bars["H1"] = ()
    end = bars["M15"][-1]
    bars["M15"] = (*bars["M15"][:-1], replace(end, high=float("nan")))
    wide = replace(sample.quote, ask=sample.quote.ask + 100)
    result = diagnose_market(replace(sample, bars=bars, quote=wide), config)
    assert result.availability.state == "partial"
    assert result.frames[0].atr > 0
    assert result.frames[1].availability.reasons == ("invalid_ohlc",)
    assert result.frames[2].availability.reasons == ("insufficient_bars",)
    assert (
        result.costs.spread > 100
        and "excessive_spread" in result.costs.availability.reasons
    )
    assert all(
        not item.stops and "excessive_spread" in item.reasons
        for item in result.directions
    )
    serialize(asdict(result))


def test_reference_cutoff_and_unverified_basis(market, settings):
    sample = market()
    config = MarketSettings.from_settings(settings, sample.symbol)
    delayed = replace(sample, at=sample.at + timedelta(minutes=30))
    result = diagnose_market(delayed, config)
    assert result.reference and result.as_of == sample.quote.time
    assert result.quote_state.reasons == ("stale_quote",)
    assert result.frames == diagnose_market(sample, config).frames
    bad = diagnose_market(replace(sample, price_basis="last"), config)
    assert bad.availability.state == "unavailable"
    assert bad.quote == sample.quote
    assert not bad.bands and all(frame.atr is None for frame in bad.frames)


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_invalid_quote_and_tick(market, settings, value):
    sample = market()
    config = MarketSettings.from_settings(settings, sample.symbol)
    invalid_quote = diagnose_market(
        replace(sample, quote=replace(sample.quote, bid=value)), config
    )
    assert (
        invalid_quote.quote is None
        and invalid_quote.availability.state == "unavailable"
    )
    invalid_tick = diagnose_market(replace(sample, tick_size=value), config)
    assert invalid_tick.frames[0].atr > 0 and invalid_tick.costs.tick_size is None
    assert all("invalid_tick_size" in side.reasons for side in invalid_tick.directions)
    serialize(asdict(invalid_tick))


def test_finite_flat_price(market, settings):
    sample = market()
    flat = {
        name: tuple(
            replace(bar, open=1000, high=1000, low=1000, close=1000) for bar in bars
        )
        for name, bars in sample.bars.items()
    }
    result = diagnose_market(
        replace(sample, bars=flat),
        MarketSettings.from_settings(settings, sample.symbol),
    )
    assert result.frames[0].atr == 0 and result.frames[0].atr_ratio is None
    assert result.frames[0].tr_ratio is None and result.frames[0].arrangement == "mixed"
    serialize(asdict(result))


def test_mt5_normalization_and_identity(market, settings):
    sample = market()
    gateway = Gateway(sample, offset=7200)
    source = fake_source(sample, settings, gateway=gateway)
    config = MarketSettings.from_settings(settings, sample.symbol)
    snapshot = source.read(sample.symbol, settings.symbols[sample.symbol])
    assert (
        diagnose_market(snapshot, config).frames
        == diagnose_market(sample, config).frames
    )
    wrong_account = fake_source(sample, settings, gateway=gateway, expected=456)
    with pytest.raises(DataError, match="照合"):
        wrong_account.read(sample.symbol, settings.symbols[sample.symbol])


def test_exit_prices_and_costs():
    sell_stop = reference_level(
        "SELL", "SL", 0, 101.0, "test", 100.0, 100.0, 100.13, 0.1, 1, 0.25
    )
    sell_tp = reference_level(
        "SELL", "TP", 0, 98.0, "test", 100.0, 100.0, 100.13, 0.1, 1, 0.1
    )
    assert (
        sell_stop.buffered_price,
        sell_stop.unrounded_exit,
        sell_stop.exit_price,
    ) == (101.25, 101.38, 101.4)
    assert sell_tp.exit_price == 98.3
    result = payoff("SELL", 100.0, sell_stop.exit_price, sell_tp.exit_price, 0.2)
    assert result.loss == 1.6 and result.reward == 1.5
    assert result.rr == pytest.approx(1.5 / 1.6) and result.break_even == pytest.approx(
        1.6 / 3.1
    )
    buy_stop = reference_level(
        "BUY", "SL", 0, 99.0, "test", 100.13, 100.0, 100.13, 0.1, 1, 0.25
    )
    assert buy_stop.exit_price == 98.7 and buy_stop.unrounded_exit == 98.75
    assert (
        reference_level(
            "BUY", "TP", 0, 101.1, "test", 100, 100, 100, 0.1, 1, 0.1
        ).exit_price
        == 101
    )


@pytest.mark.parametrize(
    ("side", "stop", "target"),
    [
        ("BUY", 100, 101),
        ("BUY", 100.1, 101),
        ("BUY", 99, 100),
        ("SELL", 100, 99),
        ("SELL", 99.9, 99),
        ("SELL", 101, 100),
    ],
)
def test_invalid_payoff_positions(side, stop, target):
    result = payoff(side, 100, stop, target, 0)
    assert result.reason == "invalid_price_order" and result.rr is None


def test_subtick_risk_and_nonpositive_reward():
    assert payoff("BUY", 100.00000000000001, 100, 101, 0).loss == 1e-14
    result = payoff("BUY", 100, 99, 100.05, 0.1)
    assert (result.reward, result.rr, result.reason) == (
        -0.05,
        None,
        "nonpositive_reward",
    )


def test_independent_targets_and_no_scoring_bounds(market, settings):
    from entry_diagnostics_tool.market_structure import Pivot, Zone
    from entry_diagnostics_tool.model import Quote
    from entry_diagnostics_tool.reference_levels import direction_reference

    sample = market()
    config = MarketSettings.from_settings(settings, sample.symbol)
    quote = Quote(sample.at, 100, 100.1)
    bands = (Zone(106, 107, 0), Zone(102, 103, 1))
    result = direction_reference("BUY", quote, 0.1, 1, (), bands, config, ())
    assert not result.stops and not result.pairs and len(result.targets) == 2
    assert result.reasons == ("no_valid_stop",)
    pivot = Pivot(96, 0, sample.at, False)
    result = direction_reference("BUY", quote, 0.1, 1, (pivot,), bands, config, ())
    assert result.stops[0].distance > 3
    assert result.targets[1].distance > 5
    assert len(result.pairs) == 2 and result.targets[0].origin == "zone-1"
