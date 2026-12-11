import itertools
from datetime import UTC, timedelta
from zoneinfo import ZoneInfo

from . import scoring
from .config import Settings, number
from .indicators import calculate
from .market_structure import pivots, progression, zones
from .model import (
    FRAMES,
    MT5_QUOTE_CLOCK_TOLERANCE,
    DataError,
    Diagnosis,
    Direction,
    Snapshot,
)
from .trade_levels import stop_candidate, target_candidates

VERSION = "1.4.0"


def grade(score):
    for minimum, label in (
        (75, "強い条件一致"),
        (65, "比較的良好"),
        (55, "条件付き候補"),
        (50, "境界領域"),
        (40, "見送り優勢"),
        (0, "根拠が弱い"),
    ):
        if score >= minimum:
            return label
    raise ValueError("スコアは0〜100である必要があります")


def unavailable(symbol, broker_symbol, source, at, reason, quote=None, closed_at=None):
    buy = Direction("BUY", "unavailable", None, None, (), None, None, (), (reason,))
    sell = Direction("SELL", "unavailable", None, None, (), None, None, (), (reason,))
    return Diagnosis(
        symbol,
        broker_symbol,
        source,
        at,
        "unavailable",
        quote,
        closed_at or {},
        buy,
        sell,
        (reason,),
        VERSION,
    )


def utc(value):
    if value.utcoffset() != timedelta(0):
        raise DataError("入力日時はUTCのタイムゾーン付き日時が必要です")
    return value.astimezone(UTC)


def daily_break_bounds(snapshot):
    if (
        snapshot.source != "mt5"
        or not snapshot.oanda_japan_daily_break
        or snapshot.reference
        or snapshot.broker_symbol not in {"US100", "USTEC", "JP225"}
    ):
        return None
    eastern = snapshot.at.astimezone(ZoneInfo("America/New_York"))
    if eastern.weekday() >= 4:
        return None
    close = eastern.replace(hour=16, minute=59, second=0, microsecond=0).astimezone(UTC)
    reopen = eastern.replace(hour=18, minute=1, second=0, microsecond=0).astimezone(UTC)
    if snapshot.at < reopen or snapshot.quote.time < reopen:
        return None
    return close, reopen


def next_bar_end(at, seconds):
    hour = at.replace(minute=0, second=0, microsecond=0)
    elapsed = at - hour
    span = timedelta(seconds=seconds)
    return hour + (elapsed // span + 1) * span


def closed_bars(snapshot, rules):
    result = {}
    carried = {}
    daily_break = daily_break_bounds(snapshot)
    grace = timedelta(seconds=rules.bar_delay_seconds)
    for frame, seconds in FRAMES.items():
        span = timedelta(seconds=seconds)
        data = snapshot.bars.get(frame, ())
        eligible = sorted(
            (bar for bar in data if utc(bar.opened) + span <= snapshot.at),
            key=lambda bar: bar.opened,
        )[-rules.warmup :]
        if len(eligible) < rules.warmup:
            raise DataError(f"{frame}の確定足不足 {len(eligible)}/{rules.warmup}")
        for previous, bar in itertools.pairwise(eligible):
            if bar.opened - previous.opened < span:
                raise DataError(f"{frame}の重複足または足の重なり")
        for bar in eligible:
            prices = (bar.open, bar.high, bar.low, bar.close)
            if not all(number(price) and price > 0 for price in prices) or not (
                bar.low
                <= min(bar.open, bar.close)
                <= max(bar.open, bar.close)
                <= bar.high
            ):
                raise DataError(f"{frame}のOHLCが不正です")
        last_end = eligible[-1].opened + span
        if daily_break:
            close, reopen = daily_break
            first_end = next_bar_end(reopen, seconds)
            if (
                last_end == next_bar_end(close, seconds)
                and snapshot.at < first_end + grace
            ):
                carried[frame] = last_end
                result[frame] = tuple(eligible)
                continue
        if snapshot.at - last_end >= span + grace:
            raise DataError(f"{frame}の最新確定足が古いか取得できません")
        result[frame] = tuple(eligible)
    return result, carried


def diagnose(snapshot: Snapshot, settings: Settings) -> Diagnosis:
    rules = settings.rules
    session = settings.symbols.get(snapshot.symbol)
    quote = snapshot.quote
    closed_at = {}
    visible_quote = None
    try:
        utc(snapshot.at)
        utc(quote.time)
        if session is None or snapshot.broker_symbol != session.broker_symbol:
            raise DataError("診断対象と設定のシンボルが一致しません")
        if not all(
            number(value) and value > 0
            for value in (quote.bid, quote.ask, snapshot.tick_size)
        ):
            raise DataError("Bid/Askまたはティックサイズが不正です")
        if quote.ask < quote.bid:
            raise DataError("AskがBidを下回っています")
        visible_quote = quote
        tolerance = (
            MT5_QUOTE_CLOCK_TOLERANCE if snapshot.source == "mt5" else timedelta(0)
        )
        if (
            not -tolerance
            <= snapshot.at - quote.time
            <= timedelta(seconds=rules.quote_age_seconds)
        ):
            raise DataError("気配値が古いか未来時刻です")
        if snapshot.price_basis != "bid":
            raise DataError("足の価格基準としてBidの確認が必要です")
        if snapshot.event_risk not in ("unknown", "clear", "risk"):
            raise DataError("経済イベントの状態が不正です")
        bars, carried = closed_bars(snapshot, rules)
        closed_at = {
            frame: values[-1].opened + timedelta(seconds=FRAMES[frame])
            for frame, values in bars.items()
        }
        indicators = {frame: calculate(values, rules) for frame, values in bars.items()}
        m5 = indicators["M5"]
        if m5.atr <= 0:
            raise DataError("M5のATRが有効な正値ではありません")
        spread = quote.ask - quote.bid
        if spread / m5.atr > rules.spread_max_atr or (
            session.spread_max_price is not None and spread > session.spread_max_price
        ):
            raise DataError("スプレッドが許容範囲を超えています")
    except DataError as error:
        return unavailable(
            snapshot.symbol,
            snapshot.broker_symbol,
            snapshot.source,
            snapshot.at,
            str(error),
            visible_quote,
            closed_at,
        )

    structures = {
        frame: pivots(
            values[-rules.structure_bars :], rules.pivot_radius, FRAMES[frame]
        )
        for frame, values in bars.items()
    }
    bands = zones(
        [(frame, pivot) for frame, values in structures.items() for pivot in values],
        rules.zone_atr * m5.atr,
        snapshot.at,
    )
    warnings = []
    if carried:
        jst = ZoneInfo("Asia/Tokyo")
        labels = ", ".join(
            f"{frame} {end.astimezone(jst):%Y-%m-%d %H:%M} JST"
            for frame, end in carried.items()
        )
        warnings.append(f"日次休場をまたいだため、休場前の確定足を使用中（{labels}）")
    if snapshot.reference:
        warnings.append("最新気配の鮮度不足。最終気配時点の参考診断です")
    if snapshot.event_risk != "clear":
        warnings.append(
            "経済イベント未確認"
            if snapshot.event_risk == "unknown"
            else "経済イベントリスクあり"
        )
    if m5.shock >= rules.shock_atr:
        warnings.append("直近の確定足で急変を検出")
    if not rules.volatility_min_ratio <= m5.atr_ratio <= rules.volatility_max_ratio:
        warnings.append("ATRが通常範囲を外れています")
    if not session.preferred(snapshot.at):
        warnings.append("設定された優先時間帯の外です")
    gaps = [
        frame
        for frame, values in bars.items()
        if any(
            (bar.opened - prev.opened).total_seconds() > FRAMES[frame]
            for prev, bar in itertools.pairwise(values)
        )
    ]
    if gaps:
        warnings.append(
            f"履歴に足間隔の空きあり（{', '.join(gaps)}）。休場または欠損の可能性"
        )
    directions = [
        evaluate(
            side,
            sign,
            entry,
            bars,
            indicators,
            structures,
            bands,
            snapshot,
            session,
            rules,
            warnings,
        )
        for side, sign, entry in (("BUY", 1, quote.ask), ("SELL", -1, quote.bid))
    ]
    status = "warning" if any(item.status != "ok" for item in directions) else "ok"
    return Diagnosis(
        snapshot.symbol,
        snapshot.broker_symbol,
        snapshot.source,
        snapshot.at,
        status,
        quote,
        closed_at,
        *directions,
        tuple(warnings),
        VERSION,
        reference=snapshot.reference,
    )


def evaluate(
    side,
    sign,
    entry,
    bars,
    indicators,
    structures,
    bands,
    snapshot,
    session,
    rules,
    common,
):
    m5 = indicators["M5"]
    spread = snapshot.quote.ask - snapshot.quote.bid
    bundles = {
        frame: (values, progression(structures[frame], sign))
        for frame, values in indicators.items()
    }
    trend = scoring.trend(bundles, sign, rules)
    fast, medium, slow = m5.averages
    aligned = sign * (fast - medium) > 0 and sign * (medium - slow) > 0
    trend_fit = (
        scoring.clamp(sign * m5.slope / (m5.atr * rules.slope_atr)) if aligned else 0
    )
    structure_fit = bundles["M5"][1] * trend_fit
    chart_entry = snapshot.quote.bid
    retest = scoring.pullback(
        sign,
        bars["M5"][-rules.structure_bars :],
        structures["M5"],
        bands,
        m5,
        chart_entry,
        trend_fit,
        rules,
    )
    stop, risk, reason = stop_candidate(
        sign,
        entry,
        spread,
        session.extra_cost,
        snapshot.tick_size,
        m5.atr,
        structures["M5"],
        bands,
        rules,
    )
    targets = (
        target_candidates(
            sign,
            entry,
            spread,
            session.extra_cost,
            snapshot.tick_size,
            m5.atr,
            risk,
            bands,
            rules,
        )
        if risk is not None
        else ()
    )
    market = scoring.environment(
        m5, spread, session.preferred(snapshot.at), structure_fit, sign, rules
    )
    components = (
        trend,
        retest,
        scoring.stop_quality(stop, risk, m5.atr, reason, rules),
        scoring.reward(targets, entry, m5.atr, rules),
        market,
    )
    warnings = list(common)
    if trend_fit == 0:
        warnings.append("M5の順方向トレンドが未確認")
    if stop is None:
        warnings.append(f"有効なSLなし。SLとRR・TPは0点  {reason}")
    elif not targets:
        warnings.append("有効な構造TPなし")
    elif targets[0].obstacle_strength >= rules.strong_obstacle:
        warnings.append("主要TPの手前に強い支持抵抗帯あり")
    score = min(100, round(sum(item.points for item in components)))
    return Direction(
        side,
        "warning" if warnings else "ok",
        score,
        grade(score),
        components,
        entry,
        stop,
        targets,
        tuple(warnings),
    )
