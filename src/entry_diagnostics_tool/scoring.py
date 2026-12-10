from .model import Component, Evidence


def clamp(value):
    return max(0.0, min(1.0, value))


def evidence(code, share, fit, observed, criterion):
    return Evidence(code, share * clamp(fit), share, str(observed), criterion)


def component(name, maximum, findings, cap=None):
    if cap is not None:
        raw = sum(item.points for item in findings)
        if raw > cap:
            findings = [
                Evidence(
                    item.code,
                    item.points * cap / raw,
                    item.maximum,
                    item.observed,
                    item.criterion,
                )
                for item in findings
            ] + [evidence("strong_obstacle_cap", 0, 0, cap, "強い途中障害による上限")]
    scaled = tuple(
        Evidence(
            item.code,
            item.points * maximum,
            item.maximum * maximum,
            item.observed,
            item.criterion,
        )
        for item in findings
    )
    return Component(name, sum(item.points for item in scaled), maximum, scaled)


def trend(bundles, sign, rules):
    findings = []
    for frame, share in (("M5", 0.4), ("M15", 0.2), ("H1", 0.2)):
        indicators, structure_fit = bundles[frame]
        fast, medium, slow = indicators.averages
        ordered = sign * (fast - medium) > 0 and sign * (medium - slow) > 0
        slope = sign * indicators.slope / indicators.atr if indicators.atr else 0
        strength = clamp(slope / rules.slope_atr)
        fit = strength * (0.75 + 0.25 * structure_fit) if ordered else 0
        findings.append(
            evidence(
                f"trend_{frame}",
                share,
                fit,
                f"EMA順序={ordered}, 傾き={slope:.3f} ATR",
                f"順方向のEMA整列・傾き {rules.slope_atr:g} ATR・構造継続",
            )
        )
    findings.append(
        evidence(
            "swing_progression",
            0.2,
            bundles["M5"][1],
            bundles["M5"][1],
            "確定スイング高値・安値の方向一致",
        )
    )
    return component("トレンド", rules.weights[0], findings)


def pullback(sign, bars, pivots, zones, indicators, price, trend_fit, rules):
    top = sign == 1
    ends = [pivot for pivot in pivots if pivot.high == top]
    end = ends[-1] if ends else None
    starts = [
        pivot
        for pivot in pivots
        if end and pivot.high != top and pivot.index < end.index
    ]
    last, previous = bars[-1], bars[-2]
    touch = last.low if top else last.high
    retracement = None
    if starts and end:
        wave = sign * (end.price - starts[-1].price)
        if wave > 0:
            extremes = [bar.low if top else bar.high for bar in bars[end.index + 1 :]]
            extreme = min(extremes) if top else max(extremes)
            touch = extreme
            retracement = sign * (end.price - extreme) / wave
    levels = indicators.averages[:2]
    bands = [
        (zone.low, zone.high)
        for zone in zones
        if (zone.high <= last.close if top else zone.low >= last.close)
    ]
    distance = (
        min(
            [abs(touch - level) for level in levels]
            + [max(low - touch, touch - high, 0) for low, high in bands]
        )
        / indicators.atr
    )
    confirmed = sign * (last.close - last.open) > 0 and (
        last.close > previous.high if top else last.close < previous.low
    )
    chase = max(0, sign * (price - last.close)) / indicators.atr
    depth_ok = (
        retracement is not None
        and rules.pullback_min <= retracement <= rules.pullback_max
    )
    return component(
        "押し目・戻りの形成",
        rules.weights[1],
        [
            evidence(
                "retracement",
                0.3,
                trend_fit * depth_ok,
                "構造不足" if retracement is None else f"{retracement:.3f}",
                f"順方向の戻し比率 {rules.pullback_min:g}〜{rules.pullback_max:g}",
            ),
            evidence(
                "structure_touch",
                0.3,
                trend_fit * (distance <= rules.touch_atr),
                f"{distance:.3f} ATR",
                f"EMAまたは構造帯まで {rules.touch_atr:g} ATR以内",
            ),
            evidence(
                "closed_reversal",
                0.4,
                trend_fit * confirmed * (chase <= rules.chase_atr),
                f"確定反転={confirmed}, 価格乖離={chase:.3f} ATR",
                f"前足の高安を終値で突破・価格乖離 {rules.chase_atr:g} ATR以内",
            ),
        ],
    )


def stop_quality(stop, risk, atr, reason, rules):
    return component(
        "SLの妥当性",
        rules.weights[2],
        [
            evidence(
                "structural_stop", 8 / 15, stop is not None, reason, "構造帯の外側にSL"
            ),
            evidence(
                "stop_atr",
                7 / 15,
                (risk is not None),
                reason,
                f"コスト込み {rules.stop_min_atr:g}〜{rules.stop_max_atr:g} ATR",
            ),
        ],
    )


def reward(targets, entry, atr, rules):
    primary = targets[0] if targets else None
    cap = (
        rules.obstructed_cap
        if primary and primary.obstacle_strength >= rules.strong_obstacle
        else None
    )
    proximity = 0.0
    if primary:
        distance = abs(primary.price - entry) / atr
        proximity = 1 - 0.75 * distance / rules.target_max_atr
    return component(
        "RR・TP到達可能性",
        rules.weights[3],
        [
            evidence(
                "net_rr",
                0.4,
                primary.rr / rules.rr_full if primary else 0,
                f"{primary.rr:.3f}" if primary else "候補なし",
                f"満点RR {rules.rr_full:g}",
            ),
            evidence(
                "target_distance",
                0.2,
                proximity,
                f"{distance:.3f} ATR" if primary else "候補なし",
                f"TP距離 {rules.target_max_atr:g} ATR以内",
            ),
            evidence(
                "target_path",
                0.4,
                1 - primary.obstacle_strength if primary else 0,
                f"最大障害強度 {primary.obstacle_strength:.3f}"
                if primary
                else "候補なし",
                f"強い障害の閾値 {rules.strong_obstacle:g}",
            ),
        ],
        cap,
    )


def environment(indicators, spread, preferred, structure, sign, rules):
    rsi_min, rsi_max = rules.rsi_buy if sign == 1 else rules.rsi_sell
    spread_ratio = spread / indicators.atr
    shock = indicators.shock >= rules.shock_atr
    volatility = (
        rules.volatility_min_ratio <= indicators.atr_ratio <= rules.volatility_max_ratio
    )
    return component(
        "市場環境",
        rules.weights[4],
        [
            evidence(
                "rsi",
                0.2,
                rsi_min <= indicators.rsi <= rsi_max,
                f"{indicators.rsi:.2f}",
                f"RSI {rsi_min}〜{rsi_max}",
            ),
            evidence(
                "atr_regime",
                0.2,
                volatility,
                f"{indicators.atr_ratio:.3f}",
                f"直前ATR中央値比 {rules.volatility_min_ratio:g}〜{rules.volatility_max_ratio:g}",
            ),
            evidence(
                "spread",
                0.2,
                1 - spread_ratio / rules.spread_max_atr,
                f"{spread_ratio:.3f} ATR",
                f"スプレッド上限 {rules.spread_max_atr:g} ATR",
            ),
            evidence("time_window", 0.2, preferred, preferred, "設定された優先時間帯"),
            evidence(
                "shock_and_range",
                0.2,
                structure if not shock else 0,
                f"TR={indicators.shock:.3f} ATR, 構造一致={structure:.2f}",
                f"急変閾値 {rules.shock_atr:g} ATR・確定スイング方向一致",
            ),
        ],
    )
