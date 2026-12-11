"""Research-only trace of the structure gates in trade_levels.py."""

import pyarrow as pa

from entry_diagnostics_tool.trade_levels import round_price

TRACE_VERSION = b"1"
KEYS = (
    "candidate_id",
    "symbol",
    "decision_time",
    "direction",
    "scenario",
    "population",
)
PROFILE = pa.struct(
    [
        ("structure_candidate_id", pa.string()),
        ("origin", pa.string()),
        ("status", pa.string()),
        ("reason", pa.string()),
        ("adopted", pa.bool_()),
        ("selected_rank", pa.int32()),
        ("pre_dedup_rank", pa.int32()),
        ("pivot_confirmed", pa.int64()),
        ("pivot_index", pa.int32()),
        ("strong_obstacle", pa.bool_()),
        *(
            (name, pa.float64())
            for name in (
                "pivot_price",
                "zone_low",
                "zone_high",
                "zone_strength",
                "anchor",
                "after_buffer",
                "before_tick",
                "price",
                "distance_before_tick",
                "distance",
                "atr_ratio_before_tick",
                "atr_ratio",
                "risk_atr_after_cost",
                "rr_before_cost",
                "rr_after_cost",
                "rr_without_spread_or_extra_cost",
                "obstacle_strength",
            )
        ),
    ]
)
TRACE_SCHEMA = pa.schema(
    [
        *((key, pa.int64() if key == "decision_time" else pa.string()) for key in KEYS),
        ("status", pa.string()),
        ("reason", pa.string()),
        ("chart_price_basis", pa.string()),
        ("exit_price_basis", pa.string()),
        ("entry", pa.float64()),
        ("atr", pa.float64()),
        ("spread", pa.float64()),
        ("extra_cost", pa.float64()),
        ("tick_size", pa.float64()),
        ("sl_trace", PROFILE),
        ("tp_trace", pa.list_(PROFILE)),
    ],
    metadata={b"schema_version": TRACE_VERSION},
)


def zone_fields(zone):
    if zone is None:
        return {}
    return {
        "zone_low": zone.low,
        "zone_high": zone.high,
        "zone_strength": zone.strength,
    }


def make_level(anchor, atr, spread, sign, buffer, tick):
    after = anchor - sign * atr * buffer
    before = after + (spread if sign == -1 else 0)
    price = round_price(before, tick, upward=sign == -1)
    return after, before, price


def stop_trace(sign, entry, atr, spread, cost, tick, pivots, zones, rules):
    relevant = next(
        (pivot for pivot in reversed(pivots) if pivot.high == (sign == -1)), None
    )
    base = {"structure_candidate_id": "SL", "origin": "engine_rules", "adopted": False}
    if relevant is None:
        return {**base, "status": "absent", "reason": "no_confirmed_pivot"}
    zone = next((z for z in zones if z.low <= relevant.price <= z.high), None)
    anchor = relevant.price if zone is None else (zone.low if sign == 1 else zone.high)
    chart_entry = entry - spread if sign == 1 else entry
    base.update(
        **zone_fields(zone),
        pivot_price=relevant.price,
        pivot_confirmed=int(relevant.confirmed.timestamp()),
        pivot_index=relevant.index,
        anchor=anchor,
    )
    if sign * (chart_entry - anchor) <= 0:
        return {**base, "status": "rejected", "reason": "structure_broken"}
    after, before, price = make_level(
        anchor, atr, spread, sign, rules.stop_buffer_atr, tick
    )
    distance = sign * (entry - price)
    pre = sign * (entry - before)
    risk = (distance + cost) / atr
    reason = (
        "nonpositive_price"
        if price <= 0
        else "wrong_side"
        if distance <= 0
        else "risk_below_min"
        if risk < rules.stop_min_atr
        else "risk_above_max"
        if risk > rules.stop_max_atr
        else None
    )
    return {
        **base,
        "status": "rejected" if reason else "adopted",
        "reason": reason,
        "adopted": reason is None,
        "selected_rank": 1 if reason is None else None,
        "after_buffer": after,
        "before_tick": before,
        "price": price,
        "distance_before_tick": pre,
        "distance": distance,
        "atr_ratio_before_tick": pre / atr,
        "atr_ratio": distance / atr,
        "risk_atr_after_cost": risk,
    }


def obstacle(sign, price, entry, spread, zone, zones):
    shift = spread if sign == -1 else 0
    strength = 0.0
    for other in zones:
        if other is zone:
            continue
        near = (other.low if sign == 1 else other.high) + shift
        far = (other.high if sign == 1 else other.low) + shift
        if sign * (far - entry) >= 0 and sign * (price - near) >= 0:
            strength = max(strength, other.strength)
    return strength


def target_trace(sign, entry, atr, spread, cost, tick, sl, zones, rules):
    risk = sl.get("distance") if sl["adopted"] else None
    result, sortable = [], []
    for index, zone in enumerate(zones):
        anchor = zone.low if sign == 1 else zone.high
        after = anchor - sign * atr * rules.target_buffer_atr
        before = (
            anchor
            + (spread if sign == -1 else 0)
            - sign * atr * rules.target_buffer_atr
        )
        price = round_price(before, tick, upward=sign == -1)
        distance = sign * (price - entry)
        pre = sign * (before - entry)
        strength = (
            obstacle(sign, price, entry, spread, zone, zones) if distance > 0 else None
        )
        strong = strength >= rules.strong_obstacle if strength is not None else None
        reason = (
            "nonpositive_price"
            if price <= 0
            else "wrong_side"
            if distance <= 0
            else "distance_above_max"
            if distance > rules.target_max_atr * atr
            else "distance_no_greater_than_cost"
            if distance <= cost
            else None
        )
        rr_available = risk is not None and distance > 0 and price > 0
        row = {
            "structure_candidate_id": f"TP:{index}",
            "origin": "engine_rules" if risk is not None else "research_only_no_sl",
            "status": "rejected" if reason or risk is None else "eligible",
            "reason": reason
            or ("engine_not_evaluated_no_sl" if risk is None else None),
            "adopted": False,
            "anchor": anchor,
            **zone_fields(zone),
            "after_buffer": after,
            "before_tick": before,
            "price": price,
            "distance_before_tick": pre,
            "distance": distance,
            "atr_ratio_before_tick": pre / atr,
            "atr_ratio": distance / atr,
            "rr_before_cost": distance / risk if rr_available else None,
            "rr_after_cost": (distance - cost) / (risk + cost)
            if rr_available
            else None,
            "rr_without_spread_or_extra_cost": (distance + spread) / (risk - spread)
            if rr_available and risk > spread
            else None,
            "strong_obstacle": strong,
            "obstacle_strength": strength,
        }
        result.append(row)
        if row["status"] == "eligible":
            sortable.append(row)

    seen = set()
    for position, row in enumerate(
        sorted(sortable, key=lambda r: (r["strong_obstacle"], r["distance"])), 1
    ):
        row["pre_dedup_rank"] = position
        price = row["price"]
        if price in seen:
            row.update(status="rejected", reason="duplicate_price")
        else:
            seen.add(price)
            rank = len(seen)
            if rank <= rules.target_count:
                row.update(status="adopted", adopted=True, selected_rank=rank)
            else:
                row.update(status="rejected", reason="candidate_limit")
    return result


def describe_structure(direction, snapshot, session, atr, pivots, zones, rules):
    if direction.score is None:
        return None
    sign = 1 if direction.side == "BUY" else -1
    if any(point.confirmed > snapshot.at for point in pivots):
        raise ValueError("Unconfirmed pivot in structure trace")
    spread = snapshot.quote.ask - snapshot.quote.bid
    entry, cost, tick = direction.entry, session.extra_cost, snapshot.tick_size
    sl = stop_trace(sign, entry, atr, spread, cost, tick, pivots, zones, rules)
    targets = target_trace(sign, entry, atr, spread, cost, tick, sl, zones, rules)
    expected = [(t.price, t.rr, t.obstacle_strength) for t in direction.targets]
    adopted = sorted(
        (t for t in targets if t["adopted"]), key=lambda t: t["selected_rank"]
    )
    if (sl.get("price") if sl["adopted"] else None) != direction.stop or [
        (t["price"], t["rr_after_cost"], t["obstacle_strength"]) for t in adopted
    ] != expected:
        raise ValueError("Research structure trace diverges from production candidates")
    return {
        "status": "evaluated" if targets else "no_tp_zones",
        "chart_price_basis": "Bid",
        "exit_price_basis": "Bid" if sign == 1 else "Ask",
        "entry": entry,
        "spread": spread,
        "atr": atr,
        "extra_cost": cost,
        "tick_size": tick,
        "sl_trace": sl,
        "tp_trace": targets,
    }


def validate_trace(row):
    fields = {item.name for item in PROFILE}
    for nested in (row.get("sl_trace"), *row.get("tp_trace", ())):
        if nested and nested.keys() - fields:
            raise ValueError(
                f"Unregistered structure profile fields: {sorted(nested.keys() - fields)}"
            )
