def numbered_levels(direction, kind):
    levels = direction.stops if kind == "SL" else direction.targets
    ordered = sorted(
        (level for level in levels if level.reason is None),
        key=lambda level: (
            level.distance,
            level.structure_price,
            level.origin,
            level.id,
        ),
    )
    return tuple((f"{kind}{index}", level) for index, level in enumerate(ordered, 1))


def level_origin(level, bands):
    prefix, separator, index = level.origin.rpartition("zone-")
    if not separator:
        return prefix or level.origin
    frames = "/".join(dict.fromkeys(swing.frame for swing in bands[int(index)].members))
    return f"{'M5スイング＋' if prefix else ''}支持抵抗帯 {frames}"
