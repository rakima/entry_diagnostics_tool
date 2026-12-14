from decimal import Decimal, InvalidOperation


def price_label(value, tick=None):
    """Display quote precision without feeding a formatted price into calculation."""
    if value is None:
        return "―"
    if tick is not None and tick > 0:
        step = Decimal(str(tick)).normalize()
        places = max(0, -step.as_tuple().exponent)
        if places <= 10:
            text = f"{value:.{places}f}"
            if Decimal(text) == Decimal(str(value)):
                return text
    return f"{value:.12g}"


def axis_price(value, tick):
    if tick is not None and tick > 0:
        try:
            step = Decimal(str(tick)).normalize()
            places = min(10, max(0, -step.as_tuple().exponent))
            text = f"{value:.{places}f}"
            if float(text) != 0:
                return text
        except (InvalidOperation, ValueError):
            pass
    return f"{value:.6g}"
