"""Document historical broker evidence without changing label eligibility."""

from datetime import UTC, datetime, timedelta, timezone

import numpy as np

JST = timezone(timedelta(hours=9))
CLOSES = (
    ("2023-07-04T02:15:00", "https://www.oanda.jp/info/1044"),
    ("2023-07-05T02:00:00", "https://www.oanda.jp/info/1044"),
    ("2023-11-24T03:00:00", "https://www.oanda.jp/info/1106"),
    ("2023-11-25T03:15:00", "https://www.oanda.jp/info/1106"),
)


def calendar_ledger(at):
    def row(category, status, source, jst=None, utc=None, affected=None):
        return {
            "symbol": "US100",
            "category": category,
            "status": status,
            "source": source,
            "boundary_jst": jst,
            "boundary_utc": utc,
            "restart_utc": None,
            "expiry_touches_or_crosses_each_side": affected,
            "applied_to_main": False,
        }

    result = []
    for wall, source in CLOSES:
        jst = datetime.fromisoformat(wall).replace(tzinfo=JST)
        utc = jst.astimezone(UTC)
        e = int(utc.timestamp())
        result.append(
            row(
                "holiday_shortening",
                "documented_close_only",
                source,
                jst.isoformat(),
                utc.isoformat(),
                int(((at < e) & (at + 3600 >= e)).sum()),
            )
        )
    result.extend(
        [
            row(
                "daily_break",
                "historical_bounds_unconfirmed",
                "https://www.oanda.jp/indices/session",
            ),
            row(
                "weekend",
                "historical_symbol_bounds_unconfirmed",
                "https://www.oanda.jp/indices/session",
            ),
            row("exceptional_closure", "no_verified_interval_in_ledger", None),
            row(
                "year_end",
                "general_notice_not_used_as_symbol_closure",
                "https://www.oanda.jp/info/967",
            ),
            row(
                "year_end",
                "general_notice_not_used_as_symbol_closure",
                "https://www.oanda.jp/info/1112",
            ),
            row("unknown", "archive_gaps_not_attributed", None),
        ]
    )
    for wall, source in (
        ("2023-03-12T07:00:00+00:00", "https://www.oanda.jp/info/994"),
        (
            "2023-11-05T06:00:00+00:00",
            "https://help.oanda.jp/oanda/faq/show/2190?site_domain=default",
        ),
    ):
        utc = datetime.fromisoformat(wall)
        e = int(utc.timestamp())
        result.append(
            row(
                "DST",
                "clock_boundary_only",
                source,
                utc.astimezone(JST).isoformat(),
                wall,
                int(np.count_nonzero((at < e) & (at + 3600 >= e))),
            )
        )
    return result
