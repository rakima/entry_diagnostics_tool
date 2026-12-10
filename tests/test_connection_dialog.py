from datetime import UTC, datetime

import pytest

from entry_diagnostics_tool.connection_dialog import clock_periods, connection_service
from entry_diagnostics_tool.storage import History

CLOCK = "2026-11-01T00:00:00Z,2027-01-01T00:00:00Z,0"


def test_gui_values_make_read_only_service_without_connecting(settings, tmp_path):
    terminal = tmp_path / "terminal64.exe"
    terminal.touch()
    history = History(tmp_path / "test.sqlite3")
    values = {
        "terminal": str(terminal),
        "account": "123",
        "server": "fixture",
        "USTEC": "USTEC.test",
        "JP225": "JP225.test",
    }
    service = connection_service(values, CLOCK, settings, history)
    assert service.source.terminal == terminal.resolve()
    assert service.source.identity == (123, "fixture")
    assert service.source.gateway is None
    assert service.settings.symbols["USTEC"].broker_symbol == "USTEC.test"
    assert service.settings.symbols["JP225"].broker_symbol == "JP225.test"
    assert settings.symbols["USTEC"].broker_symbol == "US100"
    assert not history.path.exists()

    with pytest.raises(ValueError, match="口座番号"):
        connection_service({**values, "account": "帳票"}, CLOCK, settings, history)
    with pytest.raises(ValueError, match="terminal64.exe"):
        connection_service({**values, "terminal": ""}, CLOCK, settings, history)
    with pytest.raises(ValueError, match="連続"):
        connection_service(
            values,
            CLOCK + "\n2027-01-02T00:00:00Z,2027-02-01T00:00:00Z,7200",
            settings,
            history,
        )


def test_multiple_clock_periods_and_timezone_validation():
    periods = clock_periods(CLOCK + "\n2027-01-01T00:00:00Z,2027-02-01T00:00:00Z,7200")
    assert periods[0].end == periods[1].start == datetime(2027, 1, 1, tzinfo=UTC)
    assert [period.offset_seconds for period in periods] == [0, 7200]
    for invalid in ("", CLOCK.replace("T00:00:00Z", "T00:00:00"), CLOCK[:-1] + "20"):
        with pytest.raises(ValueError, match="時計"):
            clock_periods(invalid)
