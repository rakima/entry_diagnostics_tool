from datetime import UTC, datetime

import pytest

from entry_diagnostics_tool.connection_dialog import (
    clock_periods,
    connection_service,
    saved_connection_service,
)
from entry_diagnostics_tool.connection_preferences import save_preferences
from entry_diagnostics_tool.model import DataError
from entry_diagnostics_tool.mt5_source import normalize
from entry_diagnostics_tool.storage import History

CLOCK = "2026-11-01T00:00:00Z,2027-01-01T00:00:00Z,0"


def test_saved_connection_can_start_only_with_valid_settings(settings, tmp_path):
    path = tmp_path / "connection.json"
    history = History(tmp_path / "history.sqlite3")
    terminal = tmp_path / "terminal64.exe"
    assert saved_connection_service(path, settings, history) is None
    save_preferences(
        path,
        {
            "terminal": str(terminal),
            "account": "123",
            "server": "fixture",
            "USTEC": "USTEC",
            "JP225": "JP225",
        },
        CLOCK,
    )
    with pytest.raises(ValueError, match="terminal64"):
        saved_connection_service(path, settings, history)
    terminal.touch()
    service = saved_connection_service(path, settings, history)
    assert service.source.terminal == terminal
    assert service.source.identity == (123, "fixture")
    assert not history.path.exists()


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


def test_oanda_clock_rows_parse_and_cover_current_quotes():
    periods = clock_periods(
        "2026-11-01T06:00:00Z,2027-03-14T07:00:00Z,7200\n"
        "2027-03-14T07:00:00Z,2027-11-07T06:00:00Z,10800"
    )
    for month, offset in ((1, 7200), (4, 10800)):
        actual = datetime(2027, month, 12, 15, tzinfo=UTC)
        assert normalize(actual.timestamp() + offset, periods) == actual
    older_bar = datetime(2026, 10, 30, 18, tzinfo=UTC)
    with pytest.raises(DataError, match="H1足.*取得履歴全体"):
        normalize(older_bar.timestamp() + 10800, periods, label="MT5 H1足")
