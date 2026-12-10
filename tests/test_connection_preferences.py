import json
from pathlib import Path

import pytest

from entry_diagnostics_tool.connection_preferences import (
    load_preferences,
    save_preferences,
)

VALUES = {
    "terminal": "fixture/terminal64.exe",
    "account": "123",
    "server": "fixture",
    "USTEC": "US100",
    "JP225": "JP225",
    "password": "ignored fixture",
}
CLOCK = "2026-11-01T06:00:00Z,2027-03-14T07:00:00Z,7200"


def test_connection_preferences_round_trip_and_replace(tmp_path):
    path = tmp_path / "profile" / "connection.json"
    assert load_preferences(path) == {}
    save_preferences(path, VALUES, CLOCK + "\n")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert set(payload) == {"terminal", "account", "server", "USTEC", "JP225", "clock"}
    assert load_preferences(path) == payload
    assert payload["clock"] == CLOCK
    save_preferences(path, {**VALUES, "JP225": "JP225.fixture"}, CLOCK)
    assert load_preferences(path)["JP225"] == "JP225.fixture"


def test_failed_replace_preserves_last_saved_settings(tmp_path, monkeypatch):
    path = tmp_path / "connection.json"
    save_preferences(path, VALUES, CLOCK)

    def fail_replace(self, target):
        raise PermissionError("fixture")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(PermissionError):
        save_preferences(path, {**VALUES, "account": "456"}, CLOCK)
    assert load_preferences(path)["account"] == "123"
    assert list(tmp_path.iterdir()) == [path]


def test_invalid_settings_are_rejected(tmp_path):
    path = tmp_path / "connection.json"
    path.write_text('{"account": 123}', encoding="utf-8")
    with pytest.raises(ValueError, match="形式"):
        load_preferences(path)
