import tkinter as tk
from datetime import UTC, datetime, timedelta
from math import sin

import pytest

from entry_diagnostics_tool.config import load_settings
from entry_diagnostics_tool.model import FRAMES, Bar, Quote, Snapshot

AT = datetime(2026, 12, 9, 15, 0, 5, tzinfo=UTC)


@pytest.fixture
def settings():
    return load_settings()


@pytest.fixture
def market():
    def build(sign=1, *, phase=2, shock=False):
        frames = {}
        for frame, seconds in FRAMES.items():
            close_epoch = int(AT.timestamp()) // seconds * seconds
            close = datetime.fromtimestamp(close_epoch, UTC)
            data = []
            for index in range(400):
                step = index - 399
                center = (
                    1000
                    + sign * 0.32 * step
                    + (sign or 1) * 5 * sin((step + phase) / 3)
                )
                previous = (
                    1000
                    + sign * 0.32 * (step - 1)
                    + (sign or 1) * 5 * sin((step - 1 + phase) / 3)
                )
                data.append(
                    Bar(
                        close - timedelta(seconds=seconds * (400 - index)),
                        previous,
                        max(previous, center) + 0.7,
                        min(previous, center) - 0.7,
                        center,
                    )
                )
            frames[frame] = tuple(data)
        if shock:
            row = frames["M5"][-1]
            frames["M5"] = (
                *frames["M5"][:-1],
                Bar(row.opened, row.open, row.high + 24, row.low - 24, row.close),
            )
        mid = frames["M5"][-1].close
        return Snapshot(
            "USTEC", "US100", "csv", AT, Quote(AT, mid - 0.05, mid + 0.05), frames, 0.01
        )

    return build


@pytest.fixture(scope="session")
def tk_app():
    try:
        root = tk.Tk()
    except tk.TclError as error:
        pytest.skip(f"Tkディスプレイを利用できません: {error}")
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def tk_root(tk_app):
    scale = tk_app.tk.call("tk", "scaling")
    root = tk.Toplevel(tk_app)
    yield root
    for identifier in root.tk.splitlist(root.tk.call("after", "info")):
        root.after_cancel(identifier)
    root.destroy()
    tk_app.tk.call("tk", "scaling", scale)
