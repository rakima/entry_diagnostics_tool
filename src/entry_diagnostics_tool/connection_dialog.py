import tkinter as tk
from dataclasses import replace
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from .connection_preferences import load_preferences, preferences_path, save_preferences
from .csv_source import timestamp
from .mt5_source import ClockPeriod, MT5Source
from .service import DiagnosticService


def clock_periods(text):
    """Parse confirmed UTC intervals entered as start, end, offset rows."""
    periods = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            start, end, offset = (part.strip() for part in line.split(","))
            periods.append(ClockPeriod(timestamp(start), timestamp(end), int(offset)))
        except (TypeError, ValueError) as error:
            raise ValueError(
                "時計の各行は「開始UTC,終了UTC,オフセット秒」で入力してください。"
            ) from error
    if not periods:
        raise ValueError("確認済みの時計設定を1行以上入力してください。")
    return tuple(periods)


def connection_service(values, clock_text, settings, history):
    terminal = Path(values["terminal"]).expanduser()
    if terminal.name.lower() != "terminal64.exe" or not terminal.is_file():
        raise ValueError("対象の terminal64.exe を選んでください。")
    account = values["account"].strip()
    server = values["server"].strip()
    if (
        not account.isascii()
        or not account.isdecimal()
        or int(account) <= 0
        or not server
    ):
        raise ValueError("口座番号とサーバー名を入力してください。")
    symbols = {}
    for key, symbol in settings.symbols.items():
        name = values[key].strip()
        if not name:
            raise ValueError("両銘柄のMT5シンボル名を入力してください。")
        symbols[key] = replace(symbol, broker_symbol=name)
    source = MT5Source(
        terminal.resolve(),
        int(account),
        server,
        clock_periods(clock_text),
        settings.rules,
    )
    return DiagnosticService(source, replace(settings, symbols=symbols), history)


def saved_connection_service(path, settings, history):
    saved = load_preferences(path)
    if not saved:
        return None
    return connection_service(saved, saved["clock"], settings, history)


class ConnectionDialog:
    def __init__(self, root, settings, history, on_connect):
        path = preferences_path()
        try:
            saved = load_preferences(path)
            load_message = ""
        except (OSError, ValueError):
            saved = {}
            load_message = (
                "保存済みの接続設定を読み込めません。設定を入力してください。"
            )
        self.window = window = tk.Toplevel(root)
        window.title("MT5接続設定")
        window.transient(root)
        window.grab_set()
        window.bind("<Escape>", lambda _event: window.destroy())
        form = ttk.Frame(window, padding=16)
        form.pack(fill="both", expand=True)
        form.columnconfigure(1, weight=1)
        form.rowconfigure(7, weight=1)
        self.values = {}
        for row, (key, label, initial) in enumerate(
            (
                ("terminal", "MT5端末", ""),
                ("account", "口座番号", ""),
                ("server", "サーバー名", ""),
                (
                    "USTEC",
                    "USTECのMT5シンボル",
                    settings.symbols["USTEC"].broker_symbol,
                ),
                (
                    "JP225",
                    "JP225のMT5シンボル",
                    settings.symbols["JP225"].broker_symbol,
                ),
            )
        ):
            ttk.Label(form, text=label).grid(row=row, column=0, sticky="w", pady=3)
            value = self.values[key] = tk.StringVar(
                master=window, value=saved.get(key, initial)
            )
            ttk.Entry(form, textvariable=value, width=46).grid(
                row=row, column=1, sticky="ew", padx=8
            )
        ttk.Button(form, text="参照…", command=self.browse).grid(row=0, column=2)
        ttk.Label(
            form, text="時計設定  1行につき「開始UTC,終了UTC,オフセット秒」"
        ).grid(row=5, column=0, columnspan=3, sticky="w", pady=(12, 0))
        ttk.Label(
            form,
            text="例（UTC一致を確認済みの場合）  2026-11-01T00:00:00Z,2027-01-01T00:00:00Z,0",
        ).grid(row=6, column=0, columnspan=3, sticky="w")
        self.clock = tk.Text(form, width=64, height=4, wrap="none")
        self.clock.insert("1.0", saved.get("clock", ""))
        self.clock.grid(row=7, column=0, columnspan=3, sticky="nsew", pady=(4, 8))
        self.error = tk.StringVar(master=window, value=load_message)
        ttk.Label(form, textvariable=self.error, wraplength=550).grid(
            row=8, column=0, columnspan=3, sticky="w"
        )

        def connect():
            values = {key: value.get() for key, value in self.values.items()}
            clock = self.clock.get("1.0", "end")
            try:
                service = connection_service(values, clock, settings, history)
            except (OSError, ValueError) as error:
                self.error.set(
                    str(error)
                    if isinstance(error, ValueError)
                    else "端末のパスを確認してください。"
                )
                return
            try:
                save_preferences(path, values, clock)
            except OSError:
                messagebox.showwarning(
                    "MT5接続設定",
                    "今回の設定で診断を開始します。接続設定を保存できませんでした。",
                    parent=window,
                )
            window.destroy()
            on_connect(service)

        ttk.Button(form, text="キャンセル", command=window.destroy).grid(
            row=9, column=1, sticky="e", padx=8
        )
        ttk.Button(form, text="接続して診断", command=connect).grid(row=9, column=2)

    def browse(self):
        path = filedialog.askopenfilename(
            parent=self.window,
            title="MT5端末を選択",
            filetypes=[("MT5端末", "terminal64.exe")],
        )
        if path:
            self.values["terminal"].set(path)
