import argparse
import logging
import os
import tkinter as tk
import tomllib
from concurrent.futures import ThreadPoolExecutor
from logging.handlers import RotatingFileHandler
from pathlib import Path
from tkinter import ttk
from zoneinfo import ZoneInfo

from .config import load_settings
from .connection_dialog import ConnectionForm, saved_connection_service
from .connection_preferences import preferences_path
from .csv_source import CSVSource, timestamp
from .mt5_source import ClockPeriod, MT5Source
from .realtime_view import STATUS, RealtimeView, ScrollPane, price, ratio
from .service import DiagnosticService
from .storage import History

JST = ZoneInfo("Asia/Tokyo")


def local_time(value):
    return value.astimezone(JST).strftime("%Y-%m-%d %H:%M:%S JST")


def direction_text(direction):
    score = (
        f"{direction.score} / 100  {direction.grade}"
        if direction.score is not None
        else "― / 100"
    )
    lines = [
        score,
        f"状態  {STATUS[direction.status]}",
        f"エントリー  {price(direction.entry)}    SL  {price(direction.stop)}",
    ]
    if not direction.targets:
        lines.append("TP ―    RR ―")
    for index, target in enumerate(direction.targets):
        label = "主要TP" if index == 0 else f"代替TP {index}"
        break_even = "―" if target.break_even is None else f"{target.break_even:.1%}"
        lines.append(
            f"{label}  {price(target.price)}    RR {ratio(target.rr)}    理論損益分岐 {break_even}"
        )
        if target.obstacles:
            levels = ", ".join(price(level) for level in target.obstacles)
            lines.append(
                f"  途中の支持抵抗帯 {levels}  強度 {target.obstacle_strength:.2f}"
            )
    for item in direction.components:
        lines.extend(("", f"{item.name}  {item.points:.1f} / {item.maximum:g}"))
        lines.extend(
            f"  {part.points:.1f}/{part.maximum:.1f}  {part.criterion}  [{part.observed}]"
            for part in item.evidence
        )
    if direction.warnings:
        lines.extend(
            ("", "警告・注意事項", *(f"  {warning}" for warning in direction.warnings))
        )
    return "\n".join(lines)


class Dashboard:
    def __init__(self, root, service=None, *, settings=None, history=None):
        self.root = root
        self.service = service
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.generation = 0
        self.settings = settings
        self.history = history
        self.has_diagnosis = False
        self.active_warnings = set()
        root.title("MT5 エントリー診断")
        max_width, max_height = root.maxsize()
        root.geometry(f"{min(1440, max_width)}x{min(960, max_height)}")
        root.minsize(720, 475)
        header = ttk.Frame(root, padding=12)
        header.pack(fill="x")
        ttk.Label(header, text="銘柄").pack(side="left")
        self.symbol = tk.StringVar(value="USTEC（US100）")
        selector = ttk.Combobox(
            header,
            textvariable=self.symbol,
            state="readonly",
            values=("USTEC（US100）", "JP225"),
            width=16,
        )
        selector.pack(side="left", padx=8)
        selector.bind("<<ComboboxSelected>>", self.switch)
        self.button = ttk.Button(
            header, text="手動更新", command=lambda: self.refresh(True)
        )
        self.button.pack(side="left")
        if settings is not None:
            self.setup = ttk.Button(
                header, text="MT5接続設定", command=self.configure_connection
            )
            self.setup.pack(side="left", padx=8)
        if service is None:
            self.button.state(["disabled"])
        self.summary = tk.StringVar(
            value="データ未取得"
            if service
            else "データ未取得  MT5接続設定を入力してください"
        )
        self.update_notice = tk.StringVar()
        ttk.Label(root, textvariable=self.update_notice, padding=(12, 0)).pack(fill="x")
        ttk.Label(root, textvariable=self.summary, padding=(12, 0, 12, 8)).pack(
            fill="x"
        )
        self.tabs = ttk.Notebook(root)
        self.tabs.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.realtime = RealtimeView(self.tabs)
        self.tabs.add(self.realtime, text="リアルタイム診断")
        details = ttk.Frame(self.tabs)
        self.tabs.add(details, text="診断詳細")
        self.settings_tab = ScrollPane(self.tabs)
        self.tabs.add(self.settings_tab, text="設定")
        self.connection_form = None
        if settings is not None:
            self.connection_form = ConnectionForm(
                self.settings_tab.content, settings, history, self.activate_connection
            )
            self.connection_form.pack(fill="x")
        panes = ttk.Panedwindow(details, orient="horizontal")
        panes.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.views = []
        for name in ("BUY", "SELL"):
            pane = ttk.LabelFrame(panes, text=name, padding=8)
            view = tk.Text(
                pane, width=45, wrap="word", state="disabled", padx=6, pady=6
            )
            scroll = ttk.Scrollbar(pane, orient="vertical", command=view.yview)
            view.configure(yscrollcommand=scroll.set)
            scroll.pack(side="right", fill="y")
            view.pack(fill="both", expand=True)
            panes.add(pane, weight=1)
            self.views.append(view)
        log_frame = ttk.LabelFrame(details, text="更新ログ", padding=6)
        log_frame.pack(fill="x", padx=12, pady=(0, 12))
        self.logs = tk.Text(log_frame, height=6, wrap="word", state="disabled")
        log_scroll = ttk.Scrollbar(
            log_frame, orient="vertical", command=self.logs.yview
        )
        self.logs.configure(yscrollcommand=log_scroll.set)
        log_scroll.pack(side="right", fill="y")
        self.logs.pack(fill="x", expand=True)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(
            0,
            self.start_saved_connection
            if service is None
            else lambda: self.refresh(True),
        )
        root.after(5000, self.poll)

    def set_text(self, view, value):
        if view.get("1.0", "end-1c") == value:
            return
        position = view.yview()[0] if value else 0
        view.configure(state="normal")
        view.delete("1.0", "end")
        view.insert("1.0", value)
        view.configure(state="disabled")
        view.yview_moveto(position)

    def append_log(self, message):
        self.logs.configure(state="normal")
        self.logs.insert("end", message + "\n")
        if int(self.logs.index("end-1c").split(".")[0]) > 300:
            self.logs.delete("1.0", "101.0")
        self.logs.configure(state="disabled")
        self.logs.see("end")

    def switch(self, _event):
        if self.service is None:
            return
        self.generation += 1
        self.clear_diagnosis("銘柄の診断を更新中")
        self.refresh(True)

    def clear_diagnosis(self, message):
        self.has_diagnosis = False
        self.active_warnings.clear()
        self.update_notice.set("")
        self.summary.set(f"データ未取得  {message}")
        self.realtime.show(None, ())
        self.realtime.canvas.yview_moveto(0)
        for view in self.views:
            self.set_text(view, "")

    def poll(self):
        self.refresh(False)
        self.root.after(5000, self.poll)

    def start_saved_connection(self):
        try:
            service = saved_connection_service(
                preferences_path(), self.settings, self.history
            )
        except (OSError, ValueError):
            self.configure_connection()
            self.connection_form.error.set("保存済みの設定を確認し、接続してください。")
            return
        if service is None:
            self.configure_connection()
        else:
            self.activate_connection(service)

    def configure_connection(self):
        self.tabs.select(self.settings_tab)

    def activate_connection(self, service):
        self.service = service
        self.tabs.select(0)
        self.clear_diagnosis("MT5に接続して診断中")
        self.refresh(True)

    def refresh(self, manual):
        if self.service is None or self.pending is not None:
            return
        symbol = "JP225" if self.symbol.get() == "JP225" else "USTEC"
        self.pending = self.executor.submit(self.service.update, symbol, manual=manual)
        self.button.state(["disabled"])
        if self.connection_form is not None:
            self.connection_form.connect_button.state(["disabled"])
        self.root.after(50, self.finish, self.generation)

    def finish(self, generation):
        if not self.pending.done():
            self.root.after(50, self.finish, generation)
            return
        completed, self.pending = self.pending, None
        self.button.state(["!disabled"])
        if self.connection_form is not None:
            self.connection_form.connect_button.state(["!disabled"])
        if generation != self.generation:
            self.refresh(True)
            return
        error = completed.exception()
        if error:
            logging.getLogger(__name__).error(
                "診断更新失敗 type=%s", type(error).__name__
            )
            reason = "診断更新に失敗しました。実行ログを確認してください"
            self.append_log(reason)
            if self.has_diagnosis:
                self.update_notice.set(f"{reason}。以下は前回の診断です")
            else:
                self.summary.set(reason)
            self.realtime.show_warnings((reason,))
            return
        update = completed.result()
        if update is not None:
            self.render_update(update)

    def render_update(self, update):
        result = update.result
        warnings = list(result.warnings)
        for direction in (result.buy, result.sell):
            warnings.extend(
                f"{direction.side}  {warning}"
                for warning in direction.warnings
                if warning not in result.warnings
            )
        if update.storage_warning:
            warnings.append(update.storage_warning)
        for warning in dict.fromkeys(warnings):
            if warning not in self.active_warnings:
                self.append_log(
                    f"{local_time(result.at)}  {result.broker_symbol}  {warning}"
                )
        self.active_warnings = set(warnings)
        has_details = bool(result.buy.components or result.sell.components)
        if self.has_diagnosis and not has_details:
            self.update_notice.set(
                f"最新の診断不可 {local_time(result.at)}  前回の診断を表示中"
            )
            self.realtime.show_warnings(warnings)
            return
        self.has_diagnosis = has_details
        self.update_notice.set(
            "参考診断  最終気配の時点で評価した結果です" if result.reference else ""
        )
        quote = result.quote
        current = (
            f"Bid {price(quote.bid)} / Ask {price(quote.ask)}"
            if quote
            else "気配値なし"
        )
        bars = " | ".join(
            f"{frame} {local_time(instant)}"
            for frame, instant in result.closed_at.items()
        )
        history = (
            f"履歴 #{update.record_id}"
            if update.record_id is not None
            else "履歴未保存"
        )
        self.summary.set(
            f"{result.broker_symbol}  {current}  {STATUS[result.status]}  {history}\n"
            f"診断 {local_time(result.at)}    確定足 {bars or '―'}"
        )
        for view, direction in zip(self.views, (result.buy, result.sell)):
            self.set_text(view, direction_text(direction))
        self.realtime.show(result, warnings)

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def source_from_args(args, settings):
    if args.csv is not None:
        return CSVSource(args.csv)
    with args.clock_profile.open("rb") as stream:
        profile = tomllib.load(stream)
    periods = tuple(
        ClockPeriod(
            timestamp(row["start"]), timestamp(row["end"]), row["offset_seconds"]
        )
        for row in profile["periods"]
    )
    account = int(os.environ["ENTRY_DIAGNOSTICS_MT5_ACCOUNT"])
    server = os.environ["ENTRY_DIAGNOSTICS_MT5_SERVER"]
    if not args.terminal.is_file() or account <= 0 or not server.strip():
        raise ValueError("端末または照合設定が不正です")
    return MT5Source(args.terminal.resolve(), account, server, periods, settings.rules)


def main():
    parser = argparse.ArgumentParser(description="MT5 / CSV エントリー診断")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--csv", type=Path)
    source.add_argument("--terminal", type=Path)
    parser.add_argument("--clock-profile", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--db", type=Path, default=Path("runtime/diagnostics.sqlite3"))
    args = parser.parse_args()
    if args.terminal and not args.clock_profile:
        parser.error("MT5接続には --clock-profile が必要です")
    try:
        settings = load_settings(args.config)
        market = source_from_args(args, settings) if args.csv or args.terminal else None
        args.db.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            args.db.with_name("entry_diagnostics.log"),
            maxBytes=1_000_000,
            backupCount=3,
            encoding="utf-8",
        )
    except (OSError, KeyError, TypeError, ValueError):
        parser.error(
            "設定・時刻プロファイル・端末・照合環境変数・DBディレクトリを確認してください"
        )
    logging.basicConfig(
        level=logging.INFO,
        handlers=[handler],
        format="%(asctime)s %(levelname)s %(message)s",
    )
    try:
        root = tk.Tk()
    except tk.TclError:
        parser.exit(
            1,
            "GUIを起動できません。PythonのTcl/TkとWindowsのデスクトップ環境を確認してください。\n",
        )
    history = History(args.db)
    if market is None:
        Dashboard(root, settings=settings, history=history)
    else:
        Dashboard(
            root,
            DiagnosticService(market, settings, history),
            settings=settings,
            history=history,
        )
    root.mainloop()
