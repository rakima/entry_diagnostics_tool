import argparse
import logging
import os
import sqlite3
import tkinter as tk
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from tkinter import ttk
from zoneinfo import ZoneInfo

from .comparison_view import ComparisonView
from .config import load_settings
from .connection_dialog import ConnectionForm, saved_connection_service
from .connection_preferences import preferences_path
from .csv_source import CSVSource, timestamp
from .market_chart import MarketChart
from .market_history import DEFAULT_PATH, MarketHistory
from .market_service import MarketService, MarketUpdate
from .market_view import STATE, MarketView, detail_text, flexible_label, reason_text
from .mt5_source import ClockPeriod, MT5Source
from .realtime_view import STATUS, ScrollPane, price, ratio
from .simulator import InputScope
from .simulator_view import SimulatorView
from .storage import History, serialize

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
        self.connection_generation = int(service is not None)
        self.settings = settings
        self.history = history
        self.displayed = None
        self.active_warnings = set()
        root.title("市場診断  |  MT5 / CSV")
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
        flexible_label(
            root, textvariable=self.update_notice, padding=(12, 2), foreground="#8a4412"
        ).pack(fill="x")
        flexible_label(root, textvariable=self.summary, padding=(12, 0, 12, 8)).pack(
            fill="x"
        )
        self.tabs = ttk.Notebook(root)
        self.tabs.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.realtime = MarketView(self.tabs)
        self.tabs.add(self.realtime, text="市場診断")
        self.chart = MarketChart(self.tabs, self.selected_reference_levels)
        self.tabs.add(self.chart, text="チャート")
        for panel in self.realtime.panels.values():
            panel.on_selection = self.refresh_reference_selection
        details = ttk.Frame(self.tabs)
        self.tabs.add(details, text="診断詳細")
        self.simulator = SimulatorView(self.tabs, self.selected_reference_levels)
        self.tabs.add(self.simulator, text="シミュレーター")
        self.comparison = ComparisonView(self.tabs, self.import_comparison)
        self.tabs.add(self.comparison, text="参考条件比較")
        self.simulator.set_market(self.input_scope(), None)
        self.settings_tab = ScrollPane(self.tabs)
        self.tabs.add(self.settings_tab, text="設定")
        self.connection_form = None
        if settings is not None:
            self.connection_form = ConnectionForm(
                self.settings_tab.content,
                settings,
                history,
                self.activate_connection,
                factory=MarketService,
            )
            self.connection_form.pack(fill="x")
        pane = ttk.Frame(details, padding=(8, 8))
        pane.pack(fill="both", expand=True)
        self.detail = tk.Text(
            pane,
            width=40,
            wrap="word",
            state="disabled",
            padx=10,
            pady=8,
            font="TkDefaultFont",
        )
        scroll = ttk.Scrollbar(pane, orient="vertical", command=self.detail.yview)
        self.detail.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.detail.pack(fill="both", expand=True)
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
        self.generation += 1
        self.clear_diagnosis("銘柄の診断を更新中")
        self.refresh(True)

    def clear_diagnosis(self, message):
        self.displayed = None
        self.simulator.set_market(self.input_scope(), None)
        self.comparison.show(self.input_scope(), None)
        self.active_warnings.clear()
        self.update_notice.set("")
        self.summary.set(f"データ未取得  {message}")
        self.realtime.show(None)
        self.chart.show(None, {})
        self.realtime.canvas.yview_moveto(0)
        self.set_text(self.detail, "")

    def poll(self):
        self.refresh(False)
        self.root.after(5000, self.poll)

    def start_saved_connection(self):
        try:
            service = saved_connection_service(
                preferences_path(), self.settings, self.history, factory=MarketService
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
        self.generation += 1
        self.connection_generation += 1
        self.service = service
        self.tabs.select(0)
        self.clear_diagnosis("MT5に接続して診断中")
        self.refresh(True)

    def refresh(self, manual):
        if self.service is None or self.pending is not None:
            return
        symbol = self.selected_symbol()
        self.pending = self.executor.submit(self.service.update, symbol, manual=manual)
        self.button.state(["disabled"])
        if self.displayed is None:
            self.summary.set("データ未取得  接続・取得を確認中")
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
            self.render_update(
                MarketUpdate(
                    self.service.source.name,
                    self.selected_symbol(),
                    datetime.now(UTC),
                    error="診断更新に失敗しました。実行ログを確認してください",
                )
            )
        else:
            update = completed.result()
            if update is not None:
                self.render_update(update)

    def selected_symbol(self):
        return "JP225" if self.symbol.get() == "JP225" else "USTEC"

    def input_scope(self):
        return InputScope(self.selected_symbol(), self.connection_generation)

    def import_comparison(self, result, side, row):
        if self.simulator.import_pair(result, side, row.stop, row.target):
            self.tabs.select(self.simulator)

    def refresh_reference_selection(self):
        self.realtime.price_map.render()
        self.chart.render()

    def selected_reference_levels(self, side, result):
        if self.realtime.result is result:
            return self.realtime.panels[side].selected_levels()
        return {}

    def render_update(self, update):
        result = update.result
        warnings = list(result.availability.reasons if result else ())
        messages = [reason_text((warning,)) for warning in warnings]
        failure = update.error
        if result is not None and result.quote is None:
            failure = reason_text(result.quote_state.reasons) or "気配値がありません"
        messages.extend(
            message for message in (failure, update.storage_warning) if message
        )
        fresh = set(messages)
        for message in dict.fromkeys(messages):
            if message not in self.active_warnings:
                self.append_log(
                    f"{local_time(update.updated_at)}  {update.symbol}  {message}"
                )
        self.active_warnings = fresh
        source = update.source.upper()
        updated = local_time(update.updated_at)
        warnings_text = update.storage_warning or ""
        if failure:
            self.simulator.set_market(self.input_scope(), None)
            self.comparison.show(self.input_scope(), None)
            previous = self.displayed
            self.update_notice.set(
                f"最新の取得・診断失敗  {updated}  {failure}"
                + (f"\n{warnings_text}" if warnings_text else "")
            )
            if (
                previous is not None
                and previous.symbol == update.symbol
                and previous.source == update.source
            ):
                self.realtime.mark_previous()
                self.chart.show(previous, self.chart.frames, previous=True)
                self.summary.set(
                    f"{previous.broker_symbol}  {source}  診断不可｜前回結果（現在値ではありません）\n"
                    f"前回診断 {local_time(previous.as_of)}  気配 {local_time(previous.quote.time)}"
                )
            else:
                self.realtime.show(None)
                self.chart.show(None, {})
                self.set_text(self.detail, "")
                self.displayed = None
                self.summary.set(
                    f"{update.symbol}  {source}  診断不可｜利用できる前回結果なし"
                )
            return
        self.displayed = result
        self.update_notice.set(warnings_text)
        age = (
            update.updated_at - result.quote.time
            if update.source == "mt5"
            else result.evaluated_at - result.quote.time
        )
        if result.reference:
            basis = f"参考時点 {local_time(result.as_of)}"
        elif update.source == "csv":
            basis = f"CSV評価時点 {local_time(result.as_of)}"
        else:
            basis = "取得時の気配"
        history = (
            f"直近保存 #{update.history_id}"
            if update.history_id is not None
            else "履歴未保存"
        )
        connection = "MT5照合済み" if update.source == "mt5" else "ファイル取得済み"
        self.summary.set(
            f"{result.broker_symbol}  {source}  {connection}  {STATE[result.availability.state]}  ／  {basis}\n"
            f"最新更新 {updated}  ／  気配 {local_time(result.quote.time)}  経過 {age.total_seconds():+.1f}秒  ／  {history}"
        )
        m5 = update.charts.get("M5")
        self.realtime.show(result, bars=m5.bars if m5 else ())
        self.chart.show(result, update.charts)
        self.simulator.set_market(self.input_scope(), result)
        self.comparison.show(self.input_scope(), result)
        self.set_text(self.detail, detail_text(result))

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
    return MT5Source(
        args.terminal.resolve(),
        account,
        server,
        periods,
        settings.rules,
        allow_partial=True,
    )


def main():
    parser = argparse.ArgumentParser(description="MT5 / CSV エントリー診断")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--csv", type=Path)
    source.add_argument("--terminal", type=Path)
    parser.add_argument("--clock-profile", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("runtime/diagnostics.sqlite3"),
        help="旧採点履歴DB（--replay 用）",
    )
    parser.add_argument(
        "--replay",
        type=int,
        metavar="ID",
        help="旧採点履歴をオフラインで再計算しJSON出力",
    )
    parser.add_argument(
        "--market-db", type=Path, default=DEFAULT_PATH, help="客観診断履歴DB"
    )
    args = parser.parse_args()
    if args.replay is not None:
        if args.csv or args.terminal or not args.db.is_file():
            parser.error(
                "--replay には既存の旧DBを指定してください。価格取得とは併用できません"
            )
        try:
            print(serialize(asdict(History(args.db).replay(args.replay))))
        except (OSError, ValueError, sqlite3.Error) as error:
            parser.error(f"旧履歴の再計算に失敗しました（{type(error).__name__}）")
        return
    if args.market_db.resolve() == args.db.resolve():
        parser.error("旧DBと客観診断DBに別のパスを指定してください")
    if args.terminal and not args.clock_profile:
        parser.error("MT5接続には --clock-profile が必要です")
    try:
        settings = load_settings(args.config)
        market = source_from_args(args, settings) if args.csv or args.terminal else None
        args.market_db.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            args.market_db.with_name("entry_diagnostics.log"),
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
    history = MarketHistory(args.market_db)
    if market is None:
        Dashboard(root, settings=settings, history=history)
    else:
        Dashboard(
            root,
            MarketService(market, settings, history),
            settings=settings,
            history=history,
        )
    root.mainloop()
