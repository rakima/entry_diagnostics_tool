import tkinter as tk
from dataclasses import asdict
from tkinter import ttk
from zoneinfo import ZoneInfo

from .display_numbers import price_label
from .display_widgets import MetricRow, RatioBar
from .price_position_map import PricePositionMap
from .realtime_view import ScrollPane
from .reference_display import level_origin, numbered_levels

JST = ZoneInfo("Asia/Tokyo")
STATE = {
    "available": "利用可",
    "reference": "参考",
    "partial": "一部利用可",
    "unavailable": "診断不可",
}
ARRAY = {"ascending": "上昇配列", "descending": "下降配列", "mixed": "混在"}
UPDATE = {"higher": "切り上げ", "lower": "切り下げ", "equal": "同値"}
REASONS = {
    "symbol_mismatch": "銘柄不一致",
    "non_utc_time": "時刻がUTCではありません",
    "invalid_quote": "不正な気配値",
    "crossed_quote": "AskがBid未満",
    "future_quote": "気配が未来時刻",
    "stale_quote": "気配が古いため参考時点",
    "unverified_bid_basis": "Bid足を確認できません",
    "invalid_event_risk": "経済イベント情報が不正",
    "event_risk_unknown": "経済イベント未確認",
    "event_risk_risk": "経済イベントの注意あり",
    "non_utc_bar": "足の時刻がUTCではありません",
    "overlapping_bars": "足に重複・重なり",
    "invalid_ohlc": "OHLC不正",
    "insufficient_bars": "確定足不足",
    "stale_bars": "確定足が古い",
    "nonfinite_indicator": "指標計算が非有限",
    "bar_gaps": "足間隔に空き",
    "daily_break_carry": "日次休場前の確定足を使用",
    "zero_or_invalid_atr_baseline": "比較用ATR未算出",
    "insufficient_swings_for_update": "更新判定に必要なスイング不足",
    "m5_atr_unavailable": "M5の有効ATRなし",
    "no_confirmed_structure": "確定構造なし",
    "invalid_tick_size": "ティックサイズ不正",
    "excessive_spread": "スプレッドが許容範囲を超過",
    "spread_atr_unavailable": "スプレッド/ATR未算出",
    "invalid_reference_arithmetic": "参考価格計算の範囲外",
    "no_valid_stop": "有効なSL候補なし",
    "no_valid_target": "有効なTP候補なし",
    "structure_on_wrong_side": "構造位置が入口方向と不整合",
    "invalid_exit_position": "丸め後価格が同値・逆位置または不正",
    "invalid_input": "損益計算の入力不正",
    "invalid_price_order": "損益計算の価格順序不正",
    "nonfinite_payoff": "損益計算の範囲外",
    "nonpositive_reward": "追加コスト控除後の利益幅が非正",
}


def instant(value):
    return value.astimezone(JST).strftime("%m/%d %H:%M:%S JST") if value else "―"


def number(value, *, exact=False):
    if value is None:
        return "―"
    return str(value) if exact else f"{value:.6g}"


def reason_text(codes):
    return "、".join(REASONS.get(code, code) for code in codes)


def state_text(availability):
    explanation = reason_text(availability.reasons)
    return (
        f"{STATE[availability.state]}｜{explanation}"
        if explanation
        else STATE[availability.state]
    )


def swing_identity(swing):
    return swing.frame, swing.high, swing.opened, swing.confirmed, swing.price


def level_key(level, bands):
    # Zone indexes are result-local. Confirm member identity before carrying a selection.
    head, separator, zone = level.origin.rpartition("zone-")
    members = ()
    if separator:
        band = bands[int(zone)]
        members = tuple(swing_identity(swing) for swing in band.members)
    return head if separator else level.origin, level.structure_price, members


def flexible_label(parent, **kwargs):
    label = ttk.Label(parent, justify="left", **kwargs)
    label.bind(
        "<Configure>", lambda event: label.configure(wraplength=max(1, event.width - 4))
    )
    return label


class DirectionPanel(ttk.LabelFrame):
    def __init__(self, parent, side):
        super().__init__(parent, text=f"{side} 参考取引条件", padding=10)
        self.columnconfigure(1, weight=1)
        self.heading = tk.StringVar(master=self)
        self.output = tk.StringVar(master=self)
        self.notice = tk.StringVar(master=self)
        flexible_label(self, textvariable=self.heading).grid(
            row=0, columnspan=2, sticky="ew"
        )
        self.selectors = {}
        self.options = {}
        self.names = {}
        self.keys = {}
        self.on_selection = None
        self.direction = None
        self.bands = ()
        self.cost = None
        self.payoff = None
        self.initialized = set()
        for row, kind in enumerate(("SL", "TP"), start=1):
            ttk.Label(self, text=kind).grid(row=row, column=0, sticky="w", padx=(0, 8))
            combo = self.selectors[kind] = ttk.Combobox(
                self, state="readonly", width=24
            )
            combo.grid(row=row, column=1, sticky="ew", pady=2)
            combo.bind(
                "<<ComboboxSelected>>", lambda event, kind=kind: self.choose(kind)
            )
        flexible_label(self, textvariable=self.notice, foreground="#8a4412").grid(
            row=3, columnspan=2, sticky="ew"
        )
        self.metrics = MetricRow(self, ("損失幅", "利益幅", "RR", "理論損益分岐勝率"))
        self.metrics.grid(row=4, columnspan=2, sticky="ew")
        flexible_label(self, textvariable=self.output).grid(
            row=5, columnspan=2, sticky="ew", pady=(4, 0)
        )

    def choose(self, kind):
        index = self.selectors[kind].current()
        self.keys[kind] = (
            level_key(self.options[kind][index], self.bands) if index >= 0 else None
        )
        self.notice.set("")
        self.render_payoff()
        if self.on_selection:
            self.on_selection()

    def show(self, direction, bands, cost, *, atr=None, tick=None):
        self.direction, self.bands, self.cost = direction, bands, cost
        if direction is None:
            self.initialized.clear()
            self.keys.clear()
            self.notice.set("")
            self.heading.set("データ未取得")
        else:
            self.heading.set(
                f"入口 {direction.entry_side} {number(direction.entry, exact=True)}  ／  出口 {direction.exit_side}"
                + (
                    f"（想定スプレッド {number(direction.assumed_exit_spread)}）"
                    if direction.assumed_exit_spread is not None
                    else ""
                )
            )
        lost = []
        self.names.clear()
        for kind in ("SL", "TP"):
            combo = self.selectors[kind]
            named = numbered_levels(direction, kind) if direction else ()
            options = self.options[kind] = [level for _, level in named]
            self.names.update({level.id: name for name, level in named})
            labels = [
                f"{name} | {price_label(level.exit_price, tick)} | 距離 {number(level.distance)}"
                + (
                    f" | {number(level.distance / atr)} ATR"
                    if atr and atr > 0
                    else " | ― ATR"
                )
                + f" | {level_origin(level, bands)}"
                for name, level in named
            ]
            if tuple(combo["values"]) != tuple(labels):
                combo.configure(values=labels)
            key = self.keys.get(kind)
            matches = [
                index
                for index, level in enumerate(options)
                if level_key(level, bands) == key
            ]
            if len(matches) == 1:
                combo.current(matches[0])
            elif kind not in self.initialized and options:
                self.initialized.add(kind)
                combo.current(0)
                self.keys[kind] = level_key(options[0], bands)
            else:
                combo.set("")
                if key is not None:
                    lost.append(kind)
                    self.keys[kind] = None
        if lost:
            self.notice.set(
                f"{'・'.join(lost)}の候補が変わりました。選択し直してください。"
            )
        self.render_payoff()

    def selected_levels(self):
        return {
            kind: self.options[kind][index]
            for kind, combo in self.selectors.items()
            if (index := combo.current()) >= 0
        }

    def render_payoff(self):
        if self.direction is None:
            self.payoff = None
            self.metrics.show("―", "―", "―", "―")
            self.output.set("")
            return
        selected = self.selected_levels()
        lines = [
            f"{self.names[level.id]}  出口 {price_label(level.exit_price)}  ／  {level_origin(level, self.bands)}"
            for kind, level in selected.items()
        ]
        pair = None
        if len(selected) == 2:
            pair = next(
                (
                    pair
                    for pair in self.direction.pairs
                    if (pair.stop_id, pair.target_id)
                    == (selected["SL"].id, selected["TP"].id)
                ),
                None,
            )
        payoff = self.payoff = pair.payoff if pair else None
        rate = (
            f"{payoff.break_even:.2%}"
            if payoff and payoff.break_even is not None
            else "―"
        )
        self.metrics.show(
            number(payoff.loss if payoff else None),
            number(payoff.reward if payoff else None),
            number(payoff.rr if payoff else None),
            rate,
        )
        lines.append(f"追加往復コスト {number(self.cost)}")
        codes = (
            *self.direction.reasons,
            *((payoff.reason,) if payoff and payoff.reason else ()),
        )
        if codes:
            lines.append(reason_text(codes))
        elif not pair:
            lines.append("SLとTPを選択してください")
        self.output.set("\n".join(lines))


class MarketView(ScrollPane):
    def __init__(self, parent):
        super().__init__(parent)
        box = self.content
        self.result = None
        self.price_heading = tk.StringVar(master=self, value="価格・取引コスト")
        quote_box = ttk.LabelFrame(box, padding=10)
        quote_box.configure(
            labelwidget=ttk.Label(quote_box, textvariable=self.price_heading)
        )
        quote_box.pack(fill="x", padx=8, pady=4)
        self.quote_metrics = MetricRow(
            quote_box, ("Bid", "Ask", "スプレッド", "データ状態")
        )
        self.quote_metrics.pack(fill="x")
        self.prices = tk.StringVar(master=self, value="―")
        flexible_label(quote_box, textvariable=self.prices).pack(fill="x")
        frame = ttk.LabelFrame(box, text="マルチタイムフレーム", padding=10)
        frame.pack(fill="x", padx=8, pady=4)
        self.columns = []
        self.cells = {}
        self.array_labels = {}
        for col, title in enumerate(
            (
                "時間足",
                "EMA配列",
                "EMA差",
                "ATR",
                "RSI",
                "確定足 JST",
                "状態",
                "高値／安値更新",
            )
        ):
            frame.columnconfigure(col, weight=1)
            label = ttk.Label(frame, text=title, foreground="#294f70")
            label.grid(row=0, column=col, sticky="w", padx=3)
            self.columns.append(label)
        for row, timeframe in enumerate(("M5", "M15", "H1"), start=1):
            ttk.Label(frame, text=timeframe).grid(row=row, column=0, sticky="w")
            for col in range(1, 8):
                var = self.cells[timeframe, col] = tk.StringVar(master=self, value="―")
                label = flexible_label(frame, textvariable=var)
                if col == 1:
                    self.array_labels[timeframe] = label
                label.grid(row=row, column=col, sticky="ew", padx=3, pady=3)
        levels = ttk.Frame(box)
        self.levels = levels
        self.panels = {side: DirectionPanel(levels, side) for side in ("BUY", "SELL")}
        self.stacked = None
        levels.bind("<Configure>", lambda event: self.arrange_panels(event.width))
        self.arrange_panels(0)
        self.price_map = PricePositionMap(box, self.panels, self.toggle_lists)
        self.price_map.pack(fill="x", padx=8, pady=4)
        for panel in self.panels.values():
            panel.on_selection = self.price_map.render
        volatility_box = ttk.LabelFrame(box, text="ボラティリティ", padding=10)
        volatility_box.pack(fill="x", padx=8, pady=4)
        self.vol_metrics = MetricRow(
            volatility_box, ("M5 ATR", "M5 ATR相対水準", "M5 TR/前回ATR")
        )
        self.vol_metrics.pack(fill="x")
        self.vol_ratio_bar = RatioBar(volatility_box)
        self.vol_ratio_bar.pack(fill="x", pady=3)
        self.volatility = tk.StringVar(master=self, value="―")
        flexible_label(volatility_box, textvariable=self.volatility).pack(fill="x")
        self.structure = self.section(box, "価格構造・Bidからの距離")
        self.warnings = self.section(box, "データ品質・注意事項")

    def toggle_lists(self):
        if self.levels.winfo_manager():
            self.levels.pack_forget()
        else:
            self.levels.pack(fill="x", padx=8, pady=4, after=self.price_map)

    def arrange_panels(self, width):
        stacked = width < 950
        if stacked == self.stacked:
            return
        self.stacked = stacked
        parent = self.panels["BUY"].master
        parent.columnconfigure(0, weight=1, uniform="" if stacked else "direction")
        parent.columnconfigure(
            1, weight=0 if stacked else 1, uniform="" if stacked else "direction"
        )
        for index, panel in enumerate(self.panels.values()):
            panel.grid(
                row=index if stacked else 0,
                column=0 if stacked else index,
                sticky="nsew",
                padx=2,
                pady=2,
            )

    def section(self, parent, title):
        frame = ttk.LabelFrame(
            parent, text=title if isinstance(title, str) else "", padding=10
        )
        if not isinstance(title, str):
            frame.configure(labelwidget=ttk.Label(frame, textvariable=title))
        frame.pack(fill="x", padx=8, pady=4)
        variable = tk.StringVar(master=self, value="―")
        flexible_label(frame, textvariable=variable).pack(fill="x")
        return variable

    def mark_previous(self):
        self.price_map.show(self.result, previous=True)
        self.price_heading.set("前回の価格・取引コスト")
        self.quote_metrics.metrics["データ状態"].set("前回結果")

    def show(self, result, *, bars=()):
        self.result = result
        title = "価格・取引コスト"
        if result is not None:
            title = (
                "参考時点の価格・取引コスト"
                if result.reference
                else "CSV評価時点の価格・取引コスト"
                if result.source == "csv"
                else "取得時の価格・取引コスト"
            )
        self.price_heading.set(title)
        if result is None:
            self.quote_metrics.show("―", "―", "―", "未取得")
            self.vol_metrics.show("―", "―", "―")
            self.vol_ratio_bar.show(None)
            for var in (
                self.prices,
                self.structure,
                self.volatility,
                self.warnings,
                *self.cells.values(),
            ):
                var.set("―")
            for panel in self.panels.values():
                panel.show(None, (), None)
            self.price_map.show(None)
            return
        settings = result.settings
        headers = (
            f"EMA差 · {settings.slope_bars}本",
            f"ATR{settings.atr_period}",
            f"RSI{settings.rsi_period}",
        )
        for col, title in zip((2, 3, 4), headers):
            self.columns[col].configure(text=title)
        quote, cost = result.quote, result.costs
        self.quote_metrics.show(
            price_label(quote.bid if quote else None, cost.tick_size),
            price_label(quote.ask if quote else None, cost.tick_size),
            number(cost.spread),
            STATE[result.availability.state],
        )
        m5 = result.frames[0]
        self.vol_metrics.show(number(m5.atr), number(m5.atr_ratio), number(m5.tr_ratio))
        self.vol_ratio_bar.show(m5.atr_ratio)
        self.prices.set(
            f"スプレッド/ATR {number(cost.spread_atr)}  ／  ティック {number(cost.tick_size)}"
            f"  ／  追加往復コスト {number(cost.extra_cost)}  ／  {state_text(cost.availability)}"
        )
        structure, volatility, quality = [], [], []
        for frame in result.frames:
            self.array_labels[frame.frame].configure(
                foreground={"ascending": "#216f87", "descending": "#945b32"}.get(
                    frame.arrangement, "#405b72"
                )
            )
            values = (
                ARRAY.get(frame.arrangement, "―"),
                " / ".join(map(number, frame.ema_change)) or "―",
                number(frame.atr),
                number(frame.rsi),
                instant(frame.closed_at),
                STATE[frame.availability.state],
                f"{UPDATE.get(frame.high_update, '―')} / {UPDATE.get(frame.low_update, '―')}",
            )
            for col, value in enumerate(values, start=1):
                self.cells[frame.frame, col].set(value)
            quality.append(
                f"{frame.frame}  {state_text(frame.availability)}  空白 {frame.gaps}件  {instant(frame.closed_at)}"
            )
            structure.append(
                f"{frame.frame}  高値 {number(frame.high)}（{UPDATE.get(frame.high_update, '―')}）  安値 {number(frame.low)}（{UPDATE.get(frame.low_update, '―')}）"
            )
            for high in (True, False):
                swing = next(
                    (value for value in reversed(frame.swings) if value.high == high),
                    None,
                )
                if swing:
                    structure.append(
                        f"  確定{'高値' if high else '安値'} {number(swing.price)}  Bid差 {number(swing.bid_distance)}  確認 {instant(swing.confirmed)}"
                    )
            volatility.append(
                f"{frame.frame}  ATR {number(frame.atr)}  相対ATR {number(frame.atr_ratio)}  TR/前回ATR {number(frame.tr_ratio)}  1・3・5本差 {' / '.join(map(number, frame.close_changes)) or '―'}"
            )
        closest = sorted(
            result.bands,
            key=lambda band: (
                abs(band.bid_distance)
                if band.bid_distance is not None
                else float("inf")
            ),
        )
        structure.extend(
            f"帯 {number(b.low)} ～ {number(b.high)}  Bid差 {number(b.bid_distance)}  ATR比 {number(b.atr_distance)}"
            for b in closest[:4]
        )
        self.structure.set(
            "\n".join(
                [
                    state_text(result.structure_state),
                    *structure,
                    f"全{len(result.bands)}帯。全件は診断詳細。",
                ]
            )
        )
        self.volatility.set("\n".join(volatility))
        self.warnings.set("\n".join([state_text(result.availability), *quality]))
        for direction in result.directions:
            self.panels[direction.side].show(
                direction,
                result.bands,
                cost.extra_cost,
                atr=m5.atr,
                tick=cost.tick_size,
            )
        self.price_map.show(result, bars=bars)


def detail_text(result):
    lines = [
        f"{result.broker_symbol}  {result.source.upper()}  {state_text(result.availability)}",
        f"評価 {instant(result.evaluated_at)} ／ 使用時点 {instant(result.as_of)} ／ 足の価格基準 {result.price_basis}",
        f"客観診断エンジン {result.version}  計算規則 {result.rules_version}",
        "",
        "■ 適用設定",
        *(f"{key}  {value}" for key, value in asdict(result.settings).items()),
    ]
    for frame in result.frames:
        lines.extend(
            (
                "",
                f"■ {frame.frame}  {instant(frame.closed_at)}  {state_text(frame.availability)}",
                f"ATR {number(frame.atr)}  RSI {number(frame.rsi)}  足間隔の空き {frame.gaps}件",
                f"ATR相対 {number(frame.atr_ratio)}  TR/前回ATR {number(frame.tr_ratio)}",
            )
        )
        for period, ema, change, distance in zip(
            result.settings.ema_periods,
            frame.ema,
            frame.ema_change,
            frame.bid_minus_ema,
        ):
            lines.append(
                f"EMA{period}  {number(ema)}  期間差 {number(change)}  Bid−EMA {number(distance)}"
            )
        for swing in frame.swings:
            lines.append(
                f"{'高値' if swing.high else '安値'} {number(swing.price, exact=True)}  極値足 {instant(swing.opened)}  確認 {instant(swing.confirmed)}"
                f"  Bid差 {number(swing.bid_distance)}  ATR比 {number(swing.atr_distance)}"
            )
    lines.extend(("", "■ 支持抵抗帯", state_text(result.structure_state)))
    for index, band in enumerate(result.bands):
        lines.append(
            f"zone-{index}  {number(band.low)} ～ {number(band.high)}  Bid差 {number(band.bid_distance)}  ATR比 {number(band.atr_distance)}"
        )
        lines.extend(
            f"  {s.frame}  {'高値' if s.high else '安値'} {number(s.price, exact=True)}  極値足 {instant(s.opened)}  確認 {instant(s.confirmed)}"
            for s in band.members
        )
    lines.extend(
        (
            "",
            "■ 参考価格の計算",
            "RR＝利益幅÷損失幅。損益分岐勝率＝損失幅÷（損失幅＋利益幅）。",
            "価格側換算のスプレッドは損益幅へ再加算しません。",
        )
    )
    for side in result.directions:
        lines.append(
            f"{side.side}  {side.entry_side} → {side.exit_side}  SELL出口用の仮定 {number(side.assumed_exit_spread)}  {reason_text(side.reasons)}"
        )
        for level in (*side.stops, *side.targets):
            lines.append(
                f"  {level.id}  {level.origin}  構造 {number(level.structure_price, exact=True)}"
                f"  バッファ {number(level.buffer)} → {number(level.buffered_price, exact=True)}"
                f"  出口換算 {number(level.unrounded_exit, exact=True)} → 丸め {number(level.exit_price, exact=True)}"
                f"  {reason_text((level.reason,)) if level.reason else ''}"
            )
    return "\n".join(lines)
