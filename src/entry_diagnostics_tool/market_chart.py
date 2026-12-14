import tkinter as tk
from datetime import timedelta
from math import isfinite
from tkinter import font, ttk

from .chart_model import gap_indices, place_labels, plot_geometry, reference_lines
from .display_numbers import axis_price, price_label
from .market_view import JST, flexible_label, state_text
from .model import FRAMES
from .realtime_view import ScrollPane
from .reference_display import numbered_levels

EMA_COLORS = ("#2e73b8", "#a66315", "#7852a5")
LEVEL_COLORS = {
    "entry": "#5e6596",
    "SL": "#af6138",
    "TP": "#236c81",
    "structure": "#667787",
}
INK = "#172c42"
MUTED = "#516981"


def metric(value):
    return "―" if value is None else f"{value:.6g}"


def local_time(value):
    return value.astimezone(JST).strftime("%Y-%m-%d %H:%M:%S JST")


class MarketChart(ScrollPane):
    def __init__(self, parent, get_levels):
        super().__init__(parent)
        self.get_levels = get_levels
        self.result = None
        self.frames = {}
        self.previous = False
        self.frame = tk.StringVar(master=self, value="M5")
        self.count = tk.StringVar(master=self, value="100")
        self.overlay = tk.StringVar(master=self, value="非表示")
        self.heading = tk.StringVar(master=self)
        self.readout = tk.StringVar(master=self)
        self.legend = tk.StringVar(master=self)
        self.atr_summary = tk.StringVar(master=self)
        self.bands_summary = tk.StringVar(master=self)
        self.static_redraws = 0
        self.static_key = None
        self.layers = {}
        controls = ttk.Frame(self.content, padding=(10, 8))
        controls.pack(fill="x")
        for text, var, values, width in (
            ("時間足", self.frame, tuple(FRAMES), 5),
            ("表示本数", self.count, ("50", "100", "200", "400"), 5),
            ("参考SL/TP", self.overlay, ("非表示", "BUY", "SELL"), 7),
        ):
            ttk.Label(controls, text=text).pack(side="left", padx=(0, 4))
            selector = ttk.Combobox(
                controls, textvariable=var, values=values, width=width, state="readonly"
            )
            selector.pack(side="left", padx=(0, 12))
            selector.bind("<<ComboboxSelected>>", lambda _: self.render())
        for variable in (self.heading, self.legend, self.readout):
            flexible_label(self.content, textvariable=variable, padding=(10, 3)).pack(
                fill="x"
            )
        self.price_canvas = self.panel("確定ローソク足 · Bid", 345)
        self.price_canvas.bind("<Motion>", self.inspect)
        flexible_label(
            self.content, textvariable=self.bands_summary, padding=(10, 3)
        ).pack(fill="x")
        flexible_label(
            self.content, textvariable=self.atr_summary, padding=(10, 3)
        ).pack(fill="x")
        self.atr_canvas = self.panel("ATR推移", 145)
        self.pending_render = None
        self.bind("<Map>", self.queue_render)
        self.render()

    def panel(self, title, height):
        box = ttk.LabelFrame(self.content, text=title, padding=4)
        box.pack(fill="x", padx=8, pady=3)
        scale = self.winfo_fpixels("1i") / 96
        canvas = tk.Canvas(
            box, height=int(height * scale), background="#ffffff", highlightthickness=0
        )
        canvas.pack(fill="x")
        canvas.bind("<Configure>", self.queue_render)
        return canvas

    def queue_render(self, _event):
        if self.pending_render is None:
            self.pending_render = self.after_idle(self.draw_pending)

    def draw_pending(self):
        self.pending_render = None
        self.render()

    def show(self, result, frames, *, previous=False):
        self.result, self.frames, self.previous = result, frames, previous
        self.render()

    def render(self):
        result = self.result
        frame = self.frame.get()
        analysis = (
            next((item for item in result.frames if item.frame == frame), None)
            if result
            else None
        )
        data = self.frames.get(frame)
        if result:
            basis = (
                "前回結果・現在値ではありません"
                if self.previous
                else "参考時点"
                if result.reference
                else "CSV評価時点"
                if result.source == "csv"
                else "診断時点"
            )
            self.heading.set(
                f"{result.broker_symbol}  {frame}  {basis} {local_time(result.as_of)}  ／  {state_text(result.availability)}"
                + (
                    f"\n{frame} {state_text(analysis.availability)}  確定 {local_time(analysis.closed_at) if analysis.closed_at else '―'}"
                    if analysis
                    else ""
                )
            )
        else:
            self.heading.set("データ未取得")
        if data is None or analysis is None or not data.bars:
            self.static_key = None
            self.layers.clear()
            for canvas in (self.price_canvas, self.atr_canvas):
                canvas.delete("all")
                canvas.create_text(
                    12, 18, anchor="w", text=f"{frame}の描画データなし", fill=MUTED
                )
            for variable in (
                self.legend,
                self.atr_summary,
                self.readout,
                self.bands_summary,
            ):
                variable.set("")
            return

        periods = result.settings.ema_periods
        self.legend.set(
            "EMA "
            + "  ｜  ".join(
                f"{period} {color}"
                for period, color in zip(periods, ("青", "黄土", "紫"))
            )
            + "  ｜  ローソク：終値≧始値 青緑・終値＜始値 茶  ｜  ▲ 安値・▼ 高値（確認済み）  ｜  破線 空白  ｜  横軸：観測足順（等間隔）"
        )
        self.atr_summary.set(
            f"{frame} 最新ATR{result.settings.atr_period} {metric(analysis.atr)}"
            f"  ／  ATR相対水準 {metric(analysis.atr_ratio)}  ／  直近TR/前回ATR {metric(analysis.tr_ratio)}"
        )
        bands = tuple(
            (band.low, band.high, tuple(dict.fromkeys(s.frame for s in band.members)))
            for band in result.bands
        )
        swings = tuple(
            (swing.opened, swing.confirmed, swing.price, swing.high)
            for swing in analysis.swings
        )
        sizes = tuple(
            (c.winfo_width(), c.winfo_height())
            for c in (self.price_canvas, self.atr_canvas)
        )
        key = (
            frame,
            data,
            self.count.get(),
            sizes,
            bands,
            swings,
            analysis.high,
            analysis.low,
            result.costs.tick_size,
        )
        if not self.winfo_ismapped() or min(sizes[0][0], sizes[1][0]) < 40:
            return
        if key != self.static_key:
            self.static_key = key
            self.static_redraws += 1
            self.draw_static(data, analysis, result.costs.tick_size, bands, swings)
        self.draw_overlay()

    def axes(self, canvas, low, high, bars, tick):
        # Divide first for extreme but finite source prices.
        center = low / 2 + high / 2
        spread = max(high / 2 - low / 2, abs(center) * 1e-12, 1e-300)
        low, high = center - spread * 1.18, center + spread * 1.18
        width = canvas.winfo_width()
        gutter = (
            min(width * 0.43, 275 * self.winfo_fpixels("1i") / 96)
            if canvas is self.price_canvas
            else 92
        )
        left, right = (76 if canvas is self.price_canvas else 48), width - gutter
        top, bottom = 12, canvas.winfo_height() - 26
        if right <= left or bottom <= top or not (isfinite(low) and isfinite(high)):
            return None
        step = (right - left) / len(bars)

        def x(index):
            return left + step * (index + 0.5)

        def y(price):
            return bottom - (price / 2 - low / 2) / (high / 2 - low / 2) * (
                bottom - top
            )

        for index in range(5):
            fraction = index / 4
            value = low * (1 - fraction) + high * fraction
            row = y(value)
            canvas.create_line(left, row, right + 20, row, fill="#e3eaf2")
            canvas.create_text(
                (left - 5 if canvas is self.price_canvas else right + 24),
                row,
                anchor=("e" if canvas is self.price_canvas else "w"),
                text=axis_price(value, tick),
                fill=MUTED,
            )
        for index in sorted(
            {0, len(bars) // 4, len(bars) // 2, 3 * len(bars) // 4, len(bars) - 1}
        ):
            canvas.create_text(
                x(index),
                bottom + 11,
                text=bars[index].opened.astimezone(JST).strftime("%m/%d %H:%M"),
                fill=MUTED,
            )
        return x, y, left, right, top, bottom, step, low, high

    def draw_static(self, data, analysis, tick, bands, swings):
        chart, atr_chart = self.price_canvas, self.atr_canvas
        chart.delete("all")
        atr_chart.delete("all")
        self.layers.clear()
        count = int(self.count.get())
        bars = data.bars[-count:]
        ema = tuple(line[-count:] for line in data.ema)
        gaps = gap_indices(bars, analysis.frame)
        low, high = plot_geometry(bars, ema)
        geo = self.axes(chart, low, high, bars, tick)
        if geo is None:
            return
        x, y, left, right, top, bottom, step, low, high = geo
        self.layers = {
            "geo": geo,
            "bars": bars,
            "swings": {t: [] for t, _, _, _ in swings},
        }
        for t, confirmed, price, is_high in swings:
            self.layers["swings"][t].append((confirmed, price, is_high))
        for index in gaps:
            edge = x(index) - step / 2
            chart.create_line(
                edge, top, edge, bottom, fill="#9a6f46", dash=(3, 3), tags="gap"
            )
        width = max(1, min(6, step * 0.33))
        for index, bar in enumerate(bars):
            pos = x(index)
            changed = "#147d79" if bar.close >= bar.open else "#a26149"
            chart.create_line(
                pos, y(bar.low), pos, y(bar.high), fill=changed, tags="candle"
            )
            yy = sorted((y(bar.open), y(bar.close)))
            chart.create_rectangle(
                pos - width,
                yy[0],
                pos + width,
                max(yy[0] + 1, yy[1]),
                fill=changed,
                outline="",
                tags="candle",
            )
            for _, price, is_high in self.layers["swings"].get(bar.opened, ()):
                base = y(price) + (-2 if is_high else 2)
                tip = base + (-8 if is_high else 8)
                chart.create_polygon(
                    pos, base, pos - 4, tip, pos + 4, tip, fill=INK, tags="swing"
                )
        self.curves(chart, ema, gaps, x, y, EMA_COLORS)
        for value in (analysis.high, analysis.low):
            if value is not None and low <= value <= high:
                chart.create_line(
                    left, y(value), right, y(value), fill="#8e9eae", dash=(1, 4)
                )
        for band_low, band_high, _ in bands:
            if band_high >= low and band_low <= high:
                chart.create_rectangle(
                    right + 2,
                    y(min(high, band_high)),
                    right + 19,
                    y(max(low, band_low)),
                    fill="#d1deef",
                    outline="#6986a2",
                    tags="band",
                )
        matched = {time: atr for time, atr in analysis.atr_history}
        span = timedelta(seconds=FRAMES[analysis.frame])
        values = tuple(matched.get(bar.opened + span) for bar in bars)
        measured = tuple(item for item in values if item is not None)
        if measured:
            geo = self.axes(atr_chart, min(measured), max(measured), bars, None)
            if geo:
                ax, ay, _, _, top, bottom, step, *_ = geo
                for index in gaps:
                    edge = ax(index) - step / 2
                    atr_chart.create_line(
                        edge, top, edge, bottom, fill="#9a6f46", dash=(3, 3), tags="gap"
                    )
                self.curves(atr_chart, (values,), gaps, ax, ay, ("#34678c",))
        self.inspect()

    @staticmethod
    def curves(canvas, lines, gaps, x, y, colors):
        for line, color in zip(lines, colors):
            segment = []
            for index, value in enumerate((*line, None)):
                if index in gaps or value is None:
                    if len(segment) > 2:
                        canvas.create_line(*segment, fill=color, width=2, tags="curve")
                    segment = []
                if value is not None:
                    segment.extend((x(index), y(value)))

    def draw_overlay(self):
        result = self.result
        chart = self.price_canvas
        chart.delete("quote_overlay")
        chart.delete("selection_overlay")
        if not self.layers:
            return
        _, y, left, right, _, _, _, low, high = self.layers["geo"]
        bid = result.quote.bid if result.quote else None
        ask = result.quote.ask if result.quote else None
        tick = result.costs.tick_size
        side = self.overlay.get()
        direction = next(
            (item for item in result.directions if item.side == side), None
        )
        selected = self.get_levels(side, result) if direction else {}
        lines = reference_lines(direction, selected)
        labels = []
        legend = []
        named = (
            {
                kind: next(
                    (
                        name
                        for name, level in numbered_levels(direction, kind)
                        if level == selected.get(kind)
                    ),
                    kind,
                )
                for kind in ("SL", "TP")
            }
            if direction
            else {}
        )
        for title, value, kind in (("Bid", bid, "Bid"), ("Ask", ask, "Ask"), *lines):
            if value is None:
                continue
            inside = low <= value <= high
            value_text = price_label(value, tick)
            legend.append(
                f"{title} {value_text}" + ("（表示範囲外）" if not inside else "")
            )
            if not inside:
                continue
            priority = {
                "Bid": 0,
                "Ask": 0,
                "entry": 1,
                "SL": 2,
                "TP": 3,
                "structure": 4,
            }[kind]
            color = LEVEL_COLORS.get(kind, "#418baf")
            style = (
                (4, 3)
                if kind == "Bid"
                else (1, 3)
                if kind == "Ask"
                else (3, 4)
                if kind == "structure"
                else ()
            )
            tag = "quote_overlay" if priority == 0 else "selection_overlay"
            row = y(value)
            chart.create_line(
                left, row, right, row, fill=color, dash=style, tags=(tag, "price_line")
            )
            short = (
                f"{named.get(kind, kind)} {'想定Ask' if side == 'SELL' else 'Bid'}出口"
                if kind in ("SL", "TP")
                else title
            )
            labels.append((row, priority, f"{short} {value_text}", color, tag))
        line_font = font.nametofont("TkDefaultFont", root=self)
        spacing = line_font.metrics("linespace") + 4
        label_left = right + 83
        max_width = chart.winfo_width() - label_left - 4
        placements = (
            place_labels(
                [(row, priority) for row, priority, *_ in labels],
                spacing,
                chart.winfo_height() - 28,
                spacing,
            )
            if max_width >= 30
            else ()
        )
        for index, true_row, label_row in placements:
            _, _, title, color, tag = labels[index]
            if line_font.measure(title) > max_width:
                while title and line_font.measure(title + "…") > max_width:
                    title = title[:-1]
                title += "…"
            chart.create_line(
                right,
                true_row,
                right + 5,
                true_row,
                label_left - 8,
                label_row,
                label_left - 2,
                label_row,
                fill=color,
                tags=(tag, "label_guide"),
            )
            chart.create_text(
                label_left,
                label_row,
                text=title,
                anchor="w",
                fill=color,
                tags=(tag, "price_label"),
            )
        self.bands_summary.set(
            f"Bid {price_label(bid, tick)}（長破線）  ／  Ask {price_label(ask, tick)}（点線）  ／  スプレッド {price_label(result.costs.spread)}"
            + ("\n" + "  ｜  ".join(legend) if legend else "")
            + (
                "\n省略したラベルは上の凡例を参照。"
                if len(placements) < len(labels)
                else ""
            )
            + "\n細い点線は直近高値・安値。右端の青帯：診断時点の支持抵抗帯（過去の帯は描画しません）。SELL出口線は診断時のスプレッドを使った参考Ask。"
            + (
                "\n"
                + "  ｜  ".join(
                    f"{price_label(band.low, tick)}–{price_label(band.high, tick)} "
                    f"[{'/'.join(dict.fromkeys(s.frame for s in band.members))}]"
                    for band in result.bands
                )
                if result.bands
                else ""
            )
        )

    def inspect(self, event=None):
        if not self.layers or self.result is None:
            return
        bars = self.layers["bars"]
        _, _, left, _, _, _, step, _, _ = self.layers["geo"]
        index = (
            len(bars) - 1
            if event is None
            else min(len(bars) - 1, max(0, int((event.x - left) / step)))
        )
        bar = bars[index]
        self.readout.set(
            f"{local_time(bar.opened)} 開始  ／  O {price_label(bar.open)}  H {price_label(bar.high)}  "
            f"L {price_label(bar.low)}  C {price_label(bar.close)}"
            + "".join(
                f"  ｜  {'高値' if high else '安値'} {price_label(price)} 確認 {local_time(confirmed)}"
                for confirmed, price, high in self.layers["swings"].get(bar.opened, ())
            )
        )
