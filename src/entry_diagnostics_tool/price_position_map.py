import tkinter as tk
from dataclasses import dataclass
from tkinter import font, ttk

from .chart_model import gap_indices, place_labels
from .display_numbers import axis_price, price_label
from .display_widgets import MetricRow, WidthComparison
from .reference_display import level_origin


@dataclass(frozen=True)
class PriceMark:
    title: str
    price: float
    kind: str
    candidate: str | None = None
    distance: float | None = None
    selected: bool = False


def price_bounds(marks, entry, nearby):
    prices = [mark.price for mark in marks]
    if nearby and entry is not None:
        distances = [
            abs(mark.price - entry)
            for mark in marks
            if mark.candidate and mark.price != entry
        ]
        if distances:
            distances.sort()
            radius = distances[min(5, len(distances) - 1)] * 1.12
            quotes = [
                price for mark, price in zip(marks, prices) if mark.candidate is None
            ]
            return min(entry - radius, *quotes), max(entry + radius, *quotes)
    low, high = min(prices), max(prices)
    padding = max((high - low) * 0.08, abs(high) * 1e-10, 1e-12)
    return low - padding, high + padding


def price_y(price, low, high, top, bottom):
    return bottom - (price - low) / (high - low) * (bottom - top)


def map_marks(quote, direction, names, options, selected):
    marks = [PriceMark("Bid", quote.bid, "quote"), PriceMark("Ask", quote.ask, "quote")]
    if direction.entry is not None:
        marks.append(
            PriceMark(f"入口 {direction.entry_side}", direction.entry, "quote")
        )
    for kind, levels in options.items():
        for level in levels:
            marks.append(
                PriceMark(
                    names[level.id],
                    level.exit_price,
                    kind,
                    level.id,
                    level.distance,
                    selected.get(kind) is level,
                )
            )
    return tuple(marks)


def representative_marks(marks, limit=5):
    chosen = {
        i for i, mark in enumerate(marks) if mark.candidate is None or mark.selected
    }
    for kind in ("SL", "TP"):
        indices = [i for i, mark in enumerate(marks) if mark.kind == kind]
        if len(indices) <= limit:
            chosen.update(indices)
        else:
            chosen.update(
                indices[round(rank * (len(indices) - 1) / (limit - 1))]
                for rank in range(limit)
            )
    return tuple(mark for i, mark in enumerate(marks) if i in chosen)


class PricePositionMap(ttk.LabelFrame):
    def __init__(self, parent, panels, toggle_lists):
        super().__init__(parent, text="SL/TP 価格位置マップ", padding=8)
        self.panels = panels
        self.result = None
        self.previous = False
        self.bars = ()
        self.candle_key = None
        self.candle_redraws = 0
        self.focused_kind = None
        self.side = tk.StringVar(master=self, value="BUY")
        self.range = tk.StringVar(master=self, value="現在価格付近")
        self.note = tk.StringVar(master=self)
        self.detail = tk.StringVar(master=self)
        self.caption = tk.StringVar(master=self)
        controls = ttk.Frame(self)
        controls.pack(fill="x")
        for var, choices, width in (
            (self.side, ("BUY", "SELL"), 6),
            (self.range, ("現在価格付近", "全候補"), 14),
        ):
            combo = ttk.Combobox(
                controls,
                textvariable=var,
                values=choices,
                width=width,
                state="readonly",
            )
            combo.pack(side="left", padx=(0, 6))
            combo.bind("<<ComboboxSelected>>", lambda _: self.render())
        ttk.Button(controls, text="候補リストを表示・収納", command=toggle_lists).pack(
            side="left"
        )
        self.caption_label = ttk.Label(self, textvariable=self.caption)
        self.caption_label.pack(anchor="w", pady=2)
        self.canvas = tk.Canvas(
            self, background="#fff", height=244, highlightthickness=0
        )
        self.canvas.pack(fill="x")
        self.canvas.bind("<Configure>", lambda _: self.render())
        self.summary = MetricRow(self, ("損失幅", "利益幅", "RR", "理論損益分岐勝率"))
        self.summary.pack(fill="x")
        self.bar = WidthComparison(self)
        self.bar.pack(fill="x")
        ttk.Label(self, textvariable=self.note).pack(anchor="w")
        detail = ttk.Label(self, textvariable=self.detail, justify="left")
        detail.pack(fill="x")
        detail.bind(
            "<Configure>",
            lambda event: detail.configure(wraplength=max(1, event.width - 4)),
        )

    def show(self, result, *, previous=False, bars=()):
        self.result, self.previous = result, previous
        if not previous:
            self.bars = bars[-24:]
        self.render()

    def choose(self, kind, candidate):
        if self.previous:
            return
        panel = self.panels[self.side.get()]
        for index, level in enumerate(panel.options[kind]):
            if level.id == candidate:
                self.focused_kind = kind
                panel.selectors[kind].current(index)
                panel.choose(kind)
                break

    def show_detail(self, mark=None):
        from .market_view import number

        panel = self.panels[self.side.get()]
        if mark is None:
            levels = panel.selected_levels()
            focused = levels.get(self.focused_kind)
            if focused is not None:
                self.show_detail(
                    PriceMark(
                        panel.names[focused.id],
                        focused.exit_price,
                        self.focused_kind,
                        focused.id,
                    )
                )
                return
            self.detail.set(
                "選択中  "
                + "  ／  ".join(
                    f"{panel.names[level.id]} {price_label(level.exit_price)}"
                    for level in levels.values()
                )
                if levels
                else ""
            )
            return
        level = next(
            level for level in panel.options[mark.kind] if level.id == mark.candidate
        )
        atr = self.result.frames[0].atr
        self.detail.set(
            f"{self.side.get()} {mark.kind}  {mark.title}  {price_label(mark.price, self.result.costs.tick_size)}"
            f"  ／  距離 {number(level.distance)}  ／  {number(level.distance / atr) if atr and atr > 0 else '―'} ATR"
            f"  ／  {level_origin(level, panel.bands)}  ／  {'選択不可（前回結果）' if self.previous else '選択可'}"
        )

    def draw_candles(self, axis, top, bottom, low, high):
        key = self.bars, axis, top, bottom, low, high
        if key == self.candle_key:
            return
        self.candle_key = key
        self.candle_redraws += 1
        canvas = self.canvas
        canvas.delete("mini")
        if not self.bars:
            canvas.create_text(
                8, top, anchor="nw", text="M5確定足なし", fill="#516981", tags="mini"
            )
            return
        step = max(1, (axis - 90) / len(self.bars))
        gaps = set(gap_indices(self.bars, "M5"))

        def y(price):
            return price_y(price, low, high, top, bottom)

        for index, bar in enumerate(self.bars):
            x = 8 + step * (index + 0.5)
            if index in gaps:
                canvas.create_line(
                    x - step / 2,
                    top,
                    x - step / 2,
                    bottom,
                    dash=(2, 3),
                    fill="#9a6f46",
                    tags="mini",
                )
            color = "#147d79" if bar.close >= bar.open else "#a26149"
            canvas.create_line(x, y(bar.high), x, y(bar.low), fill=color, tags="mini")
            upper, lower = sorted((y(bar.open), y(bar.close)))
            half = max(1, step * 0.28)
            canvas.create_rectangle(
                x - half,
                upper,
                x + half,
                max(upper + 1, lower),
                fill=color,
                outline="",
                tags="mini",
            )
        canvas.tag_lower("mini")

    def render(self):
        canvas = self.canvas
        canvas.delete("map")
        panel = self.panels[self.side.get()]
        direction = panel.direction
        result = self.result
        if result is None or result.quote is None or direction is None:
            self.focused_kind = None
            canvas.delete("mini")
            self.candle_key = None
            self.detail.set("")
            self.caption.set("利用できる気配なし")
            self.note.set("")
            self.summary.show("―", "―", "―", "―")
            self.bar.show(None, None)
            return
        from .market_view import instant, number, reason_text

        rate = panel.payoff
        self.summary.show(
            number(rate.loss if rate else None),
            number(rate.reward if rate else None),
            number(rate.rr if rate else None),
            f"{rate.break_even:.2%}" if rate and rate.break_even is not None else "―",
        )
        self.bar.show(rate.loss if rate else None, rate.reward if rate else None)
        side = "参考Ask" if self.side.get() == "SELL" else "Bid"
        clock = (
            "前回結果・現在値ではありません"
            if self.previous
            else "参考時点"
            if result.reference
            else "CSV評価時点"
            if result.source == "csv"
            else "診断時点"
        )
        self.caption.set(
            f"{clock} {instant(result.as_of)}  ／  {direction.side} 入口 {direction.entry_side}・SL/TP出口 {side}  ／  左：直近M5確定Bid足"
        )
        marks = map_marks(
            result.quote, direction, panel.names, panel.options, panel.selected_levels()
        )
        low, high = price_bounds(
            marks, direction.entry, self.range.get() == "現在価格付近"
        )
        inside = [mark for mark in marks if low <= mark.price <= high]
        if self.bars:
            low = min(low, min(bar.low for bar in self.bars))
            high = max(high, max(bar.high for bar in self.bars))
            inside = [mark for mark in marks if low <= mark.price <= high]
        visible = representative_marks(inside)
        sampled = len(inside) - len(visible)
        top, bottom = 17, max(45, canvas.winfo_height() - 15)
        axis = max(70, canvas.winfo_width() * 0.28)
        text_left = axis + 86
        base_font = font.nametofont("TkDefaultFont", root=self)
        spacing = base_font.metrics("linespace") + 3
        positions = [
            (
                price_y(mark.price, low, high, top, bottom),
                0 if mark.kind == "quote" else 1 if mark.selected else 2,
            )
            for mark in visible
        ]
        layout = place_labels(positions, top, bottom, spacing)
        tick = result.costs.tick_size
        self.draw_candles(axis, top, bottom, low, high)
        self.show_detail()
        canvas.create_line(axis, top, axis, bottom, fill="#64748b", tags="map")
        for step in range(5):
            price = low + (high - low) * step / 4
            row = price_y(price, low, high, top, bottom)
            canvas.create_text(
                axis - 12,
                row,
                text=axis_price(price, tick),
                anchor="e",
                fill="#475569",
                tags="map",
            )
        for mark, (row, _) in zip(visible, positions):
            color = {"quote": "#475569", "SL": "#a1353e", "TP": "#147152"}[mark.kind]
            if self.bars and (mark.selected or mark.kind == "quote"):
                canvas.create_line(
                    8, row, axis - 86, row, fill=color, dash=(2, 4), tags="map"
                )
            canvas.create_line(
                axis - 7,
                row,
                axis + 13,
                row,
                fill=color,
                width=3 if mark.selected else 1,
                tags="map",
            )
        for index, real_y, label_y in layout:
            mark = visible[index]
            color = {"quote": "#475569", "SL": "#a1353e", "TP": "#147152"}[mark.kind]
            tag = f"mark-{index}"
            canvas.create_line(
                axis + 13,
                real_y,
                axis + 31,
                real_y,
                text_left - 9,
                label_y,
                text_left - 3,
                label_y,
                fill=color,
                width=2 if mark.selected else 1,
                tags=("map", tag),
            )
            distance = (
                f"  距離 {number(mark.distance)}" if mark.distance is not None else ""
            )
            label = f"{'◆ ' if mark.selected else ''}{mark.title}  {price_label(mark.price, tick)}{distance}"
            canvas.create_text(
                text_left,
                label_y,
                text=label,
                anchor="w",
                fill=color,
                tags=("map", tag),
            )
            if mark.candidate and not self.previous:
                canvas.tag_bind(
                    tag,
                    "<Button-1>",
                    lambda _, m=mark: self.choose(m.kind, m.candidate),
                )
            if mark.candidate:
                canvas.tag_bind(tag, "<Enter>", lambda _, m=mark: self.show_detail(m))
                canvas.tag_bind(tag, "<Leave>", lambda _: self.show_detail())
        above = sum(mark.price > high for mark in marks)
        below = sum(mark.price < low for mark in marks)
        hidden = len(visible) - len(layout)
        reason = panel.notice.get() or reason_text(direction.reasons)
        self.note.set(
            f"範囲外 上{above}・下{below}  ／  一部省略 {hidden + sampled}（候補リストで選択可）  {reason}"
        )
