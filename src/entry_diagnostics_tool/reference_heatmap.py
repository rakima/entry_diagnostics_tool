import tkinter as tk
from tkinter import font, ttk

from .display_numbers import price_label
from .display_widgets import MetricRow, WidthComparison
from .reference_display import level_origin

LIGHT = (235, 244, 253)
DARK = (36, 81, 141)


def cell_style(value, metric):
    upper = 4 if metric == "rr" else 1
    fraction = max(0.0, min(1.0, value / upper))
    if metric == "break_even":
        fraction = 1 - fraction
    rgb = tuple(round(a + (b - a) * fraction) for a, b in zip(LIGHT, DARK))
    shade = "#{:02x}{:02x}{:02x}".format(*rgb)
    return shade, "#ffffff" if fraction > 0.62 else "#172b3c", value > upper


def matrix_rows(rows):
    return {(row.stop_name, row.target_name): row for row in rows}


def page_offset(current, visible, total, command):
    if not command:
        new = current
    elif command[0] == "moveto":
        new = round(float(command[1]) * total)
    else:
        new = current + int(command[1]) * (visible if command[2] == "pages" else 1)
    return min(max(0, total - visible), max(0, new))


class ReferenceHeatmap(ttk.Frame):
    def __init__(self, parent, on_select):
        super().__init__(parent)
        self.on_select = on_select
        self.stops = self.targets = ()
        self.rows = {}
        self.matches = self.winners = frozenset()
        self.selected = None
        self.tick = None
        self.x = self.y = 0
        self.viewport = (0, 0)
        self.paint_key = None
        self.paint_count = 0
        self.metric = tk.StringVar(master=self, value="RR")
        self.values = tk.StringVar(master=self, value="色＋数値")
        self.preview = tk.StringVar(master=self)
        self.hover_cell = None
        self.direction = None
        self.bands = ()
        self.legend = tk.StringVar(master=self)
        self.details = tk.StringVar(master=self)
        controls = ttk.Frame(self)
        controls.pack(fill="x")
        for var, values, width in (
            (self.metric, ("RR", "理論損益分岐勝率"), 19),
            (self.values, ("色のみ", "色＋数値", "詳細数値"), 12),
        ):
            box = ttk.Combobox(
                controls, textvariable=var, values=values, width=width, state="readonly"
            )
            box.pack(side="left", padx=(0, 6))
            box.bind("<<ComboboxSelected>>", lambda _: self.draw())
        legend = ttk.Label(self, textvariable=self.legend, justify="left")
        legend.pack(fill="x", pady=2)
        legend.bind(
            "<Configure>",
            lambda event: legend.configure(wraplength=max(1, event.width - 5)),
        )
        ttk.Label(self, textvariable=self.preview).pack(fill="x")
        grid = ttk.Frame(self)
        grid.rowconfigure(0, weight=1)
        grid.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(
            grid, height=195, width=300, background="#ffffff", highlightthickness=0
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.vertical = ttk.Scrollbar(
            grid, command=lambda *args: self.scroll(False, args)
        )
        self.vertical.grid(row=0, column=1, sticky="ns")
        self.horizontal = ttk.Scrollbar(
            grid, orient="horizontal", command=lambda *args: self.scroll(True, args)
        )
        self.horizontal.grid(row=1, column=0, sticky="ew")
        self.canvas.bind("<Configure>", lambda _: self.draw())
        self.scaling = 1
        self.canvas.bind("<Button-1>", self.click)
        self.canvas.bind("<Motion>", self.hover)
        self.canvas.bind("<Leave>", lambda _: self.set_preview(None))
        self.canvas.bind("<MouseWheel>", lambda event: self.wheel(event, False))
        self.canvas.bind("<Shift-MouseWheel>", lambda event: self.wheel(event, True))
        self.bar = WidthComparison(self)
        self.bar.pack(side="bottom", fill="x")
        self.metrics = MetricRow(self, ("損失幅", "利益幅", "RR", "理論損益分岐勝率"))
        self.metrics.pack(side="bottom", fill="x")
        detail = ttk.Label(self, textvariable=self.details, justify="left")
        detail.pack(side="bottom", fill="x", pady=(3, 0))
        detail.bind(
            "<Configure>",
            lambda event: detail.configure(wraplength=max(1, event.width - 4)),
        )
        grid.pack(fill="both", expand=True)
        self.bind("<Configure>", self.arrange_height)

    def arrange_height(self, event):
        # At minimum height the matrix and selected values take priority.
        enough = event.height >= 300
        if enough and not self.bar.winfo_manager():
            self.bar.pack(side="bottom", fill="x", before=self.metrics)
        elif not enough and self.bar.winfo_manager():
            self.bar.pack_forget()

    def wheel(self, event, horizontal):
        self.scroll(
            horizontal,
            (
                "scroll",
                -max(1, event.delta // 120)
                if event.delta > 0
                else max(1, -event.delta // 120),
                "units",
            ),
        )
        return "break"

    def scroll(self, horizontal, command):
        self.set_preview(None)
        if horizontal:
            self.x = page_offset(self.x, self.viewport[0], len(self.targets), command)
        else:
            self.y = page_offset(self.y, self.viewport[1], len(self.stops), command)
        self.draw()

    def set_data(
        self,
        stops,
        targets,
        rows,
        matches,
        winners,
        selected,
        tick,
        *,
        direction=None,
        bands=(),
    ):
        self.stops, self.targets = stops, targets
        self.rows = matrix_rows(rows)
        self.matches = frozenset(row.identity for row in matches)
        self.winners = frozenset(row.identity for row in winners)
        self.selected, self.tick = selected, tick
        self.direction, self.bands = direction, bands
        cell = self.hover_cell
        if cell is not None and (cell[0] not in stops or cell[1] not in targets):
            cell = None
        self.set_preview(cell)
        self.draw()
        self.show_details()

    def choose(self, sl, tp):
        row = self.rows.get((sl, tp))
        if row is not None and row.identity in self.matches:
            self.on_select(row)

    def cell_size(self):
        return (100, 43) if self.values.get() == "詳細数値" else (69, 30)

    def cell_at(self, event):
        w, h = (value * self.scaling for value in self.cell_size())
        left, top = 49 * self.scaling, 27 * self.scaling
        col, row = int((event.x - left) // w), int((event.y - top) // h)
        if (
            0 <= col < self.viewport[0]
            and 0 <= row < self.viewport[1]
            and self.x + col < len(self.targets)
            and self.y + row < len(self.stops)
        ):
            return self.stops[self.y + row], self.targets[self.x + col]
        return None

    def click(self, event):
        cell = self.cell_at(event)
        if cell:
            self.choose(*cell)

    def hover(self, event):
        cell = self.cell_at(event)
        if cell != self.hover_cell:
            self.set_preview(cell)

    def set_preview(self, cell):
        from .market_view import number

        self.hover_cell = cell
        if cell is None:
            self.preview.set("")
            return
        row = self.rows.get(cell)
        title = "/".join(cell)
        if row is None:
            self.preview.set(f"{title}  不成立・取り込み不可")
            return
        valid = row.identity in self.matches
        p = row.pair.payoff
        self.preview.set(
            f"{title}  RR {number(p.rr)}  ／  損失 {number(p.loss)}・利益 {number(p.reward)}  ／  "
            + ("有効・クリックで選択" if valid else "条件外・取り込み不可")
        )

    def draw(self):
        c = self.canvas
        self.scaling = scale = max(
            1.0, font.nametofont("TkDefaultFont", root=self).metrics("linespace") / 15
        )
        w, h = (value * scale for value in self.cell_size())
        left, top = 49 * scale, 27 * scale
        columns = max(1, int((c.winfo_width() - left) // w))
        lines = max(1, int((c.winfo_height() - top) // h))
        self.viewport = columns, lines
        self.x = page_offset(self.x, columns, len(self.targets), ())
        self.y = page_offset(self.y, lines, len(self.stops), ())
        stops = self.stops[self.y : self.y + lines]
        targets = self.targets[self.x : self.x + columns]
        metric = "rr" if self.metric.get() == "RR" else "break_even"
        numbers = self.values.get() != "色のみ"
        detailed = self.values.get() == "詳細数値"
        cells = []
        for sl in stops:
            for tp in targets:
                row = self.rows.get((sl, tp))
                if row is None:
                    cells.append(("#e9eef3", "#516375", "×", False, False))
                    continue
                if row.identity not in self.matches:
                    cells.append(("#d5d7da", "#48515a", "―", False, False))
                    continue
                value = row.value(metric)
                color, ink, capped = cell_style(value, metric)
                active = self.selected == row.identity
                winner = row.identity in self.winners
                label = f"{value:.2f}" if metric == "rr" else f"{value:.1%}"
                text = (
                    label + ("↑" if capped else "")
                    if numbers or active
                    else "↑"
                    if capped
                    else ""
                )
                if detailed:
                    text += (
                        f"\n−{row.pair.payoff.loss:.3g} / +{row.pair.payoff.reward:.3g}"
                    )
                cells.append((color, ink, text, active, winner))
        key = scale, stops, targets, cells, metric, self.x, self.y
        self.legend.set(
            (
                "RR 0 薄 → 4 濃（4超は↑）"
                if metric == "rr"
                else "理論損益分岐勝率 100% 薄 → 0% 濃"
            )
            + "  ／  灰 ― 条件外・× 不成立・空の軸はデータなし  ／  ◆ 目的に一致  ／  濃さは指標値"
        )
        self.horizontal.set(
            self.x / max(1, len(self.targets)),
            min(1, (self.x + columns) / max(1, len(self.targets))),
        )
        self.vertical.set(
            self.y / max(1, len(self.stops)),
            min(1, (self.y + lines) / max(1, len(self.stops))),
        )
        if key == self.paint_key:
            return
        self.paint_key = key
        self.paint_count += 1
        c.delete("all")
        if not stops or not targets:
            c.create_text(
                10,
                18,
                anchor="w",
                text="SL/TP候補のデータが不足しています",
                fill="#526579",
            )
            return
        for i, title in enumerate(targets):
            c.create_text(left + w * (i + 0.5), top / 2, text=title, fill="#364c61")
        for j, title in enumerate(stops):
            c.create_text(left / 2, top + h * (j + 0.5), text=title, fill="#364c61")
        for index, (color, ink, text, active, winner) in enumerate(cells):
            j, i = divmod(index, len(targets))
            x, y = left + i * w, top + j * h
            c.create_rectangle(
                x + 1,
                y + 1,
                x + w - 2,
                y + h - 2,
                fill=color,
                outline="#172b3c" if active else "#718fa8" if winner else "",
                width=3 if active else 1,
            )
            if text:
                c.create_text(x + w * 0.49, y + h * 0.52, text=text, fill=ink)
            if winner:
                c.create_text(x + w - 9, y + 7, text="◆", fill=ink)

    def show_details(self):
        from .market_view import number

        row = (
            next((r for r in self.rows.values() if r.identity == self.selected), None)
            if self.selected
            else None
        )
        if row is None:
            self.details.set("有効なセルを選択すると条件を表示します")
            self.metrics.show("―", "―", "―", "―")
            self.bar.show(None, None)
            return
        p = row.pair.payoff
        direction = self.direction
        basis = (
            f"{direction.side} 入口 {direction.entry_side} {price_label(direction.entry, self.tick)}"
            if direction
            else ""
        )
        self.details.set(
            f"{basis}  ／  {row.stop_name} {price_label(row.stop.exit_price, self.tick)}  ／  {row.target_name} {price_label(row.target.exit_price, self.tick)}"
            f"  ／  距離 SL {number(row.stop_atr)}・TP {number(row.target_atr)} ATR"
            + (
                f"\nSL {level_origin(row.stop, self.bands)}  ／  TP {level_origin(row.target, self.bands)}  ／  条件内・取り込み可"
                if direction
                else ""
            )
        )
        self.metrics.show(
            number(p.loss), number(p.reward), number(p.rr), f"{p.break_even:.2%}"
        )
        self.bar.show(p.loss, p.reward)
