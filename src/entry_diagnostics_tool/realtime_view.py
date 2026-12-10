import math
import tkinter as tk
from tkinter import font, ttk

from PIL import Image, ImageDraw, ImageTk

AXES = ("トレンド", "押し目・戻り", "SL妥当性", "RR・TP到達可能性", "市場環境")
STATUS = {
    "ok": "正常",
    "warning": "注意あり",
    "unavailable": "診断不可",
}
MODES = {"重ね合わせ": ("BUY", "SELL"), "BUYのみ": ("BUY",), "SELLのみ": ("SELL",)}
COLORS = {"BUY": "#14775e", "SELL": "#b14152"}
INK = "#172b3c"
MUTED = "#4e6375"
BORDER = "#d6dfe7"
SURFACE = "#ffffff"
CANVAS = "#edf2f6"


def price(value):
    return "―" if value is None else f"{value:.10g}"


def ratio(value):
    return "―" if value is None else f"{value:.2f}"


def direction_status(direction):
    return STATUS[direction.status] if direction is not None else "データ未取得"


def meter_extent(score):
    return -180 * score / 100 if score is not None else 0


def attainment(component):
    if component is None or component.maximum <= 0:
        return None
    return 100 * component.points / component.maximum


def radar_points(values, cx, cy, radius):
    points = []
    for index, value in enumerate(values):
        angle = math.tau * index / len(AXES) - math.pi / 2
        if value is None:
            points.append(None)
        else:
            length = radius * max(0, min(value, 100)) / 100
            points.append(
                (cx + length * math.cos(angle), cy + length * math.sin(angle))
            )
    return tuple(points)


def level_text(direction):
    if direction is None:
        return "エントリー ―    SL ―\nTP ―    RR ―"
    stop_status = "候補あり" if direction.stop is not None else "未算出"
    lines = [
        f"エントリー {price(direction.entry)}",
        f"SL {price(direction.stop)}  [{stop_status}]",
    ]
    if not direction.targets:
        lines.append("TP ―  [未算出]    RR ―")
    for index, target in enumerate(direction.targets):
        label = "主要TP" if index == 0 else f"代替TP {index}"
        lines.append(
            f"{label} {price(target.price)}  [候補あり]    RR {ratio(target.rr)}"
        )
    return "\n".join(lines)


class ScrollPane(ttk.Frame):
    def __init__(self, parent, *, background=CANVAS):
        super().__init__(parent)
        self.canvas = canvas = tk.Canvas(
            self, background=background, highlightthickness=0
        )
        scroll = ttk.Scrollbar(self, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        self.content = ttk.Frame(canvas)
        window = canvas.create_window(0, 0, window=self.content, anchor="nw")
        self.content.bind(
            "<Configure>",
            lambda _event: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas.bind(
            "<Configure>", lambda event: canvas.itemconfigure(window, width=event.width)
        )
        self.wheel_binding = self.winfo_toplevel().bind(
            "<MouseWheel>", self.scroll, add="+"
        )
        self.bind("<Destroy>", self.unbind_wheel)

    def scroll(self, event):
        if str(event.widget).startswith(f"{self}.") and not isinstance(
            event.widget, tk.Text
        ):
            steps = max(1, abs(event.delta) // 120)
            self.canvas.yview_scroll(-steps if event.delta > 0 else steps, "units")
            return "break"

    def unbind_wheel(self, event):
        if event.widget is self:
            self.winfo_toplevel().unbind("<MouseWheel>", self.wheel_binding)


class Meter(tk.Canvas):
    def __init__(self, parent, side):
        self.scale = max(1.0, parent.winfo_fpixels("1i") / 96)
        super().__init__(
            parent,
            height=round(146 * self.scale),
            width=160,
            background=SURFACE,
            highlightthickness=0,
        )
        self.side = side
        self.direction = None
        self.bind("<Configure>", lambda _event: self.draw())

    def show(self, direction):
        self.direction = direction
        self.draw()

    def draw(self):
        self.delete("all")
        width = self.winfo_width()
        if width < 50:
            return
        center = width / 2
        radius = min(76 * self.scale, width / 2 - 22)
        baseline = 98 * self.scale
        box = (center - radius, baseline - radius, center + radius, baseline + radius)
        self.create_arc(
            *box,
            start=180,
            extent=-180,
            style="arc",
            width=10 * self.scale,
            outline=BORDER,
        )
        score = self.direction.score if self.direction else None
        color = COLORS[self.side]
        if score:
            self.create_arc(
                *box,
                start=180,
                extent=meter_extent(score),
                style="arc",
                width=10 * self.scale,
                outline=color,
                tags="score_arc",
            )
        self.create_text(
            center,
            9 * self.scale,
            text=self.side,
            fill=color,
            font=("Segoe UI", 10, "bold"),
        )
        self.create_text(
            center,
            78 * self.scale,
            text="―" if score is None else f"{score} / 100",
            fill=INK,
            font=("Segoe UI", 21, "bold"),
            tags="score_value",
        )
        grade = self.direction.grade if self.direction else None
        self.create_text(
            center,
            104 * self.scale,
            text=grade or "―",
            fill=INK,
            font=("TkDefaultFont", 10),
        )
        status_color = {"ok": "#14644f", "warning": "#805217", "unavailable": "#a73344"}
        status = self.direction.status if self.direction else ""
        self.create_text(
            center,
            128 * self.scale,
            text=direction_status(self.direction),
            fill=status_color.get(status, MUTED),
            font=("TkDefaultFont", 10, "bold"),
        )


class Radar(tk.Canvas):
    def __init__(self, parent):
        self.scale = max(1.0, parent.winfo_fpixels("1i") / 96)
        super().__init__(
            parent,
            height=round(250 * self.scale),
            width=280,
            background=SURFACE,
            highlightthickness=0,
        )
        self.series = {}
        self.fill_image = None
        self.axis_font = font.nametofont("TkDefaultFont", root=self).copy()
        self.axis_font.configure(size=9)
        self.bind("<Configure>", lambda _event: self.draw())

    def show(self, series):
        self.series = series
        self.draw()

    def draw(self):
        self.delete("all")
        self.fill_image = None
        width, height = self.winfo_width(), self.winfo_height()
        if width < 150 or height < 150:
            return
        cx, cy = width / 2, height / 2 + 4
        side_label = max(self.axis_font.measure(AXES[index]) for index in (1, 4))
        radius = min(
            height / 2 - 37 * self.scale,
            width * 0.23,
            max(12, width / 2 - side_label - 16 * self.scale),
        )
        polygons = {
            side: radar_points(values, cx, cy, radius)
            for side, values in self.series.items()
        }
        image = Image.new("RGBA", (width, height))
        for side, points in polygons.items():
            if None not in points:
                layer = Image.new("RGBA", image.size)
                color = tuple(int(COLORS[side][i : i + 2], 16) for i in (1, 3, 5))
                ImageDraw.Draw(layer).polygon(points, fill=(*color, 58))
                image = Image.alpha_composite(image, layer)
        self.fill_image = ImageTk.PhotoImage(image, master=self)
        self.create_image(0, 0, image=self.fill_image, anchor="nw")
        for level in (25, 50, 75, 100):
            vertices = radar_points((level,) * len(AXES), cx, cy, radius)
            self.create_line(*vertices, vertices[0], fill=BORDER)
        for index, (x, y) in enumerate(
            radar_points((100,) * len(AXES), cx, cy, radius)
        ):
            self.create_line(cx, cy, x, y, fill=BORDER)
            label_x, label_y, anchor = x, y + 16 * self.scale, "center"
            if index == 0:
                label_y = y - 15 * self.scale
            elif index == 1:
                label_x, label_y, anchor = x + 9 * self.scale, y, "w"
            elif index == 4:
                label_x, label_y, anchor = x - 9 * self.scale, y, "e"
            else:
                label_x = cx + (width * 0.16 if index == 2 else -width * 0.16)
            self.create_text(
                label_x,
                label_y,
                text=AXES[index],
                anchor=anchor,
                fill=MUTED,
                font=self.axis_font,
                tags="axis_label",
            )
        for side, points in polygons.items():
            for first, second in zip(points, (*points[1:], points[0]), strict=True):
                if first is not None and second is not None:
                    self.create_line(
                        *first, *second, fill=COLORS[side], width=2, tags=side
                    )
            for point in points:
                if point is not None:
                    x, y = point
                    self.create_oval(
                        x - 3,
                        y - 3,
                        x + 3,
                        y + 3,
                        fill=COLORS[side],
                        outline="",
                        tags=side,
                    )


class RealtimeView(ScrollPane):
    def __init__(self, parent):
        super().__init__(parent)
        self.result = None
        page = self.content
        style = ttk.Style(self)
        style.configure("Realtime.TFrame", background=CANVAS)
        page.configure(style="Realtime.TFrame", padding=(12, 10))
        ttk.Label(
            page,
            text="条件適合度。勝率ではありません。",
            background=CANVAS,
            foreground=MUTED,
        ).pack(anchor="w", pady=(0, 5))
        meters = ttk.Frame(page, style="Realtime.TFrame")
        meters.pack(fill="x")
        self.meters = {}
        for column, side in enumerate(COLORS):
            meters.columnconfigure(column, weight=1, uniform="meter")
            self.meters[side] = Meter(meters, side)
            self.meters[side].grid(
                row=0,
                column=column,
                sticky="ew",
                padx=(0, 5) if column == 0 else (5, 0),
            )
        chart = ttk.LabelFrame(page, text="項目別の達成率", padding=8)
        chart.pack(fill="x", pady=(10, 0))
        chart.columnconfigure(0, weight=1)
        controls = ttk.Frame(chart)
        controls.grid(row=0, column=0, columnspan=2, sticky="ew")
        self.mode = tk.StringVar(master=self, value="重ね合わせ")
        choices = ttk.Combobox(
            controls,
            textvariable=self.mode,
            values=tuple(MODES),
            state="readonly",
            width=15,
        )
        choices.pack(side="left")
        choices.bind("<<ComboboxSelected>>", lambda _event: self.update_radar())
        for side, color in COLORS.items():
            ttk.Label(controls, text=side, foreground=color).pack(
                side="left", padx=(12, 0)
            )
        self.radar = Radar(chart)
        self.radar.grid(row=1, column=0, sticky="ew", pady=(5, 0))
        table = ttk.Frame(chart, padding=(10, 4))
        table.grid(row=1, column=1, sticky="ns")
        self.cells = {}
        for column, label in enumerate(("項目", "BUY", "SELL")):
            ttk.Label(table, text=label, foreground=COLORS.get(label, INK)).grid(
                row=0, column=column, sticky="w", padx=5
            )
        for row, label in enumerate(AXES, 1):
            ttk.Label(table, text=label).grid(row=row, column=0, sticky="w", pady=6)
            for column, side in enumerate(COLORS, 1):
                value = self.cells[side, row - 1] = tk.StringVar(master=self, value="―")
                ttk.Label(table, textvariable=value, width=11).grid(
                    row=row, column=column, padx=4
                )

        def arrange_chart(event):
            compact = event.width < table.winfo_reqwidth() + 310 * self.radar.scale
            self.radar.grid_configure(columnspan=2 if compact else 1)
            table.grid_configure(
                row=2 if compact else 1,
                column=0 if compact else 1,
                columnspan=2 if compact else 1,
            )

        chart.bind("<Configure>", arrange_chart)
        levels = ttk.Frame(page, style="Realtime.TFrame")
        levels.pack(fill="x", pady=(10, 0))
        self.levels = {}
        for index, side in enumerate(COLORS):
            levels.columnconfigure(index, weight=1, uniform="levels")
            card = ttk.LabelFrame(levels, text=f"{side} 価格候補", padding=10)
            card.grid(
                row=0,
                column=index,
                sticky="nsew",
                padx=(0, 5) if index == 0 else (5, 0),
            )
            value = self.levels[side] = tk.StringVar(master=self)
            label = ttk.Label(card, textvariable=value, justify="left")
            label.pack(fill="x")
            card.bind(
                "<Configure>",
                lambda event, label=label: label.configure(
                    wraplength=max(100, event.width - 28)
                ),
            )
        alerts = ttk.LabelFrame(page, text="警告・注意事項", padding=10)
        alerts.pack(fill="x", pady=(10, 0))
        self.warnings = tk.StringVar(master=self)
        notice = ttk.Label(alerts, textvariable=self.warnings, justify="left")
        notice.pack(fill="x")
        alerts.bind(
            "<Configure>",
            lambda event: notice.configure(wraplength=max(100, event.width - 28)),
        )
        self.show(None, ())

    def show(self, result, warnings):
        self.result = result
        for side, meter in self.meters.items():
            direction = getattr(result, side.lower()) if result else None
            meter.show(direction)
            self.levels[side].set(level_text(direction))
        self.show_warnings(warnings)
        self.update_radar()

    def show_warnings(self, warnings):
        self.warnings.set("\n".join(warnings) if warnings else "―")

    def update_radar(self):
        series = {}
        for side in COLORS:
            direction = getattr(self.result, side.lower()) if self.result else None
            components = direction.components if direction else ()
            values = [None] * len(AXES)
            for index in range(len(AXES)):
                component = components[index] if index < len(components) else None
                values[index] = attainment(component)
                self.cells[side, index].set(
                    f"{component.points:g}/{component.maximum:g}" if component else "―"
                )
            if side in MODES[self.mode.get()] and any(
                value is not None for value in values
            ):
                series[side] = tuple(values)
        self.radar.show(series)
