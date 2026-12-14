import tkinter as tk
from tkinter import ttk


class MetricRow(ttk.Frame):
    def __init__(self, parent, labels):
        super().__init__(parent)
        self.metrics = {}
        for index, label in enumerate(labels):
            self.columnconfigure(index, weight=1)
            cell = ttk.Frame(self, padding=(4, 3))
            cell.grid(row=0, column=index, sticky="nsew")
            ttk.Label(cell, text=label, foreground="#405b72").pack(anchor="w")
            value = self.metrics[label] = tk.StringVar(master=self, value="―")
            ttk.Label(
                cell,
                textvariable=value,
                font=("Segoe UI", 14, "bold"),
                foreground="#172c42",
            ).pack(anchor="w")

    def show(self, *values):
        for var, value in zip(self.metrics.values(), values):
            var.set(value)


class WidthComparison(tk.Canvas):
    def __init__(self, parent):
        super().__init__(parent, height=58, background="#ffffff", highlightthickness=0)
        self.values = (None, None)
        self.bind("<Configure>", lambda _: self.draw())

    def show(self, loss, reward):
        self.values = loss, reward
        self.draw()

    def draw(self):
        self.delete("all")
        width = max(1, self.winfo_width())
        space = max(width / 2 - 15, 0)
        maximum = max(
            (abs(value) for value in self.values if value is not None), default=0
        )
        center = width / 2
        self.create_line(center, 4, center, 54, fill="#a5b7c5")
        for row, (label, value, color) in enumerate(
            zip(
                ("損失幅（負側）", "利益幅（符号付き）"),
                self.values,
                ("#6b719c", "#33828a"),
            )
        ):
            top = 5 + 25 * row
            self.create_text(7, top + 6, text=label, fill="#405b72", anchor="w")
            if maximum and value is not None:
                signed = -value if row == 0 else value
                edge = center + space * (signed / maximum)
                self.create_rectangle(
                    min(center, edge),
                    top + 13,
                    max(center, edge),
                    top + 22,
                    fill=color,
                    outline="",
                )
