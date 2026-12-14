import tkinter as tk
from math import isfinite
from tkinter import ttk

from .display_numbers import price_label
from .market_view import flexible_label, instant, level_key, number, reason_text
from .reference_comparison import comparison_rows, filter_sort
from .reference_display import numbered_levels
from .reference_heatmap import ReferenceHeatmap

FILTERS = (
    ("最小RR", "rr", False),
    ("最大損失幅", "loss", True),
    ("最大損失幅/ATR", "loss_atr", True),
    ("最小SL距離/ATR", "stop_atr", False),
    ("最大TP距離/ATR", "target_atr", True),
    ("最小利益幅", "reward", False),
    ("最大損益分岐率 (%)", "break_even", True),
)
COLUMNS = (
    ("sl", "SL"),
    ("tp", "TP"),
    ("sl_price", "SL出口"),
    ("tp_price", "TP出口"),
    ("loss", "損失幅"),
    ("reward", "利益幅"),
    ("rr", "RR"),
    ("break_even", "理論損益分岐率"),
    ("stop_atr", "SL距離/ATR"),
    ("target_atr", "TP距離/ATR"),
    ("loss_atr", "損失幅/ATR"),
    ("reward_atr", "利益幅/ATR"),
)
SORTABLE = {"loss", "reward", "rr", "break_even", "stop_atr", "target_atr"}
PURPOSES = {
    "なし": (None, False),
    "条件内の損失幅最小": ("loss", False),
    "条件内のRR最大": ("rr", True),
    "条件内の利益幅最大": ("reward", True),
    "条件内のTP距離最小": ("target_atr", False),
}


class ComparisonView(ttk.Frame):
    page_size = 100

    def __init__(self, parent, on_import):
        super().__init__(parent, padding=8)
        self.on_import = on_import
        self.side = tk.StringVar(master=self, value="BUY")
        self.purpose = tk.StringVar(master=self, value="なし")
        self.status = tk.StringVar(master=self)
        self.notice = tk.StringVar(master=self)
        self.result = None
        self.scope = None
        self.sort_key = None
        self.descending = False
        self.limits = ()
        self.selection_key = None
        self.page = 0
        self.selected_row = None
        self.presentation = tk.StringVar(master=self, value="ヒートマップ")
        controls = ttk.Frame(self)
        controls.pack(fill="x")
        for variable, values in (
            (self.side, ("BUY", "SELL")),
            (self.purpose, tuple(PURPOSES)),
        ):
            selector = ttk.Combobox(
                controls,
                state="readonly",
                textvariable=variable,
                values=values,
                width=12 if variable is self.side else 24,
            )
            selector.pack(side="left", padx=(0, 6))
            selector.bind(
                "<<ComboboxSelected>>",
                lambda event, var=variable: self.controls_changed(var),
            )
        mode = ttk.Combobox(
            controls,
            textvariable=self.presentation,
            values=("ヒートマップ", "詳細テーブル"),
            state="readonly",
            width=14,
        )
        mode.pack(side="left", padx=(0, 6))
        mode.bind("<<ComboboxSelected>>", lambda _: self.change_presentation())
        ttk.Button(
            controls, text="選択を手動入力へ", command=self.import_selected
        ).pack(side="left")
        fields = ttk.LabelFrame(
            self, text="条件フィルター（空欄は適用なし）", padding=5
        )
        self.filter_panel = fields
        self.filter_button = ttk.Button(
            controls, text="絞り込み", command=self.toggle_filters
        )
        self.filter_button.pack(side="left", padx=5)
        self.filters = {}
        for index, (label, key, _) in enumerate(FILTERS):
            row, column = divmod(index, 2)
            ttk.Label(fields, text=label).grid(
                row=row, column=column * 2, sticky="w", padx=3
            )
            var = self.filters[key] = tk.StringVar(master=self)
            ttk.Entry(fields, width=9, textvariable=var).grid(
                row=row, column=column * 2 + 1, sticky="w", padx=3
            )
        ttk.Button(fields, text="適用", command=self.apply_filters).grid(
            row=3, column=2, sticky="w"
        )
        ttk.Button(fields, text="解除", command=self.clear_filters).grid(
            row=3, column=3, sticky="w"
        )
        self.status_label = flexible_label(self, textvariable=self.status)
        self.status_label.pack(fill="x")
        flexible_label(self, textvariable=self.notice, foreground="#8a4412").pack(
            fill="x"
        )
        self.heatmap = ReferenceHeatmap(self, self.select_cell)
        self.table_panel = ttk.Frame(self)
        pager = ttk.Frame(self.table_panel)
        pager.pack(fill="x")
        ttk.Button(pager, text="前の100組", command=lambda: self.page_by(-1)).pack(
            side="left"
        )
        ttk.Button(pager, text="次の100組", command=lambda: self.page_by(1)).pack(
            side="left"
        )
        table = ttk.Frame(self.table_panel)
        table.pack(fill="both", expand=True)
        table.columnconfigure(0, weight=1)
        table.rowconfigure(0, weight=1)
        self.tree = ttk.Treeview(
            table,
            columns=[key for key, _ in COLUMNS],
            show="headings",
            selectmode="browse",
        )
        self.tree.grid(sticky="nsew")
        vertical = ttk.Scrollbar(table, command=self.tree.yview)
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal = ttk.Scrollbar(table, orient="horizontal", command=self.tree.xview)
        horizontal.grid(row=1, column=0, sticky="ew")
        self.tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        self.tree.tag_configure("purpose", background="#d5e7f2")
        for key, label in COLUMNS:
            self.tree.column(
                key,
                width=100 if key not in ("sl", "tp") else 56,
                stretch=False,
                anchor="e",
            )
            self.tree.heading(key, text=label, command=lambda key=key: self.sort(key))
        self.visible = {}
        self.tree.bind("<<TreeviewSelect>>", self.select)
        self.bind("<Map>", lambda _: self.render())
        self.change_presentation()

    def toggle_filters(self):
        if self.filter_panel.winfo_manager():
            self.filter_panel.pack_forget()
        else:
            self.filter_panel.pack(fill="x", pady=5, before=self.status_label)

    def change_presentation(self):
        heat = self.presentation.get() == "ヒートマップ"
        (self.table_panel if heat else self.heatmap).pack_forget()
        (self.heatmap if heat else self.table_panel).pack(fill="both", expand=True)
        self.render()

    def select_cell(self, row):
        self.selection_key = self.row_key(row)
        self.selected_row = row
        self.notice.set("")
        self.heatmap.selected = row.identity
        self.heatmap.draw()
        self.heatmap.show_details()

    def show(self, scope, result):
        if scope != self.scope:
            if self.selection_key is not None:
                self.notice.set("銘柄・接続の変更により選択を解除しました。")
            self.selection_key = None
            self.page = 0
        if (
            result is None or result.availability.state == "unavailable"
        ) and self.selection_key is not None:
            self.selection_key = None
            self.notice.set("最新の条件を確認できないため選択を解除しました。")
        self.scope, self.result = scope, result
        if self.winfo_ismapped() or self.selection_key is not None:
            self.render()

    def row_key(self, row):
        return (
            self.side.get(),
            level_key(row.stop, self.result.bands),
            level_key(row.target, self.result.bands),
        )

    def select(self, _event):
        selected = self.tree.selection()
        if selected and selected[0] in self.visible:
            self.selected_row = self.visible[selected[0]]
            self.selection_key = self.row_key(self.selected_row)

    def controls_changed(self, variable):
        if variable is self.purpose:
            self.sort_key, self.descending = PURPOSES[self.purpose.get()]
        self.page = 0
        self.render()

    def sort(self, key):
        if key not in SORTABLE:
            return
        self.descending = not self.descending if self.sort_key == key else False
        self.sort_key = key
        self.page = 0
        self.render()

    def apply_filters(self):
        limits = []
        for label, key, maximum in FILTERS:
            raw = self.filters[key].get().strip()
            if not raw:
                continue
            try:
                value = float(raw)
                if (
                    not isfinite(value)
                    or value < 0
                    or (key == "break_even" and value > 100)
                ):
                    raise ValueError
            except ValueError:
                self.notice.set(
                    f"{label}の入力を確認してください。適用済み条件を維持します。"
                )
                return
            limits.append((key, maximum, value / 100 if key == "break_even" else value))
        self.limits = tuple(limits)
        self.filter_button.configure(
            text=f"絞り込み ({len(limits)})" if limits else "絞り込み"
        )
        self.notice.set("")
        self.page = 0
        self.render()

    def clear_filters(self):
        for var in self.filters.values():
            var.set("")
        self.apply_filters()

    def page_by(self, step):
        self.page = max(0, self.page + step)
        self.render()

    def render(self):
        scroll = self.tree.yview()[0]
        horizontal = self.tree.xview()[0]
        children = self.tree.get_children()
        if children:
            self.tree.delete(*children)
        self.visible.clear()
        result = self.result
        if result is None or result.availability.state == "unavailable":
            self.selected_row = None
            self.heatmap.set_data((), (), (), (), (), None, None)
            self.status.set("比較できる最新の診断結果がありません。")
            if self.selection_key is not None:
                self.selection_key = None
                self.notice.set("最新の条件を確認できないため選択を解除しました。")
            return
        direction = next(
            item for item in result.directions if item.side == self.side.get()
        )
        atr = result.frames[0].atr
        rows, rejected = comparison_rows(direction, atr)
        matches = filter_sort(rows, self.limits, self.sort_key, self.descending)
        selected = (
            [row for row in matches if self.row_key(row) == self.selection_key]
            if self.selection_key is not None
            else []
        )
        self.selected_row = selected[0] if len(selected) == 1 else None
        if self.selection_key is not None and self.selected_row is None:
            self.selection_key = None
            self.notice.set(
                "選択した組み合わせが消失したか条件外になったため、選択を解除しました。"
            )
        key, descending = PURPOSES[self.purpose.get()]
        eligible = [row for row in matches if row.value(key) is not None] if key else []
        extreme = (max if descending else min)(
            (row.value(key) for row in eligible), default=None
        )
        self.page = min(self.page, max(0, (len(matches) - 1) // self.page_size))
        start = self.page * self.page_size
        shown = matches[start : start + self.page_size]
        basis = (
            "参考時点"
            if result.reference
            else "CSV評価時点"
            if result.source == "csv"
            else "診断時点"
        )
        sorting = dict(COLUMNS).get(self.sort_key, "候補順")
        winners = [row for row in eligible if row.value(key) == extreme]
        objective = (
            f"  ／  {self.purpose.get()} {number(extreme)}"
            + (
                f"  {winners[0].stop_name}/{winners[0].target_name}（同条件 {len(winners)}組）"
                if winners
                else ""
            )
            if key
            else ""
        )
        none_text = "指定条件に一致する候補なし。" if not matches and rows else ""
        self.status.set(
            f"{direction.side}  {basis} {instant(result.as_of)}  ／  条件一致 {len(matches)}/{len(rows)}組"
            f"  ／  不成立除外 {rejected}組  ／  {sorting}{' ↓' if self.descending else ' ↑' if self.sort_key else ''}{objective}"
            + (
                f"  ／  表示 {start + 1 if shown else 0}–{start + len(shown)}"
                if self.presentation.get() == "詳細テーブル"
                else ""
            )
            + "\n"
            + none_text
            + reason_text(direction.reasons)
        )
        tick = result.costs.tick_size
        if self.presentation.get() == "ヒートマップ":
            stops = tuple(name for name, _ in numbered_levels(direction, "SL"))
            targets = tuple(name for name, _ in numbered_levels(direction, "TP"))
            self.heatmap.set_data(
                stops,
                targets,
                rows,
                matches,
                winners,
                self.selected_row.identity if self.selected_row else None,
                tick,
                direction=direction,
                bands=result.bands,
            )
            return
        for row in shown:
            pay = row.pair.payoff
            vals = (
                row.stop_name,
                row.target_name,
                price_label(row.stop.exit_price, tick),
                price_label(row.target.exit_price, tick),
                number(pay.loss),
                number(pay.reward),
                number(pay.rr),
                f"{pay.break_even:.2%}",
                number(row.stop_atr),
                number(row.target_atr),
                number(row.loss_atr),
                number(row.reward_atr),
            )
            tags = (
                ("purpose",)
                if extreme is not None and row.value(key) == extreme
                else ()
            )
            token = self.tree.insert("", "end", values=vals, tags=tags)
            self.visible[token] = row
            if (
                self.selection_key is not None
                and self.row_key(row) == self.selection_key
            ):
                self.tree.selection_set(token)
        self.tree.yview_moveto(scroll)
        self.tree.xview_moveto(horizontal)

    def import_selected(self):
        if self.selected_row is None or self.result is None:
            self.notice.set("取り込む組み合わせを選択してください。")
            return
        self.on_import(self.result, self.side.get(), self.selected_row)
