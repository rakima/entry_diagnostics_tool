import tkinter as tk
from datetime import UTC, datetime
from tkinter import ttk

from .market_view import JST, flexible_label, reason_text
from .realtime_view import ScrollPane
from .simulator import FIELDS, InputScope, Provenance, import_mode, simulate

LABEL = {"entry": "入口", "stop": "SL", "target": "TP", "cost": "追加往復コスト"}
INPUT_REASON = {
    "empty": "入力してください",
    "invalid_number": "有限の数値を入力してください",
    "out_of_range": "取り扱える数値の範囲を超えています",
    "negative_cost": "0以上を入力してください",
    "nonpositive_price": "正の価格を入力してください",
}


def formatted(value):
    return "―" if value is None else f"{value:.8g}"


def timestamp(value):
    return (
        value.astimezone(JST).strftime("%Y-%m-%d %H:%M:%S JST")
        if value is not None
        else "―"
    )


class SimulatorView(ScrollPane):
    def __init__(self, parent, selected_levels, *, clock=None):
        super().__init__(parent)
        self.selected_levels = selected_levels
        self.clock = clock or (lambda: datetime.now(UTC))
        self.scope = None
        self.input_scope = None
        self.latest = None
        self.provenance = None
        self.imported_as = None
        self.side = tk.StringVar(master=self, value="BUY")
        self.values = {
            name: tk.StringVar(master=self, value="0" if name == "cost" else "")
            for name in FIELDS
        }
        self.context = tk.StringVar(master=self)
        self.origin = tk.StringVar(master=self)
        self.mismatch = tk.StringVar(master=self)
        self.notice = tk.StringVar(master=self)
        self.output = tk.StringVar(master=self)
        self.validation = tk.StringVar(master=self)
        self.mode = tk.StringVar(master=self)
        self.price_sides = tk.StringVar(master=self)

        source = self.section("取り込み元")
        for variable in (self.context, self.mode, self.origin, self.mismatch):
            flexible_label(source, textvariable=variable).pack(fill="x")
        actions = self.section("参考値の取り込み")
        ttk.Button(actions, text="現在価格を取り込む", command=self.import_live).pack(
            anchor="w", pady=2
        )
        ttk.Button(
            actions,
            text="表示時点の入口を取り込む（CSV・参考）",
            command=self.import_historical,
        ).pack(anchor="w", pady=2)
        ttk.Button(
            actions,
            text="選択中の参考条件を取り込む（表示時点）",
            command=self.import_reference,
        ).pack(anchor="w", pady=2)
        flexible_label(actions, textvariable=self.notice, foreground="#85521c").pack(
            fill="x"
        )

        form = self.section("手動入力（価格幅）")
        form.columnconfigure(1, weight=1)
        ttk.Label(form, text="方向").grid(row=0, column=0, sticky="w")
        ttk.Combobox(
            form,
            textvariable=self.side,
            values=("BUY", "SELL"),
            state="readonly",
            width=12,
        ).grid(row=0, column=1, sticky="w")
        flexible_label(form, textvariable=self.price_sides).grid(
            row=1, columnspan=2, sticky="ew", pady=4
        )
        for row, name in enumerate(FIELDS, start=2):
            ttk.Label(form, text=LABEL[name]).grid(
                row=row, column=0, sticky="w", padx=(0, 12)
            )
            ttk.Entry(form, textvariable=self.values[name], width=26).grid(
                row=row, column=1, sticky="w", pady=2
            )
        ttk.Button(form, text="入力をクリア", command=self.clear_input).grid(
            row=6, columnspan=2, sticky="w", pady=(6, 0)
        )

        result = self.section("損益計算")
        flexible_label(result, textvariable=self.output).pack(fill="x")
        flexible_label(result, textvariable=self.validation, foreground="#85521c").pack(
            fill="x"
        )
        flexible_label(
            result,
            text="理論損益分岐勝率は入力した利確・損切りの二結果に基づく計算値です。予測勝率ではありません。",
        ).pack(fill="x", pady=(4, 0))
        for variable in (self.side, *self.values.values()):
            variable.trace_add("write", self.edited)
        self.render()

    def section(self, title):
        box = ttk.LabelFrame(self.content, text=title, padding=10)
        box.pack(fill="x", padx=8, pady=4)
        return box

    def set_market(self, scope: InputScope, result):
        changed = scope != self.scope
        self.scope = scope
        self.latest = result
        self.context.set(f"現在選択  {scope.symbol}  接続世代 {scope.connection}")
        if changed:
            self.notice.set("")
        mode = import_mode(result, self.clock())
        self.mode.set(
            {
                "live": "最新のMT5気配を取り込み可",
                "historical": "表示時点の仮想条件を取り込み可（現在価格の取り込みは利用不可）",
                None: "取り込める最新結果なし",
            }[mode]
        )
        self.show_origin()

    def show_origin(self):
        scope = self.input_scope
        if self.provenance:
            source = self.provenance
            self.origin.set(
                f"入力元  {source.broker_symbol}（{source.scope.symbol}）  {source.source.upper()}  "
                f"接続世代 {source.scope.connection}  ／  {self.imported_as}  ／  参考時点 {'あり' if source.reference else 'なし'}\n"
                f"気配 {timestamp(source.quote_time)}  評価 {timestamp(source.evaluated_at)}  使用時点 {timestamp(source.as_of)}\n"
                f"ティック {formatted(source.tick)}  M5 ATR {formatted(source.atr)}  ATR確定時刻 {timestamp(source.atr_at)}"
            )
        elif scope:
            self.origin.set(
                f"入力元  手動入力（{scope.symbol}  接続世代 {scope.connection}）  気配・ATRの参照なし"
            )
        else:
            self.origin.set("入力元  ―")
        self.mismatch.set(
            "入力元と現在選択の銘柄または接続世代が異なります。現在の銘柄の条件として使用する場合は、入力をクリアするか参考条件を一括で取り込んでください。"
            if scope is not None and scope != self.scope
            else ""
        )

    def edited(self, *_args):
        if self.input_scope is None and (
            any(self.values[field].get() for field in FIELDS[:-1])
            or self.values["cost"].get() != "0"
        ):
            self.input_scope = self.scope
        self.render()

    def clear_input(self):
        for field, var in self.values.items():
            var.set("0" if field == "cost" else "")
        self.input_scope = self.provenance = self.imported_as = None
        self.notice.set("")
        self.render()

    def import_live(self):
        self.import_entry("live")

    def import_historical(self):
        self.import_entry("historical")

    def import_entry(self, required_mode):
        result = self.latest
        mode = import_mode(result, self.clock())
        if mode != required_mode:
            self.notice.set(
                "現在価格を取り込めません。CSV・参考時点は表示時点の入口を取り込んでください。"
                if mode == "historical"
                else "この操作で取り込める気配がありません。"
            )
            return
        if self.input_scope is not None and self.input_scope != self.scope:
            self.notice.set(
                "他の銘柄・接続の入力が残っています。クリアするか参考条件を一括で取り込んでください。"
            )
            return
        self.set_provenance(mode, result)
        quote = result.quote
        self.values["entry"].set(
            str(quote.ask if self.side.get() == "BUY" else quote.bid)
        )
        self.notice.set(
            "入口だけ取り込みました。SL・TP・追加往復コストは入力欄の値を使います。"
        )

    def import_reference(self):
        result = self.latest
        mode = import_mode(result, self.clock())
        if mode is None:
            self.notice.set(
                "最新の参考条件を取得できません。前回表示からの取り込みはできません。"
            )
            return
        side = self.side.get()
        direction = next(item for item in result.directions if item.side == side)
        selected = self.selected_levels(side, result)
        missing = [key for key in ("SL", "TP") if key not in selected]
        if missing:
            self.notice.set(
                f"{side} の{'・'.join(missing)}を市場診断で選択してください。"
                + (f" {reason_text(direction.reasons)}" if direction.reasons else "")
            )
            return
        if direction.entry is None:
            self.notice.set("選択方向の入口価格を取得できません。")
            return
        self.set_provenance(mode, result)
        values = (
            direction.entry,
            selected["SL"].exit_price,
            selected["TP"].exit_price,
            result.costs.extra_cost,
        )
        for field, value in zip(FIELDS, values):
            self.values[field].set(str(value))
        self.notice.set(f"{side}の入口・SL・TP・追加往復コストを一括で取り込みました。")

    def set_provenance(self, mode, result):
        self.input_scope = self.scope
        self.provenance = Provenance.from_result(self.scope, result)
        self.imported_as = "MT5気配のコピー" if mode == "live" else "表示時点の仮想条件"

    def render(self):
        source = self.provenance
        side = self.side.get()
        self.price_sides.set(
            "BUY 入口 Ask  ／  SL・TP出口 Bid"
            if side == "BUY"
            else "SELL 入口 Bid  ／  SL・TP出口 Ask"
        )
        outcome = simulate(
            side,
            {name: var.get() for name, var in self.values.items()},
            tick=source.tick if source else None,
            atr=source.atr if source else None,
        )
        pay = outcome.payoff
        break_even = (
            f"{pay.break_even:.4%}" if pay and pay.break_even is not None else "―"
        )
        lines = [
            f"損失幅 {formatted(pay.loss if pay else None)}  ／  利益幅 {formatted(pay.reward if pay else None)}  ／  追加往復コスト {formatted(outcome.cost)}",
            f"RR {formatted(pay.rr if pay else None)}  ／  理論損益分岐勝率 {break_even}",
        ]
        if outcome.atr_distances is None:
            lines.append("ATR換算  ―")
        else:
            sl, tp, loss, reward = map(formatted, outcome.atr_distances)
            lines.extend(
                (
                    f"価格距離/ATR   SL {sl}   TP {tp}",
                    f"コスト反映後/ATR   損失幅 {loss}   利益幅 {reward}",
                )
            )
        errors = [
            f"{LABEL[field]}  {INPUT_REASON[reason]}"
            for field, reason in outcome.errors
        ]
        if pay and pay.reason:
            errors.append(
                f"{side}側の価格関係を満たすようにSL・TPを再入力してください。"
                if pay.reason == "invalid_price_order"
                else reason_text((pay.reason,))
            )
        if outcome.off_tick:
            names = "・".join(LABEL[field] for field in outcome.off_tick)
            errors.append(
                f"{names}が参照ティックに一致しません。入力価格のまま仮想条件として計算します。"
            )
        elif not outcome.tick_known:
            errors.append("ティックサイズ未確認。入力は仮想価格として扱います。")
        self.output.set("\n".join(lines))
        self.validation.set("\n".join(errors))
        self.show_origin()
