from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .model import (
    FRAMES,
    MT5_QUOTE_CLOCK_TOLERANCE,
    Bar,
    DataError,
    Quote,
    Snapshot,
    finite_price,
)


@dataclass(frozen=True)
class ClockPeriod:
    start: datetime
    end: datetime
    offset_seconds: int

    def __post_init__(self):
        if (
            self.start.utcoffset() != timedelta(0)
            or self.end.utcoffset() != timedelta(0)
            or self.start >= self.end
            or type(self.offset_seconds) is not int
            or abs(self.offset_seconds) > 14 * 3600
            or self.offset_seconds % 60
        ):
            raise ValueError(
                "時計プロファイルにはUTCの期間と分単位のオフセットが必要です"
            )


def normalize(raw, periods, *, label="MT5"):
    raw_time = datetime.fromtimestamp(raw, UTC)
    candidates = []
    for period in periods:
        actual = raw_time - timedelta(seconds=period.offset_seconds)
        if period.start <= actual < period.end:
            candidates.append(actual)
    if not candidates:
        raise DataError(
            f"{label}の時刻が時計設定で変換できません。取得履歴全体を覆う期間とオフセットを確認してください"
        )
    if len(candidates) > 1:
        raise DataError(
            f"{label}の時刻を一意に正規化できません。時計設定の切替境界を確認してください"
        )
    return candidates[0]


class FutureQuoteError(DataError):
    dedupe_key = "mt5_future_quote"

    def __init__(self, raw_ms: int, quote_at: datetime, pc_at: datetime):
        raw_at = datetime.fromtimestamp(raw_ms / 1000, UTC)
        raw_text = raw_at.replace(tzinfo=None).isoformat(timespec="milliseconds")
        offset = int((raw_at - quote_at).total_seconds())
        delta = (quote_at - pc_at).total_seconds()
        super().__init__(
            "MT5の気配値が未来時刻です。時計設定とPC時刻を確認してください"
            f" | MT5受信時刻（未補正）={raw_text}"
            f" | 適用オフセット={offset:+d}秒"
            f" | 補正後の気配UTC={quote_at.isoformat(timespec='microseconds')}"
            f" | PC UTC={pc_at.isoformat(timespec='microseconds')}"
            f" | 差分（気配−PC）={delta:+.6f}秒"
            f" | 許容差={MT5_QUOTE_CLOCK_TOLERANCE.total_seconds():g}秒"
        )


class MT5Source:
    name = "mt5"

    def __init__(
        self,
        terminal: Path,
        expected_account: int,
        expected_server: str,
        periods: tuple[ClockPeriod, ...],
        rules,
        *,
        gateway=None,
        clock=None,
        allow_partial=False,
    ):
        self.terminal = terminal
        self.identity = (expected_account, expected_server)
        self.periods = tuple(sorted(periods, key=lambda period: period.start))
        if not self.periods or any(
            left.end != right.start
            for left, right in zip(self.periods, self.periods[1:])
        ):
            raise ValueError("時計プロファイルの期間は連続している必要があります")
        self.rules = rules
        self.gateway = gateway
        self.allow_partial = allow_partial
        self.clock = clock or (lambda: datetime.now(UTC))

    def read(self, symbol, config):
        mt5 = self.gateway
        if mt5 is None:
            try:
                import MetaTrader5 as mt5
            except (ImportError, OSError) as error:
                raise DataError(
                    "MetaTrader5を読み込めません。Windows x64とmt5依存を確認してください"
                ) from error
        try:
            if not mt5.initialize(path=str(self.terminal), timeout=5000):
                raise DataError(
                    "MT5接続に失敗しました。指定端末と既存ログインを確認してください"
                )
            self._verify(mt5)
            info = mt5.symbol_info(config.broker_symbol)
            if info is None or info.name != config.broker_symbol or not info.visible:
                raise DataError(
                    "設定した銘柄が取得できません。MT5の気配値表示を確認してください"
                )
            # SYMBOL_CHART_MODE_BID is 0 in the MT5 symbol metadata.
            if info.chart_mode != 0:
                raise DataError("MT5のチャート価格基準がBidではありません")
            for _ in range(2):
                start, _ = self._quote(mt5, config.broker_symbol)
                frames, open_m5 = self._bars(mt5, config.broker_symbol)
                quote, raw_ms = self._quote(mt5, config.broker_symbol)
                at = self.clock()
                if quote.time - at > MT5_QUOTE_CLOCK_TOLERANCE:
                    raise FutureQuoteError(raw_ms, quote.time, at)
                end_m5 = open_m5 + timedelta(seconds=FRAMES["M5"])
                if open_m5 <= start.time <= quote.time < end_m5:
                    reference = (
                        at >= end_m5
                        or (at - quote.time).total_seconds()
                        > self.rules.quote_age_seconds
                    )
                    self._verify(mt5)
                    return Snapshot(
                        symbol,
                        config.broker_symbol,
                        self.name,
                        quote.time if reference else at,
                        quote,
                        frames,
                        finite_price(info.trade_tick_size),
                        reference=reference,
                        oanda_japan_daily_break=self.identity[1]
                        .casefold()
                        .startswith("oanda-japan"),
                    )
            raise DataError(
                "取得中にM5が切り替わったか、気配値と形成中の足の時刻が一致しません"
            )
        except (OSError, RuntimeError, OverflowError) as error:
            raise DataError("MT5データ取得に失敗しました") from error
        finally:
            mt5.shutdown()

    def _verify(self, mt5):
        terminal = mt5.terminal_info()
        account = mt5.account_info()
        if (
            terminal is None
            or not terminal.connected
            or account is None
            or (account.login, account.server) != self.identity
        ):
            raise DataError("接続済みMT5端末の照合に失敗しました")

    def _quote(self, mt5, symbol):
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            raise DataError("MT5の気配値を取得できません")
        raw_ms = tick.time_msc
        instant = normalize(raw_ms / 1000, self.periods, label="MT5気配値")
        return Quote(instant, finite_price(tick.bid), finite_price(tick.ask)), raw_ms

    def _bars(self, mt5, symbol):
        frames = {}
        current_m5 = None
        for frame in FRAMES:
            rows = mt5.copy_rates_from_pos(
                symbol, getattr(mt5, f"TIMEFRAME_{frame}"), 0, self.rules.warmup + 1
            )
            if rows is None or len(rows) < 2:
                if self.allow_partial and frame != "M5":
                    frames[frame] = ()
                    continue
                raise DataError(f"MT5の{frame}足データを取得できません")
            ordered = sorted(
                (
                    Bar(
                        normalize(
                            int(row["time"]), self.periods, label=f"MT5 {frame}足"
                        ),
                        *(
                            float(row[key])
                            if self.allow_partial
                            else finite_price(row[key])
                            for key in ("open", "high", "low", "close")
                        ),
                    )
                    for row in rows
                ),
                key=lambda bar: bar.opened,
            )
            if ordered[-1].opened == ordered[-2].opened:
                raise DataError(f"MT5の{frame}足に重複があります")
            if frame == "M5":
                current_m5 = ordered[-1].opened
            frames[frame] = tuple(ordered[:-1])
        return frames, current_m5
