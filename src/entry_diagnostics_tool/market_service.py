import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime

from .chart_model import FrameSeries
from .market_diagnosis import MarketDiagnosis, MarketSettings, diagnose_market
from .market_history import SnapshotStorageError
from .model import DataError


@dataclass(frozen=True)
class MarketUpdate:
    source: str
    symbol: str
    updated_at: datetime
    result: MarketDiagnosis | None = None
    error: str | None = None
    history_id: int | None = None
    storage_warning: str | None = None
    charts: dict[str, FrameSeries] = field(default_factory=dict)


class MarketService:
    """One source and connection configuration per instance."""

    def __init__(self, source, settings, history, clock=None):
        self.source = source
        self.settings = settings
        self.history = history
        self.clock = clock or (lambda: datetime.now(UTC))
        self.saved = {}

    def update(self, symbol, *, manual):
        source = self.source.name
        config = MarketSettings.from_settings(self.settings, symbol)
        try:
            snapshot = self.source.read(symbol, self.settings.symbols[symbol])
        except DataError as error:
            at = self.clock()
            key = ("failure", error.dedupe_key or str(error))
            record, warning = self.persist(
                (source, symbol), key, manual, config, at, failure="source_read_failed"
            )
            return MarketUpdate(
                source,
                symbol,
                at,
                error=str(error),
                history_id=record,
                storage_warning=warning,
            )

        at = self.clock()
        charts = {}
        result = diagnose_market(snapshot, config, chart_frames=charts)
        key = (
            tuple(frame.closed_at for frame in result.frames),
            result.availability,
            result.quote_state,
            result.structure_state,
            result.costs.availability,
            tuple(frame.availability for frame in result.frames),
            tuple(direction.reasons for direction in result.directions),
            result.as_of if result.reference else None,
        )
        record, warning = self.persist(
            (source, symbol), key, manual, config, at, snapshot=snapshot
        )
        return MarketUpdate(
            source,
            symbol,
            at,
            result,
            history_id=record,
            storage_warning=warning,
            charts=charts,
        )

    def persist(self, scope, key, manual, config, at, *, snapshot=None, failure=None):
        previous = self.saved.get(scope)
        if not manual and previous is not None and previous[0] == key:
            return previous[1], previous[2]
        warning = None
        try:
            if snapshot is not None:
                try:
                    record = self.history.save(snapshot, config)
                except SnapshotStorageError:
                    warning = "入力に保存不能な値があります。診断は表示し、入力なしの履歴を記録します。"
                    record = self.history.save_failure(
                        evaluated_at=at,
                        source=scope[0],
                        settings=config,
                        reason="snapshot_not_serializable",
                    )
            else:
                record = self.history.save_failure(
                    evaluated_at=at,
                    source=scope[0],
                    settings=config,
                    reason=failure,
                )
        except (OSError, sqlite3.Error, ValueError):
            message = "履歴を保存できません。DBの場所・アクセス権・使用状況を確認してください。"
            return None, f"{warning} {message}" if warning else message
        self.saved[scope] = (key, record, warning)
        return record, warning
