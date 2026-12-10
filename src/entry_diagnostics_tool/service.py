import logging
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime

from .engine import diagnose, unavailable
from .model import DataError, Diagnosis

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Update:
    result: Diagnosis
    record_id: int | None
    storage_warning: str | None


class DiagnosticService:
    def __init__(self, source, settings, history, clock=None):
        self.source = source
        self.settings = settings
        self.history = history
        self.clock = clock or (lambda: datetime.now(UTC))
        self.last_m5 = {}

    def update(self, symbol, *, manual):
        config = self.settings.symbols[symbol]
        snapshot = None
        failure_key = None
        try:
            snapshot = self.source.read(symbol, config)
            result = diagnose(snapshot, self.settings)
        except DataError as error:
            failure_key = error.dedupe_key
            result = unavailable(
                symbol, config.broker_symbol, self.source.name, self.clock(), str(error)
            )
        m5 = result.closed_at.get("M5")
        ready = any(side.score is not None for side in (result.buy, result.sell))
        marker = (
            m5,
            result.status,
            ready,
            result.reference,
            result.at if result.reference else None,
            (failure_key or result.warnings) if m5 is None else (),
        )
        if not manual and self.last_m5.get(symbol) == marker:
            return None
        try:
            record_id = self.history.save(result, snapshot, self.settings)
        except (OSError, sqlite3.Error, ValueError):
            LOGGER.warning("診断履歴の保存に失敗 symbol=%s", symbol)
            return Update(result, None, "診断履歴を保存できませんでした")
        self.last_m5[symbol] = marker
        return Update(result, record_id, None)
