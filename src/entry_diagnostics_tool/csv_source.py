import csv
import json
from datetime import UTC, datetime
from pathlib import Path

from .model import FRAMES, Bar, DataError, Quote, Snapshot, finite_price


def timestamp(value):
    parsed = datetime.fromisoformat(value)
    if parsed.utcoffset() is None:
        raise ValueError("日時にはオフセットが必要です")
    return parsed.astimezone(UTC)


class CSVSource:
    name = "csv"

    def __init__(self, root: Path):
        self.root = root

    def read(self, symbol, config):
        directory = self.root / symbol
        try:
            meta = json.loads((directory / "snapshot.json").read_text(encoding="utf-8"))
            broker_symbol = meta["broker_symbol"]
            if not isinstance(broker_symbol, str):
                raise DataError("CSVのMT5シンボル名は文字列が必要です")
            bars = {}
            for frame in FRAMES:
                with (directory / f"{frame}.csv").open(
                    encoding="utf-8-sig", newline=""
                ) as stream:
                    bars[frame] = tuple(
                        Bar(
                            timestamp(row["time"]),
                            *(
                                finite_price(row[key])
                                for key in ("open", "high", "low", "close")
                            ),
                        )
                        for row in csv.DictReader(stream)
                    )
            return Snapshot(
                symbol,
                broker_symbol,
                self.name,
                timestamp(meta["evaluated_at"]),
                Quote(
                    timestamp(meta["quote_time"]),
                    finite_price(meta["bid"]),
                    finite_price(meta["ask"]),
                ),
                bars,
                finite_price(meta["tick_size"]),
                meta["price_basis"],
                meta.get("event_risk", "unknown"),
            )
        except (
            OSError,
            UnicodeError,
            ValueError,
            KeyError,
            TypeError,
            csv.Error,
        ) as error:
            raise DataError(
                "CSV診断データを読み込めません。ファイル構成、時刻、数値を確認してください"
            ) from error
