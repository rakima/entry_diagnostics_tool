import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import asdict
from datetime import datetime

from .config import Rules, Settings, SymbolConfig
from .model import Bar, Quote, Snapshot

MARKET_APPLICATION_ID = 0x45444D44


def serialize(value):
    return json.dumps(
        value,
        default=datetime.isoformat,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def fingerprint(payload):
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def unpack_snapshot(value):
    data = json.loads(value)
    data["at"] = datetime.fromisoformat(data["at"])
    quote = data["quote"]
    data["quote"] = Quote(
        datetime.fromisoformat(quote["time"]), quote["bid"], quote["ask"]
    )
    data["bars"] = {
        frame: tuple(
            Bar(**{**bar, "opened": datetime.fromisoformat(bar["opened"])})
            for bar in rows
        )
        for frame, rows in data["bars"].items()
    }
    return Snapshot(**data)


def differences(previous, current):
    if previous is None:
        return {"reason": "比較可能な前回診断なし"}
    result = {}
    for side in ("buy", "sell"):
        old, new = previous[side], current[side]
        old_evidence = {
            item["code"]: item
            for component in old["components"]
            for item in component["evidence"]
        }
        result[side] = {
            "previous_score": old["score"],
            "score": new["score"],
            "status": [old["status"], new["status"]],
            "warnings": new["warnings"],
            "changed_evidence": [
                {
                    "code": item["code"],
                    "before": old_evidence.get(item["code"]),
                    "after": item,
                }
                for component in new["components"]
                for item in component["evidence"]
                if old_evidence.get(item["code"]) != item
            ],
        }
    return result


class History:
    def __init__(self, path):
        self.path = path

    def connect(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.execute("PRAGMA foreign_keys = ON")
        return db

    def save(self, diagnosis, snapshot, settings):
        config = serialize(asdict(settings))
        cfg_hash = fingerprint(config)
        snapshot_payload = serialize(asdict(snapshot)) if snapshot else None
        market = json.loads(snapshot_payload) if snapshot_payload else None
        # Deduplicate bars separately, so unchanged windows can be shared across quotes.
        bars_payload = serialize(market.pop("bars")) if market else None
        bars_hash = fingerprint(bars_payload) if bars_payload else None
        if market is not None:
            market["bars_hash"] = bars_hash
        market_payload = serialize(market) if market else None
        current = json.loads(serialize(asdict(diagnosis)))
        payload = serialize(current)
        scope = (
            diagnosis.source,
            diagnosis.symbol,
            diagnosis.broker_symbol,
            diagnosis.version,
            cfg_hash,
        )
        at = diagnosis.at.isoformat()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            if (
                db.execute("PRAGMA application_id").fetchone()[0]
                == MARKET_APPLICATION_ID
            ):
                raise ValueError(
                    "Legacy scoring cannot write to objective market history"
                )
            db.execute("""
                CREATE TABLE IF NOT EXISTS bar_sets (
                    hash TEXT PRIMARY KEY, payload TEXT NOT NULL
                )
                """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS diagnoses (
                    id INTEGER PRIMARY KEY,
                    source TEXT NOT NULL, symbol TEXT NOT NULL, broker_symbol TEXT NOT NULL,
                    version TEXT NOT NULL, config_hash TEXT NOT NULL, evaluated_at TEXT NOT NULL,
                    config TEXT NOT NULL, bars_hash TEXT REFERENCES bar_sets(hash),
                    market TEXT, result TEXT NOT NULL, changes TEXT NOT NULL,
                    buy_score INTEGER, sell_score INTEGER
                )
                """)
            db.execute("""
                CREATE INDEX IF NOT EXISTS diagnostics_series
                    ON diagnoses(source, symbol, broker_symbol, version, config_hash, evaluated_at, id);
            """)
            row = db.execute(
                """
                SELECT result FROM diagnoses WHERE source=? AND symbol=? AND broker_symbol=?
                AND version=? AND config_hash=? AND evaluated_at<=?
                ORDER BY evaluated_at DESC, id DESC LIMIT 1
            """,
                (*scope, at),
            ).fetchone()
            delta = differences(json.loads(row[0]) if row else None, current)
            if bars_hash:
                db.execute(
                    "INSERT OR IGNORE INTO bar_sets VALUES (?, ?)",
                    (bars_hash, bars_payload),
                )
            cursor = db.execute(
                """
                INSERT INTO diagnoses(source, symbol, broker_symbol, version, config_hash, evaluated_at,
                    config, bars_hash, market, result, changes, buy_score, sell_score)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    *scope,
                    at,
                    config,
                    bars_hash,
                    market_payload,
                    payload,
                    serialize(delta),
                    diagnosis.buy.score,
                    diagnosis.sell.score,
                ),
            )
            return cursor.lastrowid

    def replay(self, record_id):
        from .engine import VERSION, diagnose

        with closing(self.connect()) as db:
            record = db.execute(
                """
                SELECT d.market, b.payload, d.config, d.version
                FROM diagnoses d LEFT JOIN bar_sets b ON b.hash=d.bars_hash WHERE d.id=?
            """,
                (record_id,),
            ).fetchone()
        if not record or record[0] is None:
            raise ValueError("再計算できる入力スナップショットがありません")
        market, bars, config, version = record
        if version != VERSION:
            raise ValueError("保存時の診断エンジンのバージョンが必要です")
        data = json.loads(market)
        data.pop("bars_hash")
        data["bars"] = json.loads(bars)
        settings = json.loads(config)
        return diagnose(
            unpack_snapshot(serialize(data)),
            Settings(
                Rules(**settings["rules"]),
                {
                    symbol: SymbolConfig(**values)
                    for symbol, values in settings["symbols"].items()
                },
            ),
        )
