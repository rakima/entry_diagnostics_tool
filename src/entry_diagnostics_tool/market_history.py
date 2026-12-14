import json
import sqlite3
from contextlib import closing
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from .market_diagnosis import RULES_VERSION, VERSION, MarketSettings, diagnose_market
from .model import Snapshot
from .storage import MARKET_APPLICATION_ID, fingerprint, serialize, unpack_snapshot

SCHEMA_VERSION = 1
DEFAULT_PATH = Path("runtime/market_diagnostics.sqlite3")


class SnapshotStorageError(ValueError):
    pass


class MarketHistory:
    def __init__(self, path: Path = DEFAULT_PATH):
        self.path = Path(path)

    def _check(self, db, *, create=False):
        app = db.execute("PRAGMA application_id").fetchone()[0]
        version = db.execute("PRAGMA user_version").fetchone()[0]
        tables = db.execute(
            "SELECT name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"
        ).fetchall()
        if create and app == version == 0 and not tables:
            db.execute(f"PRAGMA application_id = {MARKET_APPLICATION_ID}")
            db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            db.execute(
                "CREATE TABLE bar_sets (hash TEXT PRIMARY KEY, payload TEXT NOT NULL)"
            )
            db.execute("""
                CREATE TABLE market_diagnoses (
                    id INTEGER PRIMARY KEY, schema_version INTEGER NOT NULL,
                    engine_version TEXT NOT NULL, rules_version TEXT NOT NULL,
                    evaluated_at TEXT NOT NULL, quote_at TEXT, source TEXT NOT NULL,
                    symbol TEXT NOT NULL, config TEXT NOT NULL, config_hash TEXT NOT NULL,
                    bars_hash TEXT REFERENCES bar_sets(hash), market TEXT, market_hash TEXT,
                    result TEXT NOT NULL
                )
                """)
            return
        if app != MARKET_APPLICATION_ID:
            raise ValueError("客観診断DBの識別子が一致しません")
        if version != SCHEMA_VERSION:
            raise ValueError(f"未対応の客観診断DBスキーマ {version}")
        if {row[0] for row in tables} != {"bar_sets", "market_diagnoses"}:
            raise ValueError("客観診断DBのテーブル構成が不正です")

    def save(self, snapshot: Snapshot, settings: MarketSettings) -> int:
        result = diagnose_market(snapshot, settings)
        market = asdict(snapshot)
        try:
            bars_payload = serialize(market.pop("bars"))
            market["bars_hash"] = fingerprint(bars_payload)
            market_payload = serialize(market)
        except (TypeError, ValueError) as error:
            raise SnapshotStorageError(
                "Snapshot cannot be serialized as strict JSON"
            ) from error
        return self._save(
            snapshot.at,
            snapshot.quote.time,
            snapshot.source,
            snapshot.symbol,
            settings,
            serialize(asdict(result)),
            bars_payload,
            market_payload,
        )

    def save_failure(
        self,
        *,
        evaluated_at: datetime,
        source: str,
        settings: MarketSettings,
        reason: str,
    ) -> int:
        if not reason or not isinstance(reason, str):
            raise ValueError("入力取得失敗の理由コードが必要です")
        return self._save(
            evaluated_at,
            None,
            source,
            settings.symbol,
            settings,
            serialize({"state": "unavailable", "reasons": [reason]}),
            None,
            None,
        )

    def _save(self, at, quote_at, source, symbol, settings, result, bars, market):
        config = serialize(asdict(settings))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("BEGIN IMMEDIATE")
            self._check(db, create=True)
            bars_hash = fingerprint(bars) if bars is not None else None
            if bars_hash is not None:
                db.execute(
                    "INSERT OR IGNORE INTO bar_sets VALUES (?, ?)", (bars_hash, bars)
                )
                stored = db.execute(
                    "SELECT payload FROM bar_sets WHERE hash=?", (bars_hash,)
                ).fetchone()
                if stored != (bars,):
                    raise ValueError("保存済み足セットの内容がハッシュに対応しません")
            row = db.execute(
                """
                INSERT INTO market_diagnoses (
                    schema_version, engine_version, rules_version, evaluated_at, quote_at,
                    source, symbol, config, config_hash, bars_hash, market, market_hash, result
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    SCHEMA_VERSION,
                    VERSION,
                    RULES_VERSION,
                    at.isoformat(),
                    quote_at.isoformat() if quote_at else None,
                    source,
                    symbol,
                    config,
                    fingerprint(config),
                    bars_hash,
                    market,
                    fingerprint(market) if market is not None else None,
                    result,
                ),
            )
            return row.lastrowid

    def _read(self, record_id):
        with closing(
            sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            self._check(db)
            row = db.execute(
                """
                SELECT d.schema_version, d.engine_version, d.rules_version,
                       d.config, d.config_hash, d.market, d.market_hash,
                       b.payload, d.bars_hash, d.result
                FROM market_diagnoses AS d LEFT JOIN bar_sets AS b ON d.bars_hash=b.hash
                WHERE d.id=?
                """,
                (record_id,),
            ).fetchone()
        if row is None:
            raise ValueError("客観診断履歴がありません")
        schema, engine, rules = row[:3]
        if (schema, engine, rules) != (SCHEMA_VERSION, VERSION, RULES_VERSION):
            raise ValueError(
                f"未対応の客観診断履歴バージョン {schema}/{engine}/{rules}"
            )
        return row[3:]

    def read_result(self, record_id):
        return json.loads(self._read(record_id)[-1])

    def replay(self, record_id):
        config, config_hash, market, market_hash, bars, bars_hash, saved = self._read(
            record_id
        )
        if market is None:
            raise ValueError("入力Snapshotのない失敗履歴は再計算できません")
        if (
            bars is None
            or fingerprint(config) != config_hash
            or fingerprint(market) != market_hash
            or fingerprint(bars) != bars_hash
        ):
            raise ValueError("客観診断履歴の入力ハッシュが一致しません")
        payload = json.loads(market)
        if payload.pop("bars_hash") != bars_hash:
            raise ValueError("客観診断履歴の足セット参照が一致しません")
        payload["bars"] = json.loads(bars)
        parameters = json.loads(config)
        parameters["ema_periods"] = tuple(parameters["ema_periods"])
        result = diagnose_market(
            unpack_snapshot(serialize(payload)), MarketSettings(**parameters)
        )
        if serialize(asdict(result)) != saved:
            raise ValueError("客観診断の再計算結果が保存結果と一致しません")
        return result
