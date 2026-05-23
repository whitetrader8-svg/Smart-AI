"""PostgreSQL ``StructureMemoryRepository`` — stub for the production backend.

This file lays out the structure of the eventual SQLAlchemy 2.0 async
implementation.  Full SQL is intentionally deferred until ``docker-compose``
provides a Postgres instance for integration testing.

Schema (see ``migrations/versions/001_structure_memory_tables.py``):
    - ``events`` table          — append-only event log per (symbol, offset)
    - ``snapshots`` table       — periodic cache snapshots per symbol
    - ``fired_signals`` table   — idempotent signal-emission ledger

Connection pooling is provided by ``asyncpg`` via SQLAlchemy's async engine.
"""

from datetime import datetime

from smc_platform.services.signal_service.smc.events import SMCEvent

from ..dto import FiredSignalRecord, MemorySnapshot
from ..repository import StructureMemoryRepository

_DEFERRED = "PostgresRepository: implementation deferred until docker-compose Postgres is available"


class PostgresRepository(StructureMemoryRepository):  # pragma: no cover
    """Stub — full implementation pending Postgres availability.

    Args:
        dsn: ``postgresql+asyncpg://...`` connection string.
        pool_size: Connection pool size (default 10).
    """

    def __init__(self, dsn: str, pool_size: int = 10) -> None:
        self._dsn = dsn
        self._pool_size = pool_size
        # TODO: create async engine + session factory
        # TODO: self._engine = create_async_engine(dsn, pool_size=pool_size)

    async def append_event(self, symbol: str, event: SMCEvent, offset: int) -> None:
        # TODO: INSERT INTO events (symbol, event_id, event_type, timeframe,
        #   payload, offset, created_at) VALUES (...) ON CONFLICT (event_id) DO NOTHING
        raise NotImplementedError(_DEFERRED)

    async def get_events_after(self, symbol: str, offset: int) -> list[SMCEvent]:
        # TODO: SELECT payload FROM events WHERE symbol=$1 AND offset>$2 ORDER BY offset
        raise NotImplementedError(_DEFERRED)

    async def get_last_offset(self, symbol: str) -> int:
        # TODO: SELECT COALESCE(MAX(offset), 0) FROM events WHERE symbol=$1
        raise NotImplementedError(_DEFERRED)

    async def save_snapshot(self, snapshot: MemorySnapshot) -> None:
        # TODO: INSERT INTO snapshots (symbol, snapshot_id, payload,
        #   last_event_offset, created_at) VALUES (...)
        raise NotImplementedError(_DEFERRED)

    async def get_latest_snapshot(self, symbol: str) -> MemorySnapshot | None:
        # TODO: SELECT payload FROM snapshots WHERE symbol=$1
        #   ORDER BY created_at DESC LIMIT 1
        raise NotImplementedError(_DEFERRED)

    async def event_exists(self, event_id: str) -> bool:
        # TODO: SELECT 1 FROM events WHERE event_id=$1
        raise NotImplementedError(_DEFERRED)

    async def record_fired_signal(self, symbol: str, record: FiredSignalRecord) -> bool:
        # TODO: INSERT INTO fired_signals (symbol, structure_id, direction,
        #   idempotency_key, fired_at) VALUES (...) ON CONFLICT (idempotency_key) DO NOTHING
        # Returns True if INSERT succeeded, False if conflict
        raise NotImplementedError(_DEFERRED)

    async def get_recent_fired_signals(
        self, symbol: str, since: datetime
    ) -> list[FiredSignalRecord]:
        # TODO: SELECT * FROM fired_signals WHERE symbol=$1 AND fired_at>=$2
        #   ORDER BY fired_at DESC
        raise NotImplementedError(_DEFERRED)
