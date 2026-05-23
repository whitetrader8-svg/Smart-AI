"""In-memory ``StructureMemoryRepository`` for tests and ephemeral use."""

import asyncio
from datetime import datetime

from smc_platform.services.signal_service.smc.events import SMCEvent

from ..dto import FiredSignalRecord, MemorySnapshot
from ..repository import StructureMemoryRepository


class InMemoryRepository(StructureMemoryRepository):
    """Dict-backed, asyncio-lock-protected repository.

    All state is held in-process and lost on shutdown — use ``PostgresRepository``
    for persistence.  Suitable for unit tests, replay scenarios, and dev workflows.
    """

    def __init__(self) -> None:
        self._events: dict[str, list[tuple[int, SMCEvent]]] = {}  # symbol → [(offset, event)]
        self._event_ids: set[str] = set()
        self._snapshots: dict[str, list[MemorySnapshot]] = {}  # symbol → snapshots (ascending)
        self._fired_signals: dict[str, list[FiredSignalRecord]] = {}  # symbol → records
        self._idempotency_keys: set[str] = set()
        self._lock = asyncio.Lock()

    async def append_event(self, symbol: str, event: SMCEvent, offset: int) -> None:
        async with self._lock:
            self._events.setdefault(symbol, []).append((offset, event))
            self._event_ids.add(event.event_id)

    async def get_events_after(self, symbol: str, offset: int) -> list[SMCEvent]:
        async with self._lock:
            entries = self._events.get(symbol, [])
            return [ev for off, ev in entries if off > offset]

    async def get_last_offset(self, symbol: str) -> int:
        async with self._lock:
            entries = self._events.get(symbol, [])
            if not entries:
                return 0
            return max(off for off, _ in entries)

    async def save_snapshot(self, snapshot: MemorySnapshot) -> None:
        async with self._lock:
            self._snapshots.setdefault(snapshot.symbol, []).append(snapshot)

    async def get_latest_snapshot(self, symbol: str) -> MemorySnapshot | None:
        async with self._lock:
            snaps = self._snapshots.get(symbol, [])
            if not snaps:
                return None
            return max(snaps, key=lambda s: s.created_at)

    async def event_exists(self, event_id: str) -> bool:
        async with self._lock:
            return event_id in self._event_ids

    async def record_fired_signal(self, symbol: str, record: FiredSignalRecord) -> bool:
        async with self._lock:
            if record.idempotency_key in self._idempotency_keys:
                return False
            self._idempotency_keys.add(record.idempotency_key)
            self._fired_signals.setdefault(symbol, []).append(record)
            return True

    async def get_recent_fired_signals(
        self, symbol: str, since: datetime
    ) -> list[FiredSignalRecord]:
        async with self._lock:
            records = self._fired_signals.get(symbol, [])
            return [r for r in records if r.fired_at >= since]

    async def reset(self) -> None:
        """Test helper — clear all stored data."""
        async with self._lock:
            self._events.clear()
            self._event_ids.clear()
            self._snapshots.clear()
            self._fired_signals.clear()
            self._idempotency_keys.clear()
