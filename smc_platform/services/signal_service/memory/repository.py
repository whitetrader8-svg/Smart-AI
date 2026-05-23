"""Abstract repository contract for Structure Memory persistence."""

from abc import ABC, abstractmethod
from datetime import datetime

from smc_platform.services.signal_service.smc.events import SMCEvent

from .dto import FiredSignalRecord, MemorySnapshot


class StructureMemoryRepository(ABC):
    """Persistence contract for the Structure Memory module.

    Two interchangeable implementations are provided in ``repositories/``:
    ``InMemoryRepository`` (tests, ephemeral) and ``PostgresRepository``
    (production, persistent — currently a stub).
    """

    @abstractmethod
    async def append_event(self, symbol: str, event: SMCEvent, offset: int) -> None:
        """Persist an SMC event at the given monotonic offset.

        Args:
            symbol: Trading pair the event belongs to.
            event: The event to persist.
            offset: Monotonic per-symbol offset (caller-assigned).
        """
        ...

    @abstractmethod
    async def get_events_after(self, symbol: str, offset: int) -> list[SMCEvent]:
        """Return events with ``offset > offset`` ordered ascending."""
        ...

    @abstractmethod
    async def get_last_offset(self, symbol: str) -> int:
        """Return the highest offset stored for *symbol*, or 0 if none."""
        ...

    @abstractmethod
    async def save_snapshot(self, snapshot: MemorySnapshot) -> None:
        """Persist a memory snapshot."""
        ...

    @abstractmethod
    async def get_latest_snapshot(self, symbol: str) -> MemorySnapshot | None:
        """Return the most recent snapshot for *symbol*, or ``None`` if none."""
        ...

    @abstractmethod
    async def event_exists(self, event_id: str) -> bool:
        """Return ``True`` if an event with this id has been persisted."""
        ...

    @abstractmethod
    async def record_fired_signal(self, symbol: str, record: FiredSignalRecord) -> bool:
        """Atomically record a fired signal.

        Returns:
            ``True`` if recorded, ``False`` if the ``idempotency_key`` already
            existed (duplicate).
        """
        ...

    @abstractmethod
    async def get_recent_fired_signals(
        self, symbol: str, since: datetime
    ) -> list[FiredSignalRecord]:
        """Return fired signals for *symbol* with ``fired_at >= since``."""
        ...
