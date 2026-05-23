"""Main ``StructureMemory`` facade — hybrid in-process / service-ready API."""

import asyncio
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import structlog

from smc_platform.services.signal_service.smc.events import SMCEvent
from smc_platform.shared.domain.enums import Trend

from .cache import StructureCache
from .config import StructureMemoryConfig
from .dto import (
    FiredSignalRecord,
    MemorySnapshot,
    SignalDedupRequest,
    SignalDedupResponse,
    StructureQuery,
    StructureView,
)
from .repository import StructureMemoryRepository

log = structlog.get_logger(__name__)


class StructureMemory:
    """Hybrid memory layer for SMC structures with service-ready async API.

    Pipeline contracts:

    - ``apply(event)`` — idempotent.  Same event_id applied twice returns
      ``False`` on the second call without side-effects.
    - ``query(...)``   — hot-path read from in-memory cache, no I/O.
    - ``dedup_signal(...)`` — atomic check-and-record protected by an internal
      asyncio lock and the repository's idempotency_key uniqueness constraint.
    - Snapshot triggers — whichever fires first: every N events
      (``snapshot_every_n_events``) or every X seconds
      (``snapshot_every_seconds``).
    """

    def __init__(
        self,
        symbol: str,
        config: StructureMemoryConfig,
        repository: StructureMemoryRepository,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._symbol = symbol
        self._config = config
        self._repository = repository
        self._clock = clock if clock is not None else lambda: datetime.now(UTC)
        self._cache = StructureCache(symbol, config, clock=self._clock)
        self._lock = asyncio.Lock()
        self._initialized = False
        self._last_offset = 0
        self._last_snapshot_at: datetime = self._clock()

    # ── Public API ────────────────────────────────────────────────────────────

    @property
    def symbol(self) -> str:
        return self._symbol

    async def initialize(self) -> None:
        """Restore from latest snapshot + replay events stored after it.

        Idempotent: a second call is a no-op.
        """
        async with self._lock:
            if self._initialized:
                return
            snapshot = await self._repository.get_latest_snapshot(self._symbol)
            last_offset = 0
            if snapshot is not None:
                self._cache.restore_from_snapshot(snapshot)
                last_offset = snapshot.last_event_offset
                log.info(
                    "structure_memory_restored",
                    symbol=self._symbol,
                    snapshot_id=snapshot.snapshot_id,
                    offset=last_offset,
                )
            events = await self._repository.get_events_after(self._symbol, last_offset)
            for ev in events:
                self._cache.apply_event(ev)
                last_offset += 1
            self._last_offset = max(
                last_offset,
                await self._repository.get_last_offset(self._symbol),
            )
            # Reset snapshot counter — events replayed from disk shouldn't trigger
            # an immediate re-snapshot.
            self._cache.reset_snapshot_counter()
            self._last_snapshot_at = self._clock()
            self._initialized = True

    async def apply(self, event: SMCEvent) -> bool:
        """Apply an SMC event to memory.  Returns ``False`` on duplicate.

        Idempotency is enforced both in-cache (event_id set) and at the
        repository layer (events with the same event_id are persisted at most
        once).
        """
        async with self._lock:
            if not self._cache.apply_event(event):
                return False  # in-cache duplicate
            if await self._repository.event_exists(event.event_id):
                # Could happen if cache was cleared but repository retained the id.
                # Cache has already been updated; treat as duplicate from the caller's POV.
                return False
            self._last_offset += 1
            await self._repository.append_event(self._symbol, event, self._last_offset)
            if self._should_snapshot():
                await self._take_snapshot_locked()
            return True

    async def query(self, query: StructureQuery) -> list[StructureView]:
        """Return active structures matching the filter (hot path, no I/O)."""
        return self._cache.query(query)

    async def get_structure(self, structure_id: str) -> StructureView | None:
        """O(1) lookup by ``structure_id``.  Returns ``None`` if not active.

        Use when the caller already knows the id — avoids the full-scan cost
        of ``query()``.
        """
        return self._cache.get_structure(structure_id)

    async def dedup_signal(self, request: SignalDedupRequest) -> SignalDedupResponse:
        """Atomically check and record a signal candidate.

        Returns ``allowed=False`` when:
        - ``idempotency_key`` already recorded — duplicate request
        - same ``structure_id`` (any direction) fired within ``dedup_window_days``
        """
        if request.symbol != self._symbol:
            return SignalDedupResponse(
                allowed=False,
                reason=f"symbol_mismatch:{request.symbol}!={self._symbol}",
            )
        async with self._lock:
            # Idempotency-key check must take precedence over the time-window
            # check so callers can distinguish "duplicate request" from "you
            # already fired on this setup".
            dup_key = self._cache.find_signal_by_idempotency_key(request.idempotency_key)
            if dup_key is not None:
                return SignalDedupResponse(
                    allowed=False,
                    reason="idempotency_key_duplicate",
                    last_signal_at=dup_key.fired_at,
                )
            window = timedelta(days=self._config.dedup_window_days)
            recent = self._cache.is_signal_recently_fired(
                request.structure_id, request.direction, window
            )
            if recent is not None:
                return SignalDedupResponse(
                    allowed=False,
                    reason="signal_within_dedup_window",
                    last_signal_at=recent.fired_at,
                )
            record = FiredSignalRecord(
                structure_id=request.structure_id,
                direction=request.direction,
                fired_at=request.requested_at,
                idempotency_key=request.idempotency_key,
            )
            recorded = await self._repository.record_fired_signal(self._symbol, record)
            if not recorded:  # pragma: no cover
                # Defensive — unreachable in practice. The cache-level
                # ``find_signal_by_idempotency_key`` above catches duplicates
                # before reaching the repository.  Retained as a guard against
                # cache/repo divergence (e.g. after a partial restore).
                return SignalDedupResponse(
                    allowed=False,
                    reason="idempotency_key_duplicate",
                )
            self._cache.add_fired_signal(record)
            return SignalDedupResponse(allowed=True)

    async def get_trend_context(self, timeframe: str) -> Trend:
        """Return the current trend for *timeframe* (default RANGE)."""
        return self._cache.get_trend_context(timeframe)

    async def force_snapshot(self) -> MemorySnapshot:
        """Take an immediate snapshot regardless of trigger thresholds."""
        async with self._lock:
            return await self._take_snapshot_locked()

    async def shutdown(self) -> None:
        """Flush state — take a final snapshot if snapshots are enabled."""
        if self._config.enable_snapshots:
            await self.force_snapshot()

    # ── Internals ─────────────────────────────────────────────────────────────

    def _should_snapshot(self) -> bool:
        if not self._config.enable_snapshots:
            return False
        if self._cache.events_since_snapshot >= self._config.snapshot_every_n_events:
            return True
        elapsed = (self._clock() - self._last_snapshot_at).total_seconds()
        return elapsed >= self._config.snapshot_every_seconds

    async def _take_snapshot_locked(self) -> MemorySnapshot:
        """Build, persist, and return a snapshot. Caller must hold ``self._lock``."""
        snapshot_id = uuid.uuid4().hex
        snapshot = self._cache.build_snapshot(snapshot_id, self._last_offset)
        await self._repository.save_snapshot(snapshot)
        self._cache.reset_snapshot_counter()
        self._last_snapshot_at = self._clock()
        log.debug(
            "structure_memory_snapshot_taken",
            symbol=self._symbol,
            snapshot_id=snapshot_id,
            offset=self._last_offset,
            structures=len(snapshot.active_structures),
        )
        return snapshot
