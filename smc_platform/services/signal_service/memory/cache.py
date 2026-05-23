"""In-memory hot-path cache for the Structure Memory module.

Indexes active structures by id and timeframe, tracks per-TF trend context,
and maintains a bounded fired-signals ring buffer.  All queries are O(N) over
active structures (N ≤ ``max_active_structures_per_type * #types``), giving
sub-millisecond latency for typical workloads.

Not persistent — rebuilt from repository state on engine start via
``restore_from_snapshot`` + event replay.
"""

from collections import OrderedDict
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from smc_platform.services.signal_service.smc.events import (
    BearishBOSEvent,
    BearishCHoCHEvent,
    BearishFVGEvent,
    BearishIFVGEvent,
    BearishOBEvent,
    BullishBOSEvent,
    BullishCHoCHEvent,
    BullishFVGEvent,
    BullishIFVGEvent,
    BullishOBEvent,
    FVGFilledEvent,
    OBMitigatedEvent,
    SMCEvent,
    SwingHighEvent,
    SwingLowEvent,
)
from smc_platform.shared.domain.enums import Trend

from .config import StructureMemoryConfig
from .dto import (
    FiredSignalRecord,
    MemorySnapshot,
    SignalDirectionLiteral,
    StructureQuery,
    StructureTypeLiteral,
    StructureView,
    TrendLiteral,
)

if TYPE_CHECKING:
    pass


_TREND_TO_LITERAL: dict[Trend, TrendLiteral] = {
    Trend.BULLISH: "BULLISH",
    Trend.BEARISH: "BEARISH",
    Trend.RANGE: "RANGE",
}
_LITERAL_TO_TREND: dict[TrendLiteral, Trend] = {
    "BULLISH": Trend.BULLISH,
    "BEARISH": Trend.BEARISH,
    "RANGE": Trend.RANGE,
}


class StructureCache:
    """Sliding-window in-memory state for one symbol's SMC structures."""

    def __init__(
        self,
        symbol: str,
        config: StructureMemoryConfig,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._symbol = symbol
        self._config = config
        self._clock = clock if clock is not None else lambda: datetime.now(UTC)

        # structure_id → StructureView (ordered by insertion for FIFO eviction)
        self._structures: OrderedDict[str, StructureView] = OrderedDict()
        # tf → Trend
        self._trend_context: dict[str, Trend] = {}
        # bounded list of fired signals (newest last)
        self._fired_signals: list[FiredSignalRecord] = []
        # event-id de-dup set (bounded)
        self._seen_event_ids: OrderedDict[str, None] = OrderedDict()
        # most recent event id / count for snapshot triggers
        self._last_event_id: str | None = None
        self._events_since_snapshot: int = 0

    # ── Public surface ────────────────────────────────────────────────────────

    @property
    def events_since_snapshot(self) -> int:
        """Number of events applied since the last snapshot (snapshot trigger)."""
        return self._events_since_snapshot

    def apply_event(self, event: SMCEvent) -> bool:
        """Apply an SMC event to the cache.

        Returns:
            ``True`` if applied, ``False`` if the event_id was already seen.
        """
        if event.event_id in self._seen_event_ids:
            return False
        self._remember_event_id(event.event_id)
        self._last_event_id = event.event_id
        self._events_since_snapshot += 1

        if isinstance(event, BullishOBEvent | BearishOBEvent):
            self._add_ob(event)
        elif isinstance(event, OBMitigatedEvent):
            self._remove_structure(event.original_ob_id)
        elif isinstance(event, BullishFVGEvent | BearishFVGEvent):
            self._add_fvg(event)
        elif isinstance(event, FVGFilledEvent):
            self._remove_structure(event.original_fvg_id)
        elif isinstance(event, BullishIFVGEvent | BearishIFVGEvent):
            self._add_ifvg(event)
        elif isinstance(event, SwingHighEvent):
            self._add_liquidity(event, "LIQUIDITY_HIGH")
        elif isinstance(event, SwingLowEvent):
            self._add_liquidity(event, "LIQUIDITY_LOW")
        elif isinstance(event, BullishBOSEvent | BullishCHoCHEvent):
            self._trend_context[event.timeframe] = Trend.BULLISH
        elif isinstance(event, BearishBOSEvent | BearishCHoCHEvent):
            self._trend_context[event.timeframe] = Trend.BEARISH
        # SWEEP_BULL / SWEEP_BEAR — transient, not stored
        return True

    def get_structure(self, structure_id: str) -> StructureView | None:
        """O(1) direct lookup by ``structure_id`` — uses the internal index.

        Faster than ``query()`` when the caller already knows the id.  Returns
        ``None`` if the structure has been evicted/mitigated.
        """
        return self._structures.get(structure_id)

    def query(self, q: StructureQuery) -> list[StructureView]:
        """Return active structures matching the filter."""
        results: list[StructureView] = list(self._structures.values())
        if q.timeframe is not None:
            results = [s for s in results if s.timeframe == q.timeframe]
        if q.structure_types is not None:
            results = [s for s in results if s.structure_type in q.structure_types]
        now = self._clock()
        if q.min_age_seconds is not None:
            cutoff = now - timedelta(seconds=q.min_age_seconds)
            results = [s for s in results if s.created_at <= cutoff]
        if q.max_age_seconds is not None:
            cutoff = now - timedelta(seconds=q.max_age_seconds)
            results = [s for s in results if s.created_at >= cutoff]
        if q.price_zone is not None:
            lo, hi = q.price_zone
            results = [s for s in results if s.price_low <= hi and s.price_high >= lo]
        return results

    def add_fired_signal(self, record: FiredSignalRecord) -> None:
        """Append a fired-signal record to the bounded ring buffer."""
        self._fired_signals.append(record)
        # Bound to a reasonable size — older signals are pruned
        cap = self._config.cache_recent_events_limit
        if len(self._fired_signals) > cap:
            self._fired_signals = self._fired_signals[-cap:]

    def is_signal_recently_fired(
        self,
        structure_id: str,
        direction: SignalDirectionLiteral,
        window: timedelta,
    ) -> FiredSignalRecord | None:
        """Return the most recent fired signal for *structure_id* within *window*.

        Any direction blocks (flip-flop protection) — *direction* is accepted
        for API symmetry and future per-direction policies.
        """
        cutoff = self._clock() - window
        for record in reversed(self._fired_signals):
            if record.fired_at < cutoff:
                break
            if record.structure_id == structure_id:
                return record
        return None

    def find_signal_by_idempotency_key(self, key: str) -> FiredSignalRecord | None:
        """Return the fired signal with this idempotency key, or ``None``."""
        for record in reversed(self._fired_signals):
            if record.idempotency_key == key:
                return record
        return None

    def get_trend_context(self, timeframe: str) -> Trend:
        """Return the current trend for *timeframe* (default RANGE)."""
        return self._trend_context.get(timeframe, Trend.RANGE)

    def build_snapshot(self, snapshot_id: str, last_event_offset: int) -> MemorySnapshot:
        """Build an immutable snapshot of the current cache state."""
        return MemorySnapshot(
            snapshot_id=snapshot_id,
            symbol=self._symbol,
            created_at=self._clock(),
            last_event_id=self._last_event_id,
            last_event_offset=last_event_offset,
            active_structures=list(self._structures.values()),
            trend_contexts={tf: _TREND_TO_LITERAL[t] for tf, t in self._trend_context.items()},
            fired_signals=list(self._fired_signals),
        )

    def restore_from_snapshot(self, snapshot: MemorySnapshot) -> None:
        """Replace cache state with the snapshot's contents."""
        self._structures.clear()
        for view in snapshot.active_structures:
            self._structures[view.structure_id] = view
        self._trend_context = {
            tf: _LITERAL_TO_TREND[t] for tf, t in snapshot.trend_contexts.items()
        }
        self._fired_signals = list(snapshot.fired_signals)
        self._last_event_id = snapshot.last_event_id
        self._events_since_snapshot = 0
        # Seed seen-event set so replayed events are not re-counted as duplicates
        # but new events still apply.  Snapshot itself does not encode the full
        # event-id history; we rely on repository replay to populate it.
        self._seen_event_ids.clear()

    def reset_snapshot_counter(self) -> None:
        """Reset the events-since-snapshot counter after a successful snapshot."""
        self._events_since_snapshot = 0

    # ── Event-handler internals ───────────────────────────────────────────────

    def _add_ob(self, event: BullishOBEvent | BearishOBEvent) -> None:
        structure_type: StructureTypeLiteral = (
            "OB_BULL" if isinstance(event, BullishOBEvent) else "OB_BEAR"
        )
        view = StructureView(
            structure_id=event.ob_id,
            structure_type=structure_type,
            symbol=event.symbol,
            timeframe=event.timeframe,
            price_high=event.high,
            price_low=event.low,
            created_at=event.formed_at,
            last_updated_at=event.confirmed_at,
            metadata={
                "impulse_atr_ratio": str(event.impulse_atr_ratio),
                "originated_bos_id": event.originated_bos_id,
            },
        )
        self._add_structure(view)

    def _add_fvg(self, event: BullishFVGEvent | BearishFVGEvent) -> None:
        structure_type: StructureTypeLiteral = (
            "FVG_BULL" if isinstance(event, BullishFVGEvent) else "FVG_BEAR"
        )
        view = StructureView(
            structure_id=event.fvg_id,
            structure_type=structure_type,
            symbol=event.symbol,
            timeframe=event.timeframe,
            price_high=event.high,
            price_low=event.low,
            created_at=event.formed_at,
            last_updated_at=event.confirmed_at,
            metadata={
                "gap_size": str(event.gap_size),
                "gap_atr_ratio": str(event.gap_atr_ratio),
            },
        )
        self._add_structure(view)

    def _add_ifvg(self, event: BullishIFVGEvent | BearishIFVGEvent) -> None:
        structure_type: StructureTypeLiteral = (
            "IFVG_BULL" if isinstance(event, BullishIFVGEvent) else "IFVG_BEAR"
        )
        # Derive a unique-ish ID from the original FVG plus IFVG kind.
        ifvg_id = f"{structure_type}:{event.original_fvg_id}"
        view = StructureView(
            structure_id=ifvg_id,
            structure_type=structure_type,
            symbol=event.symbol,
            timeframe=event.timeframe,
            price_high=event.high,
            price_low=event.low,
            created_at=event.formed_at,
            last_updated_at=event.confirmed_at,
            metadata={"original_fvg_id": event.original_fvg_id},
        )
        self._add_structure(view)

    def _add_liquidity(
        self,
        event: SwingHighEvent | SwingLowEvent,
        kind: StructureTypeLiteral,
    ) -> None:
        liq_id = f"{kind}:{event.symbol}:{event.timeframe}:{event.formed_at.isoformat()}"
        view = StructureView(
            structure_id=liq_id,
            structure_type=kind,
            symbol=event.symbol,
            timeframe=event.timeframe,
            price_high=event.price,
            price_low=event.price,
            created_at=event.formed_at,
            last_updated_at=event.confirmed_at,
            metadata={"price": str(event.price)},
        )
        self._add_structure(view)

    def _add_structure(self, view: StructureView) -> None:
        # If a structure with same id exists, replace (preserves order via move_to_end)
        if view.structure_id in self._structures:
            self._structures[view.structure_id] = view
            self._structures.move_to_end(view.structure_id)
        else:
            self._structures[view.structure_id] = view
        # Enforce per-type cap — FIFO eviction
        cap = self._config.max_active_structures_per_type
        same_type = [
            sid for sid, s in self._structures.items() if s.structure_type == view.structure_type
        ]
        if len(same_type) > cap:
            # Evict oldest of this type
            for sid in same_type[: len(same_type) - cap]:
                del self._structures[sid]

    def _remove_structure(self, structure_id: str) -> None:
        self._structures.pop(structure_id, None)

    def _remember_event_id(self, event_id: str) -> None:
        self._seen_event_ids[event_id] = None
        cap = self._config.cache_recent_events_limit
        # OrderedDict pops oldest cheaply
        while len(self._seen_event_ids) > cap:
            self._seen_event_ids.popitem(last=False)
