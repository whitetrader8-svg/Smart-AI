"""News-blackout filter — Protocol + Stub + InMemory implementations.

Real provider (ForexFactory, Trading Economics, etc.) is deferred to a future
iteration.  The contract is fixed here so swap-in is a transport-layer change.
"""

from datetime import datetime
from decimal import Decimal
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from smc_platform.shared.domain.types import UTCDatetime

NewsImpactLiteral = Literal["LOW", "MEDIUM", "HIGH"]


class NewsEvent(BaseModel, frozen=True):
    """A scheduled news event that may trigger a blackout window."""

    event_id: str
    name: str
    impact: NewsImpactLiteral
    at_time: UTCDatetime
    affected_symbols: frozenset[str] = Field(default_factory=frozenset)


class NewsBlackoutResult(BaseModel, frozen=True):
    """Outcome of a single ``is_blackout`` query."""

    is_blackout: bool
    blocking_event: NewsEvent | None = None
    next_event_in_minutes: Decimal | None = None


class NewsProvider(Protocol):
    """Async contract for news-blackout queries.

    Args (of ``is_blackout``):
        symbol: Trading pair being evaluated.
        at_time: Reference time (the candidate signal's ``created_at``).
        minutes_before: Reject if a qualifying event lies within this many
            minutes *after* ``at_time``.
        minutes_after: Reject if a qualifying event lies within this many
            minutes *before* ``at_time``.
        block_impact: Which impact levels qualify for blackout.
    """

    async def is_blackout(
        self,
        symbol: str,
        at_time: datetime,
        minutes_before: int,
        minutes_after: int,
        block_impact: frozenset[NewsImpactLiteral],
    ) -> NewsBlackoutResult: ...


class StubNewsProvider:
    """No-op provider — always returns ``is_blackout=False``.

    Use in dev / tests where news effects are out of scope.
    """

    async def is_blackout(
        self,
        symbol: str,
        at_time: datetime,
        minutes_before: int,
        minutes_after: int,
        block_impact: frozenset[NewsImpactLiteral],
    ) -> NewsBlackoutResult:
        return NewsBlackoutResult(is_blackout=False)


class InMemoryNewsProvider:
    """Test-friendly provider backed by an in-memory list of events.

    Args:
        events: Pre-populated list of ``NewsEvent`` objects.  No copy is made.
    """

    def __init__(self, events: list[NewsEvent]) -> None:
        self._events = sorted(events, key=lambda e: e.at_time)

    async def is_blackout(
        self,
        symbol: str,
        at_time: datetime,
        minutes_before: int,
        minutes_after: int,
        block_impact: frozenset[NewsImpactLiteral],
    ) -> NewsBlackoutResult:
        next_minutes: Decimal | None = None
        for event in self._events:
            if event.impact not in block_impact:
                continue
            # Empty affected_symbols → global (applies to all symbols)
            if event.affected_symbols and symbol not in event.affected_symbols:
                continue
            delta_seconds = (event.at_time - at_time).total_seconds()
            delta_minutes = delta_seconds / 60.0
            # Blackout if event is in [-minutes_after, +minutes_before]
            # (event already happened minutes_after ago, or comes minutes_before in future)
            if -minutes_after <= delta_minutes <= minutes_before:
                return NewsBlackoutResult(is_blackout=True, blocking_event=event)
            if delta_minutes > 0 and (
                next_minutes is None or Decimal(str(delta_minutes)) < next_minutes
            ):
                next_minutes = Decimal(str(delta_minutes))
        return NewsBlackoutResult(is_blackout=False, next_event_in_minutes=next_minutes)
