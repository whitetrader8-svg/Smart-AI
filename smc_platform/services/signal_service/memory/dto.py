"""Cross-boundary DTOs for the Structure Memory module.

All DTOs are frozen Pydantic models suitable for serialisation across process
or network boundaries when the module is later promoted to a standalone service.
"""

from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, Field

from smc_platform.shared.domain.types import UTCDatetime

StructureTypeLiteral = Literal[
    "OB_BULL",
    "OB_BEAR",
    "FVG_BULL",
    "FVG_BEAR",
    "IFVG_BULL",
    "IFVG_BEAR",
    "LIQUIDITY_HIGH",
    "LIQUIDITY_LOW",
]

SignalDirectionLiteral = Literal["LONG", "SHORT"]
TrendLiteral = Literal["BULLISH", "BEARISH", "RANGE"]


class StructureQuery(BaseModel, frozen=True):
    """Query filter for ``StructureMemory.query()``."""

    symbol: str
    timeframe: str | None = None  # None = all timeframes
    structure_types: frozenset[StructureTypeLiteral] | None = None
    active_only: bool = True
    min_age_seconds: int | None = Field(default=None, ge=0)
    max_age_seconds: int | None = Field(default=None, ge=0)
    price_zone: tuple[Decimal, Decimal] | None = None  # (low, high)


class StructureView(BaseModel, frozen=True):
    """Read-only snapshot of an active structure tracked by memory."""

    structure_id: str
    structure_type: StructureTypeLiteral
    symbol: str
    timeframe: str
    price_high: Decimal
    price_low: Decimal
    created_at: UTCDatetime
    last_updated_at: UTCDatetime
    metadata: dict[str, Any] = Field(default_factory=dict)


class SignalDedupRequest(BaseModel, frozen=True):
    """Atomic check-and-record request for a candidate signal."""

    structure_id: str
    symbol: str
    direction: SignalDirectionLiteral
    requested_at: UTCDatetime
    idempotency_key: str


class SignalDedupResponse(BaseModel, frozen=True):
    """Response to a ``SignalDedupRequest``."""

    allowed: bool
    reason: str | None = None  # populated when allowed=False
    last_signal_at: UTCDatetime | None = None


class FiredSignalRecord(BaseModel, frozen=True):
    """Persistent record of a signal that has been emitted."""

    structure_id: str
    direction: SignalDirectionLiteral
    fired_at: UTCDatetime
    idempotency_key: str


class MemorySnapshot(BaseModel, frozen=True):
    """Serialisable snapshot of the in-memory cache for persistence / restore."""

    snapshot_id: str
    symbol: str
    created_at: UTCDatetime
    last_event_id: str | None
    last_event_offset: int
    active_structures: list[StructureView] = Field(default_factory=list)
    trend_contexts: dict[str, TrendLiteral] = Field(default_factory=dict)
    fired_signals: list[FiredSignalRecord] = Field(default_factory=list)
