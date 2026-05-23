"""Cross-boundary DTOs for the Signal Engine.

All DTOs are frozen Pydantic models suitable for serialisation across process
or network boundaries.  Performance telemetry (``processing_time_ms``,
``processing_breakdown``) is embedded in every result so callers can monitor
regressions without an auxiliary side-channel.
"""

from decimal import Decimal
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from smc_platform.services.signal_service.memory.dto import StructureTypeLiteral
from smc_platform.shared.domain.types import UTCDatetime

DirectionLiteral = Literal["LONG", "SHORT"]


class SignalSetup(BaseModel, frozen=True):
    """Geometric setup derived from a structure — entry, SL, TP, RR."""

    structure_id: str
    structure_type: StructureTypeLiteral
    direction: DirectionLiteral
    entry: Decimal
    stop_loss: Decimal
    take_profit: Decimal
    rr: Decimal
    timeframe: str
    formed_at: UTCDatetime  # structure formation timestamp — drives idempotency
    setup_quality_hints: dict[str, Decimal] = Field(default_factory=dict)


class SignalFeatures(BaseModel, frozen=True):
    """Quantitative features derived from setup + market memory context."""

    impulse_atr_ratio: Decimal  # source structure's impulse strength
    structure_age_bars: int  # bars since structure formed
    distance_to_entry_atr: Decimal  # |current_price - entry| / ATR
    htf_trend_alignment: bool  # HTF trend matches setup direction
    fvg_present_in_zone: bool  # another FVG/IFVG overlaps setup zone
    sweep_recently: bool  # SWEEP fired in last ``sweep_lookback_bars``


class TradingSignal(BaseModel, frozen=True):
    """Emitted trading signal — the positive outcome of the pipeline."""

    signal_id: str
    symbol: str
    timeframe: str
    direction: DirectionLiteral
    entry: Decimal
    stop_loss: Decimal
    take_profit: Decimal
    rr: Decimal
    rule_score: Decimal
    ml_prob: Decimal | None = None
    final_score: Decimal
    setup: SignalSetup
    features: SignalFeatures
    structure_ids: list[str]
    created_at: UTCDatetime
    idempotency_key: str

    # Performance telemetry
    processing_time_ms: Decimal
    processing_breakdown: dict[str, Decimal] = Field(default_factory=dict)


class NoTradeReason(StrEnum):
    """Reason why a signal was *not* emitted."""

    IRRELEVANT_EVENT = "IRRELEVANT_EVENT"
    STRUCTURE_NOT_FOUND = "STRUCTURE_NOT_FOUND"
    INVALID_SETUP = "INVALID_SETUP"
    RR_BELOW_MIN = "RR_BELOW_MIN"
    SESSION_CLOSED = "SESSION_CLOSED"
    NEWS_BLACKOUT = "NEWS_BLACKOUT"
    LIQUIDITY_INSUFFICIENT = "LIQUIDITY_INSUFFICIENT"
    SCORE_BELOW_THRESHOLD = "SCORE_BELOW_THRESHOLD"
    HTF_TREND_MISALIGNED = "HTF_TREND_MISALIGNED"
    DEDUP_DUPLICATE = "DEDUP_DUPLICATE"
    DEDUP_DUPLICATE_PREFLIGHT = "DEDUP_DUPLICATE_PREFLIGHT"
    DEDUP_WINDOW = "DEDUP_WINDOW"


class NoTradeRecord(BaseModel, frozen=True):
    """Explicit rejection with reason — alternative outcome of the pipeline.

    ``features`` and ``setup`` are populated when the pipeline made it far
    enough to compute them — this gives downstream consumers an audit trail
    for analytics ("which setups got rejected and why").
    """

    reason: NoTradeReason
    event_id: str
    structure_id: str | None
    symbol: str
    timeframe: str
    details: dict[str, Any] = Field(default_factory=dict)
    features: SignalFeatures | None = None
    setup: SignalSetup | None = None
    timestamp: UTCDatetime

    # Performance telemetry
    processing_time_ms: Decimal
    processing_breakdown: dict[str, Decimal] = Field(default_factory=dict)


class SignalEngineStats(BaseModel, frozen=True):
    """Aggregate observability stats for one ``SignalEngine`` instance.

    Returned by ``SignalEngine.stats`` as a snapshot.  All counters are
    monotonically non-decreasing for the engine's lifetime (reset only on
    explicit ``reset_stats()``).
    """

    total_events_processed: int
    htf_cache_hits: int
    htf_cache_misses: int
    preflight_dedup_hits: int
    full_dedup_hits: int
    emitted_signals: int

    @property
    def htf_cache_hit_rate(self) -> Decimal:
        """Cache hits / total HTF lookups in ``[0.0, 1.0]``.  ``0`` if no lookups."""
        total = self.htf_cache_hits + self.htf_cache_misses
        if total == 0:
            return Decimal("0")
        return Decimal(self.htf_cache_hits) / Decimal(total)

    @property
    def preflight_efficiency(self) -> Decimal:
        """Share of duplicates caught by the fast path: PREFLIGHT / (PREFLIGHT + FULL).

        Healthy: > 0.9.  Falling below 0.5 indicates the ring buffer is undersized
        for the workload or there are concurrent writes bypassing the ring.
        Returns ``0`` if no duplicates have been seen yet.
        """
        total = self.preflight_dedup_hits + self.full_dedup_hits
        if total == 0:
            return Decimal("0")
        return Decimal(self.preflight_dedup_hits) / Decimal(total)
