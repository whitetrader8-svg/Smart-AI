"""Backtest service DTOs — all frozen Pydantic models.

Naming convention
-----------------
- ``BacktestError`` (in ``exceptions.py``) is the raised exception type.
- ``BacktestErrorRecord`` (here) is a non-raising audit-trail DTO that captures
  an error that occurred during a run without halting it.
"""

from collections.abc import Iterable
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field

from smc_platform.services.signal_service.memory.dto import StructureTypeLiteral
from smc_platform.services.signal_service.signal_engine import (
    NoTradeRecord,
    SignalEngineConfig,
    SignalFeatures,
)
from smc_platform.services.signal_service.smc.config import SMCConfig
from smc_platform.shared.domain.types import UTCDatetime

from .config import BacktestConfig

DirectionLiteral = Literal["LONG", "SHORT"]
ExitReasonLiteral = Literal["SL_HIT", "TP_HIT", "TIME_EXIT", "END_OF_BACKTEST"]
ScoreBucketKey = Literal["0.0-0.3", "0.3-0.5", "0.5-0.7", "0.7-0.9", "0.9-1.0"]
ConfidenceKey = Literal["LOW", "MEDIUM", "HIGH"]


# ── Lifecycle DTOs ────────────────────────────────────────────────────────────


class BacktestRun(BaseModel, frozen=True):
    """Metadata describing a backtest invocation."""

    run_id: str
    symbol: str
    timeframe: str
    start: UTCDatetime
    end: UTCDatetime
    config: BacktestConfig
    smc_config: SMCConfig
    signal_config: SignalEngineConfig
    started_at: UTCDatetime


# ── Trade lifecycle ──────────────────────────────────────────────────────────


class SimulatedTrade(BaseModel, frozen=True):
    """One simulated round-trip trade.  Closed when ``exit_*`` fields are set."""

    trade_id: str
    signal_id: str
    symbol: str
    direction: DirectionLiteral

    # Entry
    entry_price: Decimal
    entry_time: UTCDatetime
    entry_commission: Decimal

    # Exit (None while open)
    exit_price: Decimal | None = None
    exit_time: UTCDatetime | None = None
    exit_reason: ExitReasonLiteral | None = None
    exit_commission: Decimal | None = None

    # Levels at entry
    initial_sl: Decimal
    initial_tp: Decimal

    # Sizing
    position_size: Decimal

    # Audit
    signal_score: Decimal
    signal_features: SignalFeatures
    structure_id: str
    structure_type: StructureTypeLiteral
    bars_held: int = 0  # set on close

    @property
    def is_closed(self) -> bool:
        return self.exit_price is not None

    @property
    def gross_pnl(self) -> Decimal | None:
        """Price-only P&L * size, ignoring commissions."""
        if self.exit_price is None:
            return None
        delta = (
            self.exit_price - self.entry_price
            if self.direction == "LONG"
            else self.entry_price - self.exit_price
        )
        return delta * self.position_size

    @property
    def net_pnl(self) -> Decimal | None:
        """``gross_pnl`` minus entry + exit commissions."""
        g = self.gross_pnl
        if g is None or self.exit_commission is None:
            return None
        return g - self.entry_commission - self.exit_commission

    @property
    def rr_realized(self) -> Decimal | None:
        """Realized R-multiple: actual reward / planned risk.  Negative on losses."""
        if self.exit_price is None:
            return None
        planned_risk = (
            self.entry_price - self.initial_sl
            if self.direction == "LONG"
            else self.initial_sl - self.entry_price
        )
        if planned_risk <= Decimal("0"):
            return None
        realised = (
            self.exit_price - self.entry_price
            if self.direction == "LONG"
            else self.entry_price - self.exit_price
        )
        return realised / planned_risk


# ── Aggregated metrics ───────────────────────────────────────────────────────


class ScoreBucketMetrics(BaseModel, frozen=True):
    """Aggregated trade stats within a final-score bucket."""

    trades: int
    win_rate: Decimal
    expectancy: Decimal
    profit_factor: Decimal | None


class ConfidenceMetrics(BaseModel, frozen=True):
    """Aggregated stats by ``Confidence`` enum (placeholder — populated once
    Confidence is wired into TradingSignal in a future iteration)."""

    trades: int
    win_rate: Decimal
    average_pnl: Decimal


class EquityPoint(BaseModel, frozen=True):
    """One sample on the equity curve."""

    timestamp: UTCDatetime
    equity: Decimal
    open_pnl: Decimal


class BacktestMetrics(BaseModel, frozen=True):
    """Top-level metrics for one backtest run."""

    # Counts
    total_signals: int
    total_trades: int
    no_trade_breakdown: dict[str, int] = Field(default_factory=dict)

    # Outcomes
    wins: int
    losses: int
    breakeven: int
    win_rate: Decimal

    # P&L
    total_pnl: Decimal
    gross_pnl: Decimal
    total_commissions: Decimal

    # Ratios
    profit_factor: Decimal | None
    expectancy: Decimal
    average_winner: Decimal
    average_loser: Decimal
    largest_winner: Decimal
    largest_loser: Decimal

    # Risk
    max_drawdown_pct: Decimal
    max_drawdown_abs: Decimal
    max_drawdown_duration_bars: int
    max_consecutive_losses: int
    max_consecutive_wins: int

    # Risk-adjusted (simple — full sharpe/sortino in Iter 9)
    sharpe_ratio_simple: Decimal | None
    sortino_ratio_simple: Decimal | None

    # Distributions
    performance_by_score_bucket: dict[str, ScoreBucketMetrics] = Field(default_factory=dict)
    performance_by_confidence: dict[str, ConfidenceMetrics] = Field(default_factory=dict)

    # Equity curve — None if compute_drawdown_curve=False
    equity_curve: list[EquityPoint] | None = None


# ── Error capture ────────────────────────────────────────────────────────────


class BacktestErrorRecord(BaseModel, frozen=True):
    """Captures an error that occurred during a run without halting it.

    Distinct from the raised ``BacktestError`` exception in ``exceptions.py``.
    """

    bar_timestamp: UTCDatetime
    error_type: str
    message: str
    traceback: str | None = None


# ── Result ────────────────────────────────────────────────────────────────────


class BacktestResult(BaseModel, frozen=True):
    """Full output of one backtest run."""

    run: BacktestRun
    trades: list[SimulatedTrade]
    no_trades: list[NoTradeRecord]
    metrics: BacktestMetrics
    finished_at: UTCDatetime
    processing_time_seconds: Decimal
    bars_processed: int
    errors: list[BacktestErrorRecord] = Field(default_factory=list)


# ── Fill-model intermediate DTOs ─────────────────────────────────────────────


class EntryResult(BaseModel, frozen=True):
    """Outcome of ``NaiveFillModel.simulate_entry``."""

    executed: bool
    entry_price: Decimal | None = None
    reason: str | None = None  # populated when ``executed=False``


class ExitResult(BaseModel, frozen=True):
    """Outcome of ``NaiveFillModel.check_exit``."""

    exit_price: Decimal
    exit_reason: ExitReasonLiteral
    triggered_at_bar: UTCDatetime


# ── Helper ──────────────────────────────────────────────────────────────────


def score_bucket_for(score: Decimal) -> str:
    """Map a final score to its string bucket key."""
    if score < Decimal("0.3"):
        return "0.0-0.3"
    if score < Decimal("0.5"):
        return "0.3-0.5"
    if score < Decimal("0.7"):
        return "0.5-0.7"
    if score < Decimal("0.9"):
        return "0.7-0.9"
    return "0.9-1.0"


def iter_score_buckets() -> Iterable[str]:
    """Stable iteration order for bucket keys."""
    return ("0.0-0.3", "0.3-0.5", "0.5-0.7", "0.7-0.9", "0.9-1.0")
