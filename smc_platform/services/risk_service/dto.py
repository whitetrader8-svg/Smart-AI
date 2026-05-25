"""Risk Service Data Transfer Objects.

All DTOs are frozen Pydantic v2 models suitable for serialisation across
process or persistence boundaries.  Monetary fields use ``Decimal`` and
temporal fields use ``UTCDatetime``.
"""

from __future__ import annotations

from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, Field

from smc_platform.shared.domain.enums import Confidence, SignalDirection
from smc_platform.shared.domain.types import UTCDatetime


class RiskOutcome(StrEnum):
    """Top-level outcome of :meth:`RiskManager.evaluate`."""

    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class RejectionReason(StrEnum):
    """Machine-readable reason for a ``REJECTED`` outcome.

    Reasons are stable identifiers — downstream automation may switch on
    them; renaming requires a coordinated migration.
    """

    # ── Hard structural rejects ───────────────────────────────────────────────
    INVALID_SIGNAL = "INVALID_SIGNAL"
    RR_BELOW_MIN = "RR_BELOW_MIN"
    SHORT_NOT_ALLOWED = "SHORT_NOT_ALLOWED"
    SYMBOL_NOT_TRADEABLE = "SYMBOL_NOT_TRADEABLE"

    # ── Sizing rejects ────────────────────────────────────────────────────────
    SIZING_BELOW_MIN_LOT = "SIZING_BELOW_MIN_LOT"
    SIZING_BELOW_MIN_NOTIONAL = "SIZING_BELOW_MIN_NOTIONAL"
    MAX_RISK_PER_TRADE_EXCEEDED = "MAX_RISK_PER_TRADE_EXCEEDED"
    MAX_LEVERAGE_EXCEEDED = "MAX_LEVERAGE_EXCEEDED"
    INSUFFICIENT_BALANCE = "INSUFFICIENT_BALANCE"

    # ── Limit rejects ─────────────────────────────────────────────────────────
    MAX_CONCURRENT_POSITIONS = "MAX_CONCURRENT_POSITIONS"
    MAX_SYMBOL_CONCENTRATION = "MAX_SYMBOL_CONCENTRATION"
    DAILY_DRAWDOWN_BREACHED = "DAILY_DRAWDOWN_BREACHED"
    WEEKLY_DRAWDOWN_BREACHED = "WEEKLY_DRAWDOWN_BREACHED"
    MONTHLY_DRAWDOWN_BREACHED = "MONTHLY_DRAWDOWN_BREACHED"

    # ── Emergency rejects ─────────────────────────────────────────────────────
    EMERGENCY_HALT_NEW = "EMERGENCY_HALT_NEW"
    EMERGENCY_HALT_ALL = "EMERGENCY_HALT_ALL"
    EMERGENCY_CLOSE_ALL = "EMERGENCY_CLOSE_ALL"


class ReservationState(StrEnum):
    """Lifecycle state of a pending position reservation."""

    PENDING = "PENDING"
    CONFIRMED = "CONFIRMED"
    CANCELLED = "CANCELLED"
    EXPIRED = "EXPIRED"


class EmergencyStateName(StrEnum):
    """Current operating state of :class:`EmergencyProtection`.

    Transitions are monotone in severity: ``NORMAL → DEGRADED → HALT_NEW
    → HALT_ALL → CLOSE_ALL``.  Manual reset is required to step back
    toward ``NORMAL``.
    """

    NORMAL = "NORMAL"
    DEGRADED = "DEGRADED"
    HALT_NEW = "HALT_NEW"
    HALT_ALL = "HALT_ALL"
    CLOSE_ALL = "CLOSE_ALL"


class EmergencyTrigger(StrEnum):
    """Stable identifier of the cause that engaged emergency state."""

    DATA_DISCONNECTED = "DATA_DISCONNECTED"
    BROKER_DISCONNECTED = "BROKER_DISCONNECTED"
    CONSECUTIVE_LOSS_LIMIT = "CONSECUTIVE_LOSS_LIMIT"
    EQUITY_FLOOR_BREACHED = "EQUITY_FLOOR_BREACHED"
    DAILY_DRAWDOWN_BREACHED = "DAILY_DRAWDOWN_BREACHED"
    FLASH_CRASH = "FLASH_CRASH"
    MANUAL_HALT = "MANUAL_HALT"


class EmergencyState(BaseModel, frozen=True):
    """Snapshot of EmergencyProtection state.

    Args:
        name: Current state name.
        trigger: Trigger that engaged the state; ``None`` while ``NORMAL``.
        engaged_at: When the current state was entered; ``None`` while NORMAL.
        details: Extra context for audit (e.g. heartbeat ages).
    """

    name: EmergencyStateName = EmergencyStateName.NORMAL
    trigger: EmergencyTrigger | None = None
    engaged_at: UTCDatetime | None = None
    details: dict[str, str] = Field(default_factory=dict)


class ClosedTradeRecord(BaseModel, frozen=True):
    """Record of a closed trade fed into :class:`RiskStateTracker`.

    The Risk Service does not own trade history beyond what it needs for
    consecutive-loss tracking and drawdown computation, so this DTO carries
    only the minimum required information.

    Args:
        position_id: Broker position id.
        symbol: Trading pair.
        closed_at: Close timestamp (UTC).
        realized_pnl: Net realised P&L in account currency (after fees).
    """

    position_id: str
    symbol: str
    closed_at: UTCDatetime
    realized_pnl: Decimal


class OpenPositionRecord(BaseModel, frozen=True):
    """Lightweight position view stored inside :class:`RiskStateTracker`.

    Args:
        position_id: Broker position id.
        symbol: Trading pair.
        side: BUY (long) or SELL (short).
        quantity: Size in base asset.
        entry_price: Average entry price.
        risk_amount: Money at risk if SL hits = |entry - sl| x quantity.
        opened_at: Open timestamp.
    """

    position_id: str
    symbol: str
    side: SignalDirection
    quantity: Decimal
    entry_price: Decimal
    risk_amount: Decimal
    opened_at: UTCDatetime


class ReservationRecord(BaseModel, frozen=True):
    """Pending reservation entry.

    A reservation is created when :meth:`RiskManager.evaluate` approves a
    signal and is consumed by either ``confirm_executed`` (→ open position)
    or ``cancel_reservation`` (broker rejected / timeout).  Pending
    reservations count toward concurrency and concentration limits exactly
    like open positions to close the race-window described in Q-C1.

    Args:
        reservation_id: Unique id (mirrors the generated order_id).
        signal_id: Originating signal id (for audit / dedup correlation).
        symbol: Trading pair.
        direction: LONG / SHORT.
        quantity: Computed size.
        entry_price: Sizer-derived entry price.
        risk_amount: |entry - sl| x quantity in account currency.
        state: Current lifecycle state.
        created_at: When the reservation was added.
    """

    reservation_id: str
    signal_id: str
    symbol: str
    direction: SignalDirection
    quantity: Decimal
    entry_price: Decimal
    risk_amount: Decimal
    state: ReservationState = ReservationState.PENDING
    created_at: UTCDatetime


class AccountState(BaseModel, frozen=True):
    """Immutable snapshot of risk-relevant account state.

    Built by :meth:`RiskStateTracker.snapshot` at the start of each
    :meth:`RiskManager.evaluate` to give the sizing / limits / emergency
    components a consistent view (Q-C2 snapshot isolation).

    Args:
        equity: Current account equity (balance + unrealised P&L).
        balance: Free cash balance.
        equity_high_water_mark: All-time high equity recorded.
        open_positions: Currently open positions held by the broker.
        pending_reservations: Reservations awaiting execution confirmation.
        daily_pnl: Realised P&L since the current UTC day boundary.
        weekly_pnl: Realised P&L since the current ISO-week boundary.
        monthly_pnl: Realised P&L since the current calendar-month boundary.
        consecutive_losses: Count of consecutive losing closed trades.
        snapshot_at: When the snapshot was built.
    """

    equity: Decimal
    balance: Decimal
    equity_high_water_mark: Decimal
    open_positions: tuple[OpenPositionRecord, ...]
    pending_reservations: tuple[ReservationRecord, ...]
    daily_pnl: Decimal
    weekly_pnl: Decimal
    monthly_pnl: Decimal
    consecutive_losses: int
    snapshot_at: UTCDatetime


class RiskDecision(BaseModel, frozen=True):
    """Result of :meth:`RiskManager.evaluate`.

    Args:
        decision_id: Stable id derived from signal_id + decided_at_ns.
        signal_id: Originating signal id.
        outcome: APPROVED or REJECTED.
        reason: Rejection reason; ``None`` when ``APPROVED``.
        reservation_id: Reservation id created on APPROVED; ``None``
            otherwise.  Pass this id to :meth:`confirm_executed` or
            :meth:`cancel_reservation`.
        order_id: Deterministic order id to use when submitting to the
            broker.  Identical to ``reservation_id``.
        symbol, direction, quantity, entry_price, stop_loss, take_profit:
            Sized order parameters.  Populated only on ``APPROVED``.
        risk_amount: |entry - sl| x quantity.  Populated only on ``APPROVED``.
        confidence: Derived confidence bucket; populated on both outcomes
            when the signal carried a score.
        sizing_breakdown: Diagnostics for analytics (multiplier, raw size,
            lot-step rounding, etc.) — never load-bearing for execution.
        emergency_state: Snapshot of EmergencyProtection state at decision
            time, for audit.
        decided_at: UTC timestamp the decision was finalised.
    """

    decision_id: str
    signal_id: str
    outcome: RiskOutcome
    reason: RejectionReason | None = None
    reservation_id: str | None = None
    order_id: str | None = None
    symbol: str | None = None
    direction: SignalDirection | None = None
    quantity: Decimal | None = None
    entry_price: Decimal | None = None
    stop_loss: Decimal | None = None
    take_profit: Decimal | None = None
    risk_amount: Decimal | None = None
    confidence: Confidence | None = None
    sizing_breakdown: dict[str, Decimal] = Field(default_factory=dict)
    emergency_state: EmergencyState = Field(default_factory=EmergencyState)
    decided_at: UTCDatetime


class SizingResult(BaseModel, frozen=True):
    """Internal output of :class:`PositionSizer`.

    Not exposed through :class:`RiskDecision` directly — the relevant
    fields are flattened into the decision for ergonomic access.

    Args:
        approved: True if the sizer produced a valid quantity.
        reason: Rejection reason when ``approved`` is False.
        quantity: Lot-step-rounded quantity (base asset).
        risk_amount: |entry - sl| x quantity (account currency).
        notional: quantity x entry_price (account currency).
        leverage: notional / equity.
        confidence: Resolved confidence bucket.
        breakdown: Diagnostic key→Decimal map.
    """

    approved: bool
    reason: RejectionReason | None = None
    quantity: Decimal = Decimal("0")
    risk_amount: Decimal = Decimal("0")
    notional: Decimal = Decimal("0")
    leverage: Decimal = Decimal("0")
    confidence: Confidence = Confidence.LOW
    breakdown: dict[str, Decimal] = Field(default_factory=dict)


class LimitsResult(BaseModel, frozen=True):
    """Internal output of :class:`RiskLimits` check.

    Args:
        approved: True if all limits pass.
        reason: First-failing limit's rejection reason.
        details: Diagnostic context (e.g. observed_pct, limit_pct).
    """

    approved: bool
    reason: RejectionReason | None = None
    details: dict[str, str] = Field(default_factory=dict)
