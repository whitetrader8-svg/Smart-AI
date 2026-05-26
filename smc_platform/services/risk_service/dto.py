"""Risk Service Data Transfer Objects.

All DTOs are frozen Pydantic v2 models suitable for serialisation across
process or persistence boundaries.  Monetary fields use ``Decimal`` and
temporal fields use ``UTCDatetime``.
"""

from __future__ import annotations

from decimal import Decimal
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from smc_platform.shared.domain.enums import Confidence, SignalDirection
from smc_platform.shared.domain.types import UTCDatetime


class RiskOutcome(StrEnum):
    """Top-level outcome of :meth:`RiskManager.evaluate`."""

    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class RejectReason(StrEnum):
    """Machine-readable reason for a ``REJECTED`` outcome.

    Reasons are stable identifiers — downstream automation switches on them;
    renaming requires a coordinated migration.
    """

    # ── Hard structural rejects ───────────────────────────────────────────────
    INVALID_SIGNAL = "INVALID_SIGNAL"
    INVALID_SL_DISTANCE = "INVALID_SL_DISTANCE"  # SL == entry → division-by-zero risk
    RR_BELOW_MIN = "RR_BELOW_MIN"
    NOT_SHORTABLE = "NOT_SHORTABLE"  # spot account + SHORT signal
    SYMBOL_NOT_TRADEABLE = "SYMBOL_NOT_TRADEABLE"

    # ── Sizing rejects ────────────────────────────────────────────────────────
    BELOW_MIN_SIZE = "BELOW_MIN_SIZE"  # < min_lot or < min_notional
    MAX_RISK_PER_TRADE_EXCEEDED = "MAX_RISK_PER_TRADE_EXCEEDED"
    MAX_LEVERAGE_EXCEEDED = "MAX_LEVERAGE_EXCEEDED"
    INSUFFICIENT_BALANCE = "INSUFFICIENT_BALANCE"

    # ── Exposure limit rejects (Q3) ───────────────────────────────────────────
    MAX_CONCURRENT_POSITIONS = "MAX_CONCURRENT_POSITIONS"
    MAX_PORTFOLIO_RISK = "MAX_PORTFOLIO_RISK"
    MAX_POSITION_PER_SYMBOL = "MAX_POSITION_PER_SYMBOL"
    MAX_DAILY_NEW_POSITIONS = "MAX_DAILY_NEW_POSITIONS"

    # ── Drawdown rejects (Q5) ────────────────────────────────────────────────
    DAILY_DD_EXCEEDED = "DAILY_DD_EXCEEDED"
    WEEKLY_DD_EXCEEDED = "WEEKLY_DD_EXCEEDED"
    MONTHLY_DD_EXCEEDED = "MONTHLY_DD_EXCEEDED"

    # ── Loss-streak reject (Q4 halt threshold) ───────────────────────────────
    EXCESSIVE_LOSS_STREAK = "EXCESSIVE_LOSS_STREAK"

    # ── Emergency rejects (Q9) ────────────────────────────────────────────────
    EMERGENCY_PAUSE = "EMERGENCY_PAUSE"
    EMERGENCY_STOP_NEW_ORDERS = "EMERGENCY_STOP_NEW_ORDERS"
    EMERGENCY_HALT_ALL = "EMERGENCY_HALT_ALL"
    EMERGENCY_STOP_FINAL = "EMERGENCY_STOP_FINAL"  # manual reset only


# Note: ``RejectionReason`` alias (pre-refactor name) removed in Phase 10.
# Use ``RejectReason`` (spec name) exclusively.
RejectionReason = RejectReason  # — kept for one release cycle external use


class ReservationState(StrEnum):
    """Lifecycle state of a pending position reservation."""

    PENDING = "PENDING"
    CONFIRMED = "CONFIRMED"
    CANCELLED = "CANCELLED"
    EXPIRED = "EXPIRED"


class EmergencyStateName(StrEnum):
    """Current operating halt level of :class:`EmergencyProtection`.

    Spec ladder (Q9): ``NORMAL → PAUSE → STOP_NEW_ORDERS → HALT_ALL →
    EMERGENCY_STOP``.  Higher severity always dominates.  Each state has
    its own auto-reset policy (see :class:`RiskConfig`).
    """

    NORMAL = "NORMAL"
    PAUSE = "PAUSE"  # ATR spike — soft halt
    STOP_NEW_ORDERS = "STOP_NEW_ORDERS"  # daily DD / loss streak — new entries blocked
    HALT_ALL = "HALT_ALL"  # disconnects / weekly+monthly DD
    EMERGENCY_STOP = "EMERGENCY_STOP"  # equity-peak DD / balance / manual — manual reset only


class EmergencyTrigger(StrEnum):
    """Stable identifier of the cause that engaged emergency state."""

    DATA_DISCONNECTED = "DATA_DISCONNECTED"
    BROKER_DISCONNECTED = "BROKER_DISCONNECTED"
    CONSECUTIVE_LOSS_LIMIT = "CONSECUTIVE_LOSS_LIMIT"
    EQUITY_DD_PEAK = "EQUITY_DD_PEAK"
    DAILY_DRAWDOWN_BREACHED = "DAILY_DRAWDOWN_BREACHED"
    WEEKLY_DRAWDOWN_BREACHED = "WEEKLY_DRAWDOWN_BREACHED"
    MONTHLY_DRAWDOWN_BREACHED = "MONTHLY_DRAWDOWN_BREACHED"
    ATR_SPIKE = "ATR_SPIKE"
    BALANCE_THRESHOLD = "BALANCE_THRESHOLD"
    MANUAL_HALT = "MANUAL_HALT"


class EmergencyState(BaseModel, frozen=True):
    """Snapshot of EmergencyProtection state.

    Args:
        halt_level: Current state name (renamed from ``name`` per spec).
        triggered_by: Tuple of all triggers currently firing.  Empty while
            ``NORMAL``.  Per-trigger metadata in :class:`TriggerRecord` (not
            embedded here; full records are in audit log).
        state_since: When the current state was entered; ``None`` while NORMAL.
        auto_reset_at: Earliest UTC time at which :class:`EmergencyProtection`
            may auto-step-down (whichever first across active triggers).
            ``None`` if at least one active trigger requires manual reset.
        details: Free-form audit context (e.g. heartbeat ages, atr ratio).
    """

    halt_level: EmergencyStateName = EmergencyStateName.NORMAL
    triggered_by: tuple[EmergencyTrigger, ...] = ()
    state_since: UTCDatetime | None = None
    auto_reset_at: UTCDatetime | None = None
    details: dict[str, str] = Field(default_factory=dict)

    @property
    def name(self) -> EmergencyStateName:
        """Backward-compat alias (removed in Phase 10)."""
        return self.halt_level

    @property
    def trigger(self) -> EmergencyTrigger | None:
        """Backward-compat alias for first trigger (removed in Phase 10)."""
        return self.triggered_by[0] if self.triggered_by else None

    @property
    def engaged_at(self) -> UTCDatetime | None:
        """Backward-compat alias (removed in Phase 10)."""
        return self.state_since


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
    equity_high_water_mark: Decimal  # alias of peak_equity for backward compat
    peak_equity: Decimal  # all-time peak
    peak_equity_at: UTCDatetime  # timestamp of peak
    open_positions: tuple[OpenPositionRecord, ...]
    pending_reservations: tuple[ReservationRecord, ...]
    daily_pnl: Decimal
    weekly_pnl: Decimal
    monthly_pnl: Decimal
    consecutive_losses: int
    new_positions_today: int
    snapshot_at: UTCDatetime

    @property
    def portfolio_risk_amount(self) -> Decimal:
        """Sum of open + PENDING reservation risks (account currency)."""
        total = Decimal("0")
        for p in self.open_positions:
            total += p.risk_amount
        for r in self.pending_reservations:
            total += r.risk_amount
        return total

    @property
    def portfolio_risk_pct(self) -> Decimal:
        """Sum of risks as fraction of current equity.  Returns 0 if equity ≤ 0."""
        if self.equity <= Decimal("0"):
            return Decimal("0")
        return self.portfolio_risk_amount / self.equity

    @property
    def equity_dd_from_peak_pct(self) -> Decimal:
        """``(peak - equity) / peak`` clamped to [0, 1].  Returns 0 if peak ≤ 0."""
        if self.peak_equity <= Decimal("0"):
            return Decimal("0")
        dd = (self.peak_equity - self.equity) / self.peak_equity
        return max(dd, Decimal("0"))


class Order(BaseModel, frozen=True):
    """Approved order intent emitted by :class:`RiskManager`.

    Semantically distinct from :class:`smc_platform.shared.domain.order.Order`
    (broker-side): this DTO is immutable post-approval, carries risk
    metadata, and exists only until Execution Service converts it into a
    broker-side order.

    Args:
        order_id: Deterministic, derived from signal_id + decided_at_ns
            (Q-R2).  Used as idempotency key.
        symbol: Trading pair.
        direction: LONG or SHORT.
        size: Quantity in base asset (lot-step rounded).
        notional: ``size * entry_price`` in quote currency.
        entry_price: Sizer-derived entry.
        stop_loss: SL price.
        take_profit: TP price.
        risk_amount: ``|entry - sl| * size`` in quote currency.
        risk_pct_of_equity: ``risk_amount / equity_at_decision`` as fraction.
        signal_id: Originating signal id (audit trail).
        created_at: Decision time (UTC).
    """

    order_id: str
    symbol: str
    direction: Literal["LONG", "SHORT"]
    size: Decimal = Field(..., gt=0)
    notional: Decimal = Field(..., gt=0)
    entry_price: Decimal = Field(..., gt=0)
    stop_loss: Decimal = Field(..., gt=0)
    take_profit: Decimal = Field(..., gt=0)
    risk_amount: Decimal = Field(..., gt=0)
    risk_pct_of_equity: Decimal = Field(..., gt=0)
    signal_id: str
    created_at: UTCDatetime


class CalculationBreakdown(BaseModel, frozen=True):
    """Detailed breakdown of the sizing calculation for audit.

    All fields populated on every sizing attempt, regardless of approval
    outcome — analysts use REJECTED breakdowns to understand "why didn't
    this signal size to anything".

    Args:
        base_risk_pct: Configured per-trade risk budget before multipliers.
        confidence_multiplier: Applied confidence multiplier (LOW=0.5,
            MEDIUM=1.0, HIGH=1.5 by default).
        loss_streak_multiplier: Applied loss-streak multiplier (1.0 if no
            penalty, 0.0 if halt threshold reached).
        effective_risk_pct: ``base_risk_pct * confidence_mult *
            loss_streak_mult``, capped by ``max_position_risk_pct``.
        effective_risk_amount: ``effective_risk_pct * equity``.
        sl_distance: ``|entry - sl|``.
        raw_position_size: ``effective_risk_amount / sl_distance``
            (before lot-step rounding).
        rounded_position_size: ``raw_position_size`` floored to ``lot_step``.
        min_lot_from_broker: Broker's ``min_lot`` (informational).
        notional: ``rounded_position_size * entry_price``.
        leverage: ``notional / equity``.
        required_margin: ``notional * margin_rate``.
    """

    base_risk_pct: Decimal
    confidence_multiplier: Decimal
    loss_streak_multiplier: Decimal
    effective_risk_pct: Decimal
    effective_risk_amount: Decimal
    sl_distance: Decimal
    raw_position_size: Decimal
    rounded_position_size: Decimal
    min_lot_from_broker: Decimal
    notional: Decimal
    leverage: Decimal
    required_margin: Decimal


class RiskDecision(BaseModel, frozen=True):
    """Result of :meth:`RiskManager.evaluate`.

    Always populated for audit (regardless of outcome):
    ``account_state_snapshot``, ``applied_multipliers``,
    ``multipliers_breakdown``, ``decided_at``, ``signal_id``, ``decision_id``,
    ``emergency_state``.

    APPROVED outcome additionally populates: ``order``, ``reservation_id``.

    REJECTED outcome additionally populates: ``reject_reason``,
    ``reject_details`` (free-form context).

    ``calculation_breakdown`` is populated whenever the sizer ran (even on
    REJECT past the sizing step).

    Args:
        decision_id: Stable id = sha256(signal_id + decided_at_ns)[:16].
        signal_id: Originating signal id.
        decided_at: UTC timestamp the decision was finalised.
        outcome: ``"APPROVED"`` or ``"REJECTED"``.
        order: Approved order intent (APPROVED only).
        reservation_id: Reservation id (APPROVED only).  Equals
            ``order.order_id``.
        reject_reason: First-failing rejection reason (REJECTED only).
        reject_details: Free-form context for the rejection (REJECTED only).
        account_state_snapshot: Snapshot of account state at decision time.
        calculation_breakdown: Sizing breakdown (populated if sizer ran).
        applied_multipliers: Audit list, e.g. ``["confidence:HIGH=1.5",
            "streak:3=0.5"]``.
        multipliers_breakdown: Internal-access form, e.g.
            ``{"confidence": Decimal("1.5"), "streak": Decimal("0.5")}``.
        confidence: Derived confidence bucket (always populated).
        emergency_state: Snapshot of EmergencyProtection state.
    """

    decision_id: str
    signal_id: str
    decided_at: UTCDatetime
    outcome: Literal["APPROVED", "REJECTED"]

    # APPROVED-only
    order: Order | None = None
    reservation_id: str | None = None

    # REJECTED-only
    reject_reason: RejectReason | None = None
    reject_details: dict[str, Any] = Field(default_factory=dict)

    # Always populated
    account_state_snapshot: AccountState | None = None
    calculation_breakdown: CalculationBreakdown | None = None
    applied_multipliers: list[str] = Field(default_factory=list)
    multipliers_breakdown: dict[str, Decimal] = Field(default_factory=dict)
    confidence: Confidence | None = None
    emergency_state: EmergencyState = Field(default_factory=EmergencyState)

    @model_validator(mode="after")
    def _check_outcome_consistency(self) -> RiskDecision:
        """APPROVED requires order; REJECTED requires reject_reason."""
        if self.outcome == "APPROVED":
            if self.order is None:
                raise ValueError("APPROVED decision must include 'order'")
            if self.reservation_id is None:
                raise ValueError("APPROVED decision must include 'reservation_id'")
            if self.reject_reason is not None:
                raise ValueError("APPROVED decision must not include 'reject_reason'")
        else:  # REJECTED
            if self.reject_reason is None:
                raise ValueError("REJECTED decision must include 'reject_reason'")
            if self.order is not None:
                raise ValueError("REJECTED decision must not include 'order'")
            if self.reservation_id is not None:
                raise ValueError("REJECTED decision must not include 'reservation_id'")
        return self

    # ── Backward-compat shims (removed in Phase 10) ──────────────────────────

    @property
    def reason(self) -> RejectReason | None:
        """Alias for ``reject_reason`` (deprecated)."""
        return self.reject_reason

    @property
    def order_id(self) -> str | None:
        """Convenience: ``order.order_id`` or None."""
        return self.order.order_id if self.order is not None else None

    @property
    def symbol(self) -> str | None:
        return self.order.symbol if self.order is not None else None

    @property
    def quantity(self) -> Decimal | None:
        return self.order.size if self.order is not None else None

    @property
    def entry_price(self) -> Decimal | None:
        return self.order.entry_price if self.order is not None else None

    @property
    def stop_loss(self) -> Decimal | None:
        return self.order.stop_loss if self.order is not None else None

    @property
    def take_profit(self) -> Decimal | None:
        return self.order.take_profit if self.order is not None else None

    @property
    def risk_amount(self) -> Decimal | None:
        return self.order.risk_amount if self.order is not None else None

    @property
    def direction(self) -> SignalDirection | None:
        if self.order is None:
            return None
        return SignalDirection.LONG if self.order.direction == "LONG" else SignalDirection.SHORT

    @property
    def sizing_breakdown(self) -> dict[str, Decimal]:
        """Legacy dict view derived from :class:`CalculationBreakdown`."""
        if self.calculation_breakdown is None:
            return {}
        cb = self.calculation_breakdown
        return {
            "base_risk_pct": cb.base_risk_pct,
            "confidence_multiplier": cb.confidence_multiplier,
            "loss_streak_multiplier": cb.loss_streak_multiplier,
            "effective_risk_pct": cb.effective_risk_pct,
            "effective_risk_amount": cb.effective_risk_amount,
            "sl_distance": cb.sl_distance,
            "raw_position_size": cb.raw_position_size,
            "rounded_position_size": cb.rounded_position_size,
            "notional": cb.notional,
            "leverage": cb.leverage,
        }


class SizingResult(BaseModel, frozen=True):
    """Internal output of :class:`PositionSizer`.

    Args:
        approved: True if the sizer produced a valid quantity.
        reason: Rejection reason when ``approved`` is False.
        quantity: Lot-step-rounded quantity (base asset).
        risk_amount: ``|entry - sl| * quantity`` (account currency).
        notional: ``quantity * entry_price`` (account currency).
        leverage: ``notional / equity``.
        confidence: Resolved confidence bucket.
        applied_multipliers: Audit list ``["confidence:HIGH=1.5", ...]``.
        multipliers_breakdown: dict view for programmatic access.
        calculation_breakdown: Full sizing breakdown DTO.
    """

    approved: bool
    reason: RejectReason | None = None
    quantity: Decimal = Decimal("0")
    risk_amount: Decimal = Decimal("0")
    notional: Decimal = Decimal("0")
    leverage: Decimal = Decimal("0")
    confidence: Confidence = Confidence.LOW
    applied_multipliers: list[str] = Field(default_factory=list)
    multipliers_breakdown: dict[str, Decimal] = Field(default_factory=dict)
    calculation_breakdown: CalculationBreakdown | None = None


class LimitsResult(BaseModel, frozen=True):
    """Internal output of :class:`RiskLimits` check.

    Args:
        approved: True if all limits pass.
        reason: First-failing limit's rejection reason.
        details: Diagnostic context (e.g. observed_pct, limit_pct).
    """

    approved: bool
    reason: RejectReason | None = None
    details: dict[str, str] = Field(default_factory=dict)
