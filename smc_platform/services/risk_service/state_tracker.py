"""Authoritative risk-relevant account state.

:class:`RiskStateTracker` is the *only* source of truth for:

* current equity & high-water mark,
* per-period realised P&L accumulators (daily / weekly / monthly),
* consecutive-loss streak,
* pending reservations (Q-C1 pessimistic reservation model),
* a *local* view of open positions (Q-I3 — one source of truth across all
  exposure tracking; broker is reconciled at startup only).

All mutating operations run under an :class:`asyncio.Lock` so concurrent
:meth:`RiskManager.evaluate` calls cannot observe torn state and cannot
race when claiming concurrency slots.

The tracker is *snapshot-isolated* (Q-C2): :meth:`snapshot` returns an
immutable :class:`AccountState` that downstream sizing / limits / emergency
components consume.  No component mutates state through the snapshot.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import structlog

from .config import RiskConfig
from .dto import (
    AccountState,
    ClosedTradeRecord,
    EmergencyState,
    OpenPositionRecord,
    ReservationRecord,
    ReservationState,
)
from .exceptions import (
    InvariantViolationError,
    ReservationNotFoundError,
    ReservationStateError,
)
from .persistence import RiskStateSnapshot

log = structlog.get_logger(__name__)

_TerminalReservationStates = frozenset(
    {
        ReservationState.CONFIRMED,
        ReservationState.CANCELLED,
        ReservationState.EXPIRED,
    }
)


def _utc_day_start(ts: datetime) -> datetime:
    return ts.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)


def _utc_week_start(ts: datetime) -> datetime:
    """ISO-week boundary: Monday 00:00 UTC at or before *ts*."""
    day = _utc_day_start(ts)
    return day - timedelta(days=day.weekday())


def _utc_month_start(ts: datetime) -> datetime:
    return ts.astimezone(UTC).replace(day=1, hour=0, minute=0, second=0, microsecond=0)


class RiskStateTracker:
    """In-memory state with async-locked mutators.

    Args:
        config: Risk configuration (boundaries / limits).
        initial_equity: Bootstrap equity value used until the first balance
            refresh from the broker.  Treated as the initial HWM.
        clock: Callable returning UTC ``datetime`` — overridable for tests.
    """

    def __init__(
        self,
        config: RiskConfig,
        initial_equity: Decimal,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        if initial_equity <= Decimal("0"):
            raise InvariantViolationError(
                "initial_equity must be positive",
                invariant="initial_equity_positive",
                observed={"initial_equity": initial_equity},
            )
        self._config = config
        self._clock = clock

        self._lock = asyncio.Lock()
        self._equity: Decimal = initial_equity
        self._balance: Decimal = initial_equity

        now = clock()
        self._daily_boundary_at: datetime = _utc_day_start(now)
        self._weekly_boundary_at: datetime = _utc_week_start(now)
        self._monthly_boundary_at: datetime = _utc_month_start(now)

        self._daily_pnl: Decimal = Decimal("0")
        self._weekly_pnl: Decimal = Decimal("0")
        self._monthly_pnl: Decimal = Decimal("0")
        # Q3/Q6: count of APPROVED → CONFIRMED positions opened in the current
        # UTC day.  Reset at UTC midnight together with daily_pnl.
        self._new_positions_today: int = 0

        self._consecutive_losses: int = 0

        # Peak-equity tracking (Q5 spec) — for relative DD.
        self._peak_equity: Decimal = initial_equity
        self._peak_equity_at: datetime = now

        self._open_positions: dict[str, OpenPositionRecord] = {}
        self._reservations: dict[str, ReservationRecord] = {}
        self._emergency_state: EmergencyState = EmergencyState()

    # ── Snapshot (Q-C2) ───────────────────────────────────────────────────────

    async def snapshot(self) -> AccountState:
        """Return an immutable snapshot of risk-relevant state.

        Implements Q-C2 snapshot isolation: callers use the returned object
        for the full ``evaluate`` lifecycle so all components see identical
        state.

        Boundary refresh: if a UTC day/week/month boundary has been crossed
        since the last snapshot, the corresponding P&L accumulator and the
        ``new_positions_today`` counter are reset before the snapshot.

        Expired-reservation cleanup (R3): stale PENDING reservations older
        than ``reservation_timeout_seconds`` are transitioned to EXPIRED
        in-line, so portfolio risk and concurrency counts in the snapshot
        do not include zombie reservations.  This eliminates the reaper
        cadence dependency for read-consistency.
        """
        async with self._lock:
            now = self._clock()
            self._refresh_boundaries_locked()
            self._expire_stale_reservations_locked(now)
            return AccountState(
                equity=self._equity,
                balance=self._balance,
                equity_high_water_mark=self._peak_equity,
                peak_equity=self._peak_equity,
                peak_equity_at=self._peak_equity_at,
                open_positions=tuple(
                    sorted(
                        self._open_positions.values(),
                        key=lambda p: p.opened_at,
                    )
                ),
                pending_reservations=tuple(
                    sorted(
                        (
                            r
                            for r in self._reservations.values()
                            if r.state == ReservationState.PENDING
                        ),
                        key=lambda r: r.created_at,
                    )
                ),
                daily_pnl=self._daily_pnl,
                weekly_pnl=self._weekly_pnl,
                monthly_pnl=self._monthly_pnl,
                consecutive_losses=self._consecutive_losses,
                new_positions_today=self._new_positions_today,
                snapshot_at=now,
            )

    # ── Reservation lifecycle (Q-C1) ──────────────────────────────────────────

    async def add_pending_reservation(self, reservation: ReservationRecord) -> None:
        """Atomically register a new pending reservation.

        Raises:
            ReservationStateError: If a reservation with the same id is
                already known.
        """
        async with self._lock:
            existing = self._reservations.get(reservation.reservation_id)
            if existing is not None:
                raise ReservationStateError(
                    reservation.reservation_id,
                    current_state=existing.state.value,
                    attempted_transition="add_pending",
                )
            if reservation.state != ReservationState.PENDING:
                raise ReservationStateError(
                    reservation.reservation_id,
                    current_state=reservation.state.value,
                    attempted_transition="add_pending(expected PENDING)",
                )
            self._reservations[reservation.reservation_id] = reservation

    async def confirm_reservation(
        self,
        reservation_id: str,
        *,
        position_id: str,
        actual_quantity: Decimal,
        actual_entry_price: Decimal,
        opened_at: datetime,
    ) -> OpenPositionRecord:
        """Promote a PENDING reservation to an open position.

        The reservation is moved to ``CONFIRMED`` (kept for audit) and a
        new :class:`OpenPositionRecord` is added to the local positions
        map.  ``actual_quantity`` / ``actual_entry_price`` come from the
        broker fill and may differ slightly from the sizer's plan.
        """
        async with self._lock:
            # Refresh boundaries first so a midnight crossover during the
            # operation doesn't leave the counter in the previous day.
            self._refresh_boundaries_locked()
            r = self._reservations.get(reservation_id)
            if r is None:
                raise ReservationNotFoundError(reservation_id)
            if r.state != ReservationState.PENDING:
                raise ReservationStateError(
                    reservation_id,
                    current_state=r.state.value,
                    attempted_transition="confirm",
                )
            risk_per_unit = r.risk_amount / r.quantity if r.quantity > 0 else Decimal("0")
            actual_risk_amount = risk_per_unit * actual_quantity

            position = OpenPositionRecord(
                position_id=position_id,
                symbol=r.symbol,
                side=r.direction,
                quantity=actual_quantity,
                entry_price=actual_entry_price,
                risk_amount=actual_risk_amount,
                opened_at=opened_at,
            )
            self._open_positions[position_id] = position
            # Q6: increment daily-new-positions counter on successful fill.
            self._new_positions_today += 1
            self._reservations[reservation_id] = r.model_copy(
                update={"state": ReservationState.CONFIRMED}
            )
            return position

    async def cancel_reservation(self, reservation_id: str, reason: str) -> None:
        """Mark a PENDING reservation cancelled (broker rejected / timeout).

        Idempotent for already-cancelled reservations: a second call with
        the same id and reason is a no-op.  Confirming an already
        ``CONFIRMED`` reservation, by contrast, raises.
        """
        async with self._lock:
            r = self._reservations.get(reservation_id)
            if r is None:
                raise ReservationNotFoundError(reservation_id)
            if r.state in {ReservationState.CANCELLED, ReservationState.EXPIRED}:
                return
            if r.state == ReservationState.CONFIRMED:
                raise ReservationStateError(
                    reservation_id,
                    current_state=r.state.value,
                    attempted_transition=f"cancel({reason})",
                )
            self._reservations[reservation_id] = r.model_copy(
                update={"state": ReservationState.CANCELLED}
            )

    async def expire_stale_reservations(self, now: datetime) -> list[str]:
        """Cancel PENDING reservations older than the configured timeout.

        Used by the background reaper.

        Returns:
            List of reservation ids that were expired in this call.
        """
        async with self._lock:
            expired = self._expire_stale_reservations_locked(now)
        if expired:
            log.warning(
                "risk_reservations_expired",
                count=len(expired),
                reservation_ids=expired,
                timeout_seconds=self._config.reservation_timeout_seconds,
            )
        return expired

    def _expire_stale_reservations_locked(self, now: datetime) -> list[str]:
        """Expire PENDING reservations older than the timeout (caller holds lock).

        Shared between :meth:`snapshot` (R3 — cleanup before read) and
        :meth:`expire_stale_reservations` (background reaper path).
        """
        threshold = now - timedelta(seconds=self._config.reservation_timeout_seconds)
        expired: list[str] = []
        for rid, r in list(self._reservations.items()):
            if r.state != ReservationState.PENDING:
                continue
            if r.created_at <= threshold:
                self._reservations[rid] = r.model_copy(update={"state": ReservationState.EXPIRED})
                expired.append(rid)
        return expired

    async def purge_terminal_reservations(self, retain_last: int = 100) -> int:
        """Drop terminal reservations beyond *retain_last* most-recent.

        Pure house-keeping — terminal reservations contain no risk
        information but are kept briefly for audit.  Returns the number
        purged.
        """
        async with self._lock:
            terminal = [
                r for r in self._reservations.values() if r.state in _TerminalReservationStates
            ]
            if len(terminal) <= retain_last:
                return 0
            terminal.sort(key=lambda r: r.created_at)
            to_drop = terminal[: len(terminal) - retain_last]
            for r in to_drop:
                del self._reservations[r.reservation_id]
            return len(to_drop)

    # ── Position lifecycle (Q-I3) ─────────────────────────────────────────────

    async def record_position_closed(self, record: ClosedTradeRecord) -> None:
        """Move a position to history and update P&L accumulators.

        Updates equity by ``realized_pnl``, refreshes HWM, increments
        consecutive-loss streak on loss / resets on win, and folds the
        P&L into daily / weekly / monthly accumulators.
        """
        async with self._lock:
            self._refresh_boundaries_locked()

            self._equity += record.realized_pnl
            self._balance += record.realized_pnl
            if self._equity > self._peak_equity:
                self._peak_equity = self._equity
                self._peak_equity_at = self._clock()

            self._daily_pnl += record.realized_pnl
            self._weekly_pnl += record.realized_pnl
            self._monthly_pnl += record.realized_pnl

            if record.realized_pnl < Decimal("0"):
                self._consecutive_losses += 1
            elif record.realized_pnl > Decimal("0"):
                self._consecutive_losses = 0
            # break-even (exactly 0) does not affect the streak

            self._open_positions.pop(record.position_id, None)

    async def remove_open_position(self, position_id: str) -> None:
        """Remove an open position without P&L bookkeeping.

        Used during startup reconciliation when broker no longer reports a
        position we believed open.  P&L impact has presumably already been
        accounted for through the missing fill stream.
        """
        async with self._lock:
            self._open_positions.pop(position_id, None)

    async def upsert_open_position(self, position: OpenPositionRecord) -> None:
        """Reconciliation helper — insert/replace an open position record."""
        async with self._lock:
            self._open_positions[position.position_id] = position

    # ── Balance / equity refresh ──────────────────────────────────────────────

    async def update_equity(self, equity: Decimal, balance: Decimal) -> None:
        """Refresh equity and balance from broker; updates HWM if new max."""
        if equity < Decimal("0") or balance < Decimal("0"):
            raise InvariantViolationError(
                "equity/balance must be non-negative",
                invariant="equity_balance_non_negative",
                observed={"equity": equity, "balance": balance},
            )
        async with self._lock:
            self._equity = equity
            self._balance = balance
            if equity > self._peak_equity:
                self._peak_equity = equity
                self._peak_equity_at = self._clock()

    # ── Emergency state ──────────────────────────────────────────────────────

    async def get_emergency_state(self) -> EmergencyState:
        async with self._lock:
            return self._emergency_state

    async def set_emergency_state(self, state: EmergencyState) -> None:
        async with self._lock:
            self._emergency_state = state

    # ── Persistence integration ──────────────────────────────────────────────

    async def to_snapshot(self) -> RiskStateSnapshot:
        """Build a serialisable snapshot from current state."""
        async with self._lock:
            now = self._clock()
            return RiskStateSnapshot(
                equity_high_water_mark=self._peak_equity,
                peak_equity=self._peak_equity,
                peak_equity_at=self._peak_equity_at,
                daily_pnl=self._daily_pnl,
                weekly_pnl=self._weekly_pnl,
                monthly_pnl=self._monthly_pnl,
                daily_boundary_at=self._daily_boundary_at,
                weekly_boundary_at=self._weekly_boundary_at,
                monthly_boundary_at=self._monthly_boundary_at,
                consecutive_losses=self._consecutive_losses,
                new_positions_today=self._new_positions_today,
                open_positions=tuple(self._open_positions.values()),
                pending_reservations=tuple(
                    r for r in self._reservations.values() if r.state == ReservationState.PENDING
                ),
                emergency_state=self._emergency_state,
                saved_at=now,
            )

    async def restore_from_snapshot(self, snap: RiskStateSnapshot) -> None:
        """Overwrite in-memory state with *snap*.

        Note: MIGRATION-mode snapshots (v1 → v2) carry ``peak_equity_at ==
        saved_at`` as a best-effort approximation; the original peak
        timestamp is lost.  See :class:`BootstrapMode` for the migration
        contract.
        """
        async with self._lock:
            self._peak_equity = snap.peak_equity
            self._peak_equity_at = snap.peak_equity_at
            self._equity = snap.peak_equity
            self._balance = snap.peak_equity
            self._new_positions_today = snap.new_positions_today
            self._daily_pnl = snap.daily_pnl
            self._weekly_pnl = snap.weekly_pnl
            self._monthly_pnl = snap.monthly_pnl
            self._daily_boundary_at = snap.daily_boundary_at
            self._weekly_boundary_at = snap.weekly_boundary_at
            self._monthly_boundary_at = snap.monthly_boundary_at
            self._consecutive_losses = snap.consecutive_losses
            self._open_positions = {p.position_id: p for p in snap.open_positions}
            self._reservations = {r.reservation_id: r for r in snap.pending_reservations}
            self._emergency_state = snap.emergency_state

    # ── Internal helpers ─────────────────────────────────────────────────────

    def _refresh_boundaries_locked(self) -> None:
        """Reset P&L accumulators when a UTC boundary has been crossed.

        Caller must hold ``self._lock``.
        """
        now = self._clock()
        new_day = _utc_day_start(now)
        new_week = _utc_week_start(now)
        new_month = _utc_month_start(now)

        if new_day > self._daily_boundary_at:
            self._daily_pnl = Decimal("0")
            self._daily_boundary_at = new_day
            # Reset the daily-new-positions counter at UTC midnight (Q6).
            self._new_positions_today = 0
        if new_week > self._weekly_boundary_at:
            self._weekly_pnl = Decimal("0")
            self._weekly_boundary_at = new_week
        if new_month > self._monthly_boundary_at:
            self._monthly_pnl = Decimal("0")
            self._monthly_boundary_at = new_month

    # ── Diagnostic helpers (for tests / inspection) ──────────────────────────

    @property
    def equity(self) -> Decimal:
        return self._equity

    @property
    def equity_high_water_mark(self) -> Decimal:
        return self._peak_equity

    @property
    def consecutive_losses(self) -> int:
        return self._consecutive_losses

    def open_position_count(self) -> int:
        return len(self._open_positions)

    def pending_reservation_count(self) -> int:
        return sum(1 for r in self._reservations.values() if r.state == ReservationState.PENDING)

    def effective_concurrent_count(self) -> int:
        """Sum of open positions + PENDING reservations.

        Used by the property test for the reservation invariant.
        """
        return self.open_position_count() + self.pending_reservation_count()

    def per_symbol_exposure_pct(self, symbol: str) -> Decimal:
        """Aggregate exposure for *symbol* as fraction of current equity.

        Includes both open positions and PENDING reservations (Q-C1).
        """
        if self._equity <= Decimal("0"):
            return Decimal("0")
        notional = Decimal("0")
        for p in self._open_positions.values():
            if p.symbol == symbol:
                notional += p.quantity * p.entry_price
        for r in self._reservations.values():
            if r.state == ReservationState.PENDING and r.symbol == symbol:
                notional += r.quantity * r.entry_price
        return notional / self._equity

    def get_reservation(self, reservation_id: str) -> ReservationRecord | None:
        return self._reservations.get(reservation_id)

    def get_open_position(self, position_id: str) -> OpenPositionRecord | None:
        return self._open_positions.get(position_id)
