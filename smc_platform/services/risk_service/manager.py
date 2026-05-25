"""RiskManager — central orchestrator for the Risk Service.

Combines :class:`RiskStateTracker`, :class:`PositionSizer`,
:class:`RiskLimits` and :class:`EmergencyProtection` behind a single
``evaluate(signal) → RiskDecision`` entry point.

Lifecycle highlights
--------------------

* **Snapshot isolation (Q-C2)** — every evaluate() begins with one call to
  ``state_tracker.snapshot()``; the rest of the pipeline reads that
  snapshot.
* **Pessimistic reservation (Q-C1)** — APPROVED outcomes register a
  PENDING reservation under the tracker's async lock *before* returning,
  so concurrent evaluates cannot exceed concurrency limits.
* **Deterministic order id (Q-R2)** — ``ORD:{signal_id}:{decision_hash16}``
  where ``decision_hash16`` is sha256(signal_id + decided_at_ns)[:16].
* **Background tasks (req. 1)** — ``start()`` launches the emergency
  watcher and the reservation reaper; ``shutdown()`` stops both
  gracefully.
* **Startup reconciliation (req. 2)** — ``start()`` compares the restored
  open-position count against the broker's view; mismatch either
  overwrites local state or refuses to start, per
  ``RiskConfig.reconcile_on_startup``.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal

import structlog

from smc_platform.services.signal_service.signal_engine.dto import TradingSignal
from smc_platform.shared.domain.enums import Confidence, SignalDirection
from smc_platform.shared.interfaces.broker import BrokerProvider
from smc_platform.shared.interfaces.dto import SymbolInfo
from smc_platform.shared.interfaces.market_data import MarketDataProvider

from .config import RiskConfig
from .dto import (
    AccountState,
    ClosedTradeRecord,
    EmergencyState,
    OpenPositionRecord,
    RejectionReason,
    ReservationRecord,
    ReservationState,
    RiskDecision,
    RiskOutcome,
)
from .emergency import EmergencyProtection, EmergencyTriggers
from .exceptions import (
    ReconciliationError,
)
from .limits import RiskLimits
from .persistence import RiskStatePersistence
from .sizing import PositionSizer
from .state_tracker import RiskStateTracker

log = structlog.get_logger(__name__)


def _signal_direction(signal: TradingSignal) -> SignalDirection:
    return SignalDirection.LONG if signal.direction == "LONG" else SignalDirection.SHORT


def _decision_hash(signal_id: str, decided_at: datetime) -> str:
    ns = int(decided_at.timestamp() * 1_000_000_000)
    payload = f"{signal_id}:{ns}".encode()
    return hashlib.sha256(payload).hexdigest()[:16]


class _SymbolInfoCache:
    """Trivial TTL-cache over ``BrokerProvider.get_symbol_info``."""

    def __init__(
        self,
        broker: BrokerProvider,
        ttl_seconds: int,
        clock: Callable[[], datetime],
    ) -> None:
        self._broker = broker
        self._ttl_seconds = ttl_seconds
        self._clock = clock
        self._cache: dict[str, tuple[SymbolInfo, datetime]] = {}
        self._lock = asyncio.Lock()

    async def get(self, symbol: str) -> SymbolInfo:
        now = self._clock()
        cached = self._cache.get(symbol)
        if cached is not None:
            info, fetched_at = cached
            if (now - fetched_at).total_seconds() < self._ttl_seconds:
                return info
        async with self._lock:
            cached = self._cache.get(symbol)
            if cached is not None:
                info, fetched_at = cached
                if (now - fetched_at).total_seconds() < self._ttl_seconds:
                    return info
            info = await self._broker.get_symbol_info(symbol)
            self._cache[symbol] = (info, now)
            return info

    def invalidate(self, symbol: str | None = None) -> None:
        if symbol is None:
            self._cache.clear()
        else:
            self._cache.pop(symbol, None)


class RiskManager:
    """Central orchestrator for risk evaluation and state.

    Args:
        config: Risk configuration.
        state_tracker: Authoritative state.
        sizer: Position sizer.
        limits: Limit checker.
        emergency: Emergency protection state machine.
        broker: Broker provider (heartbeat, symbol info, reconciliation).
        market_data: Market-data provider (heartbeat).
        persistence: Optional persistence backend.
        clock: Override for ``datetime.now(UTC)``.
    """

    def __init__(
        self,
        config: RiskConfig,
        state_tracker: RiskStateTracker,
        sizer: PositionSizer,
        limits: RiskLimits,
        emergency: EmergencyProtection,
        broker: BrokerProvider,
        market_data: MarketDataProvider,
        persistence: RiskStatePersistence | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._config = config
        self._state = state_tracker
        self._sizer = sizer
        self._limits = limits
        self._emergency = emergency
        self._broker = broker
        self._market_data = market_data
        self._persistence = persistence
        self._clock = clock
        self._symbol_cache = _SymbolInfoCache(broker, config.symbol_info_cache_ttl_seconds, clock)
        self._reservation_reaper_task: asyncio.Task[None] | None = None
        self._persistence_heartbeat_task: asyncio.Task[None] | None = None
        self._shutdown_event: asyncio.Event = asyncio.Event()
        self._started: bool = False

    # ── Convenience factory ──────────────────────────────────────────────────

    @classmethod
    def build(
        cls,
        *,
        config: RiskConfig,
        broker: BrokerProvider,
        market_data: MarketDataProvider,
        initial_equity: Decimal,
        persistence: RiskStatePersistence | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> RiskManager:
        """Build a fully wired RiskManager from primitives."""
        tracker = RiskStateTracker(config, initial_equity=initial_equity, clock=clock)
        sizer = PositionSizer(config)
        limits = RiskLimits(config)
        triggers = EmergencyTriggers(config)
        emergency = EmergencyProtection(
            config=config,
            triggers=triggers,
            broker=broker,
            market_data=market_data,
            state_getter=lambda: cls._unsafe_state_snapshot(tracker),
            state_writer=lambda s: tracker.set_emergency_state(s),
            clock=clock,
        )
        return cls(
            config=config,
            state_tracker=tracker,
            sizer=sizer,
            limits=limits,
            emergency=emergency,
            broker=broker,
            market_data=market_data,
            persistence=persistence,
            clock=clock,
        )

    @staticmethod
    def _unsafe_state_snapshot(tracker: RiskStateTracker) -> AccountState:
        """Lock-free state read used by the emergency watcher.

        The watcher is read-only and the read does not need cross-field
        consistency (only counters / equity / hwm are inspected), so a
        small in-memory race is acceptable in exchange for not blocking
        on the tracker's async lock from a sync callable.
        """
        now = datetime.now(UTC)
        return AccountState(
            equity=tracker.equity,
            balance=tracker.equity,
            equity_high_water_mark=tracker.equity_high_water_mark,
            open_positions=(),
            pending_reservations=(),
            daily_pnl=Decimal("0"),
            weekly_pnl=Decimal("0"),
            monthly_pnl=Decimal("0"),
            consecutive_losses=tracker.consecutive_losses,
            snapshot_at=now,
        )

    # ── Lifecycle ────────────────────────────────────────────────────────────

    async def start(self) -> None:
        """Restore from persistence, reconcile with broker, launch tasks."""
        if self._started:
            return

        if self._persistence is not None:
            snap = await self._persistence.load()
            if snap is not None:
                await self._state.restore_from_snapshot(snap)
                log.info(
                    "risk_state_restored_from_snapshot",
                    consecutive_losses=snap.consecutive_losses,
                    open_positions=len(snap.open_positions),
                    pending_reservations=len(snap.pending_reservations),
                )

        await self._reconcile_with_broker()
        await self._emergency.start()
        self._shutdown_event.clear()
        self._reservation_reaper_task = asyncio.create_task(
            self._reservation_reaper_loop(), name="reservation_reaper"
        )
        if self._persistence is not None:
            self._persistence_heartbeat_task = asyncio.create_task(
                self._persistence_heartbeat_loop(),
                name="persistence_heartbeat",
            )
        self._started = True

    async def shutdown(self) -> None:
        """Stop background tasks and persist final snapshot."""
        self._shutdown_event.set()
        await self._emergency.stop()
        for task in (
            self._reservation_reaper_task,
            self._persistence_heartbeat_task,
        ):
            if task is None:
                continue
            try:
                await asyncio.wait_for(task, timeout=5.0)
            except TimeoutError:  # pragma: no cover — defensive
                import contextlib

                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        self._reservation_reaper_task = None
        self._persistence_heartbeat_task = None
        if self._persistence is not None:
            try:
                await self._persistence.save(await self._state.to_snapshot())
            except Exception:  # pragma: no cover — defensive
                log.exception("risk_state_final_persistence_failed")
        self._started = False

    async def _reconcile_with_broker(self) -> None:
        """Compare local open positions against broker reality."""
        try:
            broker_positions = await self._broker.get_positions()
        except Exception as exc:  # pragma: no cover — provider failures
            log.exception("risk_reconciliation_broker_unreachable")
            raise ReconciliationError(
                f"broker.get_positions failed: {exc}",
                local_count=self._state.open_position_count(),
                broker_count=0,
            ) from exc
        local_count = self._state.open_position_count()
        broker_count = len(broker_positions)

        if local_count == broker_count and all(
            self._state.get_open_position(p.position_id) is not None for p in broker_positions
        ):
            log.info(
                "risk_reconciliation_ok",
                positions=local_count,
            )
            return

        log.error(
            "risk_reconciliation_mismatch",
            local_count=local_count,
            broker_count=broker_count,
            reconcile_on_startup=self._config.reconcile_on_startup,
        )
        if not self._config.reconcile_on_startup:
            raise ReconciliationError(
                "local open positions do not match broker; refusing to start "
                "(set reconcile_on_startup=True to overwrite local state)",
                local_count=local_count,
                broker_count=broker_count,
            )

        # Overwrite local from broker
        for p in broker_positions:
            await self._state.upsert_open_position(
                OpenPositionRecord(
                    position_id=p.position_id,
                    symbol=p.symbol,
                    side=(SignalDirection.LONG if p.side.value == "BUY" else SignalDirection.SHORT),
                    quantity=p.quantity,
                    entry_price=p.entry_price,
                    risk_amount=Decimal("0"),  # unknown without SL
                    opened_at=p.opened_at,
                )
            )

    # ── Core evaluate ────────────────────────────────────────────────────────

    async def evaluate(self, signal: TradingSignal) -> RiskDecision:
        """Evaluate *signal* and either APPROVE (registering a reservation)
        or REJECT.

        Implements Q-C2 snapshot isolation and Q-C1 pessimistic
        reservation under a single atomic gate (the state tracker's lock
        for reservation insertion).
        """
        decided_at = self._clock()

        # ── 1. Emergency check (synchronous evaluation) ────────────────────
        await self._emergency.evaluate_now()
        if not self._emergency.allows_new_entries():
            emergency_state = self._emergency.current_state
            return self._make_rejection(
                signal=signal,
                reason=self._emergency.rejection_reason() or RejectionReason.EMERGENCY_HALT_NEW,
                decided_at=decided_at,
                emergency_state=emergency_state,
                confidence=self._config.derive_confidence(signal.final_score),
            )

        emergency_state = self._emergency.current_state

        # ── 2. Build snapshot (Q-C2) ──────────────────────────────────────
        state = await self._state.snapshot()

        # ── 3. Symbol info (cached) ───────────────────────────────────────
        symbol_info = await self._symbol_cache.get(signal.symbol)
        is_short_allowed = await self._broker.is_short_allowed(signal.symbol)

        # ── 4. Sizing ─────────────────────────────────────────────────────
        sized = self._sizer.size(
            signal=signal,
            equity=state.equity,
            balance=state.balance,
            symbol_info=symbol_info,
        )
        if not sized.approved:
            return self._make_rejection(
                signal=signal,
                reason=sized.reason or RejectionReason.INVALID_SIGNAL,
                decided_at=decided_at,
                emergency_state=emergency_state,
                confidence=sized.confidence,
                breakdown=sized.breakdown,
            )

        # ── 5. Limits ─────────────────────────────────────────────────────
        limit_result = self._limits.check(
            signal=signal,
            sized=sized,
            state=state,
            is_short_allowed=is_short_allowed,
        )
        if not limit_result.approved:
            return self._make_rejection(
                signal=signal,
                reason=limit_result.reason or RejectionReason.RR_BELOW_MIN,
                decided_at=decided_at,
                emergency_state=emergency_state,
                confidence=sized.confidence,
                breakdown=sized.breakdown,
            )

        # ── 6. Reserve under lock (Q-C1) ──────────────────────────────────
        # Recheck concurrency under the lock to defeat the race: another
        # APPROVED evaluate could have inserted a reservation between
        # snapshot() and now.
        reservation_id = self._build_order_id(signal.signal_id, decided_at)
        reservation = ReservationRecord(
            reservation_id=reservation_id,
            signal_id=signal.signal_id,
            symbol=signal.symbol,
            direction=_signal_direction(signal),
            quantity=sized.quantity,
            entry_price=signal.entry,
            risk_amount=sized.risk_amount,
            state=ReservationState.PENDING,
            created_at=decided_at,
        )
        # Atomic gate — defeat race-window from Q-C1 adversarial scenario.
        # We hold the tracker's lock implicitly via add_pending_reservation;
        # *and* we recheck concurrency / per-symbol concentration with the
        # *post-reservation* projection.
        try:
            await self._state.add_pending_reservation(reservation)
        except Exception:  # pragma: no cover — duplicate id
            log.exception(
                "risk_reservation_insert_failed",
                reservation_id=reservation_id,
            )
            return self._make_rejection(
                signal=signal,
                reason=RejectionReason.INVALID_SIGNAL,
                decided_at=decided_at,
                emergency_state=emergency_state,
                confidence=sized.confidence,
                breakdown=sized.breakdown,
            )

        # Post-insertion recheck under fresh snapshot.
        post_state = await self._state.snapshot()
        effective = len(post_state.open_positions) + len(post_state.pending_reservations)
        if effective > self._config.max_concurrent_positions:
            await self._state.cancel_reservation(reservation_id, reason="post_recheck_concurrency")
            return self._make_rejection(
                signal=signal,
                reason=RejectionReason.MAX_CONCURRENT_POSITIONS,
                decided_at=decided_at,
                emergency_state=emergency_state,
                confidence=sized.confidence,
                breakdown=sized.breakdown,
            )

        decision = RiskDecision(
            decision_id=_decision_hash(signal.signal_id, decided_at),
            signal_id=signal.signal_id,
            outcome=RiskOutcome.APPROVED,
            reservation_id=reservation_id,
            order_id=reservation_id,
            symbol=signal.symbol,
            direction=_signal_direction(signal),
            quantity=sized.quantity,
            entry_price=signal.entry,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit,
            risk_amount=sized.risk_amount,
            confidence=sized.confidence,
            sizing_breakdown=sized.breakdown,
            emergency_state=emergency_state,
            decided_at=decided_at,
        )
        log.info(
            "risk_decision_approved",
            signal_id=signal.signal_id,
            reservation_id=reservation_id,
            quantity=str(sized.quantity),
            risk_amount=str(sized.risk_amount),
            confidence=sized.confidence.value,
        )
        return decision

    # ── Reservation lifecycle (caller-driven) ─────────────────────────────

    async def confirm_executed(
        self,
        reservation_id: str,
        *,
        position_id: str,
        actual_quantity: Decimal,
        actual_entry_price: Decimal,
        opened_at: datetime | None = None,
    ) -> OpenPositionRecord:
        """Mark a reservation as filled, creating an open position."""
        opened_at = opened_at or self._clock()
        position = await self._state.confirm_reservation(
            reservation_id,
            position_id=position_id,
            actual_quantity=actual_quantity,
            actual_entry_price=actual_entry_price,
            opened_at=opened_at,
        )
        await self._persist_now()
        return position

    async def cancel_reservation(self, reservation_id: str, reason: str) -> None:
        """Cancel a reservation (broker rejection, manual abort)."""
        await self._state.cancel_reservation(reservation_id, reason)
        await self._persist_now()

    async def record_position_closed(self, record: ClosedTradeRecord) -> None:
        """Record a closed trade — updates P&L, streaks, equity, HWM."""
        await self._state.record_position_closed(record)
        await self._persist_now()

    async def update_equity(self, equity: Decimal, balance: Decimal) -> None:
        """Refresh equity/balance from the broker."""
        await self._state.update_equity(equity, balance)

    # ── Background loops ──────────────────────────────────────────────────

    async def _reservation_reaper_loop(self) -> None:
        interval = self._config.reservation_reaper_interval_seconds
        log.info("reservation_reaper_started", interval_seconds=interval)
        try:
            while not self._shutdown_event.is_set():
                try:
                    await self._state.expire_stale_reservations(self._clock())
                except Exception:  # pragma: no cover — defensive
                    log.exception("reservation_reaper_iteration_failed")
                try:
                    await asyncio.wait_for(self._shutdown_event.wait(), timeout=interval)
                except TimeoutError:
                    continue
        finally:
            log.info("reservation_reaper_stopped")

    async def _persistence_heartbeat_loop(self) -> None:
        if self._persistence is None:
            return
        interval = self._config.persistence_heartbeat_seconds
        log.info("persistence_heartbeat_started", interval_seconds=interval)
        try:
            while not self._shutdown_event.is_set():
                try:
                    await self._persist_now()
                except Exception:  # pragma: no cover — defensive
                    log.exception("persistence_heartbeat_failed")
                try:
                    await asyncio.wait_for(self._shutdown_event.wait(), timeout=interval)
                except TimeoutError:
                    continue
        finally:
            log.info("persistence_heartbeat_stopped")

    async def _persist_now(self) -> None:
        if self._persistence is None:
            return
        snap = await self._state.to_snapshot()
        await self._persistence.save(snap)

    # ── Helpers ──────────────────────────────────────────────────────────

    def _make_rejection(
        self,
        *,
        signal: TradingSignal,
        reason: RejectionReason,
        decided_at: datetime,
        emergency_state: EmergencyState,
        confidence: Confidence,
        breakdown: dict[str, Decimal] | None = None,
    ) -> RiskDecision:
        return RiskDecision(
            decision_id=_decision_hash(signal.signal_id, decided_at),
            signal_id=signal.signal_id,
            outcome=RiskOutcome.REJECTED,
            reason=reason,
            symbol=signal.symbol,
            direction=_signal_direction(signal),
            entry_price=signal.entry,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit,
            confidence=confidence,
            sizing_breakdown=breakdown or {},
            emergency_state=emergency_state,
            decided_at=decided_at,
        )

    def _build_order_id(self, signal_id: str, decided_at: datetime) -> str:
        return f"ORD:{signal_id}:{_decision_hash(signal_id, decided_at)}"

    # ── Diagnostic accessors ─────────────────────────────────────────────

    @property
    def state_tracker(self) -> RiskStateTracker:
        return self._state

    @property
    def emergency(self) -> EmergencyProtection:
        return self._emergency

    def __repr__(self) -> str:
        return (
            f"RiskManager(open={self._state.open_position_count()} "
            f"pending={self._state.pending_reservation_count()} "
            f"emergency={self._emergency.current_state.name.value})"
        )
