"""Emergency state machine (Q9).

Halt levels (monotone severity):

    NORMAL -> PAUSE -> STOP_NEW_ORDERS -> HALT_ALL -> EMERGENCY_STOP

* ``PAUSE``: soft halt; auto-resets after 1h OR when atr_ratio drops below
  ``pause_atr_clear_ratio``.
* ``STOP_NEW_ORDERS``: new entries blocked; existing positions managed
  normally.  Engaged by daily DD or consecutive-loss limit.  Auto-resets
  after 24h.
* ``HALT_ALL``: new entries blocked + risk-layer refuses amendments.
  Engaged by disconnects (auto-reset on reconnect) or weekly/monthly DD
  (manual reset).
* ``EMERGENCY_STOP``: terminal halt; manual reset only.  Engaged by
  equity-peak DD, balance below safety threshold, or manual force.  Emits
  a ``CloseAllRequest`` event for downstream consumers (Q4).

Tick interface (R2): ``tick(now, atr_ratio)`` is the periodic check used
by both the background watcher (timer-only, no ATR context) and
:meth:`RiskManager.evaluate` (with current ``atr_ratio``).
``evaluate_now()`` is a thin wrapper for the per-evaluate call site.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import structlog
from pydantic import BaseModel, Field

from smc_platform.shared.domain.types import UTCDatetime
from smc_platform.shared.interfaces.broker import BrokerProvider
from smc_platform.shared.interfaces.market_data import MarketDataProvider

from ..config import RiskConfig
from ..dto import (
    AccountState,
    EmergencyState,
    EmergencyStateName,
    EmergencyTrigger,
    RejectReason,
)
from .triggers import EmergencyTriggers, TriggerEvaluation

log = structlog.get_logger(__name__)


# Per-trigger target halt level (Q9 mapping)
_TRIGGER_TO_STATE: dict[EmergencyTrigger, EmergencyStateName] = {
    EmergencyTrigger.ATR_SPIKE: EmergencyStateName.PAUSE,
    EmergencyTrigger.DAILY_DRAWDOWN_BREACHED: EmergencyStateName.STOP_NEW_ORDERS,
    EmergencyTrigger.CONSECUTIVE_LOSS_LIMIT: EmergencyStateName.STOP_NEW_ORDERS,
    EmergencyTrigger.BROKER_DISCONNECTED: EmergencyStateName.HALT_ALL,
    EmergencyTrigger.DATA_DISCONNECTED: EmergencyStateName.HALT_ALL,
    EmergencyTrigger.WEEKLY_DRAWDOWN_BREACHED: EmergencyStateName.HALT_ALL,
    EmergencyTrigger.MONTHLY_DRAWDOWN_BREACHED: EmergencyStateName.HALT_ALL,
    EmergencyTrigger.EQUITY_DD_PEAK: EmergencyStateName.EMERGENCY_STOP,
    EmergencyTrigger.BALANCE_THRESHOLD: EmergencyStateName.EMERGENCY_STOP,
    EmergencyTrigger.MANUAL_HALT: EmergencyStateName.EMERGENCY_STOP,
}


_STATE_SEVERITY: dict[EmergencyStateName, int] = {
    EmergencyStateName.NORMAL: 0,
    EmergencyStateName.PAUSE: 1,
    EmergencyStateName.STOP_NEW_ORDERS: 2,
    EmergencyStateName.HALT_ALL: 3,
    EmergencyStateName.EMERGENCY_STOP: 4,
}


_STATE_TO_REJECTION: dict[EmergencyStateName, RejectReason] = {
    EmergencyStateName.PAUSE: RejectReason.EMERGENCY_PAUSE,
    EmergencyStateName.STOP_NEW_ORDERS: RejectReason.EMERGENCY_STOP_NEW_ORDERS,
    EmergencyStateName.HALT_ALL: RejectReason.EMERGENCY_HALT_ALL,
    EmergencyStateName.EMERGENCY_STOP: RejectReason.EMERGENCY_STOP_FINAL,
}


# Triggers that require manual reset (no auto-step-down).
_MANUAL_RESET_TRIGGERS: frozenset[EmergencyTrigger] = frozenset(
    {
        EmergencyTrigger.EQUITY_DD_PEAK,
        EmergencyTrigger.BALANCE_THRESHOLD,
        EmergencyTrigger.MANUAL_HALT,
        EmergencyTrigger.WEEKLY_DRAWDOWN_BREACHED,
        EmergencyTrigger.MONTHLY_DRAWDOWN_BREACHED,
    }
)


class CloseAllRequest(BaseModel, frozen=True):
    """Event emitted when EMERGENCY_STOP engages (Q4 event-based close-all).

    Execution Service (or any other subscriber) listens and decides the
    close strategy (TWAP, gradual unwind, etc.).  RiskManager never calls
    the broker directly.
    """

    requested_at: UTCDatetime
    trigger: EmergencyTrigger
    halt_level: EmergencyStateName
    reason: str
    snapshot_equity: Decimal | None = None
    snapshot_peak_equity: Decimal | None = None
    details: dict[str, str] = Field(default_factory=dict)


class EmergencyProtection:
    """Emergency state machine with periodic ``tick()`` interface (R2).

    Args:
        config: Risk configuration.
        triggers: Pure trigger evaluator.
        broker: Broker provider (heartbeat source).
        market_data: Market-data provider (heartbeat source).
        state_getter: Sync callable returning the current
            :class:`AccountState`.
        state_writer: Async/sync callable persisting the new
            :class:`EmergencyState` into the state tracker.
        close_all_emitter: Optional callable invoked with a
            :class:`CloseAllRequest` when EMERGENCY_STOP engages.
        clock: Override for ``datetime.now(UTC)``.
    """

    def __init__(
        self,
        config: RiskConfig,
        triggers: EmergencyTriggers,
        broker: BrokerProvider,
        market_data: MarketDataProvider,
        state_getter: Callable[[], AccountState],
        state_writer: Callable[[EmergencyState], Awaitable[Any] | None],
        close_all_emitter: Callable[[CloseAllRequest], Awaitable[Any] | None] | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._config = config
        self._triggers = triggers
        self._broker = broker
        self._market_data = market_data
        self._state_getter = state_getter
        self._state_writer = state_writer
        self._close_all_emitter = close_all_emitter
        self._clock = clock
        self._current: EmergencyState = EmergencyState()
        self._lock = asyncio.Lock()
        self._watcher_task: asyncio.Task[None] | None = None
        self._shutdown_event: asyncio.Event = asyncio.Event()

    # ── State accessors ───────────────────────────────────────────────────────

    @property
    def current_state(self) -> EmergencyState:
        return self._current

    def rejection_reason(self) -> RejectReason | None:
        """Map the current state to a :class:`RejectReason`."""
        return _STATE_TO_REJECTION.get(self._current.halt_level)

    def allows_new_entries(self) -> bool:
        return self.rejection_reason() is None

    # ── Manual control ────────────────────────────────────────────────────────

    async def reset_to_normal(self) -> None:
        """Step down to ``NORMAL``; emits audit log."""
        async with self._lock:
            if self._current.halt_level == EmergencyStateName.NORMAL:
                return
            log.warning(
                "emergency_state_reset_to_normal",
                previous_state=self._current.halt_level.value,
                previous_triggers=[t.value for t in self._current.triggered_by],
            )
            self._current = EmergencyState()
            await self._publish(self._current)

    async def reset_emergency_stop(self, by_user: str) -> None:
        """Manual reset from EMERGENCY_STOP (only path back to NORMAL)."""
        async with self._lock:
            if self._current.halt_level != EmergencyStateName.EMERGENCY_STOP:
                # Allow reset from any halt level (super-set behaviour).
                pass
            log.warning(
                "emergency_stop_reset",
                by_user=by_user,
                previous_triggers=[t.value for t in self._current.triggered_by],
            )
            self._current = EmergencyState()
            await self._publish(self._current)

    async def trigger_manual_halt(self, reason: str) -> None:
        """Force ``EMERGENCY_STOP`` due to operator command (Q4)."""
        await self._transition(
            EmergencyStateName.EMERGENCY_STOP,
            (EmergencyTrigger.MANUAL_HALT,),
            {"operator_reason": reason},
        )

    async def force_emergency_stop(self, reason: str, by_user: str) -> None:
        """Alias of :meth:`trigger_manual_halt` per spec naming."""
        await self._transition(
            EmergencyStateName.EMERGENCY_STOP,
            (EmergencyTrigger.MANUAL_HALT,),
            {"operator_reason": reason, "by_user": by_user},
        )

    # ── tick + evaluate_now (R2) ──────────────────────────────────────────────

    async def tick(
        self,
        now: datetime | None = None,
        atr_ratio: Decimal | None = None,
    ) -> EmergencyState:
        """Periodic check.

        Called by:

        * Background watcher (no ``atr_ratio`` available).
        * Backtest engine per-bar (with bar ATR ratio).
        * :meth:`RiskManager.evaluate` (with current ATR ratio).

        Runs:

        1. Trigger evaluation (heartbeats, state-based triggers).
        2. State escalation if higher-severity trigger fires.
        3. Auto-reset if active triggers cleared AND reset conditions met.
        """
        now = now or self._clock()
        evaluation = await self._evaluate_triggers(now=now, atr_ratio=atr_ratio)
        await self._apply_evaluation(evaluation, now=now, atr_ratio=atr_ratio)
        await self._try_auto_reset(evaluation, now=now, atr_ratio=atr_ratio)
        return self._current

    async def evaluate_now(
        self,
        atr_ratio: Decimal | None = None,
    ) -> EmergencyState:
        """Per-evaluate convenience.  Delegates to :meth:`tick`."""
        return await self.tick(self._clock(), atr_ratio)

    # ── Background watcher ────────────────────────────────────────────────────

    async def start(self) -> None:
        if self._watcher_task is not None and not self._watcher_task.done():
            return
        self._shutdown_event.clear()
        interval = EmergencyTriggers.watcher_interval(self._config)
        self._watcher_task = asyncio.create_task(
            self._watcher_loop(interval), name="emergency_watcher"
        )

    async def stop(self) -> None:
        self._shutdown_event.set()
        if self._watcher_task is None:
            return
        try:
            await asyncio.wait_for(self._watcher_task, timeout=5.0)
        except TimeoutError:  # pragma: no cover - defensive
            self._watcher_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._watcher_task
        self._watcher_task = None

    async def _watcher_loop(self, interval: int) -> None:
        log.info("emergency_watcher_started", interval_seconds=interval)
        try:
            while not self._shutdown_event.is_set():
                try:
                    await self.tick(self._clock(), atr_ratio=None)
                except Exception:  # pragma: no cover - defensive
                    log.exception("emergency_watcher_iteration_failed")
                try:
                    await asyncio.wait_for(self._shutdown_event.wait(), timeout=interval)
                except TimeoutError:
                    continue
        finally:
            log.info("emergency_watcher_stopped")

    # ── Internals ─────────────────────────────────────────────────────────────

    async def _evaluate_triggers(
        self,
        now: datetime,
        atr_ratio: Decimal | None,
    ) -> TriggerEvaluation:
        broker_hb = await self._broker.last_heartbeat_at()
        data_hb = await self._market_data.last_heartbeat_at()
        state = self._state_getter()
        return self._triggers.evaluate(
            now=now,
            state=state,
            broker_heartbeat_at=broker_hb,
            data_heartbeat_at=data_hb,
            atr_ratio=atr_ratio,
        )

    async def _apply_evaluation(
        self,
        evaluation: TriggerEvaluation,
        now: datetime,
        atr_ratio: Decimal | None,
    ) -> None:
        if not evaluation.any:
            return

        # Highest-severity state implied by all fired triggers.
        target_state = EmergencyStateName.NORMAL
        for trig in evaluation.fired:
            implied = _TRIGGER_TO_STATE.get(trig, EmergencyStateName.STOP_NEW_ORDERS)
            if _STATE_SEVERITY[implied] > _STATE_SEVERITY[target_state]:
                target_state = implied

        if _STATE_SEVERITY[target_state] <= _STATE_SEVERITY[self._current.halt_level]:
            # Already at equal or higher severity.  Refresh triggered_by
            # (in case new triggers joined at the same severity level).
            if evaluation.fired and target_state == self._current.halt_level:
                merged = tuple(dict.fromkeys((*self._current.triggered_by, *evaluation.fired)))
                if merged != self._current.triggered_by:
                    async with self._lock:
                        self._current = self._current.model_copy(
                            update={
                                "triggered_by": merged,
                                "details": {**self._current.details, **evaluation.details},
                            }
                        )
                        await self._publish(self._current)
            return

        await self._transition(target_state, evaluation.fired, evaluation.details, now=now)

    async def _try_auto_reset(
        self,
        evaluation: TriggerEvaluation,
        now: datetime,
        atr_ratio: Decimal | None,
    ) -> None:
        """Step down if active triggers cleared AND reset conditions met (R7)."""
        if self._current.halt_level == EmergencyStateName.NORMAL:
            return

        # If any current trigger requires manual reset, never auto-reset.
        if any(t in _MANUAL_RESET_TRIGGERS for t in self._current.triggered_by):
            return

        active_triggers = set(evaluation.fired)
        still_active = [t for t in self._current.triggered_by if t in active_triggers]
        if still_active:
            # Some original triggers are still firing - hold the state.
            return

        # Per-trigger auto-reset condition check.
        if self._current.halt_level == EmergencyStateName.PAUSE:
            atr_cleared = atr_ratio is not None and atr_ratio <= self._config.pause_atr_clear_ratio
            timer_elapsed = (
                self._current.auto_reset_at is not None and now >= self._current.auto_reset_at
            )
            if not (atr_cleared or timer_elapsed):
                return
        elif self._current.halt_level == EmergencyStateName.STOP_NEW_ORDERS:
            timer_elapsed = (
                self._current.auto_reset_at is not None and now >= self._current.auto_reset_at
            )
            if not timer_elapsed:
                return
        elif self._current.halt_level == EmergencyStateName.HALT_ALL:
            # Disconnect-based HALT_ALL auto-resets when triggers cleared
            # (heartbeats recovered).  No timer needed for disconnects.
            pass
        else:  # pragma: no cover - EMERGENCY_STOP filtered above
            return

        async with self._lock:
            log.warning(
                "emergency_state_auto_reset",
                previous_state=self._current.halt_level.value,
                previous_triggers=[t.value for t in self._current.triggered_by],
            )
            self._current = EmergencyState()
            await self._publish(self._current)

    async def _transition(
        self,
        new_state: EmergencyStateName,
        triggers: tuple[EmergencyTrigger, ...],
        details: dict[str, str],
        now: datetime | None = None,
    ) -> None:
        now = now or self._clock()
        async with self._lock:
            if _STATE_SEVERITY[new_state] <= _STATE_SEVERITY[self._current.halt_level]:
                return
            auto_reset_at = self._compute_auto_reset_at(new_state, triggers, now)
            self._current = EmergencyState(
                halt_level=new_state,
                triggered_by=triggers,
                state_since=now,
                auto_reset_at=auto_reset_at,
                details=dict(details),
            )
            log.error(
                "emergency_state_engaged",
                new_state=new_state.value,
                triggers=[t.value for t in triggers],
                details=details,
                auto_reset_at=auto_reset_at.isoformat() if auto_reset_at else None,
            )
            await self._publish(self._current)

            # Emit close-all event when transitioning into EMERGENCY_STOP (Q4).
            if new_state == EmergencyStateName.EMERGENCY_STOP:
                await self._emit_close_all(
                    triggers[0] if triggers else EmergencyTrigger.MANUAL_HALT,
                    new_state,
                    details,
                    now,
                )

    def _compute_auto_reset_at(
        self,
        new_state: EmergencyStateName,
        triggers: tuple[EmergencyTrigger, ...],
        now: datetime,
    ) -> datetime | None:
        """Compute earliest possible auto-reset time per spec TTLs.

        Returns ``None`` if any active trigger requires manual reset, or the
        state is HALT_ALL with only disconnect triggers (condition-based
        reset only).
        """
        if any(t in _MANUAL_RESET_TRIGGERS for t in triggers):
            return None

        ttls: list[int] = []
        for trig in triggers:
            if trig in (EmergencyTrigger.DAILY_DRAWDOWN_BREACHED,):
                ttls.append(self._config.daily_dd_auto_reset_seconds)
            elif trig == EmergencyTrigger.CONSECUTIVE_LOSS_LIMIT:
                ttls.append(self._config.loss_streak_auto_reset_seconds)
            elif trig == EmergencyTrigger.ATR_SPIKE:
                ttls.append(self._config.pause_auto_reset_seconds)
            # Disconnects: no timer (condition-based reset on reconnect).

        if not ttls:
            return None
        return now + timedelta(seconds=min(ttls))

    async def _emit_close_all(
        self,
        trigger: EmergencyTrigger,
        halt_level: EmergencyStateName,
        details: dict[str, str],
        now: datetime,
    ) -> None:
        if self._close_all_emitter is None:
            return
        state = self._state_getter()
        request = CloseAllRequest(
            requested_at=now,
            trigger=trigger,
            halt_level=halt_level,
            reason=details.get("operator_reason", trigger.value),
            snapshot_equity=getattr(state, "equity", None),
            snapshot_peak_equity=getattr(state, "peak_equity", None),
            details=dict(details),
        )
        result = self._close_all_emitter(request)
        if result is not None:
            await result

    async def _publish(self, state: EmergencyState) -> None:
        result = self._state_writer(state)
        if result is not None:
            await result
