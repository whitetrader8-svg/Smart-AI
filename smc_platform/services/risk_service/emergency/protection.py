"""Emergency state machine.

States (monotone severity):

    NORMAL → DEGRADED → HALT_NEW → HALT_ALL → CLOSE_ALL

* ``DEGRADED`` — one trigger fired but does not yet warrant a full halt.
  Reserved for future use; currently every fired trigger escalates at
  least to ``HALT_NEW``.
* ``HALT_NEW`` — refuse all new entries; existing positions are managed
  normally.  Engaged by consecutive-loss limit and equity-floor breach.
* ``HALT_ALL`` — refuse new entries and refuse to amend/exit current
  positions through the risk layer (delegated to operator).  Engaged by
  disconnect detection.
* ``CLOSE_ALL`` — caller-driven shutdown; the risk layer simply rejects
  everything.  Engaged only by an explicit ``trigger_close_all`` call.

Manual reset (``reset_to_normal``) is required to step *down* — there is
no automatic recovery from a halt state because the cause (eg. broker
outage) might recur silently.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

import structlog

from smc_platform.shared.interfaces.broker import BrokerProvider
from smc_platform.shared.interfaces.market_data import MarketDataProvider

from ..config import RiskConfig
from ..dto import (
    AccountState,
    EmergencyState,
    EmergencyStateName,
    EmergencyTrigger,
    RejectionReason,
)
from .triggers import EmergencyTriggers, TriggerEvaluation

log = structlog.get_logger(__name__)


_TRIGGER_TO_STATE: dict[EmergencyTrigger, EmergencyStateName] = {
    EmergencyTrigger.BROKER_DISCONNECTED: EmergencyStateName.HALT_ALL,
    EmergencyTrigger.DATA_DISCONNECTED: EmergencyStateName.HALT_ALL,
    EmergencyTrigger.CONSECUTIVE_LOSS_LIMIT: EmergencyStateName.HALT_NEW,
    EmergencyTrigger.EQUITY_FLOOR_BREACHED: EmergencyStateName.HALT_NEW,
    EmergencyTrigger.DAILY_DRAWDOWN_BREACHED: EmergencyStateName.HALT_NEW,
    EmergencyTrigger.FLASH_CRASH: EmergencyStateName.HALT_ALL,
    EmergencyTrigger.MANUAL_HALT: EmergencyStateName.HALT_ALL,
}


_STATE_SEVERITY: dict[EmergencyStateName, int] = {
    EmergencyStateName.NORMAL: 0,
    EmergencyStateName.DEGRADED: 1,
    EmergencyStateName.HALT_NEW: 2,
    EmergencyStateName.HALT_ALL: 3,
    EmergencyStateName.CLOSE_ALL: 4,
}


_STATE_TO_REJECTION: dict[EmergencyStateName, RejectionReason] = {
    EmergencyStateName.HALT_NEW: RejectionReason.EMERGENCY_HALT_NEW,
    EmergencyStateName.HALT_ALL: RejectionReason.EMERGENCY_HALT_ALL,
    EmergencyStateName.CLOSE_ALL: RejectionReason.EMERGENCY_CLOSE_ALL,
}


class EmergencyProtection:
    """Emergency state machine with a background watcher.

    The watcher (``start()`` / ``stop()``) polls disconnects independently
    of signal flow so a long quiet period cannot mask a broker outage
    (Q-E1 hybrid heartbeat model).

    Args:
        config: Risk configuration.
        triggers: Pure trigger evaluator.
        broker: Broker provider (heartbeat source).
        market_data: Market-data provider (heartbeat source).
        state_getter: Callable returning the current :class:`AccountState`
            snapshot.  Decoupled from :class:`RiskStateTracker` to avoid
            circular construction.
        state_writer: Async callable that persists a new
            :class:`EmergencyState` into the state tracker.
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
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._config = config
        self._triggers = triggers
        self._broker = broker
        self._market_data = market_data
        self._state_getter = state_getter
        self._state_writer = state_writer
        self._clock = clock
        self._current: EmergencyState = EmergencyState()
        self._lock = asyncio.Lock()
        self._watcher_task: asyncio.Task[None] | None = None
        self._shutdown_event: asyncio.Event = asyncio.Event()

    # ── State accessors ───────────────────────────────────────────────────────

    @property
    def current_state(self) -> EmergencyState:
        return self._current

    def rejection_reason(self) -> RejectionReason | None:
        """Map the current state to a :class:`RejectionReason`.

        Returns ``None`` for NORMAL / DEGRADED — both allow new entries.
        """
        return _STATE_TO_REJECTION.get(self._current.name)

    def allows_new_entries(self) -> bool:
        """True iff the current state permits new entries.

        Equivalent to ``rejection_reason() is None``; provided as a
        readable helper for the orchestrator.
        """
        return self.rejection_reason() is None

    # ── Manual control ────────────────────────────────────────────────────────

    async def reset_to_normal(self) -> None:
        """Step down to ``NORMAL``; emits an audit log."""
        async with self._lock:
            log.warning(
                "emergency_state_reset_to_normal",
                previous_state=self._current.name.value,
                previous_trigger=(self._current.trigger.value if self._current.trigger else None),
            )
            self._current = EmergencyState()
            await self._publish(self._current)

    async def trigger_manual_halt(self, reason: str) -> None:
        """Force ``HALT_ALL`` due to operator command."""
        await self._transition(
            EmergencyStateName.HALT_ALL,
            EmergencyTrigger.MANUAL_HALT,
            {"operator_reason": reason},
        )

    async def trigger_close_all(self, reason: str) -> None:
        """Force ``CLOSE_ALL`` due to shutdown."""
        await self._transition(
            EmergencyStateName.CLOSE_ALL,
            EmergencyTrigger.MANUAL_HALT,
            {"operator_reason": reason, "intent": "close_all"},
        )

    # ── Synchronous + background evaluation ───────────────────────────────────

    async def evaluate_now(self) -> EmergencyState:
        """Synchronously evaluate triggers and apply state transition.

        Invoked at the start of :meth:`RiskManager.evaluate` so the
        decision sees an up-to-date emergency state even if the background
        watcher is paused.
        """
        evaluation = await self._evaluate_triggers()
        await self._apply_evaluation(evaluation)
        return self._current

    async def start(self) -> None:
        """Start the background watcher task."""
        if self._watcher_task is not None and not self._watcher_task.done():
            return
        self._shutdown_event.clear()
        interval = EmergencyTriggers.watcher_interval(self._config)
        self._watcher_task = asyncio.create_task(
            self._watcher_loop(interval), name="emergency_watcher"
        )

    async def stop(self) -> None:
        """Signal the watcher and wait for it to exit."""
        self._shutdown_event.set()
        if self._watcher_task is None:
            return
        try:
            await asyncio.wait_for(self._watcher_task, timeout=5.0)
        except TimeoutError:  # pragma: no cover — defensive
            import contextlib

            self._watcher_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._watcher_task
        self._watcher_task = None

    # ── Internals ────────────────────────────────────────────────────────────

    async def _watcher_loop(self, interval: int) -> None:
        log.info("emergency_watcher_started", interval_seconds=interval)
        try:
            while not self._shutdown_event.is_set():
                try:
                    await self.evaluate_now()
                except Exception:  # pragma: no cover — defensive
                    log.exception("emergency_watcher_iteration_failed")
                try:
                    await asyncio.wait_for(self._shutdown_event.wait(), timeout=interval)
                except TimeoutError:
                    continue
        finally:
            log.info("emergency_watcher_stopped")

    async def _evaluate_triggers(self) -> TriggerEvaluation:
        now = self._clock()
        broker_hb = await self._broker.last_heartbeat_at()
        data_hb = await self._market_data.last_heartbeat_at()
        state = self._state_getter()
        return self._triggers.evaluate(
            now=now,
            state=state,
            broker_heartbeat_at=broker_hb,
            data_heartbeat_at=data_hb,
        )

    async def _apply_evaluation(self, evaluation: TriggerEvaluation) -> None:
        if not evaluation.any:
            # Do not auto-recover from a halt — manual reset is required.
            return

        # Choose the highest-severity state implied by the fired triggers.
        target_state = EmergencyStateName.NORMAL
        chosen_trigger: EmergencyTrigger | None = None
        for trig in evaluation.fired:
            implied = _TRIGGER_TO_STATE.get(trig, EmergencyStateName.HALT_NEW)
            if _STATE_SEVERITY[implied] > _STATE_SEVERITY[target_state]:
                target_state = implied
                chosen_trigger = trig
            elif (
                _STATE_SEVERITY[implied] == _STATE_SEVERITY[target_state] and chosen_trigger is None
            ):
                chosen_trigger = trig

        if chosen_trigger is None:
            return

        if _STATE_SEVERITY[target_state] <= _STATE_SEVERITY[self._current.name]:
            # Already at equal or higher severity — keep existing engagement.
            return

        await self._transition(target_state, chosen_trigger, evaluation.details)

    async def _transition(
        self,
        new_state: EmergencyStateName,
        trigger: EmergencyTrigger,
        details: dict[str, str],
    ) -> None:
        async with self._lock:
            if _STATE_SEVERITY[new_state] <= _STATE_SEVERITY[self._current.name]:
                # Concurrent caller already raised severity → no-op.
                return
            self._current = EmergencyState(
                name=new_state,
                trigger=trigger,
                engaged_at=self._clock(),
                details=dict(details),
            )
            log.error(
                "emergency_state_engaged",
                new_state=new_state.value,
                trigger=trigger.value,
                details=details,
            )
            await self._publish(self._current)

    async def _publish(self, state: EmergencyState) -> None:
        result = self._state_writer(state)
        if result is not None:
            await result
