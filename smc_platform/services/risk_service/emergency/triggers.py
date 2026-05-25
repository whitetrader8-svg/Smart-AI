"""Pure trigger evaluation — no I/O, no state.

:class:`EmergencyTriggers` consumes a snapshot (account state + provider
heartbeats + clock) and produces a :class:`TriggerEvaluation` listing every
trigger that currently fires.  :class:`EmergencyProtection` is responsible
for translating these into state transitions and side-effects.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal

from pydantic import BaseModel, Field

from smc_platform.services.risk_service.config import RiskConfig
from smc_platform.services.risk_service.dto import AccountState, EmergencyTrigger


class TriggerEvaluation(BaseModel, frozen=True):
    """Snapshot of which triggers are currently engaged."""

    fired: tuple[EmergencyTrigger, ...] = ()
    details: dict[str, str] = Field(default_factory=dict)

    @property
    def any(self) -> bool:
        return len(self.fired) > 0


class EmergencyTriggers:
    """Pure trigger evaluator.

    Args:
        config: Risk configuration.
    """

    def __init__(self, config: RiskConfig) -> None:
        self._config = config

    def evaluate(
        self,
        *,
        now: datetime,
        state: AccountState,
        broker_heartbeat_at: datetime,
        data_heartbeat_at: datetime,
    ) -> TriggerEvaluation:
        """Return all currently-firing triggers.

        Args:
            now: Reference UTC time.
            state: Immutable account snapshot.
            broker_heartbeat_at: Last successful broker exchange.
            data_heartbeat_at: Last successful market-data exchange.
        """
        fired: list[EmergencyTrigger] = []
        details: dict[str, str] = {}

        broker_gap = (now - broker_heartbeat_at).total_seconds()
        if broker_gap > self._config.broker_disconnect_threshold_seconds:
            fired.append(EmergencyTrigger.BROKER_DISCONNECTED)
            details["broker_gap_seconds"] = format(broker_gap, ".1f")

        data_gap = (now - data_heartbeat_at).total_seconds()
        if data_gap > self._config.data_disconnect_threshold_seconds:
            fired.append(EmergencyTrigger.DATA_DISCONNECTED)
            details["data_gap_seconds"] = format(data_gap, ".1f")

        if state.consecutive_losses >= self._config.consecutive_loss_limit:
            fired.append(EmergencyTrigger.CONSECUTIVE_LOSS_LIMIT)
            details["consecutive_losses"] = str(state.consecutive_losses)

        if state.equity_high_water_mark > Decimal("0"):
            equity_ratio = state.equity / state.equity_high_water_mark
            if equity_ratio < self._config.equity_floor_pct:
                fired.append(EmergencyTrigger.EQUITY_FLOOR_BREACHED)
                details["equity_ratio"] = format(equity_ratio, "f")

        if state.daily_pnl < Decimal("0") and state.equity > Decimal("0"):
            loss = -state.daily_pnl
            period_start_equity = state.equity - state.daily_pnl
            if period_start_equity > Decimal("0"):
                dd_pct = loss / period_start_equity
                if dd_pct >= self._config.daily_drawdown_limit_pct:
                    fired.append(EmergencyTrigger.DAILY_DRAWDOWN_BREACHED)
                    details["daily_drawdown_pct"] = format(dd_pct, "f")

        return TriggerEvaluation(fired=tuple(fired), details=details)

    @staticmethod
    def watcher_interval(config: RiskConfig) -> int:
        """Recommended background watcher cadence.

        Returns ``min(data, broker) / 2`` (Nyquist) but never above the
        configured ``emergency_watcher_interval_seconds`` cap.
        """
        nyquist = (
            min(
                config.data_disconnect_threshold_seconds,
                config.broker_disconnect_threshold_seconds,
            )
            // 2
        )
        nyquist = max(nyquist, 1)
        return min(nyquist, config.emergency_watcher_interval_seconds)


def heartbeat_age(now: datetime, hb: datetime) -> timedelta:
    """Return the age of *hb* relative to *now* (non-negative)."""
    delta = now - hb
    return delta if delta.total_seconds() >= 0 else timedelta(0)
