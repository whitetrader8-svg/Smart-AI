"""Pure trigger evaluation - no I/O, no state.

:class:`EmergencyTriggers` consumes a snapshot (account state + provider
heartbeats + clock + optional ATR ratio) and produces a
:class:`TriggerEvaluation` listing every trigger that currently fires.
:class:`EmergencyProtection` translates these into state transitions and
side-effects.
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
        atr_ratio: Decimal | None = None,
    ) -> TriggerEvaluation:
        """Return all currently-firing triggers."""
        fired: list[EmergencyTrigger] = []
        details: dict[str, str] = {}

        # Disconnect triggers
        broker_gap = (now - broker_heartbeat_at).total_seconds()
        if broker_gap > self._config.broker_disconnect_threshold_seconds:
            fired.append(EmergencyTrigger.BROKER_DISCONNECTED)
            details["broker_gap_seconds"] = format(broker_gap, ".1f")

        data_gap = (now - data_heartbeat_at).total_seconds()
        if data_gap > self._config.data_disconnect_threshold_seconds:
            fired.append(EmergencyTrigger.DATA_DISCONNECTED)
            details["data_gap_seconds"] = format(data_gap, ".1f")

        # Consecutive losses (Q4 halt at 6+)
        if state.consecutive_losses >= self._config.loss_streak_halt_threshold:
            fired.append(EmergencyTrigger.CONSECUTIVE_LOSS_LIMIT)
            details["consecutive_losses"] = str(state.consecutive_losses)

        # Peak-relative equity DD (Q5: >20% from peak -> EMERGENCY_STOP)
        if state.peak_equity > Decimal("0"):
            dd_pct = state.equity_dd_from_peak_pct
            if dd_pct >= self._config.equity_dd_peak_pct:
                fired.append(EmergencyTrigger.EQUITY_DD_PEAK)
                details["equity_dd_pct"] = format(dd_pct, "f")

        # Balance below safety threshold (Q9 -> EMERGENCY_STOP)
        if state.balance < self._config.balance_safety_threshold:
            fired.append(EmergencyTrigger.BALANCE_THRESHOLD)
            details["balance"] = format(state.balance, "f")
            details["balance_safety_threshold"] = format(self._config.balance_safety_threshold, "f")

        # Period drawdown triggers (Q5: daily/weekly/monthly)
        for period, period_pnl, limit_pct, trigger in (
            (
                "daily",
                state.daily_pnl,
                self._config.daily_drawdown_limit_pct,
                EmergencyTrigger.DAILY_DRAWDOWN_BREACHED,
            ),
            (
                "weekly",
                state.weekly_pnl,
                self._config.weekly_drawdown_limit_pct,
                EmergencyTrigger.WEEKLY_DRAWDOWN_BREACHED,
            ),
            (
                "monthly",
                state.monthly_pnl,
                self._config.monthly_drawdown_limit_pct,
                EmergencyTrigger.MONTHLY_DRAWDOWN_BREACHED,
            ),
        ):
            if period_pnl >= Decimal("0") or state.equity <= Decimal("0"):
                continue
            loss = -period_pnl
            period_start_equity = state.equity - period_pnl
            if period_start_equity <= Decimal("0"):
                continue
            dd_pct = loss / period_start_equity
            if dd_pct >= limit_pct:
                fired.append(trigger)
                details[f"{period}_drawdown_pct"] = format(dd_pct, "f")

        # ATR spike (Q9 -> PAUSE)
        if atr_ratio is not None and atr_ratio >= self._config.atr_spike_threshold:
            fired.append(EmergencyTrigger.ATR_SPIKE)
            details["atr_ratio"] = format(atr_ratio, "f")
            details["atr_spike_threshold"] = format(self._config.atr_spike_threshold, "f")

        return TriggerEvaluation(fired=tuple(fired), details=details)

    @staticmethod
    def watcher_interval(config: RiskConfig) -> int:
        """Recommended background watcher cadence.

        Returns ``min(data, broker) / 2`` (Nyquist) capped by
        ``emergency_watcher_interval_seconds``.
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
