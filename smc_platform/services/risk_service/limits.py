"""Portfolio-level limit checks applied after sizing.

:class:`RiskLimits` operates exclusively on the immutable
:class:`AccountState` snapshot plus a :class:`SizingResult`.  It performs
*no* I/O and holds *no* state — every decision is a pure function of the
inputs, which makes it trivially testable and concurrency-safe.

Order of checks (first failure wins, mirrors :class:`RejectionReason`):

1. Hard structural — short-not-allowed (already filtered upstream when
   spot, but kept defensively).
2. RR threshold — signal must satisfy ``rr >= min_rr_required``.
3. Concurrent positions — open + pending PENDING.
4. Per-symbol concentration — notional / equity.
5. Drawdown limits — daily / weekly / monthly.
"""

from __future__ import annotations

from decimal import Decimal

from smc_platform.services.signal_service.signal_engine.dto import TradingSignal
from smc_platform.shared.domain.enums import SignalDirection

from .config import RiskConfig
from .dto import AccountState, LimitsResult, RejectionReason, SizingResult


class RiskLimits:
    """Stateless limit-check pipeline."""

    def __init__(self, config: RiskConfig) -> None:
        self._config = config

    def check(
        self,
        signal: TradingSignal,
        sized: SizingResult,
        state: AccountState,
        *,
        is_short_allowed: bool,
    ) -> LimitsResult:
        """Run all limit checks on *signal* / *sized* / *state*.

        Args:
            signal: Original signal.
            sized: Output of :class:`PositionSizer`.  Must be APPROVED by
                the sizer; callers should short-circuit on a failed sizer.
            state: Immutable account snapshot.
            is_short_allowed: Broker-reported short permission for the
                symbol.

        Returns:
            :class:`LimitsResult` — ``approved`` is True iff every check
            passes.
        """
        # ── Structural ───────────────────────────────────────────────────────
        if signal.direction == "SHORT" and not is_short_allowed:
            return LimitsResult(
                approved=False,
                reason=RejectionReason.SHORT_NOT_ALLOWED,
                details={"symbol": signal.symbol},
            )

        if signal.rr < self._config.min_rr_required:
            return LimitsResult(
                approved=False,
                reason=RejectionReason.RR_BELOW_MIN,
                details={
                    "rr": str(signal.rr),
                    "min_rr": str(self._config.min_rr_required),
                },
            )

        # ── Concurrent positions ─────────────────────────────────────────────
        current_effective = len(state.open_positions) + len(state.pending_reservations)
        if current_effective >= self._config.max_concurrent_positions:
            return LimitsResult(
                approved=False,
                reason=RejectionReason.MAX_CONCURRENT_POSITIONS,
                details={
                    "current_effective": str(current_effective),
                    "max_concurrent": str(self._config.max_concurrent_positions),
                },
            )

        # ── Per-symbol concentration ─────────────────────────────────────────
        # Aggregate (open + pending) notional for the symbol, then add the
        # candidate's notional.  Compare against equity * max_pct.
        if state.equity <= Decimal("0"):
            return LimitsResult(
                approved=False,
                reason=RejectionReason.INSUFFICIENT_BALANCE,
                details={"equity": str(state.equity)},
            )

        existing_notional = self._symbol_notional(signal.symbol, state)
        candidate_notional = sized.notional
        symbol_pct = (existing_notional + candidate_notional) / state.equity
        max_symbol_pct = self._config.max_position_per_symbol_pct
        if symbol_pct > max_symbol_pct:
            return LimitsResult(
                approved=False,
                reason=RejectionReason.MAX_SYMBOL_CONCENTRATION,
                details={
                    "symbol": signal.symbol,
                    "symbol_pct": format(symbol_pct, "f"),
                    "max_symbol_pct": str(max_symbol_pct),
                },
            )

        # ── Drawdown limits (daily / weekly / monthly) ──────────────────────
        # ``period_pnl`` is realised P&L since the period boundary.  A *loss*
        # is negative; we want to reject if losses exceed the limit.  HWM
        # at the boundary is approximated by current equity - period_pnl.
        for period, period_pnl, limit_pct, reason in (
            (
                "daily",
                state.daily_pnl,
                self._config.daily_drawdown_limit_pct,
                RejectionReason.DAILY_DRAWDOWN_BREACHED,
            ),
            (
                "weekly",
                state.weekly_pnl,
                self._config.weekly_drawdown_limit_pct,
                RejectionReason.WEEKLY_DRAWDOWN_BREACHED,
            ),
            (
                "monthly",
                state.monthly_pnl,
                self._config.monthly_drawdown_limit_pct,
                RejectionReason.MONTHLY_DRAWDOWN_BREACHED,
            ),
        ):
            if period_pnl >= Decimal("0"):
                continue  # net positive over the period — no drawdown
            loss = -period_pnl
            period_start_equity = state.equity - period_pnl  # equity before losses
            if period_start_equity <= Decimal("0"):
                continue
            dd_pct = loss / period_start_equity
            if dd_pct >= limit_pct:
                return LimitsResult(
                    approved=False,
                    reason=reason,
                    details={
                        "period": period,
                        "drawdown_pct": format(dd_pct, "f"),
                        "limit_pct": str(limit_pct),
                    },
                )

        return LimitsResult(approved=True)

    @staticmethod
    def _symbol_notional(symbol: str, state: AccountState) -> Decimal:
        """Aggregate (open + pending) notional for *symbol*."""
        notional = Decimal("0")
        for p in state.open_positions:
            if p.symbol == symbol:
                notional += p.quantity * p.entry_price
        for r in state.pending_reservations:
            if r.symbol == symbol:
                notional += r.quantity * r.entry_price
        return notional

    @staticmethod
    def _direction(signal: TradingSignal) -> SignalDirection:
        return SignalDirection.LONG if signal.direction == "LONG" else SignalDirection.SHORT
