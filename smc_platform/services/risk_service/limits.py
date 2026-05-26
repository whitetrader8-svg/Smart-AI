"""Portfolio-level limit checks applied after sizing.

:class:`RiskLimits` operates exclusively on the immutable
:class:`AccountState` snapshot plus a :class:`SizingResult`.  It performs
*no* I/O and holds *no* state - every decision is a pure function of the
inputs, which makes it trivially testable and concurrency-safe.

Order of checks per spec (cheaper first, short-circuit on first failure):

1. Structural - short permission, RR threshold.
2. Daily counter - O(1) counter check vs ``max_daily_new_positions``.
3. Concurrent positions - open + pending PENDING.
4. Per-trade leverage - single-trade leverage cap.
5. Per-symbol concentration - aggregate notional vs equity.
6. Portfolio risk - sum(open + PENDING risks) vs ``max_portfolio_risk_pct``.
7. Drawdown limits - daily / weekly / monthly realised drawdowns.
"""

from __future__ import annotations

from decimal import Decimal

from smc_platform.services.signal_service.signal_engine.dto import TradingSignal
from smc_platform.shared.domain.enums import SignalDirection

from .config import RiskConfig
from .dto import AccountState, LimitsResult, RejectReason, SizingResult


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
        """Run all limit checks on *signal* / *sized* / *state*."""
        # 1. Structural
        if signal.direction == "SHORT" and not is_short_allowed:
            return LimitsResult(
                approved=False,
                reason=RejectReason.NOT_SHORTABLE,
                details={"symbol": signal.symbol},
            )

        if signal.rr < self._config.min_rr_required:
            return LimitsResult(
                approved=False,
                reason=RejectReason.RR_BELOW_MIN,
                details={
                    "rr": str(signal.rr),
                    "min_rr": str(self._config.min_rr_required),
                },
            )

        # 2. Daily new-positions counter (O(1) - cheapest first)
        if state.new_positions_today >= self._config.max_daily_new_positions:
            return LimitsResult(
                approved=False,
                reason=RejectReason.MAX_DAILY_NEW_POSITIONS,
                details={
                    "new_positions_today": str(state.new_positions_today),
                    "max_daily_new_positions": str(self._config.max_daily_new_positions),
                },
            )

        # 3. Concurrent positions (open + PENDING)
        current_effective = len(state.open_positions) + len(state.pending_reservations)
        if current_effective >= self._config.max_concurrent_positions:
            return LimitsResult(
                approved=False,
                reason=RejectReason.MAX_CONCURRENT_POSITIONS,
                details={
                    "current_effective": str(current_effective),
                    "max_concurrent": str(self._config.max_concurrent_positions),
                },
            )

        if state.equity <= Decimal("0"):
            return LimitsResult(
                approved=False,
                reason=RejectReason.INSUFFICIENT_BALANCE,
                details={"equity": str(state.equity)},
            )

        # 4. Per-trade leverage (defensive re-check against live snapshot equity).
        candidate_leverage = (
            sized.notional / state.equity if state.equity > Decimal("0") else Decimal("0")
        )
        if candidate_leverage > self._config.max_leverage_clamp:
            return LimitsResult(
                approved=False,
                reason=RejectReason.MAX_LEVERAGE_EXCEEDED,
                details={
                    "candidate_leverage": format(candidate_leverage, "f"),
                    "max_leverage": str(self._config.max_leverage_clamp),
                },
            )

        # 5. Per-symbol concentration
        existing_notional = self._symbol_notional(signal.symbol, state)
        candidate_notional = sized.notional
        symbol_pct = (existing_notional + candidate_notional) / state.equity
        max_symbol_pct = self._config.max_position_per_symbol_pct
        if symbol_pct > max_symbol_pct:
            return LimitsResult(
                approved=False,
                reason=RejectReason.MAX_POSITION_PER_SYMBOL,
                details={
                    "symbol": signal.symbol,
                    "symbol_pct": format(symbol_pct, "f"),
                    "max_symbol_pct": str(max_symbol_pct),
                },
            )

        # 6. Portfolio risk (sum of open + PENDING risks + candidate)
        portfolio_risk_amount = state.portfolio_risk_amount + sized.risk_amount
        portfolio_pct = portfolio_risk_amount / state.equity
        if portfolio_pct > self._config.max_portfolio_risk_pct:
            return LimitsResult(
                approved=False,
                reason=RejectReason.MAX_PORTFOLIO_RISK,
                details={
                    "portfolio_risk_pct": format(portfolio_pct, "f"),
                    "max_portfolio_risk_pct": str(self._config.max_portfolio_risk_pct),
                    "candidate_risk_amount": format(sized.risk_amount, "f"),
                },
            )

        # 7. Drawdown limits (daily / weekly / monthly)
        # ``period_pnl`` is realised P&L since the period boundary.  A *loss*
        # is negative; we reject if losses exceed the limit.  Equity at the
        # period boundary is approximated by ``current_equity - period_pnl``.
        for period, period_pnl, limit_pct, reason in (
            (
                "daily",
                state.daily_pnl,
                self._config.daily_drawdown_limit_pct,
                RejectReason.DAILY_DD_EXCEEDED,
            ),
            (
                "weekly",
                state.weekly_pnl,
                self._config.weekly_drawdown_limit_pct,
                RejectReason.WEEKLY_DD_EXCEEDED,
            ),
            (
                "monthly",
                state.monthly_pnl,
                self._config.monthly_drawdown_limit_pct,
                RejectReason.MONTHLY_DD_EXCEEDED,
            ),
        ):
            if period_pnl >= Decimal("0"):
                continue
            loss = -period_pnl
            period_start_equity = state.equity - period_pnl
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
        """Aggregate (open + PENDING) notional for *symbol*."""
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
