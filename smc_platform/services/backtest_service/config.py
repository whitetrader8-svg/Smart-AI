"""Backtest engine configuration."""

from decimal import Decimal

from pydantic import BaseModel, Field


class BacktestConfig(BaseModel, frozen=True):
    """Immutable configuration for the naive bar-level backtest.

    Args:
        initial_capital: Starting equity.  Not used for sizing (fixed lot mode)
            but tracked for equity curve / drawdown.
        fixed_position_size: Position size per trade (units, not currency).
            Real position sizing comes in Iter 7 (Risk Manager).
        commission_bps: Commission in basis points charged per side (entry +
            exit).  ``4`` = 0.04% per fill.
        fill_at_next_bar_open: If True, signals fill at next bar's open.  If
            False, fill at the signal-bar's close.  Default True (more realistic).
        sl_priority_over_tp: When both SL and TP are touched within the same
            bar, choose SL first (conservative).  If False, choose TP first.
        compute_drawdown_curve: Record equity point per bar.  Disable for
            very long backtests to save memory.
        compute_per_signal_metrics: Per-score-bucket and per-confidence rollups.
        max_bars_in_position: Force-exit if a trade hasn't hit SL/TP within
            this many bars.  Reason = TIME_EXIT.
        stop_on_critical_error: If True, halt the run on any unexpected error.
            If False, capture as ``BacktestErrorRecord`` and continue.
    """

    initial_capital: Decimal = Field(Decimal("10000"), gt=Decimal("0"))
    fixed_position_size: Decimal = Field(Decimal("1.0"), gt=Decimal("0"))
    commission_bps: Decimal = Field(Decimal("4"), ge=Decimal("0"))

    fill_at_next_bar_open: bool = True
    sl_priority_over_tp: bool = True

    compute_drawdown_curve: bool = True
    compute_per_signal_metrics: bool = True

    max_bars_in_position: int = Field(1000, ge=10)
    stop_on_critical_error: bool = True
