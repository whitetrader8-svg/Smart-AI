"""Naive bar-level fill simulation.

Models entry and exit on closed candles with no slippage and no partial fills.

Entry rules
-----------
- Signal generated on bar N → fill on ``open[N+1]`` if
  ``fill_at_next_bar_open=True`` (default; more realistic), otherwise on
  ``close[N]``.

Exit rules
----------
- For each candle after entry, check whether the candle's range crosses SL or TP.
- LONG: SL hit if ``low <= initial_sl``; TP hit if ``high >= initial_tp``.
- SHORT: SL hit if ``high >= initial_sl``; TP hit if ``low <= initial_tp``.
- If both hit in the same bar: SL wins by default (``sl_priority_over_tp=True``).
- SL fill price = SL level (conservative — assume worst case).
- TP fill price = TP level (limit fill on touch).
- TIME_EXIT: after ``max_bars_in_position``, exit at the bar's close.
- Special case: if the candle's OPEN already breaches SL/TP for a LONG (open
  ≤ SL or open ≥ TP), fill at the open (gap scenario).  Mirrored for SHORT.
"""

from decimal import Decimal

from smc_platform.services.signal_service.signal_engine import TradingSignal
from smc_platform.shared.domain.candle import Candle

from .config import BacktestConfig
from .dto import EntryResult, ExitResult, SimulatedTrade


class NaiveFillModel:
    """Idealised fill model for bar-level backtests."""

    def __init__(self, config: BacktestConfig) -> None:
        self._config = config

    # ── Entry ─────────────────────────────────────────────────────────────────

    def simulate_entry(self, signal: TradingSignal, entry_bar: Candle) -> EntryResult:
        """Decide the entry fill price for *signal* using *entry_bar*."""
        price = entry_bar.open if self._config.fill_at_next_bar_open else entry_bar.close
        return EntryResult(executed=True, entry_price=price)

    # ── Exit ──────────────────────────────────────────────────────────────────

    def check_exit(
        self,
        trade: SimulatedTrade,
        current_bar: Candle,
        bars_held: int,
    ) -> ExitResult | None:
        """Inspect *current_bar* for SL/TP/TIME_EXIT.  Returns ``None`` if open.

        Args:
            trade: Open trade to test.
            current_bar: The candle being processed (must be later than entry).
            bars_held: How many bars (inclusive of this one) the trade has lived.
        """
        sl = trade.initial_sl
        tp = trade.initial_tp

        if trade.direction == "LONG":
            # Gap-open scenarios first
            if current_bar.open <= sl:
                return ExitResult(
                    exit_price=current_bar.open,
                    exit_reason="SL_HIT",
                    triggered_at_bar=current_bar.timestamp,
                )
            if current_bar.open >= tp:
                return ExitResult(
                    exit_price=current_bar.open,
                    exit_reason="TP_HIT",
                    triggered_at_bar=current_bar.timestamp,
                )
            sl_hit = current_bar.low <= sl
            tp_hit = current_bar.high >= tp
            if sl_hit and tp_hit:
                # Same-bar ambiguity — config-driven priority
                if self._config.sl_priority_over_tp:
                    return ExitResult(
                        exit_price=sl,
                        exit_reason="SL_HIT",
                        triggered_at_bar=current_bar.timestamp,
                    )
                return ExitResult(
                    exit_price=tp,
                    exit_reason="TP_HIT",
                    triggered_at_bar=current_bar.timestamp,
                )
            if sl_hit:
                return ExitResult(
                    exit_price=sl,
                    exit_reason="SL_HIT",
                    triggered_at_bar=current_bar.timestamp,
                )
            if tp_hit:
                return ExitResult(
                    exit_price=tp,
                    exit_reason="TP_HIT",
                    triggered_at_bar=current_bar.timestamp,
                )

        else:  # SHORT
            if current_bar.open >= sl:
                return ExitResult(
                    exit_price=current_bar.open,
                    exit_reason="SL_HIT",
                    triggered_at_bar=current_bar.timestamp,
                )
            if current_bar.open <= tp:
                return ExitResult(
                    exit_price=current_bar.open,
                    exit_reason="TP_HIT",
                    triggered_at_bar=current_bar.timestamp,
                )
            sl_hit = current_bar.high >= sl
            tp_hit = current_bar.low <= tp
            if sl_hit and tp_hit:
                if self._config.sl_priority_over_tp:
                    return ExitResult(
                        exit_price=sl,
                        exit_reason="SL_HIT",
                        triggered_at_bar=current_bar.timestamp,
                    )
                return ExitResult(
                    exit_price=tp,
                    exit_reason="TP_HIT",
                    triggered_at_bar=current_bar.timestamp,
                )
            if sl_hit:
                return ExitResult(
                    exit_price=sl,
                    exit_reason="SL_HIT",
                    triggered_at_bar=current_bar.timestamp,
                )
            if tp_hit:
                return ExitResult(
                    exit_price=tp,
                    exit_reason="TP_HIT",
                    triggered_at_bar=current_bar.timestamp,
                )

        # Time-based exit
        if bars_held >= self._config.max_bars_in_position:
            return ExitResult(
                exit_price=current_bar.close,
                exit_reason="TIME_EXIT",
                triggered_at_bar=current_bar.timestamp,
            )

        return None

    # ── Commission helper ────────────────────────────────────────────────────

    def commission_for(self, price: Decimal, size: Decimal) -> Decimal:
        """Commission charged for one fill at ``price`` of ``size`` units."""
        notional = price * size
        bps = self._config.commission_bps
        return notional * bps / Decimal("10000")
