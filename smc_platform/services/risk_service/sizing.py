"""Fixed-fractional position sizing with confidence multipliers.

The sizer is the single component that converts a signal + account state +
symbol info into an order quantity.  It enforces:

* **risk budget**  — risk_amount = equity x base x confidence_multiplier;
* **per-trade cap** — final risk ≤ ``max_position_risk_pct``;
* **leverage cap** — notional ≤ ``equity x max_leverage_clamp``;
* **min lot / min notional** — respects broker constraints;
* **lot-step rounding** — quantity is always a multiple of ``lot_step``.

Decimal arithmetic with ``ROUND_DOWN`` for quantity rounding ensures we
never accidentally enlarge a position above the requested risk budget.
"""

from __future__ import annotations

from decimal import ROUND_DOWN, Decimal

from smc_platform.services.signal_service.signal_engine.dto import TradingSignal
from smc_platform.shared.domain.enums import Confidence, SignalDirection
from smc_platform.shared.interfaces.dto import SymbolInfo

from .config import RiskConfig
from .dto import CalculationBreakdown, RejectReason, SizingResult
from .multipliers import RiskMultiplierCalculator


class PositionSizer:
    """Stateless fixed-fractional sizer with confidence + loss-streak multipliers.

    Args:
        config: Risk configuration.
        multiplier_calc: Optional injected multiplier calculator (for tests).
            Defaults to one built from ``config``.
    """

    def __init__(
        self,
        config: RiskConfig,
        multiplier_calc: RiskMultiplierCalculator | None = None,
    ) -> None:
        self._config = config
        self._mults = multiplier_calc or RiskMultiplierCalculator(config)

    def size(
        self,
        signal: TradingSignal,
        equity: Decimal,
        balance: Decimal,
        symbol_info: SymbolInfo,
        consecutive_losses: int = 0,
    ) -> SizingResult:
        """Compute a sized order quantity for *signal*.

        Args:
            signal: Trading signal to size.
            equity: Account equity at decision time.
            balance: Free balance at decision time (notional must fit).
            symbol_info: Broker trading rules.
            consecutive_losses: Current loss streak (Q4 multiplier input).

        Returns:
            :class:`SizingResult` — when ``approved`` is False, ``reason``
            carries a stable rejection code; otherwise ``quantity``,
            ``risk_amount``, ``notional`` and ``leverage`` are populated.

            ``calculation_breakdown`` is always populated, even on reject,
            so analysts can inspect "why didn't this size to anything".
        """
        confidence = self._config.derive_confidence(signal.final_score)
        composite, applied, mult_breakdown = self._mults.calculate(
            confidence=confidence, consecutive_losses=consecutive_losses
        )
        confidence_mult = mult_breakdown["confidence"]
        streak_mult = mult_breakdown["streak"]

        # Pre-checks that don't depend on equity
        risk_per_unit = abs(signal.entry - signal.stop_loss)
        if risk_per_unit <= Decimal("0"):
            return SizingResult(
                approved=False,
                reason=RejectReason.INVALID_SL_DISTANCE,
                confidence=confidence,
                applied_multipliers=applied,
                multipliers_breakdown=mult_breakdown,
                calculation_breakdown=self._empty_breakdown(
                    confidence_mult, streak_mult, symbol_info
                ),
            )

        if equity <= Decimal("0"):
            return SizingResult(
                approved=False,
                reason=RejectReason.INSUFFICIENT_BALANCE,
                confidence=confidence,
                applied_multipliers=applied,
                multipliers_breakdown=mult_breakdown,
                calculation_breakdown=self._empty_breakdown(
                    confidence_mult, streak_mult, symbol_info
                ),
            )

        # Loss-streak halt: composite = 0 → no risk budget.
        if composite <= Decimal("0"):
            return SizingResult(
                approved=False,
                reason=RejectReason.EXCESSIVE_LOSS_STREAK,
                confidence=confidence,
                applied_multipliers=applied,
                multipliers_breakdown=mult_breakdown,
                calculation_breakdown=self._empty_breakdown(
                    confidence_mult, streak_mult, symbol_info
                ),
            )

        # Effective risk pct = base x composite, capped by max_position_risk_pct.
        # This is the hard cap from Q3.  Confidence HIGH x base may exceed
        # max_position_risk_pct in some configs — clamp it down, not reject.
        base_pct = self._config.base_risk_per_trade_pct
        uncapped_risk_pct = base_pct * composite
        effective_risk_pct = min(uncapped_risk_pct, self._config.max_position_risk_pct)
        effective_risk_amount = equity * effective_risk_pct

        raw_quantity = effective_risk_amount / risk_per_unit
        rounded_quantity = self._round_down_to_step(raw_quantity, symbol_info.lot_step)
        notional = rounded_quantity * signal.entry
        leverage = notional / equity if equity > Decimal("0") else Decimal("0")
        required_margin = notional * symbol_info.margin_rate

        breakdown = CalculationBreakdown(
            base_risk_pct=base_pct,
            confidence_multiplier=confidence_mult,
            loss_streak_multiplier=streak_mult,
            effective_risk_pct=effective_risk_pct,
            effective_risk_amount=effective_risk_amount,
            sl_distance=risk_per_unit,
            raw_position_size=raw_quantity,
            rounded_position_size=rounded_quantity,
            min_lot_from_broker=symbol_info.min_lot,
            notional=notional,
            leverage=leverage,
            required_margin=required_margin,
        )

        # Below-min-size guard (Q8 — REJECT, no rounding up).
        if rounded_quantity < symbol_info.min_lot:
            return SizingResult(
                approved=False,
                reason=RejectReason.BELOW_MIN_SIZE,
                confidence=confidence,
                applied_multipliers=applied,
                multipliers_breakdown=mult_breakdown,
                calculation_breakdown=breakdown,
            )

        if notional < symbol_info.min_notional:
            return SizingResult(
                approved=False,
                reason=RejectReason.BELOW_MIN_SIZE,
                confidence=confidence,
                applied_multipliers=applied,
                multipliers_breakdown=mult_breakdown,
                calculation_breakdown=breakdown,
            )

        # Per-trade leverage cap — stricter of config and broker.
        effective_leverage_cap = min(self._config.max_leverage_clamp, symbol_info.max_leverage)
        if leverage > effective_leverage_cap:
            # Try to clamp size down to the leverage cap.  If even
            # ``min_lot * entry`` exceeds the cap, reject.
            max_notional_by_leverage = equity * effective_leverage_cap
            clamped_qty_raw = max_notional_by_leverage / signal.entry
            clamped_qty = self._round_down_to_step(clamped_qty_raw, symbol_info.lot_step)
            if clamped_qty < symbol_info.min_lot:
                return SizingResult(
                    approved=False,
                    reason=RejectReason.MAX_LEVERAGE_EXCEEDED,
                    confidence=confidence,
                    applied_multipliers=applied,
                    multipliers_breakdown=mult_breakdown,
                    calculation_breakdown=breakdown,
                )
            rounded_quantity = clamped_qty
            notional = rounded_quantity * signal.entry
            leverage = notional / equity
            required_margin = notional * symbol_info.margin_rate
            breakdown = breakdown.model_copy(
                update={
                    "rounded_position_size": rounded_quantity,
                    "notional": notional,
                    "leverage": leverage,
                    "required_margin": required_margin,
                }
            )
            applied.append(f"leverage_clamp:{_fmt(effective_leverage_cap)}")

        # Final balance check — quote-currency margin must fit.
        if required_margin > balance:
            return SizingResult(
                approved=False,
                reason=RejectReason.INSUFFICIENT_BALANCE,
                confidence=confidence,
                applied_multipliers=applied,
                multipliers_breakdown=mult_breakdown,
                calculation_breakdown=breakdown,
            )

        final_risk = rounded_quantity * risk_per_unit
        return SizingResult(
            approved=True,
            quantity=rounded_quantity,
            risk_amount=final_risk,
            notional=notional,
            leverage=leverage,
            confidence=confidence,
            applied_multipliers=applied,
            multipliers_breakdown=mult_breakdown,
            calculation_breakdown=breakdown,
        )

    def _empty_breakdown(
        self,
        confidence_mult: Decimal,
        streak_mult: Decimal,
        symbol_info: SymbolInfo,
    ) -> CalculationBreakdown:
        """Breakdown with zero sizing fields — used when reject-before-sizing."""
        return CalculationBreakdown(
            base_risk_pct=self._config.base_risk_per_trade_pct,
            confidence_multiplier=confidence_mult,
            loss_streak_multiplier=streak_mult,
            effective_risk_pct=Decimal("0"),
            effective_risk_amount=Decimal("0"),
            sl_distance=Decimal("0"),
            raw_position_size=Decimal("0"),
            rounded_position_size=Decimal("0"),
            min_lot_from_broker=symbol_info.min_lot,
            notional=Decimal("0"),
            leverage=Decimal("0"),
            required_margin=Decimal("0"),
        )

    @staticmethod
    def _round_down_to_step(value: Decimal, step: Decimal) -> Decimal:
        """Floor *value* to the nearest multiple of *step*.

        Uses Decimal quantize semantics — purely deterministic, no float.
        """
        if step <= Decimal("0"):
            return value
        steps = (value / step).to_integral_value(rounding=ROUND_DOWN)
        return steps * step

    @staticmethod
    def direction_for(signal: TradingSignal) -> SignalDirection:
        """Map the signal_engine literal direction onto the domain enum."""
        return SignalDirection.LONG if signal.direction == "LONG" else SignalDirection.SHORT

    @staticmethod
    def _confidence_floor(_unused: TradingSignal) -> Confidence:  # pragma: no cover
        """Placeholder used if a future signal carries explicit confidence."""
        return Confidence.LOW


def _fmt(value: Decimal) -> str:
    """Format a Decimal for audit strings (no trailing zeros)."""
    return format(value.normalize(), "f")
