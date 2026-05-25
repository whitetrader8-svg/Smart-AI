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
from .dto import RejectionReason, SizingResult


class PositionSizer:
    """Stateless fixed-fractional sizer with confidence multipliers.

    Args:
        config: Risk configuration.
    """

    def __init__(self, config: RiskConfig) -> None:
        self._config = config

    def size(
        self,
        signal: TradingSignal,
        equity: Decimal,
        balance: Decimal,
        symbol_info: SymbolInfo,
    ) -> SizingResult:
        """Compute a sized order quantity for *signal*.

        Args:
            signal: Trading signal to size.
            equity: Account equity at decision time.
            balance: Free balance at decision time (notional must fit).
            symbol_info: Broker trading rules.

        Returns:
            :class:`SizingResult` — when ``approved`` is False, ``reason``
            carries a stable rejection code; otherwise ``quantity``,
            ``risk_amount``, ``notional`` and ``leverage`` are populated.
        """
        if equity <= Decimal("0"):
            return SizingResult(
                approved=False,
                reason=RejectionReason.INSUFFICIENT_BALANCE,
                breakdown={"equity": equity},
            )

        confidence = self._config.derive_confidence(signal.final_score)
        multiplier = self._config.confidence_multipliers[confidence]
        if multiplier <= Decimal("0"):
            return SizingResult(
                approved=False,
                reason=RejectionReason.MAX_RISK_PER_TRADE_EXCEEDED,
                confidence=confidence,
                breakdown={"multiplier": multiplier},
            )

        risk_pct = self._config.base_risk_per_trade_pct * multiplier
        if risk_pct > self._config.max_position_risk_pct:
            return SizingResult(
                approved=False,
                reason=RejectionReason.MAX_RISK_PER_TRADE_EXCEEDED,
                confidence=confidence,
                breakdown={
                    "risk_pct": risk_pct,
                    "max_risk_pct": self._config.max_position_risk_pct,
                },
            )

        risk_budget = equity * risk_pct  # money at risk if SL hits
        risk_per_unit = abs(signal.entry - signal.stop_loss)
        if risk_per_unit <= Decimal("0"):
            return SizingResult(
                approved=False,
                reason=RejectionReason.INVALID_SIGNAL,
                confidence=confidence,
                breakdown={
                    "entry": signal.entry,
                    "stop_loss": signal.stop_loss,
                },
            )

        raw_quantity = risk_budget / risk_per_unit

        # Round DOWN to lot_step — never enlarge risk.
        rounded_quantity = self._round_down_to_step(raw_quantity, symbol_info.lot_step)

        breakdown: dict[str, Decimal] = {
            "risk_pct": risk_pct,
            "risk_budget": risk_budget,
            "risk_per_unit": risk_per_unit,
            "raw_quantity": raw_quantity,
            "rounded_quantity": rounded_quantity,
            "multiplier": multiplier,
        }

        if rounded_quantity < symbol_info.min_lot:
            return SizingResult(
                approved=False,
                reason=RejectionReason.SIZING_BELOW_MIN_LOT,
                confidence=confidence,
                breakdown=breakdown | {"min_lot": symbol_info.min_lot},
            )

        notional = rounded_quantity * signal.entry
        breakdown["notional"] = notional

        if notional < symbol_info.min_notional:
            return SizingResult(
                approved=False,
                reason=RejectionReason.SIZING_BELOW_MIN_NOTIONAL,
                confidence=confidence,
                breakdown=breakdown | {"min_notional": symbol_info.min_notional},
            )

        # Leverage clamp uses the platform-level config; broker-level
        # ``max_leverage`` is *also* respected (take the stricter of the two).
        leverage = notional / equity
        effective_leverage_cap = min(self._config.max_leverage_clamp, symbol_info.max_leverage)
        breakdown["leverage"] = leverage
        breakdown["effective_leverage_cap"] = effective_leverage_cap

        if leverage > effective_leverage_cap:
            # Try to clamp down to the leverage cap rather than rejecting
            # outright — gives the trader a smaller-but-valid position
            # rather than nothing.  If even ``min_lot * entry`` exceeds the
            # cap, reject.
            max_notional_by_leverage = equity * effective_leverage_cap
            clamped_qty_raw = max_notional_by_leverage / signal.entry
            clamped_qty = self._round_down_to_step(clamped_qty_raw, symbol_info.lot_step)
            if clamped_qty < symbol_info.min_lot:
                return SizingResult(
                    approved=False,
                    reason=RejectionReason.MAX_LEVERAGE_EXCEEDED,
                    confidence=confidence,
                    breakdown=breakdown | {"clamped_quantity": clamped_qty},
                )
            rounded_quantity = clamped_qty
            notional = rounded_quantity * signal.entry
            leverage = notional / equity
            breakdown["rounded_quantity"] = rounded_quantity
            breakdown["notional"] = notional
            breakdown["leverage"] = leverage
            breakdown["leverage_clamped"] = Decimal("1")

        # Final balance check — quote-currency margin must fit
        required_margin = notional * symbol_info.margin_rate
        breakdown["required_margin"] = required_margin
        if required_margin > balance:
            return SizingResult(
                approved=False,
                reason=RejectionReason.INSUFFICIENT_BALANCE,
                confidence=confidence,
                breakdown=breakdown | {"balance": balance},
            )

        final_risk = rounded_quantity * risk_per_unit
        breakdown["final_risk"] = final_risk

        return SizingResult(
            approved=True,
            quantity=rounded_quantity,
            risk_amount=final_risk,
            notional=notional,
            leverage=leverage,
            confidence=confidence,
            breakdown=breakdown,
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
