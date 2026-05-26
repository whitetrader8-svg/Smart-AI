"""Layered risk multiplier calculator (Q4 loss-streak + Q6 confidence).

Computes the composite multiplier applied to ``base_risk_per_trade_pct``.
Pure function of (confidence, consecutive_losses).  No state, no I/O.

Math
----
``composite = confidence_mult x loss_streak_mult``

* ``confidence_mult`` from ``RiskConfig.confidence_multipliers``
  (default LOW=0.5, MEDIUM=1.0, HIGH=1.5).
* ``loss_streak_mult`` from ``RiskConfig.loss_streak_multipliers`` ladder:
  - streak 0 or 1 → 1.0 (no penalty)
  - streak in ladder keys → ladder value
  - streak above ladder, below halt threshold → smallest ladder value
  - streak ≥ ``loss_streak_halt_threshold`` → 0.0 (halt sentinel)

Confidence HIGH does NOT override loss-streak penalty.  E.g. consecutive=3
+ HIGH = 1.5 x 0.5 = 0.75 (not 1.5).  consecutive=6 + HIGH = 1.5 x 0.0 = 0.0.

The caller (PositionSizer) is responsible for the additional hard cap:
``effective_risk_pct = min(base_risk_pct x composite, max_position_risk_pct)``.
"""

from __future__ import annotations

from decimal import Decimal

from smc_platform.shared.domain.enums import Confidence

from .config import RiskConfig


class RiskMultiplierCalculator:
    """Stateless calculator combining confidence and loss-streak multipliers.

    Args:
        config: Risk configuration.
    """

    def __init__(self, config: RiskConfig) -> None:
        self._config = config

    def calculate(
        self,
        confidence: Confidence,
        consecutive_losses: int,
    ) -> tuple[Decimal, list[str], dict[str, Decimal]]:
        """Compute composite multiplier.

        Args:
            confidence: Resolved confidence bucket.
            consecutive_losses: Current streak of consecutive losing trades.

        Returns:
            Tuple of:

            * ``composite``: Decimal multiplier (≥ 0; 0.0 means halt).
            * ``applied_multipliers``: Audit list, e.g.
              ``["confidence:HIGH=1.5", "streak:3=0.5"]``.
            * ``breakdown``: Programmatic dict, e.g.
              ``{"confidence": 1.5, "streak": 0.5}``.

        Invariants:
            * ``composite >= 0`` always.
            * ``streak >= loss_streak_halt_threshold`` → composite = 0.
            * ``confidence`` only amplifies if positive multiplier (LOW=0.5
              never amplifies; HIGH=1.5 amplifies but composite capped by
              ``PositionSizer`` against ``max_position_risk_pct``).
        """
        confidence_mult = self._config.confidence_multipliers[confidence]
        streak_mult = self._streak_multiplier(consecutive_losses)
        composite = confidence_mult * streak_mult

        applied = [
            f"confidence:{confidence.value}={_fmt(confidence_mult)}",
            f"streak:{consecutive_losses}={_fmt(streak_mult)}",
        ]
        breakdown = {
            "confidence": confidence_mult,
            "streak": streak_mult,
            "composite": composite,
        }
        return composite, applied, breakdown

    def _streak_multiplier(self, consecutive_losses: int) -> Decimal:
        """Resolve the ladder value for *consecutive_losses*.

        - ``< 2``: no penalty (1.0).
        - ``>= halt_threshold``: halt sentinel (0.0).
        - In between: ladder lookup; if streak exceeds ladder keys, use the
          smallest ladder value (most restrictive).
        """
        if consecutive_losses < 0:
            # Defensive: negative streak is meaningless; treat as zero.
            return Decimal("1")
        if consecutive_losses >= self._config.loss_streak_halt_threshold:
            return Decimal("0")
        if consecutive_losses < 2:
            return Decimal("1")
        ladder = self._config.loss_streak_multipliers
        if not ladder:  # pragma: no cover — model_validator forbids empty ladder
            return Decimal("1")
        if consecutive_losses in ladder:
            return ladder[consecutive_losses]
        # Above last ladder key but below halt: use the smallest configured value.
        max_key = max(ladder.keys())
        if consecutive_losses > max_key:
            return ladder[max_key]
        # Below smallest key (shouldn't happen because we already handled <2):
        # fall back to no penalty.
        return Decimal("1")  # pragma: no cover — unreachable given keys >= 2


def _fmt(value: Decimal) -> str:
    """Format a Decimal multiplier compactly for audit strings."""
    return format(value.normalize(), "f")
