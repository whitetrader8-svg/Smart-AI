"""Liquidity sweep detection.

Mathematical definitions
------------------------
BullishSweep(i) ⟺ Low[i]  < Min(Low[i-N..i-1])  ∧  Close[i] > Min(Low[i-N..i-1])
BearishSweep(i) ⟺ High[i] > Max(High[i-N..i-1]) ∧  Close[i] < Max(High[i-N..i-1])

Both conditions are verifiable when candle i closes (zero lookahead).
"""

from decimal import Decimal

from smc_platform.shared.domain.candle import Candle


def detect_bullish_sweep(
    window: list[Candle],
    lookback: int,
    current_index: int,
) -> tuple[bool, Decimal]:
    """Detect a bullish liquidity sweep at *current_index*.

    Args:
        window: Ordered candle list (oldest first).
        lookback: Number of preceding bars to compute the rolling minimum (N).
        current_index: Index of the candle being tested.

    Returns:
        ``(detected, swept_level)`` — ``swept_level`` is meaningful only when
        ``detected`` is ``True``.
    """
    if current_index < lookback:
        return False, Decimal("0")

    candle = window[current_index]
    prior = window[current_index - lookback : current_index]
    level = min(c.low for c in prior)

    if candle.low < level and candle.close > level:
        return True, level
    return False, level


def detect_bearish_sweep(
    window: list[Candle],
    lookback: int,
    current_index: int,
) -> tuple[bool, Decimal]:
    """Detect a bearish liquidity sweep at *current_index*.

    Args:
        window: Ordered candle list (oldest first).
        lookback: Number of preceding bars to compute the rolling maximum (N).
        current_index: Index of the candle being tested.

    Returns:
        ``(detected, swept_level)`` — ``swept_level`` is meaningful only when
        ``detected`` is ``True``.
    """
    if current_index < lookback:
        return False, Decimal("0")

    candle = window[current_index]
    prior = window[current_index - lookback : current_index]
    level = max(c.high for c in prior)

    if candle.high > level and candle.close < level:
        return True, level
    return False, level
