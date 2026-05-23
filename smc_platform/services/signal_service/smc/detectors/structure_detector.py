"""BOS and CHoCH detection — pure functions over close price and trend context.

Mathematical definitions
------------------------
BullishBOS(i)   ⟺  Close[i] > LSH  ∧  Trend = BULLISH
BearishBOS(i)   ⟺  Close[i] < LSL  ∧  Trend = BEARISH
BullishCHoCH(i) ⟺  Close[i] > LSH  ∧  Trend = BEARISH  (or RANGE bootstrap)
BearishCHoCH(i) ⟺  Close[i] < LSL  ∧  Trend = BULLISH  (or RANGE bootstrap)

All checks use strict inequalities; a touch without close-beyond is not a break.
"""

from decimal import Decimal

from smc_platform.shared.domain.enums import Trend

from .._models import _InternalSwing


def detect_bos_bullish(
    close: Decimal,
    last_swing_high: _InternalSwing | None,
    trend: Trend,
) -> bool:
    """Return ``True`` if the close constitutes a Bullish BOS.

    Args:
        close: Close price of the current candle.
        last_swing_high: Most recent unconsumed swing high, or ``None``.
        trend: Current trend context.

    Returns:
        ``True`` iff close > LSH and trend is BULLISH.
    """
    if last_swing_high is None or trend != Trend.BULLISH:
        return False
    return close > last_swing_high.price


def detect_bos_bearish(
    close: Decimal,
    last_swing_low: _InternalSwing | None,
    trend: Trend,
) -> bool:
    """Return ``True`` if the close constitutes a Bearish BOS.

    Args:
        close: Close price of the current candle.
        last_swing_low: Most recent unconsumed swing low, or ``None``.
        trend: Current trend context.

    Returns:
        ``True`` iff close < LSL and trend is BEARISH.
    """
    if last_swing_low is None or trend != Trend.BEARISH:
        return False
    return close < last_swing_low.price


def detect_choch_bullish(
    close: Decimal,
    last_swing_high: _InternalSwing | None,
    trend: Trend,
) -> bool:
    """Return ``True`` if the close constitutes a Bullish CHoCH.

    A Bullish CHoCH occurs when Close > LSH while in a BEARISH or RANGE
    context — it signals a potential trend reversal.

    Args:
        close: Close price of the current candle.
        last_swing_high: Most recent unconsumed swing high, or ``None``.
        trend: Current trend context.

    Returns:
        ``True`` iff close > LSH and trend is BEARISH or RANGE.
    """
    if last_swing_high is None:
        return False
    if trend not in (Trend.BEARISH, Trend.RANGE):
        return False
    return close > last_swing_high.price


def detect_choch_bearish(
    close: Decimal,
    last_swing_low: _InternalSwing | None,
    trend: Trend,
) -> bool:
    """Return ``True`` if the close constitutes a Bearish CHoCH.

    A Bearish CHoCH occurs when Close < LSL while in a BULLISH or RANGE
    context — it signals a potential trend reversal.

    Args:
        close: Close price of the current candle.
        last_swing_low: Most recent unconsumed swing low, or ``None``.
        trend: Current trend context.

    Returns:
        ``True`` iff close < LSL and trend is BULLISH or RANGE.
    """
    if last_swing_low is None:
        return False
    if trend not in (Trend.BULLISH, Trend.RANGE):
        return False
    return close < last_swing_low.price
