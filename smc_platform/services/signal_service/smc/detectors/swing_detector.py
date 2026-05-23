"""Swing high / swing low detection using strict N-bar pivot logic.

Mathematical definition
-----------------------
SwingHigh(i) ⟺ High[i] > High[i-k]  ∀k∈[1,N]  ∧  High[i] > High[i+k]  ∀k∈[1,N]
SwingLow(i)  ⟺  Low[i] < Low[i-k]   ∀k∈[1,N]  ∧   Low[i] < Low[i+k]   ∀k∈[1,N]

Ties are *not* swings (strict inequalities).
"""

from smc_platform.shared.domain.candle import Candle


def detect_swing_high(window: list[Candle], length: int, index: int) -> bool:
    """Return ``True`` if ``window[index]`` is a confirmed swing high.

    Args:
        window: Ordered candle list (oldest first).
        length: Number of bars on each side (N).
        index: Candidate pivot index.

    Returns:
        ``True`` iff High[index] strictly exceeds all N neighbours on each side.
    """
    if index - length < 0 or index + length >= len(window):
        return False
    pivot = window[index].high
    return all(
        pivot > window[index - k].high and pivot > window[index + k].high
        for k in range(1, length + 1)
    )


def detect_swing_low(window: list[Candle], length: int, index: int) -> bool:
    """Return ``True`` if ``window[index]`` is a confirmed swing low.

    Args:
        window: Ordered candle list (oldest first).
        length: Number of bars on each side (N).
        index: Candidate pivot index.

    Returns:
        ``True`` iff Low[index] strictly undercuts all N neighbours on each side.
    """
    if index - length < 0 or index + length >= len(window):
        return False
    pivot = window[index].low
    return all(
        pivot < window[index - k].low and pivot < window[index + k].low
        for k in range(1, length + 1)
    )
