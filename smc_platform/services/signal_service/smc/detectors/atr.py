"""ATR computation — initial (batch) and incremental (Wilder smoothing).

All arithmetic uses ``decimal.Decimal`` — no floats.
"""

from decimal import Decimal

from smc_platform.shared.domain.candle import Candle

from ..exceptions import InsufficientHistoryError


def true_range(candle: Candle, prev_close: Decimal | None) -> Decimal:
    """Compute True Range for *candle* given the previous close.

    Args:
        candle: Current candle.
        prev_close: Close of the immediately preceding candle, or ``None``
            for the very first candle (High-Low is used in that case).

    Returns:
        True Range as a non-negative ``Decimal``.
    """
    high_low = candle.high - candle.low
    if prev_close is None:
        return high_low
    return max(high_low, abs(candle.high - prev_close), abs(candle.low - prev_close))


def initial_atr(candles: list[Candle], period: int) -> Decimal:
    """Compute the first ATR value as a simple mean of *period* True Ranges.

    Args:
        candles: Ordered list of candles (oldest first). Must contain at
            least ``period + 1`` entries so that ``period`` TRs can be formed.
        period: ATR look-back period.

    Returns:
        Initial ATR value.

    Raises:
        InsufficientHistoryError: If ``len(candles) < period + 1``.
    """
    if len(candles) < period + 1:
        raise InsufficientHistoryError(
            f"Need {period + 1} candles for initial ATR({period}), " f"got {len(candles)}"
        )
    trs = [true_range(candles[i], candles[i - 1].close) for i in range(1, period + 1)]
    return sum(trs, Decimal("0")) / Decimal(period)


def incremental_atr(
    prev_atr: Decimal | None,
    prev_components: list[Decimal],
    new_candle: Candle,
    prev_close: Decimal,
    period: int,
) -> tuple[Decimal | None, list[Decimal]]:
    """Update ATR with one new candle using Wilder's smoothing.

    During the accumulation phase (``prev_atr is None``) TRs are collected in
    *prev_components*.  Once ``len(components) >= period`` the initial ATR is
    computed as a simple mean and Wilder smoothing takes over.

    Args:
        prev_atr: Previous ATR, or ``None`` while still accumulating.
        prev_components: Accumulated TRs so far (empty after initialisation).
        new_candle: The new candle to incorporate.
        prev_close: Close of the candle that preceded *new_candle*.
        period: ATR period.

    Returns:
        ``(new_atr, new_components)`` tuple.  After initialisation
        *new_components* is always an empty list.
    """
    tr = true_range(new_candle, prev_close)

    if prev_atr is not None:
        # Wilder smoothing: ATR = (prev * (N-1) + TR) / N
        p = Decimal(period)
        return (prev_atr * (p - 1) + tr) / p, []

    # Still accumulating
    components = [*prev_components, tr]
    if len(components) >= period:
        avg = sum(components[:period], Decimal("0")) / Decimal(period)
        return avg, []

    return None, components
