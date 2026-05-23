"""Order block detection and mitigation checking.

Mathematical definition
-----------------------
OB_bullish(i) ⟺ Close[i] < Open[i]          (bearish candle)
             ∧  ∃j > i: BullishBOS(j)
             ∧  MaxHigh[i+1..j] - Open[i] ≥ k x ATR14[i]
             ∧  j - i ≥ min_impulse_bars

OB_bearish(i) ⟺ Close[i] > Open[i]           (bullish candle)
              ∧  ∃j > i: BearishBOS(j)
              ∧  Open[i] - MinLow[i+1..j] ≥ k x ATR14[i]
              ∧  j - i ≥ min_impulse_bars

Mitigation:
  BullishOB mitigated when Low[m] ≤ ob_low   (wick touches/breaks OB low)
  BearishOB mitigated when High[m] ≥ ob_high
"""

from decimal import Decimal

from smc_platform.shared.domain.candle import Candle

from .._models import _ActiveOB
from ..config import SMCConfig


def detect_order_block(
    window: list[Candle],
    bos_bar_index: int,
    atr_value: Decimal,
    config: SMCConfig,
    is_bullish_bos: bool,
) -> _ActiveOB | None:
    """Search backward from the BOS bar for the last qualifying OB candle.

    For a Bullish BOS the function looks for the most recent *bearish* candle
    before *bos_bar_index*.  For a Bearish BOS it looks for the most recent
    *bullish* candle.

    Args:
        window: Ordered candle list (oldest first).
        bos_bar_index: Index of the candle whose close triggered the BOS.
        atr_value: Current ATR14 used for impulse validation.
        config: Engine config (impulse_atr_mult, min_impulse_bars).
        is_bullish_bos: ``True`` for a bullish BOS, ``False`` for bearish.

    Returns:
        An ``_ActiveOB`` if a valid OB is found, otherwise ``None``.
    """
    if bos_bar_index <= 0:  # pragma: no cover
        # Defensive — engine never invokes with bos_bar_index <= 0 because BOS
        # detection itself requires a confirmed swing, which in turn requires
        # ``swing_length + 1 >= 3`` candles (so cur >= 2). Kept for safety
        # when the function is called directly from tests / future callers.
        return None

    for k in range(bos_bar_index - 1, -1, -1):
        candle = window[k]
        is_origin = candle.close < candle.open if is_bullish_bos else candle.close > candle.open
        if not is_origin:
            continue

        gap = bos_bar_index - k
        if gap < config.min_impulse_bars:
            # The most-recent origin candle is too close — no OB
            break

        # Impulse: max high (bull) or min low (bear) between OB and BOS
        if is_bullish_bos:
            extreme = max(window[m].high for m in range(k + 1, bos_bar_index + 1))
            impulse = extreme - candle.open
        else:
            extreme = min(window[m].low for m in range(k + 1, bos_bar_index + 1))
            impulse = candle.open - extreme

        if impulse < config.impulse_atr_mult * atr_value:
            break  # most-recent candidate fails impulse — no OB for this BOS

        kind = "BULL" if is_bullish_bos else "BEAR"
        ts_ns = int(candle.timestamp.timestamp() * 1_000_000_000)
        ob_id = f"OB_{kind}:{candle.symbol}:{candle.timeframe}:{ts_ns}"

        return _ActiveOB(
            ob_id=ob_id,
            is_bull=is_bullish_bos,
            window_index=k,
            timestamp=candle.timestamp,
            ob_high=candle.high,
            ob_low=candle.low,
            open_price=candle.open,
            atr_at_formation=atr_value,
            impulse=impulse,
            impulse_atr_ratio=impulse / atr_value,
            originated_bos_id="",  # caller fills this in
        )

    return None


def check_ob_mitigation(ob: _ActiveOB, candle: Candle) -> bool:
    """Return ``True`` if *candle* mitigates the order block.

    Mitigation is wick-based:
    - Bullish OB: any candle with Low ≤ ob_low
    - Bearish OB: any candle with High ≥ ob_high

    Args:
        ob: The active order block to test.
        candle: New incoming candle.

    Returns:
        ``True`` if the OB is now mitigated.
    """
    if ob.is_bull:
        return candle.low <= ob.ob_low
    return candle.high >= ob.ob_high
