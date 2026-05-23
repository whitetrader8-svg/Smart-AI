"""FVG detection and fill-ratio tracking.

Mathematical definitions
------------------------
BullishFVG(i) ⟺ Low[i+1] > High[i-1]    gap = Low[i+1] - High[i-1]
BearishFVG(i) ⟺ High[i+1] < Low[i-1]    gap = Low[i-1] - High[i+1]

Detection fires on candle i+1 (when the gap is observable).

Fill ratio (cumulative deepest penetration)
-------------------------------------------
BullishFVG:
  overlap = zone_high - max(min_low_seen, zone_low)   clamped to [0, gap_size]
  fill_ratio = overlap / gap_size

BearishFVG:
  overlap = min(max_high_seen, zone_high) - zone_low   clamped to [0, gap_size]
  fill_ratio = overlap / gap_size
"""

from decimal import Decimal

from smc_platform.shared.domain.candle import Candle

from .._models import _ActiveFVG


def detect_fvg(
    window: list[Candle],
    current_index: int,
    atr_value: Decimal | None,
) -> _ActiveFVG | None:
    """Detect an FVG whose middle candle is at *current_index - 1*.

    Called after appending the new candle at *current_index* so that the
    three-candle pattern ``[i-1, i, i+1]`` is fully visible.

    Args:
        window: Ordered candle list (oldest first).
        current_index: Index of the just-appended candle (= i+1 in the formula).
        atr_value: Current ATR for gap_atr_ratio, or ``None`` before init.

    Returns:
        A new ``_ActiveFVG`` if a gap exists, otherwise ``None``.
    """
    if current_index < 2:
        return None

    prev = window[current_index - 2]  # i-1
    mid = window[current_index - 1]  # i
    cur = window[current_index]  # i+1

    mid_ts_ns = int(mid.timestamp.timestamp() * 1_000_000_000)

    if cur.low > prev.high:
        # Bullish FVG
        zone_high = cur.low
        zone_low = prev.high
        gap_size = zone_high - zone_low
        ratio = gap_size / atr_value if atr_value else Decimal("0")
        fvg_id = f"FVG_BULL:{mid.symbol}:{mid.timeframe}:{mid_ts_ns}"
        return _ActiveFVG(
            fvg_id=fvg_id,
            is_bull=True,
            middle_index=current_index - 1,
            timestamp=mid.timestamp,
            zone_high=zone_high,
            zone_low=zone_low,
            gap_size=gap_size,
            gap_atr_ratio=ratio,
        )

    if cur.high < prev.low:
        # Bearish FVG
        zone_high = prev.low
        zone_low = cur.high
        gap_size = zone_high - zone_low
        ratio = gap_size / atr_value if atr_value else Decimal("0")
        fvg_id = f"FVG_BEAR:{mid.symbol}:{mid.timeframe}:{mid_ts_ns}"
        return _ActiveFVG(
            fvg_id=fvg_id,
            is_bull=False,
            middle_index=current_index - 1,
            timestamp=mid.timestamp,
            zone_high=zone_high,
            zone_low=zone_low,
            gap_size=gap_size,
            gap_atr_ratio=ratio,
        )

    return None


def update_fvg_fill_ratio(fvg: _ActiveFVG, candle: Candle) -> Decimal:
    """Compute the updated (cumulative) fill ratio after *candle*.

    The ratio is the maximum of the existing ratio and the ratio implied
    by the deepest single-candle penetration into the zone.

    Args:
        fvg: Active FVG (its current fill_ratio is the baseline).
        candle: New incoming candle.

    Returns:
        New fill ratio in [0.0, 1.0].
    """
    if fvg.gap_size == Decimal("0"):  # pragma: no cover
        # Defensive — unreachable via ``detect_fvg`` which only constructs
        # an ``_ActiveFVG`` when the strict-gap inequalities hold (gap > 0).
        # Kept to protect against externally-constructed FVGs with zero gap.
        return Decimal("1")

    if fvg.is_bull:
        if candle.low >= fvg.zone_high:
            return fvg.fill_ratio  # no penetration
        effective_low = max(candle.low, fvg.zone_low)
        overlap = fvg.zone_high - effective_low
        new_ratio = overlap / fvg.gap_size
    else:
        if candle.high <= fvg.zone_low:
            return fvg.fill_ratio
        effective_high = min(candle.high, fvg.zone_high)
        overlap = effective_high - fvg.zone_low
        new_ratio = overlap / fvg.gap_size

    return max(fvg.fill_ratio, min(new_ratio, Decimal("1")))


def check_fvg_filled(fvg: _ActiveFVG, threshold: Decimal) -> bool:
    """Return ``True`` if the FVG fill ratio meets or exceeds the threshold.

    Args:
        fvg: Active FVG with up-to-date fill_ratio.
        threshold: Fill threshold from ``SMCConfig.fvg_fill_threshold``.

    Returns:
        ``True`` if ``fill_ratio >= threshold``.
    """
    return fvg.fill_ratio >= threshold


def create_ifvg(filled_fvg: _ActiveFVG, middle_index: int) -> _ActiveFVG:
    """Create an Inverse FVG from a fully-filled FVG.

    A filled Bullish FVG becomes a Bearish IFVG (the zone now acts as
    resistance).  A filled Bearish FVG becomes a Bullish IFVG (support).

    Args:
        filled_fvg: The FVG whose fill_ratio >= threshold.
        middle_index: Current window index (used as the IFVG anchor).

    Returns:
        A new ``_ActiveFVG`` with ``is_ifvg=True`` and inverted direction.
    """
    ts_ns = int(filled_fvg.timestamp.timestamp() * 1_000_000_000)
    kind = "BEAR" if filled_fvg.is_bull else "BULL"
    ifvg_id = f"IFVG_{kind}:{ts_ns}"

    return _ActiveFVG(
        fvg_id=ifvg_id,
        is_bull=not filled_fvg.is_bull,  # direction flips
        middle_index=middle_index,
        timestamp=filled_fvg.timestamp,
        zone_high=filled_fvg.zone_high,
        zone_low=filled_fvg.zone_low,
        gap_size=filled_fvg.gap_size,
        gap_atr_ratio=filled_fvg.gap_atr_ratio,
        is_ifvg=True,
        original_fvg_id=filled_fvg.fvg_id,
    )
