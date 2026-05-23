"""Internal mutable state models for the SMC engine.

These are engine-private dataclasses — not part of the public API.
They carry richer metadata than the domain value objects (fill ratios, IDs, etc.).
"""

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal


@dataclass
class _InternalSwing:
    """Confirmed swing point stored in engine state."""

    is_high: bool
    price: Decimal
    timestamp: datetime
    window_index: int  # position in candles_window at time of detection


@dataclass
class _ActiveOB:
    """Active order block being tracked by the engine."""

    ob_id: str
    is_bull: bool
    window_index: int  # OB candle position in the window when detected
    timestamp: datetime
    ob_high: Decimal  # High[i] — full-candle upper boundary
    ob_low: Decimal  # Low[i]  — lower boundary / mitigation level
    open_price: Decimal  # Open[i] — impulse anchor
    atr_at_formation: Decimal
    impulse: Decimal  # MaxHigh or MinLow distance from open to BOS
    impulse_atr_ratio: Decimal
    originated_bos_id: str  # event_id of the confirming BOS


@dataclass
class _ActiveFVG:
    """Active Fair Value Gap with cumulative fill tracking."""

    fvg_id: str
    is_bull: bool
    middle_index: int  # position of the middle candle (i) in the window
    timestamp: datetime  # middle candle timestamp
    zone_high: Decimal
    zone_low: Decimal
    gap_size: Decimal
    gap_atr_ratio: Decimal
    fill_ratio: Decimal = field(default_factory=lambda: Decimal("0"))
    is_ifvg: bool = False
    original_fvg_id: str | None = None
