"""SMC event value objects — all frozen, discriminated by ``event_type``.

Event ID scheme
---------------
``{event_type}:{symbol}:{timeframe}:{formed_at_ns}``

where *formed_at_ns* is the nanosecond Unix timestamp of the bar on which the
pattern *formed* (not confirmed).  IDs are deterministic: the same bar on the
same engine will always produce the same ID for the same event type.
"""

from datetime import datetime
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from smc_platform.shared.domain.enums import Trend
from smc_platform.shared.domain.types import UTCDatetime


class SMCEventBase(BaseModel, frozen=True):
    """Common fields shared by all SMC events."""

    event_id: str
    event_type: str  # narrowed to Literal in every concrete subclass
    symbol: str
    timeframe: str
    formed_at: UTCDatetime  # timestamp of the bar where the pattern originated
    confirmed_at: UTCDatetime  # timestamp of the bar that confirmed it

    @classmethod
    def generate_id(
        cls,
        event_type: str,
        symbol: str,
        timeframe: str,
        formed_at: datetime,
    ) -> str:
        """Build a deterministic event ID.

        Args:
            event_type: One of the known SMC event type literals.
            symbol: Trading pair, e.g. ``BTCUSDT``.
            timeframe: Candle interval, e.g. ``1h``.
            formed_at: Candle open-time when the pattern originated.

        Returns:
            String ID in the form ``{event_type}:{symbol}:{timeframe}:{ts_ns}``.
        """
        ts_ns = int(formed_at.timestamp() * 1_000_000_000)
        return f"{event_type}:{symbol}:{timeframe}:{ts_ns}"


# ── Swing points ─────────────────────────────────────────────────────────────


class SwingHighEvent(SMCEventBase, frozen=True):
    """A confirmed swing high has formed."""

    event_type: Literal["SWING_HIGH"] = "SWING_HIGH"
    price: Decimal


class SwingLowEvent(SMCEventBase, frozen=True):
    """A confirmed swing low has formed."""

    event_type: Literal["SWING_LOW"] = "SWING_LOW"
    price: Decimal


# ── Break of Structure ────────────────────────────────────────────────────────


class BullishBOSEvent(SMCEventBase, frozen=True):
    """Bullish Break of Structure: close > LSH while trend is BULLISH."""

    event_type: Literal["BOS_BULL"] = "BOS_BULL"
    broken_level: Decimal
    breaking_price: Decimal  # close that triggered the break
    prior_trend: Trend


class BearishBOSEvent(SMCEventBase, frozen=True):
    """Bearish Break of Structure: close < LSL while trend is BEARISH."""

    event_type: Literal["BOS_BEAR"] = "BOS_BEAR"
    broken_level: Decimal
    breaking_price: Decimal
    prior_trend: Trend


# ── Change of Character ───────────────────────────────────────────────────────


class BullishCHoCHEvent(SMCEventBase, frozen=True):
    """Bullish Change of Character: close > LSH while trend is BEARISH/RANGE."""

    event_type: Literal["CHOCH_BULL"] = "CHOCH_BULL"
    broken_level: Decimal
    breaking_price: Decimal
    new_trend: Trend  # always BULLISH


class BearishCHoCHEvent(SMCEventBase, frozen=True):
    """Bearish Change of Character: close < LSL while trend is BULLISH/RANGE."""

    event_type: Literal["CHOCH_BEAR"] = "CHOCH_BEAR"
    broken_level: Decimal
    breaking_price: Decimal
    new_trend: Trend  # always BEARISH


# ── Order Blocks ──────────────────────────────────────────────────────────────


class BullishOBEvent(SMCEventBase, frozen=True):
    """Bullish Order Block confirmed by a Bullish BOS."""

    event_type: Literal["OB_BULL"] = "OB_BULL"
    ob_id: str
    high: Decimal
    low: Decimal
    impulse_atr_ratio: Decimal
    originated_bos_id: str


class BearishOBEvent(SMCEventBase, frozen=True):
    """Bearish Order Block confirmed by a Bearish BOS."""

    event_type: Literal["OB_BEAR"] = "OB_BEAR"
    ob_id: str
    high: Decimal
    low: Decimal
    impulse_atr_ratio: Decimal
    originated_bos_id: str


class OBMitigatedEvent(SMCEventBase, frozen=True):
    """An active Order Block has been mitigated (price returned into it)."""

    event_type: Literal["OB_MITIGATED"] = "OB_MITIGATED"
    original_ob_id: str
    mitigation_price: Decimal  # Low (bull OB) or High (bear OB) that touched


# ── Fair Value Gaps ───────────────────────────────────────────────────────────


class BullishFVGEvent(SMCEventBase, frozen=True):
    """Bullish Fair Value Gap detected: Low[i+1] > High[i-1]."""

    event_type: Literal["FVG_BULL"] = "FVG_BULL"
    fvg_id: str
    high: Decimal  # zone_high = Low[i+1]
    low: Decimal  # zone_low  = High[i-1]
    gap_size: Decimal
    gap_atr_ratio: Decimal


class BearishFVGEvent(SMCEventBase, frozen=True):
    """Bearish Fair Value Gap detected: High[i+1] < Low[i-1]."""

    event_type: Literal["FVG_BEAR"] = "FVG_BEAR"
    fvg_id: str
    high: Decimal  # zone_high = Low[i-1]
    low: Decimal  # zone_low  = High[i+1]
    gap_size: Decimal
    gap_atr_ratio: Decimal


class FVGFilledEvent(SMCEventBase, frozen=True):
    """An active FVG fill_ratio has reached the configured threshold."""

    event_type: Literal["FVG_FILLED"] = "FVG_FILLED"
    original_fvg_id: str
    fill_ratio: Decimal
    fill_price: Decimal  # wick extreme that caused the fill


# ── Inverse FVGs ──────────────────────────────────────────────────────────────


class BullishIFVGEvent(SMCEventBase, frozen=True):
    """Bullish Inverse FVG created from a filled Bearish FVG."""

    event_type: Literal["IFVG_BULL"] = "IFVG_BULL"
    original_fvg_id: str
    high: Decimal
    low: Decimal


class BearishIFVGEvent(SMCEventBase, frozen=True):
    """Bearish Inverse FVG created from a filled Bullish FVG."""

    event_type: Literal["IFVG_BEAR"] = "IFVG_BEAR"
    original_fvg_id: str
    high: Decimal
    low: Decimal


# ── Liquidity Sweeps ──────────────────────────────────────────────────────────


class BullishSweepEvent(SMCEventBase, frozen=True):
    """Bullish liquidity sweep: wick below N-period low, close above it."""

    event_type: Literal["SWEEP_BULL"] = "SWEEP_BULL"
    swept_level: Decimal
    recovery_close: Decimal
    lookback_bars: int


class BearishSweepEvent(SMCEventBase, frozen=True):
    """Bearish liquidity sweep: wick above N-period high, close below it."""

    event_type: Literal["SWEEP_BEAR"] = "SWEEP_BEAR"
    swept_level: Decimal
    recovery_close: Decimal
    lookback_bars: int


# ── Discriminated union ───────────────────────────────────────────────────────

SMCEvent = Annotated[
    SwingHighEvent
    | SwingLowEvent
    | BullishBOSEvent
    | BearishBOSEvent
    | BullishCHoCHEvent
    | BearishCHoCHEvent
    | BullishOBEvent
    | BearishOBEvent
    | OBMitigatedEvent
    | BullishFVGEvent
    | BearishFVGEvent
    | FVGFilledEvent
    | BullishIFVGEvent
    | BearishIFVGEvent
    | BullishSweepEvent
    | BearishSweepEvent,
    Field(discriminator="event_type"),
]
