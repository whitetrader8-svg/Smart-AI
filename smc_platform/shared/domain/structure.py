"""Smart Money Concepts structural objects."""
from decimal import Decimal

from pydantic import BaseModel, Field, model_validator

from .enums import SignalDirection
from .types import UTCDatetime


class OrderBlock(BaseModel, frozen=True):
    """Institutional order block — price zone of large order placement.

    Args:
        symbol: Trading pair.
        timeframe: Timeframe where block was identified.
        direction: LONG (bullish OB) or SHORT (bearish OB).
        high: Upper boundary of the block.
        low: Lower boundary of the block.
        formed_at: Candle close time when block was confirmed (UTC).
        is_mitigated: True once price has returned into the block.
    """

    symbol: str
    timeframe: str
    direction: SignalDirection
    high: Decimal = Field(..., gt=0, description="Upper boundary")
    low: Decimal = Field(..., gt=0, description="Lower boundary")
    formed_at: UTCDatetime
    is_mitigated: bool = False

    @model_validator(mode="after")
    def _validate_range(self) -> "OrderBlock":
        if self.low >= self.high:
            raise ValueError(f"low {self.low} must be < high {self.high}")
        return self

    def __str__(self) -> str:
        state = "mitigated" if self.is_mitigated else "active"
        return (
            f"OB({self.symbol} {self.timeframe} {self.direction} "
            f"[{self.low}–{self.high}] {state})"
        )


class FVG(BaseModel, frozen=True):
    """Fair Value Gap — three-candle price imbalance zone.

    Args:
        symbol: Trading pair.
        timeframe: Timeframe where FVG was identified.
        direction: LONG (bullish) or SHORT (bearish) imbalance.
        upper: Top of the gap.
        lower: Bottom of the gap.
        formed_at: Candle close time when gap was confirmed (UTC).
        is_filled: True once price has closed inside the gap.
    """

    symbol: str
    timeframe: str
    direction: SignalDirection
    upper: Decimal = Field(..., gt=0, description="Top of gap")
    lower: Decimal = Field(..., gt=0, description="Bottom of gap")
    formed_at: UTCDatetime
    is_filled: bool = False

    @model_validator(mode="after")
    def _validate_gap(self) -> "FVG":
        if self.lower >= self.upper:
            raise ValueError(f"lower {self.lower} must be < upper {self.upper}")
        return self

    @property
    def size(self) -> Decimal:
        """Gap width in price units."""
        return self.upper - self.lower

    def __str__(self) -> str:
        state = "filled" if self.is_filled else "open"
        return (
            f"FVG({self.symbol} {self.timeframe} {self.direction} "
            f"[{self.lower}–{self.upper}] {state})"
        )


class SwingPoint(BaseModel, frozen=True):
    """Significant swing high or swing low.

    Args:
        symbol: Trading pair.
        timeframe: Timeframe where swing was identified.
        is_high: True = swing high; False = swing low.
        price: Price level of the swing.
        formed_at: Candle close time when swing was confirmed (UTC).
    """

    symbol: str
    timeframe: str
    is_high: bool = Field(..., description="True = swing high, False = swing low")
    price: Decimal = Field(..., gt=0)
    formed_at: UTCDatetime

    def __str__(self) -> str:
        kind = "SH" if self.is_high else "SL"
        return f"SwingPoint({self.symbol} {self.timeframe} {kind} @ {self.price})"


class LiquidityZone(BaseModel, frozen=True):
    """Price level where stop orders concentrate.

    Args:
        symbol: Trading pair.
        timeframe: Timeframe where zone was identified.
        level: Price level of liquidity concentration.
        formed_at: Formation time (UTC).
        is_swept: True once price has taken the liquidity.
    """

    symbol: str
    timeframe: str
    level: Decimal = Field(..., gt=0)
    formed_at: UTCDatetime
    is_swept: bool = False

    def __str__(self) -> str:
        state = "swept" if self.is_swept else "intact"
        return f"LiquidityZone({self.symbol} {self.timeframe} @ {self.level} {state})"


class BOSEvent(BaseModel, frozen=True):
    """Break of Structure — confirms trend continuation.

    Args:
        symbol: Trading pair.
        timeframe: Timeframe where BOS occurred.
        direction: LONG = bullish BOS, SHORT = bearish BOS.
        break_level: Price level that was broken.
        occurred_at: Candle close time when break was confirmed (UTC).
    """

    symbol: str
    timeframe: str
    direction: SignalDirection
    break_level: Decimal = Field(..., gt=0, description="Broken price level")
    occurred_at: UTCDatetime

    def __str__(self) -> str:
        return (
            f"BOS({self.symbol} {self.timeframe} "
            f"{self.direction} @ {self.break_level})"
        )


class CHoCHEvent(BaseModel, frozen=True):
    """Change of Character — first sign of potential reversal.

    Args:
        symbol: Trading pair.
        timeframe: Timeframe where CHoCH occurred.
        direction: New potential directional bias after the break.
        break_level: Price level broken against the prior trend.
        occurred_at: Candle close time when break was confirmed (UTC).
    """

    symbol: str
    timeframe: str
    direction: SignalDirection
    break_level: Decimal = Field(..., gt=0, description="Broken price level")
    occurred_at: UTCDatetime

    def __str__(self) -> str:
        return (
            f"CHoCH({self.symbol} {self.timeframe} "
            f"{self.direction} @ {self.break_level})"
        )
