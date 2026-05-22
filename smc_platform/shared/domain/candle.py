"""Candle (OHLCV) value object."""
from decimal import Decimal

from pydantic import BaseModel, Field, model_validator

from .types import UTCDatetime


class Candle(BaseModel, frozen=True):
    """Immutable OHLCV candle with validated price relationships.

    Args:
        symbol: Trading pair, e.g. ``BTCUSDT``.
        timeframe: Candle interval, e.g. ``1h``, ``4h``, ``1d``.
        timestamp: Candle open time (UTC-aware).
        open: Open price.
        high: High price.
        low: Low price.
        close: Close price.
        volume: Volume in base asset.
    """

    symbol: str = Field(..., description="Trading pair")
    timeframe: str = Field(..., description="Candle interval, e.g. 1h")
    timestamp: UTCDatetime = Field(..., description="Candle open time (UTC)")
    open: Decimal = Field(..., gt=0, description="Open price")
    high: Decimal = Field(..., gt=0, description="High price")
    low: Decimal = Field(..., gt=0, description="Low price")
    close: Decimal = Field(..., gt=0, description="Close price")
    volume: Decimal = Field(..., ge=0, description="Volume in base asset")

    @model_validator(mode="after")
    def _validate_ohlc(self) -> "Candle":
        """Enforce low ≤ {open, close} ≤ high."""
        if self.low > self.high:
            raise ValueError(f"low {self.low} > high {self.high}")
        if not (self.low <= self.open <= self.high):
            raise ValueError(
                f"open {self.open} outside [low={self.low}, high={self.high}]"
            )
        if not (self.low <= self.close <= self.high):
            raise ValueError(
                f"close {self.close} outside [low={self.low}, high={self.high}]"
            )
        return self

    def __str__(self) -> str:
        return (
            f"Candle({self.symbol} {self.timeframe} {self.timestamp.isoformat()} "
            f"O={self.open} H={self.high} L={self.low} C={self.close} V={self.volume})"
        )
