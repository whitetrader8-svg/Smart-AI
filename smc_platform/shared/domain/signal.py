"""Signal value object produced by the ML pipeline."""
from decimal import Decimal

from pydantic import BaseModel, Field, model_validator

from .enums import Confidence, SignalDirection
from .types import UTCDatetime


class Signal(BaseModel, frozen=True):
    """Immutable trading signal with entry, SL, TP and model features.

    Args:
        signal_id: Unique signal identifier.
        symbol: Trading pair.
        timeframe: Generating timeframe, e.g. ``4h``.
        direction: LONG or SHORT.
        entry: Suggested entry price.
        sl: Stop-loss price. LONG: sl < entry; SHORT: sl > entry.
        tp: Take-profit price. LONG: tp > entry; SHORT: tp < entry.
        score: Model confidence in [0.0, 1.0].
        confidence: Bucketed confidence level.
        features: Feature snapshot at signal generation time.
        generated_at: Signal creation time (UTC).
        expires_at: Optional expiry time (UTC).
    """

    signal_id: str = Field(..., description="Unique signal identifier")
    symbol: str = Field(..., description="Trading pair")
    timeframe: str = Field(..., description="Generating timeframe")
    direction: SignalDirection
    entry: Decimal = Field(..., gt=0, description="Suggested entry price")
    sl: Decimal = Field(..., gt=0, description="Stop-loss price")
    tp: Decimal = Field(..., gt=0, description="Take-profit price")
    score: float = Field(..., ge=0.0, le=1.0, description="Model confidence score")
    confidence: Confidence
    features: dict[str, float] = Field(
        default_factory=dict, description="Feature snapshot"
    )
    generated_at: UTCDatetime
    expires_at: UTCDatetime | None = None

    @model_validator(mode="after")
    def _validate_sl_tp(self) -> "Signal":
        """Enforce directional SL/TP relationship relative to entry."""
        if self.direction == SignalDirection.LONG:
            if not (self.sl < self.entry < self.tp):
                raise ValueError(
                    f"LONG requires sl < entry < tp, "
                    f"got sl={self.sl} entry={self.entry} tp={self.tp}"
                )
        else:
            if not (self.tp < self.entry < self.sl):
                raise ValueError(
                    f"SHORT requires tp < entry < sl, "
                    f"got tp={self.tp} entry={self.entry} sl={self.sl}"
                )
        return self

    @property
    def risk_reward(self) -> Decimal:
        """Risk-reward ratio: |TP − entry| / |entry − SL|.

        Returns:
            R:R ratio; higher is better.
        """
        return abs(self.tp - self.entry) / abs(self.entry - self.sl)

    def __str__(self) -> str:
        return (
            f"Signal({self.signal_id} {self.symbol} {self.timeframe} "
            f"{self.direction} entry={self.entry} sl={self.sl} tp={self.tp} "
            f"score={self.score:.2f})"
        )
