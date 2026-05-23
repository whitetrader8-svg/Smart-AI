"""SMC Engine configuration."""

from decimal import Decimal

from pydantic import BaseModel, Field


class SMCConfig(BaseModel, frozen=True):
    """Immutable configuration for the SMC incremental engine.

    Args:
        swing_length: Number of bars on each side required to confirm a swing (N).
        impulse_atr_mult: Minimum impulse size as a multiple of ATR14 for OB validation.
        atr_period: Look-back period for ATR computation (Wilder smoothing).
        fvg_fill_threshold: Fill-ratio threshold at which an FVG is considered filled.
        liquidity_sweep_lookback: Rolling-window size for sweep min/max computation.
        sliding_window_size: Maximum number of candles retained in the state window.
        min_impulse_bars: Minimum bars between the OB candle and the BOS bar.
        max_active_order_blocks: Cap on the number of active OBs (oldest evicted first).
        max_active_fvgs: Cap on the number of active FVGs (oldest evicted first).
    """

    swing_length: int = Field(5, ge=2, le=20)
    impulse_atr_mult: Decimal = Field(Decimal("1.5"), gt=Decimal("0"))
    atr_period: int = Field(14, ge=2, le=100)
    fvg_fill_threshold: Decimal = Field(Decimal("0.5"), gt=Decimal("0"), le=Decimal("1"))
    liquidity_sweep_lookback: int = Field(20, ge=5, le=100)
    sliding_window_size: int = Field(200, ge=50)
    min_impulse_bars: int = Field(1, ge=1, le=10)
    max_active_order_blocks: int = Field(10, ge=1)
    max_active_fvgs: int = Field(20, ge=1)
