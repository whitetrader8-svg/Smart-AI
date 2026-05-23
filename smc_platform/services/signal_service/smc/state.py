"""SMC engine state — mutable sliding-window state and immutable snapshot."""

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, Field

from smc_platform.shared.domain.candle import Candle
from smc_platform.shared.domain.enums import Trend
from smc_platform.shared.domain.types import UTCDatetime

from ._models import _ActiveFVG, _ActiveOB, _InternalSwing


class SMCState:
    """Mutable engine state.  Not a Pydantic model — mutated in-place by the engine.

    Attributes:
        symbol: Trading pair this engine is processing.
        timeframe: Candle interval.
        candles_window: Sliding window of recent candles (oldest first).
        last_swing_high: Most recent unconsumed swing high, or ``None``.
        last_swing_low: Most recent unconsumed swing low, or ``None``.
        trend_context: Current market trend.
        active_order_blocks: OBs awaiting mitigation (capped by config).
        active_fvgs: FVGs awaiting fill (capped by config).
        active_ifvgs: Inverse FVGs derived from filled FVGs.
        atr_value: Current ATR, or ``None`` before initialisation.
        atr_components: TR values accumulated before ATR init.
        processed_bars_count: Total candles processed since last reset.
        last_processed_timestamp: Timestamp of the most recent candle, or ``None``.
    """

    def __init__(self, symbol: str, timeframe: str) -> None:
        self.symbol = symbol
        self.timeframe = timeframe
        self.candles_window: list[Candle] = []
        self.last_swing_high: _InternalSwing | None = None
        self.last_swing_low: _InternalSwing | None = None
        self.trend_context: Trend = Trend.RANGE
        self.active_order_blocks: list[_ActiveOB] = []
        self.active_fvgs: list[_ActiveFVG] = []
        self.active_ifvgs: list[_ActiveFVG] = []
        self.atr_value: Decimal | None = None
        self.atr_components: list[Decimal] = []
        self.processed_bars_count: int = 0
        self.last_processed_timestamp: datetime | None = None

    def to_snapshot(self) -> "SMCStateSnapshot":
        """Serialise the current state into an immutable snapshot.

        Returns:
            A ``SMCStateSnapshot`` capturing all engine state fields.
        """
        return SMCStateSnapshot(
            symbol=self.symbol,
            timeframe=self.timeframe,
            candles_window=list(self.candles_window),
            last_swing_high_price=(self.last_swing_high.price if self.last_swing_high else None),
            last_swing_high_ts=(self.last_swing_high.timestamp if self.last_swing_high else None),
            last_swing_high_index=(
                self.last_swing_high.window_index if self.last_swing_high else None
            ),
            last_swing_low_price=(self.last_swing_low.price if self.last_swing_low else None),
            last_swing_low_ts=(self.last_swing_low.timestamp if self.last_swing_low else None),
            last_swing_low_index=(
                self.last_swing_low.window_index if self.last_swing_low else None
            ),
            trend_context=self.trend_context,
            active_ob_snapshots=[_ob_to_dict(ob) for ob in self.active_order_blocks],
            active_fvg_snapshots=[_fvg_to_dict(f) for f in self.active_fvgs],
            active_ifvg_snapshots=[_fvg_to_dict(f) for f in self.active_ifvgs],
            atr_value=self.atr_value,
            atr_components=list(self.atr_components),
            processed_bars_count=self.processed_bars_count,
            last_processed_timestamp=self.last_processed_timestamp,
        )

    @classmethod
    def from_snapshot(cls, snapshot: "SMCStateSnapshot") -> "SMCState":
        """Restore engine state from a snapshot.

        Args:
            snapshot: Previously captured ``SMCStateSnapshot``.

        Returns:
            A fully restored ``SMCState`` instance.
        """
        state = cls(symbol=snapshot.symbol, timeframe=snapshot.timeframe)
        state.candles_window = list(snapshot.candles_window)
        state.trend_context = snapshot.trend_context
        state.atr_value = snapshot.atr_value
        state.atr_components = list(snapshot.atr_components)
        state.processed_bars_count = snapshot.processed_bars_count
        state.last_processed_timestamp = snapshot.last_processed_timestamp

        if snapshot.last_swing_high_price is not None:
            assert snapshot.last_swing_high_ts is not None
            assert snapshot.last_swing_high_index is not None
            state.last_swing_high = _InternalSwing(
                is_high=True,
                price=snapshot.last_swing_high_price,
                timestamp=snapshot.last_swing_high_ts,
                window_index=snapshot.last_swing_high_index,
            )
        if snapshot.last_swing_low_price is not None:
            assert snapshot.last_swing_low_ts is not None
            assert snapshot.last_swing_low_index is not None
            state.last_swing_low = _InternalSwing(
                is_high=False,
                price=snapshot.last_swing_low_price,
                timestamp=snapshot.last_swing_low_ts,
                window_index=snapshot.last_swing_low_index,
            )

        state.active_order_blocks = [_ob_from_dict(d) for d in snapshot.active_ob_snapshots]
        state.active_fvgs = [_fvg_from_dict(d) for d in snapshot.active_fvg_snapshots]
        state.active_ifvgs = [_fvg_from_dict(d) for d in snapshot.active_ifvg_snapshots]
        return state


class SMCStateSnapshot(BaseModel, frozen=True):
    """Immutable, serialisable snapshot of ``SMCState``.

    Suitable for persistence, transport, and restore operations.
    """

    symbol: str
    timeframe: str
    candles_window: list[Candle]
    last_swing_high_price: Decimal | None
    last_swing_high_ts: UTCDatetime | None
    last_swing_high_index: int | None
    last_swing_low_price: Decimal | None
    last_swing_low_ts: UTCDatetime | None
    last_swing_low_index: int | None
    trend_context: Trend
    active_ob_snapshots: list[dict[str, Any]] = Field(default_factory=list)
    active_fvg_snapshots: list[dict[str, Any]] = Field(default_factory=list)
    active_ifvg_snapshots: list[dict[str, Any]] = Field(default_factory=list)
    atr_value: Decimal | None
    atr_components: list[Decimal]
    processed_bars_count: int
    last_processed_timestamp: UTCDatetime | None


# ── Serialisation helpers (private) ──────────────────────────────────────────


def _ob_to_dict(ob: _ActiveOB) -> dict[str, Any]:
    return {
        "ob_id": ob.ob_id,
        "is_bull": ob.is_bull,
        "window_index": ob.window_index,
        "timestamp": ob.timestamp.isoformat(),
        "ob_high": str(ob.ob_high),
        "ob_low": str(ob.ob_low),
        "open_price": str(ob.open_price),
        "atr_at_formation": str(ob.atr_at_formation),
        "impulse": str(ob.impulse),
        "impulse_atr_ratio": str(ob.impulse_atr_ratio),
        "originated_bos_id": ob.originated_bos_id,
    }


def _ob_from_dict(d: dict[str, Any]) -> _ActiveOB:
    from datetime import datetime

    return _ActiveOB(
        ob_id=d["ob_id"],
        is_bull=d["is_bull"],
        window_index=d["window_index"],
        timestamp=datetime.fromisoformat(d["timestamp"]).astimezone(UTC),
        ob_high=Decimal(d["ob_high"]),
        ob_low=Decimal(d["ob_low"]),
        open_price=Decimal(d["open_price"]),
        atr_at_formation=Decimal(d["atr_at_formation"]),
        impulse=Decimal(d["impulse"]),
        impulse_atr_ratio=Decimal(d["impulse_atr_ratio"]),
        originated_bos_id=d["originated_bos_id"],
    )


def _fvg_to_dict(fvg: _ActiveFVG) -> dict[str, Any]:
    return {
        "fvg_id": fvg.fvg_id,
        "is_bull": fvg.is_bull,
        "middle_index": fvg.middle_index,
        "timestamp": fvg.timestamp.isoformat(),
        "zone_high": str(fvg.zone_high),
        "zone_low": str(fvg.zone_low),
        "gap_size": str(fvg.gap_size),
        "gap_atr_ratio": str(fvg.gap_atr_ratio),
        "fill_ratio": str(fvg.fill_ratio),
        "is_ifvg": fvg.is_ifvg,
        "original_fvg_id": fvg.original_fvg_id,
    }


def _fvg_from_dict(d: dict[str, Any]) -> _ActiveFVG:
    from datetime import datetime

    return _ActiveFVG(
        fvg_id=d["fvg_id"],
        is_bull=d["is_bull"],
        middle_index=d["middle_index"],
        timestamp=datetime.fromisoformat(d["timestamp"]).astimezone(UTC),
        zone_high=Decimal(d["zone_high"]),
        zone_low=Decimal(d["zone_low"]),
        gap_size=Decimal(d["gap_size"]),
        gap_atr_ratio=Decimal(d["gap_atr_ratio"]),
        fill_ratio=Decimal(d["fill_ratio"]),
        is_ifvg=d["is_ifvg"],
        original_fvg_id=d["original_fvg_id"],
    )
