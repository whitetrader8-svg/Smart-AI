"""Position value object with unrealised P&L calculation."""
from decimal import Decimal

from pydantic import BaseModel, Field, model_validator

from .enums import PositionStatus, Side
from .types import UTCDatetime


class Position(BaseModel, frozen=True):
    """Immutable position snapshot.

    Args:
        position_id: Unique position identifier.
        symbol: Trading pair.
        side: BUY (long) or SELL (short).
        quantity: Position size in base asset (must be > 0).
        entry_price: Average entry price.
        current_price: Latest market price used for unrealised P&L.
        status: OPEN, PARTIAL, or CLOSED.
        opened_at: Position open time (UTC).
        closed_at: Close time (UTC); must be set when status is CLOSED.
        realized_pnl: Realised profit/loss in quote asset.
    """

    position_id: str = Field(..., description="Unique position identifier")
    symbol: str = Field(..., description="Trading pair")
    side: Side
    quantity: Decimal = Field(..., gt=0, description="Position size in base asset")
    entry_price: Decimal = Field(..., gt=0, description="Average entry price")
    current_price: Decimal = Field(..., gt=0, description="Latest market price")
    status: PositionStatus = PositionStatus.OPEN
    opened_at: UTCDatetime
    closed_at: UTCDatetime | None = None
    realized_pnl: Decimal = Decimal("0")

    @model_validator(mode="after")
    def _validate_closed_state(self) -> "Position":
        """Closed position must have a closing timestamp."""
        if self.status == PositionStatus.CLOSED and self.closed_at is None:
            raise ValueError("Closed position requires closed_at")
        return self

    @property
    def unrealized_pnl(self) -> Decimal:
        """Unrealised P&L in quote asset at current_price.

        Returns:
            Positive value = profit, negative = loss.
        """
        if self.side == Side.BUY:
            return (self.current_price - self.entry_price) * self.quantity
        return (self.entry_price - self.current_price) * self.quantity

    @property
    def total_pnl(self) -> Decimal:
        """Sum of realised and unrealised P&L.

        Returns:
            Total P&L in quote asset.
        """
        return self.realized_pnl + self.unrealized_pnl

    def __str__(self) -> str:
        upnl = self.unrealized_pnl
        sign = "+" if upnl >= 0 else ""
        return (
            f"Position({self.position_id} {self.symbol} {self.side} "
            f"{self.quantity} @ {self.entry_price} [{self.status}] "
            f"upnl={sign}{upnl})"
        )
