"""Order and Fill value objects."""
from decimal import Decimal

from pydantic import BaseModel, Field, model_validator

from .enums import OrderStatus, OrderType, Side, TimeInForce
from .types import UTCDatetime


class Fill(BaseModel, frozen=True):
    """Immutable record of a single order execution.

    Args:
        fill_id: Unique fill identifier.
        order_id: Parent order identifier.
        timestamp: Execution time (UTC).
        price: Fill price.
        quantity: Filled quantity in base asset.
        commission: Commission paid in quote asset.
    """

    fill_id: str = Field(..., description="Unique fill identifier")
    order_id: str = Field(..., description="Parent order identifier")
    timestamp: UTCDatetime = Field(..., description="Execution time (UTC)")
    price: Decimal = Field(..., gt=0, description="Fill price")
    quantity: Decimal = Field(..., gt=0, description="Filled quantity")
    commission: Decimal = Field(..., ge=0, description="Commission paid")

    def __str__(self) -> str:
        return (
            f"Fill({self.fill_id} order={self.order_id} "
            f"{self.price}×{self.quantity} fee={self.commission})"
        )


class Order(BaseModel, frozen=True):
    """Immutable order snapshot.

    Args:
        order_id: Unique order identifier.
        symbol: Trading pair.
        side: BUY or SELL.
        order_type: MARKET, LIMIT, STOP, or STOP_LIMIT.
        quantity: Order quantity in base asset (must be > 0).
        price: Limit price; required for LIMIT and STOP_LIMIT.
        stop_price: Stop trigger; required for STOP and STOP_LIMIT.
        time_in_force: Order duration policy.
        status: Current order lifecycle status.
        created_at: Order creation time (UTC).
        updated_at: Last status update time (UTC).
        fills: Immutable tuple of associated executions.
    """

    order_id: str = Field(..., description="Unique order identifier")
    symbol: str = Field(..., description="Trading pair")
    side: Side
    order_type: OrderType
    quantity: Decimal = Field(..., gt=0, description="Order quantity in base asset")
    price: Decimal | None = Field(None, gt=0, description="Limit price")
    stop_price: Decimal | None = Field(None, gt=0, description="Stop trigger price")
    time_in_force: TimeInForce = TimeInForce.GTC
    status: OrderStatus = OrderStatus.PENDING
    created_at: UTCDatetime
    updated_at: UTCDatetime
    fills: tuple[Fill, ...] = ()

    @model_validator(mode="after")
    def _validate_price_fields(self) -> "Order":
        """Require price/stop_price based on order type."""
        needs_price = {OrderType.LIMIT, OrderType.STOP_LIMIT}
        needs_stop = {OrderType.STOP, OrderType.STOP_LIMIT}
        if self.order_type in needs_price and self.price is None:
            raise ValueError(f"{self.order_type} order requires `price`")
        if self.order_type in needs_stop and self.stop_price is None:
            raise ValueError(f"{self.order_type} order requires `stop_price`")
        return self

    def __str__(self) -> str:
        price_part = f" @ {self.price}" if self.price else ""
        return (
            f"Order({self.order_id} {self.symbol} {self.side} "
            f"{self.quantity} {self.order_type}{price_part} [{self.status}])"
        )
