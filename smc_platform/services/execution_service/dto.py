"""Execution Service data transfer objects.

All DTOs are immutable Pydantic v2 models (frozen=True); Decimal for all
monetary/quantity fields; UTC-aware datetimes everywhere.
"""

from __future__ import annotations

from decimal import Decimal

from pydantic import BaseModel, Field

from smc_platform.shared.domain.enums import OrderStatus, Side
from smc_platform.shared.domain.types import UTCDatetime

TERMINAL_ORDER_STATUSES: frozenset[OrderStatus] = frozenset(
    {OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.REJECTED}
)


class TrackedOrder(BaseModel, frozen=True):
    """Immutable snapshot of an order tracked by :class:`OrderManager`.

    Args:
        client_order_id: Deterministic client-side identifier (equals the
            risk-intent ``order_id`` and the broker ``orderLinkId``).
        reservation_id: Risk reservation tied to this order.
        symbol: Trading pair.
        side: BUY or SELL.
        quantity: Requested quantity in base asset.
        broker_order_id: Broker-assigned identifier; None until the broker
            acknowledges the order.
        status: Current lifecycle status.
        filled_quantity: Cumulative filled quantity (monotonic).
        average_price: Volume-weighted average fill price; None until the
            first fill.
        created_at: When tracking started (UTC).
        updated_at: Last accepted update time (UTC).
        failure_reason: Machine-readable reason for REJECTED orders.
    """

    client_order_id: str
    reservation_id: str
    symbol: str
    side: Side
    quantity: Decimal = Field(..., gt=0)
    broker_order_id: str | None = None
    status: OrderStatus = OrderStatus.PENDING
    filled_quantity: Decimal = Field(default=Decimal("0"), ge=0)
    average_price: Decimal | None = Field(default=None, gt=0)
    created_at: UTCDatetime
    updated_at: UTCDatetime
    failure_reason: str | None = None

    @property
    def is_terminal(self) -> bool:
        """True once the order reached FILLED, CANCELLED, or REJECTED."""
        return self.status in TERMINAL_ORDER_STATUSES

    def __str__(self) -> str:
        return (
            f"TrackedOrder({self.client_order_id} {self.symbol} {self.side} "
            f"[{self.status}] filled={self.filled_quantity}/{self.quantity})"
        )


class ExecutionReport(BaseModel, frozen=True):
    """Outcome of one :meth:`ExecutionEngine.submit` call.

    Args:
        client_order_id: Client-side order identifier.
        broker_order_id: Broker-assigned identifier; None if placement failed.
        reservation_id: Risk reservation this execution settled.
        status: Final observed order status.
        filled_quantity: Cumulative filled quantity at completion.
        average_price: Volume-weighted average fill price; None if unfilled.
        submitted_at: When the submission started (UTC).
        completed_at: When the report was finalised (UTC).
        failure_reason: Machine-readable failure context (placement error,
            ``FILL_TIMEOUT``, ``ORDER_REJECTED``, ...); None on clean fills.
    """

    client_order_id: str
    broker_order_id: str | None
    reservation_id: str
    status: OrderStatus
    filled_quantity: Decimal = Field(default=Decimal("0"), ge=0)
    average_price: Decimal | None = Field(default=None, gt=0)
    submitted_at: UTCDatetime
    completed_at: UTCDatetime
    failure_reason: str | None = None

    def __str__(self) -> str:
        return (
            f"ExecutionReport({self.client_order_id} [{self.status}] "
            f"filled={self.filled_quantity} reason={self.failure_reason})"
        )
