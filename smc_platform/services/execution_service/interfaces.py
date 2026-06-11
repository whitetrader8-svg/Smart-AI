"""Structural interfaces consumed by the Execution Service.

These are :class:`typing.Protocol` definitions rather than ABCs so the
engine stays decoupled from concrete ``RiskManager`` / broker classes:
anything with matching method signatures satisfies them (real services,
mocks, fakes).
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Protocol, runtime_checkable

from smc_platform.shared.domain.order import Order
from smc_platform.shared.interfaces.dto import OrderResult


@runtime_checkable
class SupportsProtectiveOrders(Protocol):
    """Broker capability: place an order with attached TP/SL protection.

    Bybit linear perps support ``takeProfit``/``stopLoss`` on the entry
    order itself, so the position is never unprotected.  Brokers without
    this capability fall back to :meth:`BrokerProvider.place_order`.
    """

    async def place_order_protected(
        self,
        order: Order,
        *,
        take_profit: Decimal,
        stop_loss: Decimal,
    ) -> OrderResult:
        """Submit *order* with take-profit and stop-loss attached.

        Args:
            order: Fully specified order with client-side ``order_id``.
            take_profit: Take-profit trigger price.
            stop_loss: Stop-loss trigger price.

        Returns:
            :class:`OrderResult` with the broker-assigned ``order_id``.

        Raises:
            OrderRejectedError: If the broker refuses the order.
            InsufficientBalanceError: If account margin is too low.
            ProviderConnectionError: If the broker is not reachable.
        """
        ...


class ReservationLifecycle(Protocol):
    """The slice of ``RiskManager`` the execution engine depends on."""

    async def confirm_executed(
        self,
        reservation_id: str,
        *,
        position_id: str,
        actual_quantity: Decimal,
        actual_entry_price: Decimal,
        opened_at: datetime | None = None,
    ) -> object:
        """Promote a pending reservation into an open position."""
        ...

    async def cancel_reservation(self, reservation_id: str, reason: str) -> None:
        """Release a pending reservation (rejection, timeout, abort)."""
        ...
