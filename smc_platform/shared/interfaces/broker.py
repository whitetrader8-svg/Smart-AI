"""Abstract BrokerProvider interface."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from datetime import datetime

from smc_platform.shared.domain.order import Order
from smc_platform.shared.domain.position import Position

from .dto import (
    AccountInfo,
    Balance,
    OrderResult,
    OrderUpdate,
    PositionUpdate,
    SymbolInfo,
)


class BrokerProvider(ABC):
    """Contract for all order-execution and account-management backends.

    All monetary values use ``decimal.Decimal``; all timestamps use
    UTC-aware ``datetime``.  Stream methods return an ``AsyncIterator``
    obtained by awaiting the method.
    """

    # ── Connection ─────────────────────────────────────────────────────────────

    @property
    @abstractmethod
    def is_connected(self) -> bool:  # pragma: no cover
        """True while the broker session is active and authenticated."""

    @abstractmethod
    async def ping(self) -> float:  # pragma: no cover
        """Measure round-trip latency to the broker endpoint.

        Returns:
            Latency in milliseconds.

        Raises:
            ProviderConnectionError: If the broker is not reachable.
        """

    @abstractmethod
    async def last_heartbeat_at(self) -> datetime:  # pragma: no cover
        """Return the UTC timestamp of the most recent successful broker exchange.

        Used by ``EmergencyProtection`` to detect disconnects.  Implementations
        must update this on every successful HTTP/WS round-trip.

        Returns:
            UTC-aware timestamp; ``datetime.fromtimestamp(0, UTC)`` if never seen.
        """

    @abstractmethod
    async def is_short_allowed(self, symbol: str) -> bool:  # pragma: no cover
        """Return whether short positions are allowed for *symbol*.

        Spot brokers typically return False; margin/futures brokers True.
        Used by ``RiskManager`` to reject SHORT signals on spot accounts.

        Args:
            symbol: Trading pair identifier.

        Raises:
            SymbolNotSupportedError: If the symbol is unknown.
        """

    # ── Order management ───────────────────────────────────────────────────────

    @abstractmethod
    async def place_order(self, order: Order) -> OrderResult:  # pragma: no cover
        """Submit a new order to the broker.

        Args:
            order: Fully specified order with client-side ``order_id``.

        Returns:
            :class:`OrderResult` containing the broker-assigned ``order_id``,
            initial status, and an optional broker message.

        Raises:
            OrderRejectedError: If the broker refuses the order.
            InsufficientBalanceError: If account margin is too low.
            SymbolNotSupportedError: If the symbol is not tradeable.
            ProviderConnectionError: If the broker is not reachable.
        """

    @abstractmethod
    async def cancel_order(self, order_id: str) -> bool:  # pragma: no cover
        """Request cancellation of an open order.

        Args:
            order_id: Broker-assigned order identifier (from :class:`OrderResult`).

        Returns:
            ``True`` if the cancellation was accepted; ``False`` if the order
            was not found or was already in a terminal state.

        Raises:
            ProviderConnectionError: If the broker is not reachable.
        """

    @abstractmethod
    async def amend_order(self, order_id: str, **kwargs: object) -> bool:  # pragma: no cover
        """Modify an open order in place.

        Supported keyword arguments depend on the broker and order type.
        Common keys: ``price``, ``quantity``, ``stop_price``.

        Args:
            order_id: Broker-assigned order identifier.
            **kwargs: Fields to amend and their new values.

        Returns:
            ``True`` if the amendment was accepted.

        Raises:
            OrderRejectedError: If the broker refuses the amendment.
            ProviderConnectionError: If the broker is not reachable.
        """

    @abstractmethod
    async def get_order(self, order_id: str) -> Order | None:  # pragma: no cover
        """Retrieve a single order by its broker-assigned identifier.

        Args:
            order_id: Broker-assigned order identifier.

        Returns:
            The :class:`Order` snapshot, or ``None`` if not found.

        Raises:
            ProviderConnectionError: If the broker is not reachable.
        """

    @abstractmethod
    async def get_open_orders(self, symbol: str | None = None) -> list[Order]:  # pragma: no cover
        """Fetch all currently open orders, optionally filtered by symbol.

        Args:
            symbol: If provided, return only orders for this trading pair.

        Returns:
            List of open :class:`Order` snapshots.

        Raises:
            ProviderConnectionError: If the broker is not reachable.
        """

    # ── Positions & account ────────────────────────────────────────────────────

    @abstractmethod
    async def get_positions(self, symbol: str | None = None) -> list[Position]:  # pragma: no cover
        """Fetch all open positions, optionally filtered by symbol.

        Args:
            symbol: If provided, return only positions for this trading pair.

        Returns:
            List of open :class:`Position` snapshots.

        Raises:
            ProviderConnectionError: If the broker is not reachable.
        """

    @abstractmethod
    async def get_balance(self) -> Balance:  # pragma: no cover
        """Fetch the primary account balance.

        Returns:
            :class:`Balance` for the account's primary currency.

        Raises:
            ProviderConnectionError: If the broker is not reachable.
        """

    @abstractmethod
    async def get_symbol_info(self, symbol: str) -> SymbolInfo:  # pragma: no cover
        """Fetch trading rules and fee schedule for a symbol.

        Args:
            symbol: Trading pair identifier.

        Returns:
            :class:`SymbolInfo` with lot sizes, tick size, fees, and leverage.

        Raises:
            SymbolNotSupportedError: If the symbol is unknown.
            ProviderConnectionError: If the broker is not reachable.
        """

    @abstractmethod
    async def get_account_info(self) -> AccountInfo:  # pragma: no cover
        """Fetch a full account snapshot including all currency balances.

        Returns:
            :class:`AccountInfo` with account metadata and balance list.

        Raises:
            ProviderConnectionError: If the broker is not reachable.
        """

    # ── Streaming updates ──────────────────────────────────────────────────────

    @abstractmethod
    async def stream_order_updates(
        self,
    ) -> AsyncIterator[OrderUpdate]:  # pragma: no cover
        """Open a live stream of order lifecycle events.

        Usage::

            stream = await broker.stream_order_updates()
            async for update in stream:
                handle(update)

        Returns:
            An :class:`AsyncIterator` of :class:`OrderUpdate` events.

        Raises:
            ProviderConnectionError: If the broker is not reachable.
        """

    @abstractmethod
    async def stream_position_updates(
        self,
    ) -> AsyncIterator[PositionUpdate]:  # pragma: no cover
        """Open a live stream of position mark-to-market updates.

        Usage::

            stream = await broker.stream_position_updates()
            async for update in stream:
                handle(update)

        Returns:
            An :class:`AsyncIterator` of :class:`PositionUpdate` events.

        Raises:
            ProviderConnectionError: If the broker is not reachable.
        """
