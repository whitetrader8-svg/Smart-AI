"""In-memory BrokerProvider stub for tests."""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from datetime import UTC, datetime
from decimal import Decimal

from smc_platform.shared.domain.enums import OrderStatus, PositionStatus
from smc_platform.shared.domain.order import Order
from smc_platform.shared.domain.position import Position
from smc_platform.shared.interfaces.broker import BrokerProvider
from smc_platform.shared.interfaces.dto import (
    AccountInfo,
    Balance,
    OrderResult,
    OrderUpdate,
    PositionUpdate,
    SymbolInfo,
)

_UTC = UTC

_DEFAULT_BALANCE = Balance(
    currency="USDT",
    available=Decimal("100000"),
    locked=Decimal("0"),
    total=Decimal("100000"),
)

_DEFAULT_SYMBOL_INFO = SymbolInfo(
    symbol="BTCUSDT",
    min_lot=Decimal("0.001"),
    lot_step=Decimal("0.001"),
    tick_size=Decimal("0.01"),
    max_leverage=Decimal("100"),
    maker_fee_bps=Decimal("2"),
    taker_fee_bps=Decimal("4"),
    margin_rate=Decimal("0.01"),
)


class MockBrokerProvider(BrokerProvider):
    """Deterministic BrokerProvider backed by in-memory dicts.

    Args:
        positions: Pre-seeded positions. Defaults to empty.
        shorts_allowed: Whether SHORT signals are allowed.
        balance: Initial balance snapshot.
        symbol_info: Symbol metadata returned by ``get_symbol_info``.
        live_order_stream: If True, ``stream_order_updates`` blocks on an
            internal queue fed by :meth:`push_order_update` (terminated by
            :meth:`end_order_updates`) instead of ending immediately.
    """

    def __init__(
        self,
        positions: list[Position] | None = None,
        *,
        shorts_allowed: bool = True,
        balance: Balance | None = None,
        symbol_info: SymbolInfo | None = None,
        live_order_stream: bool = False,
    ) -> None:
        self._orders: dict[str, Order] = {}
        self._positions: dict[str, Position] = {p.position_id: p for p in (positions or [])}
        self._connected: bool = True
        self._order_counter: int = 0
        self._shorts_allowed: bool = shorts_allowed
        self._last_heartbeat: datetime = datetime.now(_UTC)
        self._balance: Balance = balance or _DEFAULT_BALANCE
        self._symbol_info: SymbolInfo = symbol_info or _DEFAULT_SYMBOL_INFO
        self._live_order_stream: bool = live_order_stream
        self._order_update_queue: asyncio.Queue[OrderUpdate | None] = asyncio.Queue()
        self._place_failure: Exception | None = None
        self.protective_params: dict[str, tuple[Decimal, Decimal]] = {}
        self.cancel_requests: list[str] = []

    # ── Connection ─────────────────────────────────────────────────────────────

    @property
    def is_connected(self) -> bool:
        return self._connected

    async def ping(self) -> float:
        self._last_heartbeat = datetime.now(_UTC)
        return 1.0

    async def last_heartbeat_at(self) -> datetime:
        return self._last_heartbeat

    async def is_short_allowed(self, symbol: str) -> bool:
        return self._shorts_allowed

    # ── Test helpers for heartbeat / connection control ────────────────────────

    def set_heartbeat(self, ts: datetime) -> None:
        """Force a specific heartbeat timestamp (test helper)."""
        self._last_heartbeat = ts

    def disconnect(self) -> None:
        """Simulate disconnect (test helper)."""
        self._connected = False

    # ── Order management ───────────────────────────────────────────────────────

    async def place_order(self, order: Order) -> OrderResult:
        """Accept the order, assign a broker ID, store as SUBMITTED."""
        if self._place_failure is not None:
            failure = self._place_failure
            self._place_failure = None
            raise failure
        self._order_counter += 1
        broker_id = f"BROKER-{self._order_counter:06d}"
        now = datetime.now(_UTC)
        self._orders[broker_id] = Order(
            order_id=broker_id,
            symbol=order.symbol,
            side=order.side,
            order_type=order.order_type,
            quantity=order.quantity,
            price=order.price,
            stop_price=order.stop_price,
            time_in_force=order.time_in_force,
            status=OrderStatus.SUBMITTED,
            created_at=order.created_at,
            updated_at=now,
        )
        return OrderResult(order_id=broker_id, status=OrderStatus.SUBMITTED)

    async def place_order_protected(
        self,
        order: Order,
        *,
        take_profit: Decimal,
        stop_loss: Decimal,
    ) -> OrderResult:
        """Accept the order recording its TP/SL protection parameters."""
        result = await self.place_order(order)
        self.protective_params[order.order_id] = (take_profit, stop_loss)
        return result

    async def cancel_order(self, order_id: str) -> bool:
        """Mark the order CANCELLED if it exists and is not terminal."""
        self.cancel_requests.append(order_id)
        if order_id not in self._orders:
            return False
        order = self._orders[order_id]
        terminal = {OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.REJECTED}
        if order.status in terminal:
            return False
        self._orders[order_id] = Order(
            order_id=order_id,
            symbol=order.symbol,
            side=order.side,
            order_type=order.order_type,
            quantity=order.quantity,
            price=order.price,
            stop_price=order.stop_price,
            time_in_force=order.time_in_force,
            status=OrderStatus.CANCELLED,
            created_at=order.created_at,
            updated_at=datetime.now(_UTC),
        )
        return True

    async def amend_order(self, order_id: str, **kwargs: object) -> bool:
        return False  # not implemented in stub

    async def get_order(self, order_id: str) -> Order | None:
        return self._orders.get(order_id)

    async def get_open_orders(self, symbol: str | None = None) -> list[Order]:
        open_statuses = {OrderStatus.PENDING, OrderStatus.SUBMITTED, OrderStatus.PARTIALLY_FILLED}
        return [
            o
            for o in self._orders.values()
            if o.status in open_statuses and (symbol is None or o.symbol == symbol)
        ]

    # ── Positions & account ────────────────────────────────────────────────────

    async def get_positions(self, symbol: str | None = None) -> list[Position]:
        return [
            p
            for p in self._positions.values()
            if p.status != PositionStatus.CLOSED and (symbol is None or p.symbol == symbol)
        ]

    async def get_balance(self) -> Balance:
        return self._balance

    async def get_symbol_info(self, symbol: str) -> SymbolInfo:
        return SymbolInfo(
            symbol=symbol,
            min_lot=self._symbol_info.min_lot,
            lot_step=self._symbol_info.lot_step,
            tick_size=self._symbol_info.tick_size,
            max_leverage=self._symbol_info.max_leverage,
            maker_fee_bps=self._symbol_info.maker_fee_bps,
            taker_fee_bps=self._symbol_info.taker_fee_bps,
            margin_rate=self._symbol_info.margin_rate,
            is_shortable=self._symbol_info.is_shortable,
            min_notional=self._symbol_info.min_notional,
        )

    async def get_account_info(self) -> AccountInfo:
        return AccountInfo(
            account_id="MOCK-ACCOUNT-001",
            currency=self._balance.currency,
            balances=(self._balance,),
        )

    # ── Test helpers for balance / account state ───────────────────────────────

    def set_balance(self, balance: Balance) -> None:
        """Replace the stored balance (test helper)."""
        self._balance = balance

    # ── Streaming updates ──────────────────────────────────────────────────────

    async def stream_order_updates(self) -> AsyncIterator[OrderUpdate]:
        if self._live_order_stream:

            async def _live() -> AsyncGenerator[OrderUpdate, None]:
                while True:
                    update = await self._order_update_queue.get()
                    if update is None:
                        return
                    yield update

            return _live()

        async def _empty() -> AsyncGenerator[OrderUpdate, None]:
            return
            yield  # make it an async generator

        return _empty()

    async def stream_position_updates(self) -> AsyncIterator[PositionUpdate]:
        async def _empty() -> AsyncGenerator[PositionUpdate, None]:
            return
            yield  # make it an async generator

        return _empty()

    # ── Test helpers ───────────────────────────────────────────────────────────

    def push_order_update(self, update: OrderUpdate) -> None:
        """Queue an order update for the live stream (test helper)."""
        self._order_update_queue.put_nowait(update)

    def end_order_updates(self) -> None:
        """Terminate the live order-update stream (test helper)."""
        self._order_update_queue.put_nowait(None)

    def fail_next_place_order(self, failure: Exception) -> None:
        """Make the next ``place_order`` call raise *failure* (test helper)."""
        self._place_failure = failure

    def seed_position(self, position: Position) -> None:
        """Add a pre-built position for test setup."""
        self._positions[position.position_id] = position

    def fill_order(self, broker_order_id: str) -> bool:
        """Mark an order as FILLED (test helper)."""
        if broker_order_id not in self._orders:
            return False
        order = self._orders[broker_order_id]
        self._orders[broker_order_id] = Order(
            order_id=broker_order_id,
            symbol=order.symbol,
            side=order.side,
            order_type=order.order_type,
            quantity=order.quantity,
            price=order.price,
            stop_price=order.stop_price,
            time_in_force=order.time_in_force,
            status=OrderStatus.FILLED,
            created_at=order.created_at,
            updated_at=datetime.now(_UTC),
        )
        return True
