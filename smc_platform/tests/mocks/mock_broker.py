"""In-memory BrokerProvider stub for tests."""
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
    """

    def __init__(self, positions: list[Position] | None = None) -> None:
        self._orders: dict[str, Order] = {}
        self._positions: dict[str, Position] = {
            p.position_id: p for p in (positions or [])
        }
        self._connected: bool = True
        self._order_counter: int = 0

    # ── Connection ─────────────────────────────────────────────────────────────

    @property
    def is_connected(self) -> bool:
        return self._connected

    async def ping(self) -> float:
        return 1.0

    # ── Order management ───────────────────────────────────────────────────────

    async def place_order(self, order: Order) -> OrderResult:
        """Accept the order, assign a broker ID, store as SUBMITTED."""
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

    async def cancel_order(self, order_id: str) -> bool:
        """Mark the order CANCELLED if it exists and is not terminal."""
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
            if o.status in open_statuses
            and (symbol is None or o.symbol == symbol)
        ]

    # ── Positions & account ────────────────────────────────────────────────────

    async def get_positions(self, symbol: str | None = None) -> list[Position]:
        return [
            p
            for p in self._positions.values()
            if p.status != PositionStatus.CLOSED
            and (symbol is None or p.symbol == symbol)
        ]

    async def get_balance(self) -> Balance:
        return _DEFAULT_BALANCE

    async def get_symbol_info(self, symbol: str) -> SymbolInfo:
        return SymbolInfo(
            symbol=symbol,
            min_lot=_DEFAULT_SYMBOL_INFO.min_lot,
            lot_step=_DEFAULT_SYMBOL_INFO.lot_step,
            tick_size=_DEFAULT_SYMBOL_INFO.tick_size,
            max_leverage=_DEFAULT_SYMBOL_INFO.max_leverage,
            maker_fee_bps=_DEFAULT_SYMBOL_INFO.maker_fee_bps,
            taker_fee_bps=_DEFAULT_SYMBOL_INFO.taker_fee_bps,
            margin_rate=_DEFAULT_SYMBOL_INFO.margin_rate,
        )

    async def get_account_info(self) -> AccountInfo:
        return AccountInfo(
            account_id="MOCK-ACCOUNT-001",
            currency="USDT",
            balances=(_DEFAULT_BALANCE,),
        )

    # ── Streaming updates ──────────────────────────────────────────────────────

    async def stream_order_updates(self) -> AsyncIterator[OrderUpdate]:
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
