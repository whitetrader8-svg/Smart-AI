"""Unit tests for ExecutionEngine — submission, fills, rejections, timeouts."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from decimal import Decimal

import pytest
from pydantic import SecretStr

from smc_platform.services.execution_service.config import (
    ENV_API_KEY,
    ENV_API_SECRET,
    ExecutionConfig,
)
from smc_platform.services.execution_service.engine import ExecutionEngine, _to_domain_order
from smc_platform.services.risk_service.dto import Order as RiskOrder
from smc_platform.shared.domain.enums import OrderStatus, OrderType, Side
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
from smc_platform.shared.interfaces.exceptions import (
    AuthenticationError,
    OrderRejectedError,
    ProviderConnectionError,
)
from smc_platform.tests.mocks.mock_broker import MockBrokerProvider

_NOW = datetime(2026, 6, 11, 12, 0, tzinfo=UTC)
_CLIENT_ID = "ORD:SIG-1:abcdef0123456789"
_BROKER_ID = "BROKER-000001"


def _config(fill_timeout_seconds: float = 2.0) -> ExecutionConfig:
    return ExecutionConfig(
        api_key=SecretStr("test-key"),
        api_secret=SecretStr("test-secret"),
        fill_timeout_seconds=fill_timeout_seconds,
    )


def _risk_order(direction: str = "LONG") -> RiskOrder:
    return RiskOrder(
        order_id=_CLIENT_ID,
        symbol="BTCUSDT",
        direction=direction,  # type: ignore[arg-type]
        size=Decimal("0.5"),
        notional=Decimal("25000"),
        entry_price=Decimal("50000"),
        stop_loss=Decimal("49000"),
        take_profit=Decimal("53000"),
        risk_amount=Decimal("500"),
        risk_pct_of_equity=Decimal("0.005"),
        signal_id="SIG-1",
        created_at=_NOW,
    )


def _update(
    status: OrderStatus,
    *,
    filled: Decimal = Decimal("0"),
    avg_price: Decimal | None = None,
) -> OrderUpdate:
    return OrderUpdate(
        order_id=_CLIENT_ID,
        status=status,
        timestamp=_NOW,
        filled_quantity=filled,
        average_price=avg_price,
    )


class FakeRiskManager:
    """Records reservation lifecycle calls."""

    def __init__(self) -> None:
        self.confirmed: list[dict[str, object]] = []
        self.cancelled: list[tuple[str, str]] = []

    async def confirm_executed(
        self,
        reservation_id: str,
        *,
        position_id: str,
        actual_quantity: Decimal,
        actual_entry_price: Decimal,
        opened_at: datetime | None = None,
    ) -> object:
        self.confirmed.append(
            {
                "reservation_id": reservation_id,
                "position_id": position_id,
                "actual_quantity": actual_quantity,
                "actual_entry_price": actual_entry_price,
                "opened_at": opened_at,
            }
        )
        return object()

    async def cancel_reservation(self, reservation_id: str, reason: str) -> None:
        self.cancelled.append((reservation_id, reason))


class UnprotectedBroker(BrokerProvider):
    """Delegating wrapper without the protective-order capability."""

    def __init__(self, inner: MockBrokerProvider) -> None:
        self._inner = inner

    @property
    def is_connected(self) -> bool:
        return self._inner.is_connected

    async def ping(self) -> float:
        return await self._inner.ping()

    async def last_heartbeat_at(self) -> datetime:
        return await self._inner.last_heartbeat_at()

    async def is_short_allowed(self, symbol: str) -> bool:
        return await self._inner.is_short_allowed(symbol)

    async def place_order(self, order: Order) -> OrderResult:
        return await self._inner.place_order(order)

    async def cancel_order(self, order_id: str) -> bool:
        return await self._inner.cancel_order(order_id)

    async def amend_order(self, order_id: str, **kwargs: object) -> bool:
        return await self._inner.amend_order(order_id, **kwargs)

    async def get_order(self, order_id: str) -> Order | None:
        return await self._inner.get_order(order_id)

    async def get_open_orders(self, symbol: str | None = None) -> list[Order]:
        return await self._inner.get_open_orders(symbol)

    async def get_positions(self, symbol: str | None = None) -> list[Position]:
        return await self._inner.get_positions(symbol)

    async def get_balance(self) -> Balance:
        return await self._inner.get_balance()

    async def get_symbol_info(self, symbol: str) -> SymbolInfo:
        return await self._inner.get_symbol_info(symbol)

    async def get_account_info(self) -> AccountInfo:
        return await self._inner.get_account_info()

    async def stream_order_updates(self) -> AsyncIterator[OrderUpdate]:
        return await self._inner.stream_order_updates()

    async def stream_position_updates(self) -> AsyncIterator[PositionUpdate]:
        return await self._inner.stream_position_updates()


async def _push_when_tracked(
    engine: ExecutionEngine,
    broker: MockBrokerProvider,
    updates: list[OrderUpdate],
) -> None:
    """Wait until the order is placed, then feed scripted updates."""
    for _ in range(1000):
        record = engine.order_manager.get(_CLIENT_ID)
        if record is not None and record.broker_order_id is not None:
            break
        await asyncio.sleep(0)
    for update in updates:
        broker.push_order_update(update)


# ════════════════════════════════════════════════════════════════════════════
# Group 0: Configuration
# ════════════════════════════════════════════════════════════════════════════


class TestExecutionConfig:
    def test_testnet_urls_by_default(self) -> None:
        config = _config()
        assert config.testnet is True
        assert config.rest_base_url == "https://api-testnet.bybit.com"
        assert config.ws_private_url == "wss://stream-testnet.bybit.com/v5/private"

    def test_mainnet_urls_when_disabled(self) -> None:
        config = ExecutionConfig(api_key=SecretStr("k"), api_secret=SecretStr("s"), testnet=False)
        assert config.rest_base_url == "https://api.bybit.com"
        assert config.ws_private_url == "wss://stream.bybit.com/v5/private"

    def test_from_env_reads_credentials(self) -> None:
        config = ExecutionConfig.from_env(
            env={ENV_API_KEY: "env-key", ENV_API_SECRET: "env-secret"},
            fill_timeout_seconds=5.0,
        )
        assert config.api_key.get_secret_value() == "env-key"
        assert config.api_secret.get_secret_value() == "env-secret"
        assert config.fill_timeout_seconds == 5.0

    def test_from_env_missing_credentials_raises(self) -> None:
        with pytest.raises(AuthenticationError):
            ExecutionConfig.from_env(env={ENV_API_KEY: "only-key"})

    def test_secrets_not_exposed_in_repr(self) -> None:
        config = _config()
        assert "test-secret" not in repr(config)
        assert "test-key" not in repr(config)


# ════════════════════════════════════════════════════════════════════════════
# Group 1: Intent conversion
# ════════════════════════════════════════════════════════════════════════════


class TestIntentConversion:
    def test_long_becomes_buy_market(self) -> None:
        order = _to_domain_order(_risk_order("LONG"), _NOW)
        assert order.side is Side.BUY
        assert order.order_type is OrderType.MARKET
        assert order.quantity == Decimal("0.5")
        assert order.order_id == _CLIENT_ID
        assert order.status is OrderStatus.PENDING

    def test_short_becomes_sell(self) -> None:
        assert _to_domain_order(_risk_order("SHORT"), _NOW).side is Side.SELL


# ════════════════════════════════════════════════════════════════════════════
# Group 2: Submission outcomes
# ════════════════════════════════════════════════════════════════════════════


class TestSubmit:
    async def test_full_fill_confirms_reservation(self) -> None:
        broker = MockBrokerProvider(live_order_stream=True)
        risk = FakeRiskManager()
        engine = ExecutionEngine(broker=broker, risk=risk, config=_config())
        await engine.start()
        try:
            pusher = asyncio.create_task(
                _push_when_tracked(
                    engine,
                    broker,
                    [
                        _update(OrderStatus.PARTIALLY_FILLED, filled=Decimal("0.2")),
                        _update(
                            OrderStatus.FILLED,
                            filled=Decimal("0.5"),
                            avg_price=Decimal("50010"),
                        ),
                    ],
                )
            )
            report = await engine.submit(_risk_order(), _CLIENT_ID)
            await pusher
        finally:
            await engine.shutdown()

        assert report.status is OrderStatus.FILLED
        assert report.filled_quantity == Decimal("0.5")
        assert report.average_price == Decimal("50010")
        assert report.broker_order_id == _BROKER_ID
        assert report.failure_reason is None
        assert risk.cancelled == []
        assert len(risk.confirmed) == 1
        confirmation = risk.confirmed[0]
        assert confirmation["reservation_id"] == _CLIENT_ID
        assert confirmation["position_id"] == _BROKER_ID
        assert confirmation["actual_quantity"] == Decimal("0.5")
        assert confirmation["actual_entry_price"] == Decimal("50010")
        # TP/SL were attached to the entry order.
        assert broker.protective_params[_CLIENT_ID] == (Decimal("53000"), Decimal("49000"))
        assert _CLIENT_ID in str(report)

    async def test_unprotected_broker_falls_back_to_plain_placement(self) -> None:
        inner = MockBrokerProvider(live_order_stream=True)
        broker = UnprotectedBroker(inner)
        risk = FakeRiskManager()
        engine = ExecutionEngine(broker=broker, risk=risk, config=_config())
        await engine.start()
        try:
            pusher = asyncio.create_task(
                _push_when_tracked(
                    engine,
                    inner,
                    [_update(OrderStatus.FILLED, filled=Decimal("0.5"))],
                )
            )
            report = await engine.submit(_risk_order(), _CLIENT_ID)
            await pusher
        finally:
            await engine.shutdown()
        assert report.status is OrderStatus.FILLED
        assert inner.protective_params == {}
        # No average price in updates → falls back to the sizer entry price.
        assert risk.confirmed[0]["actual_entry_price"] == Decimal("50000")

    async def test_placement_failure_cancels_reservation(self) -> None:
        broker = MockBrokerProvider(live_order_stream=True)
        broker.fail_next_place_order(OrderRejectedError("margin", reason="110007"))
        risk = FakeRiskManager()
        engine = ExecutionEngine(broker=broker, risk=risk, config=_config())
        await engine.start()
        try:
            report = await engine.submit(_risk_order(), _CLIENT_ID)
        finally:
            await engine.shutdown()
        assert report.status is OrderStatus.REJECTED
        assert report.broker_order_id is None
        assert report.failure_reason == "PLACEMENT_FAILED:OrderRejectedError"
        assert risk.confirmed == []
        assert risk.cancelled == [(_CLIENT_ID, "PLACEMENT_FAILED:OrderRejectedError")]

    async def test_broker_rejection_cancels_reservation(self) -> None:
        broker = MockBrokerProvider(live_order_stream=True)
        risk = FakeRiskManager()
        engine = ExecutionEngine(broker=broker, risk=risk, config=_config())
        await engine.start()
        try:
            pusher = asyncio.create_task(
                _push_when_tracked(engine, broker, [_update(OrderStatus.REJECTED)])
            )
            report = await engine.submit(_risk_order(), _CLIENT_ID)
            await pusher
        finally:
            await engine.shutdown()
        assert report.status is OrderStatus.REJECTED
        assert report.failure_reason == "ORDER_REJECTED"
        assert risk.confirmed == []
        assert risk.cancelled == [(_CLIENT_ID, "ORDER_REJECTED")]

    async def test_partial_fill_then_cancel_confirms_partial(self) -> None:
        broker = MockBrokerProvider(live_order_stream=True)
        risk = FakeRiskManager()
        engine = ExecutionEngine(broker=broker, risk=risk, config=_config())
        await engine.start()
        try:
            pusher = asyncio.create_task(
                _push_when_tracked(
                    engine,
                    broker,
                    [
                        _update(
                            OrderStatus.PARTIALLY_FILLED,
                            filled=Decimal("0.2"),
                            avg_price=Decimal("50005"),
                        ),
                        _update(
                            OrderStatus.CANCELLED,
                            filled=Decimal("0.2"),
                            avg_price=Decimal("50005"),
                        ),
                    ],
                )
            )
            report = await engine.submit(_risk_order(), _CLIENT_ID)
            await pusher
        finally:
            await engine.shutdown()
        assert report.status is OrderStatus.CANCELLED
        assert report.failure_reason == "PARTIAL_FILL"
        assert risk.cancelled == []
        assert risk.confirmed[0]["actual_quantity"] == Decimal("0.2")
        assert risk.confirmed[0]["actual_entry_price"] == Decimal("50005")

    async def test_fill_timeout_cancels_order_and_reservation(self) -> None:
        broker = MockBrokerProvider(live_order_stream=True)
        risk = FakeRiskManager()
        engine = ExecutionEngine(broker=broker, risk=risk, config=_config(0.05))
        await engine.start()
        try:
            report = await engine.submit(_risk_order(), _CLIENT_ID)
        finally:
            await engine.shutdown()
        assert report.failure_reason == "FILL_TIMEOUT"
        assert report.status is OrderStatus.SUBMITTED
        assert broker.cancel_requests == [_BROKER_ID]
        assert risk.confirmed == []
        assert risk.cancelled == [(_CLIENT_ID, "FILL_TIMEOUT")]

    async def test_engine_start_is_idempotent(self) -> None:
        broker = MockBrokerProvider(live_order_stream=True)
        engine = ExecutionEngine(broker=broker, risk=FakeRiskManager(), config=_config())
        await engine.start()
        await engine.start()
        await engine.shutdown()
        await engine.shutdown()


# ════════════════════════════════════════════════════════════════════════════
# Group 3: Update loop resilience
# ════════════════════════════════════════════════════════════════════════════


class _FlakyStreamBroker(MockBrokerProvider):
    """First stream subscription fails; subsequent ones use the live queue."""

    def __init__(self) -> None:
        super().__init__(live_order_stream=True)
        self._stream_calls = 0

    async def stream_order_updates(self) -> AsyncIterator[OrderUpdate]:
        self._stream_calls += 1
        if self._stream_calls == 1:
            raise ProviderConnectionError("ws handshake failed")
        return await super().stream_order_updates()


class TestUpdateLoop:
    async def test_loop_reconnects_after_connection_error(self) -> None:
        broker = _FlakyStreamBroker()
        risk = FakeRiskManager()
        engine = ExecutionEngine(broker=broker, risk=risk, config=_config(5.0))
        await engine.start()
        try:
            pusher = asyncio.create_task(
                _push_when_tracked(
                    engine, broker, [_update(OrderStatus.FILLED, filled=Decimal("0.5"))]
                )
            )
            report = await engine.submit(_risk_order(), _CLIENT_ID)
            await pusher
        finally:
            await engine.shutdown()
        assert report.status is OrderStatus.FILLED
        assert broker._stream_calls >= 2

    async def test_loop_restarts_after_stream_end(self) -> None:
        broker = MockBrokerProvider(live_order_stream=True)
        risk = FakeRiskManager()
        engine = ExecutionEngine(broker=broker, risk=risk, config=_config())
        await engine.start()
        try:
            broker.end_order_updates()  # first stream terminates immediately
            pusher = asyncio.create_task(
                _push_when_tracked(
                    engine, broker, [_update(OrderStatus.FILLED, filled=Decimal("0.5"))]
                )
            )
            report = await engine.submit(_risk_order(), _CLIENT_ID)
            await pusher
        finally:
            await engine.shutdown()
        assert report.status is OrderStatus.FILLED
        assert len(risk.confirmed) == 1
