"""Unit tests for LiveTradingOrchestrator — full webhook pipeline."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from decimal import Decimal

from pydantic import SecretStr

from smc_platform.services.execution_service.config import ExecutionConfig
from smc_platform.services.gateway_service.config import GatewayConfig, LiveServiceConfig
from smc_platform.services.gateway_service.dto import PineAlertPayload
from smc_platform.services.gateway_service.orchestrator import build_orchestrator
from smc_platform.services.risk_service.config import RiskConfig
from smc_platform.services.signal_service.memory.config import StructureMemoryConfig
from smc_platform.services.signal_service.signal_engine.config import SignalEngineConfig
from smc_platform.shared.domain.enums import OrderStatus
from smc_platform.shared.interfaces.dto import Balance, OrderUpdate
from smc_platform.tests.mocks.mock_broker import MockBrokerProvider

_NOW = datetime(2026, 6, 11, 12, 0, tzinfo=UTC)
_PASSPHRASE = "test-secret"


def _live_config() -> LiveServiceConfig:
    return LiveServiceConfig(
        initial_symbol="BTCUSDT",
        gateway=GatewayConfig(
            webhook_passphrase=SecretStr(_PASSPHRASE),
            allowed_symbols=frozenset({"BTCUSDT"}),
            alert_dedup_ttl_seconds=3600,
        ),
        signal_engine=SignalEngineConfig(  # type: ignore[call-arg]
            signal_threshold=Decimal("0.1"),
            min_rr=Decimal("1.5"),
            session_utc_ranges=[(0, 24)],
            require_htf_alignment=False,
        ),
        memory=StructureMemoryConfig(enable_snapshots=False),  # type: ignore[call-arg]
        risk=RiskConfig(
            reconcile_on_startup=False,
            max_position_per_symbol_pct=Decimal("1.0"),
            max_leverage_clamp=Decimal("10"),
        ),
        execution=ExecutionConfig(
            api_key=SecretStr("k"),
            api_secret=SecretStr("s"),
            fill_timeout_seconds=5.0,
        ),
    )


def _alert(alert_id: str = "alert-1") -> PineAlertPayload:
    return PineAlertPayload(
        passphrase=_PASSPHRASE,
        alert_id=alert_id,
        symbol="BTCUSDT",
        timeframe="15m",
        event_type="OB_BULL",
        formed_at=_NOW,
        confirmed_at=_NOW,
        current_price=Decimal("50050"),
        current_atr=Decimal("120.5"),
        structure_id="OB_BULL:BTCUSDT:15m:abc",
        price_high=Decimal("50100"),
        price_low=Decimal("49900"),
        impulse_atr_ratio=Decimal("2.1"),
        originated_bos_id="BOS_BULL:BTCUSDT:15m:xyz",
    )


def _fill_update(client_order_id: str) -> OrderUpdate:
    return OrderUpdate(
        order_id=client_order_id,
        status=OrderStatus.FILLED,
        timestamp=_NOW,
        filled_quantity=Decimal("0.001"),
        average_price=Decimal("50050"),
    )


async def _push_fill_when_tracked(
    orchestrator: object,
    broker: MockBrokerProvider,
    client_order_id: str,
) -> None:
    for _ in range(500):
        record = orchestrator.execution.order_manager.get(client_order_id)  # type: ignore[attr-defined]
        if record is not None and record.broker_order_id is not None:
            break
        await asyncio.sleep(0)
    broker.push_order_update(_fill_update(client_order_id))


class TestLiveOrchestrator:
    async def test_happy_path_dispatches_execution_in_background(self) -> None:
        broker = MockBrokerProvider(live_order_stream=True)
        orchestrator = build_orchestrator(
            _live_config(),
            broker=broker,
            initial_equity=Decimal("100000"),
        )
        await orchestrator.start()
        try:
            result = await orchestrator.handle_alert(_alert())
            assert result.reservation_id is not None
            pusher = asyncio.create_task(
                _push_fill_when_tracked(orchestrator, broker, result.reservation_id)
            )
            await orchestrator.wait_for_background_tasks()
            await pusher
        finally:
            await orchestrator.shutdown()

        assert result.outcome == "EXECUTING"
        assert result.signal_id is not None
        assert broker.protective_params

    async def test_duplicate_alert_rejected(self) -> None:
        broker = MockBrokerProvider(live_order_stream=True)
        orchestrator = build_orchestrator(
            _live_config(), broker=broker, initial_equity=Decimal("100000")
        )
        await orchestrator.start()
        try:
            first = await orchestrator.handle_alert(_alert("dup-1"))
            second = await orchestrator.handle_alert(_alert("dup-1"))
        finally:
            await orchestrator.shutdown()
        assert first.outcome == "EXECUTING"
        assert second.outcome == "DUPLICATE"

    async def test_invalid_symbol_returns_invalid(self) -> None:
        broker = MockBrokerProvider(live_order_stream=True)
        orchestrator = build_orchestrator(
            _live_config(), broker=broker, initial_equity=Decimal("100000")
        )
        await orchestrator.start()
        try:
            payload = _alert().model_copy(update={"symbol": "ETHUSDT"})
            result = await orchestrator.handle_alert(payload)
        finally:
            await orchestrator.shutdown()
        assert result.outcome == "INVALID"

    async def test_risk_rejection_when_equity_too_low(self) -> None:
        broker = MockBrokerProvider(
            live_order_stream=True,
            balance=Balance(
                currency="USDT",
                available=Decimal("1"),
                locked=Decimal("0"),
                total=Decimal("1"),
            ),
        )
        orchestrator = build_orchestrator(
            _live_config(), broker=broker, initial_equity=Decimal("1")
        )
        await orchestrator.start()
        try:
            result = await orchestrator.handle_alert(_alert("low-equity"))
        finally:
            await orchestrator.shutdown()
        assert result.outcome == "RISK_REJECTED"
        assert result.reject_reason is not None
