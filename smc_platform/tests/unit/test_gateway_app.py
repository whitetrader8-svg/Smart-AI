"""Integration tests for the FastAPI live gateway."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from decimal import Decimal

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr

from smc_platform.services.execution_service.config import ExecutionConfig
from smc_platform.services.gateway_service.app import create_app
from smc_platform.services.gateway_service.config import GatewayConfig, LiveServiceConfig
from smc_platform.services.gateway_service.orchestrator import build_orchestrator
from smc_platform.services.risk_service.config import RiskConfig
from smc_platform.services.signal_service.memory.config import StructureMemoryConfig
from smc_platform.services.signal_service.signal_engine.config import SignalEngineConfig
from smc_platform.tests.mocks.mock_broker import MockBrokerProvider

_NOW = datetime(2026, 6, 11, 12, 0, tzinfo=UTC)
_PASSPHRASE = "test-secret"


def _live_config() -> LiveServiceConfig:
    return LiveServiceConfig(
        initial_symbol="BTCUSDT",
        gateway=GatewayConfig(
            webhook_passphrase=SecretStr(_PASSPHRASE),
            allowed_symbols=frozenset({"BTCUSDT"}),
        ),
        signal_engine=SignalEngineConfig(  # type: ignore[call-arg]
            signal_threshold=Decimal("0.1"),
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
            fill_timeout_seconds=0.1,
        ),
    )


def _alert_body(*, alert_id: str = "alert-1", passphrase: str = _PASSPHRASE) -> dict[str, str]:
    return {
        "passphrase": passphrase,
        "alert_id": alert_id,
        "symbol": "BTCUSDT",
        "timeframe": "15m",
        "event_type": "OB_BULL",
        "formed_at": _NOW.isoformat().replace("+00:00", "Z"),
        "confirmed_at": _NOW.isoformat().replace("+00:00", "Z"),
        "current_price": "50050",
        "current_atr": "120.5",
        "structure_id": "OB_BULL:BTCUSDT:15m:abc",
        "price_high": "50100",
        "price_low": "49900",
        "impulse_atr_ratio": "2.1",
        "originated_bos_id": "BOS_BULL:BTCUSDT:15m:xyz",
    }


@pytest.fixture
def app() -> FastAPI:
    config = _live_config()
    broker = MockBrokerProvider(live_order_stream=True)
    orchestrator = build_orchestrator(config, broker=broker, initial_equity=Decimal("100000"))
    return create_app(config, orchestrator=orchestrator)


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[AsyncClient]:
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac


class TestGatewayApp:
    async def test_health(self, client: AsyncClient) -> None:
        response = await client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"

    async def test_webhook_invalid_passphrase(self, client: AsyncClient) -> None:
        response = await client.post(
            "/webhook/tradingview",
            json=_alert_body(passphrase="wrong"),
        )
        assert response.status_code == 401

    async def test_webhook_accepted(self, client: AsyncClient) -> None:
        response = await client.post("/webhook/tradingview", json=_alert_body())
        assert response.status_code == 202
        body = response.json()
        assert body["outcome"] == "EXECUTING"
        assert body["reservation_id"] is not None

    async def test_webhook_duplicate_alert(self, client: AsyncClient) -> None:
        first = await client.post("/webhook/tradingview", json=_alert_body(alert_id="dup"))
        second = await client.post("/webhook/tradingview", json=_alert_body(alert_id="dup"))
        assert first.status_code == 202
        assert second.status_code == 409

    async def test_webhook_invalid_payload(self, client: AsyncClient) -> None:
        body = _alert_body()
        body["symbol"] = "ETHUSDT"
        response = await client.post("/webhook/tradingview", json=body)
        assert response.status_code == 422
