"""FastAPI application for the TradingView webhook gateway."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import structlog
from fastapi import FastAPI, HTTPException, Request

from smc_platform.shared.domain.precision import configure_decimal_context

from .config import LiveServiceConfig
from .dto import PineAlertPayload, PipelineResult
from .orchestrator import LiveTradingOrchestrator, build_orchestrator

log = structlog.get_logger(__name__)


def create_app(
    config: LiveServiceConfig, *, orchestrator: LiveTradingOrchestrator | None = None
) -> FastAPI:
    """Build the FastAPI app for the live trading gateway.

    Args:
        config: Live-service configuration.
        orchestrator: Optional pre-built orchestrator (tests inject mocks).

    Returns:
        Configured FastAPI application with lifespan wiring.
    """
    live_orchestrator = orchestrator

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_decimal_context()
        nonlocal live_orchestrator
        if live_orchestrator is None:
            live_orchestrator = build_orchestrator(config)
        await live_orchestrator.start()
        app.state.orchestrator = live_orchestrator
        app.state.config = config
        log.info("gateway_app_started", host=config.gateway.host, port=config.gateway.port)
        try:
            yield
        finally:
            await live_orchestrator.shutdown()
            log.info("gateway_app_stopped")

    app = FastAPI(title="SMC Live Gateway", lifespan=lifespan)

    @app.post("/webhook/tradingview", status_code=202, response_model=PipelineResult)  # type: ignore[misc]
    async def tradingview_webhook(body: PineAlertPayload, request: Request) -> PipelineResult:
        """Accept a TradingView Pine alert and dispatch the live pipeline."""
        cfg: LiveServiceConfig = request.app.state.config
        expected = cfg.gateway.webhook_passphrase.get_secret_value()
        if body.passphrase != expected:
            raise HTTPException(status_code=401, detail="invalid passphrase")

        orchestrator: LiveTradingOrchestrator = request.app.state.orchestrator
        result = await orchestrator.handle_alert(body)
        if result.outcome == "DUPLICATE":
            raise HTTPException(status_code=409, detail=result.model_dump())
        if result.outcome == "INVALID":
            raise HTTPException(status_code=422, detail=result.model_dump())
        return result

    @app.get("/health")  # type: ignore[misc]
    async def health(request: Request) -> dict[str, Any]:
        """Liveness probe — reports broker connectivity."""
        orchestrator: LiveTradingOrchestrator = request.app.state.orchestrator
        broker_connected = orchestrator.broker_connected
        return {
            "status": "ok",
            "symbol": config.initial_symbol,
            "broker_connected": broker_connected,
        }

    return app
