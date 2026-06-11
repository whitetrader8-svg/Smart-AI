"""Live trading orchestrator — wires Signal → Risk → Execution in-process."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import structlog

from smc_platform.services.execution_service.engine import ExecutionEngine
from smc_platform.services.execution_service.providers.bybit import BybitBrokerProvider
from smc_platform.services.risk_service import RiskManager
from smc_platform.services.risk_service.dto import Order as RiskOrder
from smc_platform.services.risk_service.persistence import FileBasedRiskStatePersistence
from smc_platform.services.signal_service.memory import StructureMemory
from smc_platform.services.signal_service.memory.repositories.in_memory import InMemoryRepository
from smc_platform.services.signal_service.signal_engine import SignalEngine
from smc_platform.services.signal_service.signal_engine.dto import NoTradeRecord
from smc_platform.shared.interfaces.broker import BrokerProvider
from smc_platform.shared.interfaces.exceptions import (
    DataValidationError,
    ProviderError,
    SymbolNotSupportedError,
)

from .alert_parser import to_smc_event
from .config import LiveServiceConfig
from .dto import PineAlertPayload, PipelineResult
from .market_data_adapter import BrokerBackedMarketDataProvider

log = structlog.get_logger(__name__)


def _utc_now() -> datetime:
    return datetime.now(UTC)


class LiveTradingOrchestrator:
    """In-process coordinator for the live TradingView → Bybit pipeline.

    Args:
        config: Aggregated live-service configuration.
        broker: Injectable broker (tests use ``MockBrokerProvider``).
        risk: Injectable risk manager.
        signal_engine: Injectable signal engine.
        memory: Injectable structure memory.
        execution: Injectable execution engine.
        clock: Injectable UTC clock.
    """

    def __init__(
        self,
        *,
        config: LiveServiceConfig,
        broker: BrokerProvider,
        risk: RiskManager,
        signal_engine: SignalEngine,
        memory: StructureMemory,
        execution: ExecutionEngine,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._config = config
        self._broker = broker
        self._risk = risk
        self._signal_engine = signal_engine
        self._memory = memory
        self._execution = execution
        self._clock = clock or _utc_now
        self._lock = asyncio.Lock()
        self._dedup: dict[str, datetime] = {}
        self._background_tasks: set[asyncio.Task[None]] = set()
        self._started = False

    @property
    def signal_engine(self) -> SignalEngine:
        return self._signal_engine

    @property
    def execution(self) -> ExecutionEngine:
        return self._execution

    @property
    def broker_connected(self) -> bool:
        return self._broker.is_connected

    # ── Lifecycle ──────────────────────────────────────────────────────────

    async def start(self) -> None:
        """Ping broker, seed equity, and start risk + execution background loops."""
        if self._started:
            return
        await self._broker.ping()
        balance = await self._broker.get_balance()
        await self._risk.update_equity(balance.total, balance.available)
        await self._risk.start()
        await self._execution.start()
        self._started = True
        log.info(
            "live_orchestrator_started",
            symbol=self._config.initial_symbol,
            equity=str(balance.total),
        )

    async def shutdown(self) -> None:
        """Stop background loops and release broker resources."""
        if not self._started:
            return
        for task in list(self._background_tasks):
            task.cancel()
        for task in list(self._background_tasks):
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._background_tasks.clear()
        await self._execution.shutdown()
        await self._risk.shutdown()
        if isinstance(self._broker, BybitBrokerProvider):
            await self._broker.aclose()
        self._started = False
        log.info("live_orchestrator_stopped")

    # ── Alert handling ───────────────────────────────────────────────────────

    async def handle_alert(self, payload: PineAlertPayload) -> PipelineResult:
        """Process one TradingView alert through signal, risk, and execution.

        Returns within the TradingView webhook timeout.  Approved orders are
        dispatched to :meth:`ExecutionEngine.submit` in a background task.
        """
        self._purge_expired_dedup()
        if payload.alert_id in self._dedup:
            return PipelineResult(
                alert_id=payload.alert_id,
                outcome="DUPLICATE",
                reject_reason="DUPLICATE_ALERT_ID",
                details={"seen_at": self._dedup[payload.alert_id].isoformat()},
            )

        async with self._lock:
            self._purge_expired_dedup()
            if payload.alert_id in self._dedup:
                return PipelineResult(
                    alert_id=payload.alert_id,
                    outcome="DUPLICATE",
                    reject_reason="DUPLICATE_ALERT_ID",
                )
            try:
                event = to_smc_event(
                    payload,
                    allowed_symbols=self._config.gateway.allowed_symbols,
                )
            except (DataValidationError, SymbolNotSupportedError) as exc:
                return PipelineResult(
                    alert_id=payload.alert_id,
                    outcome="INVALID",
                    reject_reason=type(exc).__name__,
                    details={"message": str(exc)},
                )

            await self._memory.apply(event)
            result = await self._signal_engine.process_event(
                event,
                current_price=payload.current_price,
                current_atr=payload.current_atr,
            )

            if isinstance(result, NoTradeRecord):
                self._dedup[payload.alert_id] = self._clock()
                return PipelineResult(
                    alert_id=payload.alert_id,
                    outcome="NO_TRADE",
                    reject_reason=result.reason.value,
                    details={"event_id": result.event_id, **result.details},
                )

            decision = await self._risk.evaluate(result)
            if decision.outcome != "APPROVED" or decision.order is None:
                reason = decision.reject_reason.value if decision.reject_reason else "REJECTED"
                self._dedup[payload.alert_id] = self._clock()
                return PipelineResult(
                    alert_id=payload.alert_id,
                    outcome="RISK_REJECTED",
                    signal_id=result.signal_id,
                    reject_reason=reason,
                    details=dict(decision.reject_details),
                )

            self._dedup[payload.alert_id] = self._clock()
            reservation_id = decision.reservation_id
            assert reservation_id is not None
            task = asyncio.create_task(
                self._execute(decision.order, reservation_id, result.signal_id),
                name=f"execute-{reservation_id}",
            )
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)
            log.info(
                "execution_dispatched",
                alert_id=payload.alert_id,
                signal_id=result.signal_id,
                reservation_id=reservation_id,
            )
            return PipelineResult(
                alert_id=payload.alert_id,
                outcome="EXECUTING",
                signal_id=result.signal_id,
                reservation_id=reservation_id,
            )

    async def wait_for_background_tasks(self) -> None:
        """Block until all dispatched execution tasks complete (test helper)."""
        while self._background_tasks:
            pending = list(self._background_tasks)
            await asyncio.gather(*pending, return_exceptions=True)

    # ── Internals ──────────────────────────────────────────────────────────

    async def _execute(
        self,
        order: RiskOrder,
        reservation_id: str,
        signal_id: str,
    ) -> None:
        try:
            report = await self._execution.submit(order, reservation_id)
            log.info(
                "background_execution_complete",
                signal_id=signal_id,
                reservation_id=reservation_id,
                status=report.status.value,
                failure_reason=report.failure_reason,
            )
        except ProviderError:
            log.exception(
                "background_execution_failed",
                signal_id=signal_id,
                reservation_id=reservation_id,
            )

    def _purge_expired_dedup(self) -> None:
        ttl = timedelta(seconds=self._config.gateway.alert_dedup_ttl_seconds)
        cutoff = self._clock() - ttl
        expired = [key for key, seen_at in self._dedup.items() if seen_at < cutoff]
        for key in expired:
            del self._dedup[key]


def build_orchestrator(
    config: LiveServiceConfig,
    *,
    broker: BrokerProvider | None = None,
    initial_equity: Decimal | None = None,
) -> LiveTradingOrchestrator:
    """Wire the live pipeline from a :class:`LiveServiceConfig`.

    Args:
        config: Live-service configuration.
        broker: Optional broker override for tests.
        initial_equity: Starting equity for ``RiskManager.build``; refreshed
            from the broker on :meth:`LiveTradingOrchestrator.start`.

    Returns:
        A fully wired :class:`LiveTradingOrchestrator` (not yet started).
    """
    live_broker = broker or BybitBrokerProvider(config.execution)
    market_data = BrokerBackedMarketDataProvider(live_broker)

    persistence = None
    if config.risk_persistence_path:
        persistence = FileBasedRiskStatePersistence(config.risk_persistence_path)

    equity = initial_equity if initial_equity is not None else Decimal("10000")
    risk = RiskManager.build(
        config=config.risk,
        broker=live_broker,
        market_data=market_data,
        initial_equity=equity,
        persistence=persistence,
    )
    repository = InMemoryRepository()
    memory = StructureMemory(
        config.initial_symbol,
        config.memory,
        repository,
    )
    signal_engine = SignalEngine(
        config.initial_symbol,
        config.signal_engine,
        memory,
    )
    execution = ExecutionEngine(
        broker=live_broker,
        risk=risk,
        config=config.execution,
    )
    return LiveTradingOrchestrator(
        config=config,
        broker=live_broker,
        risk=risk,
        signal_engine=signal_engine,
        memory=memory,
        execution=execution,
    )
