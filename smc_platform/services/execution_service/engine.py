"""ExecutionEngine — converts approved risk intents into broker orders.

Flow per :meth:`ExecutionEngine.submit`:

1. Convert the risk-intent ``Order`` (LONG/SHORT + SL/TP) into a broker-side
   domain ``Order`` (BUY/SELL market entry).
2. Register it with the :class:`OrderManager` state machine, then place it
   via the :class:`BrokerProvider` — protected (TP/SL attached) when the
   broker supports it.
3. Wait for a terminal state driven by the background WebSocket consumer.
4. Close the risk loop: ``confirm_executed`` on any fill (full or partial),
   ``cancel_reservation`` on rejection, cancellation, or fill timeout.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import suppress
from datetime import UTC, datetime

import structlog

from smc_platform.services.risk_service.dto import Order as RiskOrder
from smc_platform.shared.domain.enums import OrderStatus, OrderType, Side, TimeInForce
from smc_platform.shared.domain.order import Order
from smc_platform.shared.interfaces.broker import BrokerProvider
from smc_platform.shared.interfaces.dto import OrderUpdate
from smc_platform.shared.interfaces.exceptions import ProviderConnectionError, ProviderError

from .config import ExecutionConfig
from .dto import ExecutionReport, TrackedOrder
from .exceptions import FillTimeoutError
from .interfaces import ReservationLifecycle, SupportsProtectiveOrders
from .order_manager import OrderManager

log = structlog.get_logger(__name__)

_STREAM_RESTART_DELAY_SECONDS = 1.0


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _to_domain_order(risk_order: RiskOrder, now: datetime) -> Order:
    """Convert a risk-intent order into a broker-side market order."""
    side = Side.BUY if risk_order.direction == "LONG" else Side.SELL
    return Order(
        order_id=risk_order.order_id,
        symbol=risk_order.symbol,
        side=side,
        order_type=OrderType.MARKET,
        quantity=risk_order.size,
        price=None,
        stop_price=None,
        time_in_force=TimeInForce.GTC,
        status=OrderStatus.PENDING,
        created_at=now,
        updated_at=now,
    )


class ExecutionEngine:
    """Order submission orchestrator with WS-driven fill confirmation.

    Args:
        broker: Order-execution backend.
        risk: Reservation lifecycle callbacks (typically ``RiskManager``).
        config: Execution configuration.
        order_manager: Injectable state machine; a fresh one is created
            when omitted.
        clock: Injectable UTC clock for deterministic tests.
    """

    def __init__(
        self,
        *,
        broker: BrokerProvider,
        risk: ReservationLifecycle,
        config: ExecutionConfig,
        order_manager: OrderManager | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._broker = broker
        self._risk = risk
        self._config = config
        self._clock = clock or _utc_now
        self._orders = order_manager or OrderManager(clock=self._clock)
        self._shutdown_event = asyncio.Event()
        self._update_task: asyncio.Task[None] | None = None

    @property
    def order_manager(self) -> OrderManager:
        """The underlying order state machine."""
        return self._orders

    # ── Lifecycle ──────────────────────────────────────────────────────────

    async def start(self) -> None:
        """Launch the background order-update consumer."""
        if self._update_task is not None:
            return
        self._shutdown_event.clear()
        self._update_task = asyncio.create_task(
            self._order_update_loop(), name="execution-order-updates"
        )
        log.info("execution_engine_started")

    async def shutdown(self) -> None:
        """Stop the background consumer and release resources."""
        self._shutdown_event.set()
        if self._update_task is not None:
            self._update_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._update_task
            self._update_task = None
        log.info("execution_engine_stopped")

    # ── Submission ─────────────────────────────────────────────────────────

    async def submit(self, risk_order: RiskOrder, reservation_id: str) -> ExecutionReport:
        """Execute an approved risk order and settle its reservation.

        Args:
            risk_order: Approved order intent from ``RiskManager.evaluate``.
            reservation_id: Pending reservation id from the same decision.

        Returns:
            :class:`ExecutionReport` describing the final outcome.  Broker
            failures are folded into the report (reservation released);
            they are not re-raised.
        """
        submitted_at = self._clock()
        order = _to_domain_order(risk_order, submitted_at)
        record = await self._orders.track(order, reservation_id)

        try:
            if isinstance(self._broker, SupportsProtectiveOrders):
                result = await self._broker.place_order_protected(
                    order,
                    take_profit=risk_order.take_profit,
                    stop_loss=risk_order.stop_loss,
                )
            else:
                result = await self._broker.place_order(order)
        except ProviderError as exc:
            log.exception(
                "order_placement_failed",
                order_id=order.order_id,
                symbol=order.symbol,
                reservation_id=reservation_id,
            )
            reason = f"PLACEMENT_FAILED:{type(exc).__name__}"
            record = await self._orders.mark_rejected(order.order_id, reason)
            await self._risk.cancel_reservation(reservation_id, reason)
            return self._report(record, submitted_at=submitted_at, failure_reason=reason)

        record = await self._orders.register_broker_id(order.order_id, result.order_id)
        await self._orders.apply_update(
            OrderUpdate(
                order_id=result.order_id,
                status=result.status,
                timestamp=self._clock(),
            )
        )
        log.info(
            "order_placed",
            order_id=order.order_id,
            broker_order_id=result.order_id,
            symbol=order.symbol,
        )

        try:
            record = await self._orders.await_terminal(
                order.order_id, timeout_seconds=self._config.fill_timeout_seconds
            )
        except FillTimeoutError:
            log.warning(
                "order_fill_timeout",
                order_id=order.order_id,
                broker_order_id=result.order_id,
                timeout_seconds=self._config.fill_timeout_seconds,
            )
            await self._broker.cancel_order(result.order_id)
            record = self._record(order.order_id)
            if record.filled_quantity == 0 and record.status is not OrderStatus.FILLED:
                await self._risk.cancel_reservation(reservation_id, "FILL_TIMEOUT")
                return self._report(
                    record, submitted_at=submitted_at, failure_reason="FILL_TIMEOUT"
                )
            # A fill raced the cancel — fall through and confirm what filled.

        return await self._settle(record, risk_order, reservation_id, submitted_at)

    # ── Internals ──────────────────────────────────────────────────────────

    async def _settle(
        self,
        record: TrackedOrder,
        risk_order: RiskOrder,
        reservation_id: str,
        submitted_at: datetime,
    ) -> ExecutionReport:
        """Close the risk loop for a terminal (or timed-out partial) order."""
        if record.status is OrderStatus.FILLED or record.filled_quantity > 0:
            actual_quantity = (
                record.filled_quantity if record.filled_quantity > 0 else record.quantity
            )
            actual_entry_price = record.average_price or risk_order.entry_price
            await self._risk.confirm_executed(
                reservation_id,
                position_id=record.broker_order_id or record.client_order_id,
                actual_quantity=actual_quantity,
                actual_entry_price=actual_entry_price,
                opened_at=record.updated_at,
            )
            log.info(
                "execution_confirmed",
                order_id=record.client_order_id,
                reservation_id=reservation_id,
                filled_quantity=str(actual_quantity),
                average_price=str(actual_entry_price),
            )
            failure = None if record.status is OrderStatus.FILLED else "PARTIAL_FILL"
            return self._report(record, submitted_at=submitted_at, failure_reason=failure)

        reason = f"ORDER_{record.status.value}"
        await self._risk.cancel_reservation(reservation_id, reason)
        log.info(
            "execution_reservation_cancelled",
            order_id=record.client_order_id,
            reservation_id=reservation_id,
            reason=reason,
        )
        return self._report(record, submitted_at=submitted_at, failure_reason=reason)

    async def _order_update_loop(self) -> None:
        """Consume broker order updates and feed the state machine."""
        log.info("order_update_loop_started")
        try:
            while not self._shutdown_event.is_set():
                try:
                    stream = await self._broker.stream_order_updates()
                    async for update in stream:
                        await self._orders.apply_update(update)
                except ProviderConnectionError:
                    log.exception("order_update_stream_disconnected")
                if not self._shutdown_event.is_set():
                    log.warning("order_update_stream_ended_restarting")
                    await asyncio.sleep(_STREAM_RESTART_DELAY_SECONDS)
        finally:
            log.info("order_update_loop_stopped")

    def _record(self, client_order_id: str) -> TrackedOrder:
        record = self._orders.get(client_order_id)
        assert record is not None  # tracked at the top of submit()
        return record

    def _report(
        self,
        record: TrackedOrder,
        *,
        submitted_at: datetime,
        failure_reason: str | None = None,
    ) -> ExecutionReport:
        return ExecutionReport(
            client_order_id=record.client_order_id,
            broker_order_id=record.broker_order_id,
            reservation_id=record.reservation_id,
            status=record.status,
            filled_quantity=record.filled_quantity,
            average_price=record.average_price,
            submitted_at=submitted_at,
            completed_at=self._clock(),
            failure_reason=failure_reason,
        )
