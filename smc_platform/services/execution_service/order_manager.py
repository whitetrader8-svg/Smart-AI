"""OrderManager — order lifecycle state machine (critical path).

Tracks every order submitted by the :class:`ExecutionEngine` from PENDING
through a terminal state, applying broker :class:`OrderUpdate` events under
an async lock.  The state machine is deliberately strict:

* transitions outside :data:`ALLOWED_TRANSITIONS` are ignored (stale or
  out-of-order WS delivery), never applied;
* ``filled_quantity`` is monotonically non-decreasing and never exceeds the
  order quantity;
* terminal states (FILLED / CANCELLED / REJECTED) absorb all further
  updates — replays are idempotent no-ops.

Updates are resolved through an alias map containing both the client
``order_id`` (Bybit ``orderLinkId``) and the broker-assigned id, so WS
events that race ahead of the REST acknowledgement still resolve.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from datetime import UTC, datetime

import structlog

from smc_platform.shared.domain.enums import OrderStatus
from smc_platform.shared.domain.order import Order
from smc_platform.shared.interfaces.dto import OrderUpdate

from .dto import TERMINAL_ORDER_STATUSES, TrackedOrder
from .exceptions import DuplicateOrderError, FillTimeoutError, UnknownOrderError

log = structlog.get_logger(__name__)

ALLOWED_TRANSITIONS: Mapping[OrderStatus, frozenset[OrderStatus]] = {
    OrderStatus.PENDING: frozenset(
        {
            OrderStatus.SUBMITTED,
            OrderStatus.PARTIALLY_FILLED,
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.REJECTED,
        }
    ),
    OrderStatus.SUBMITTED: frozenset(
        {
            OrderStatus.PARTIALLY_FILLED,
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.REJECTED,
        }
    ),
    # PARTIALLY_FILLED → PARTIALLY_FILLED is legal: each partial fill grows
    # the cumulative quantity.  A reject after partial execution is not a
    # state Bybit emits — only FILLED or CANCELLED close a partial.
    OrderStatus.PARTIALLY_FILLED: frozenset(
        {
            OrderStatus.PARTIALLY_FILLED,
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
        }
    ),
    OrderStatus.FILLED: frozenset(),
    OrderStatus.CANCELLED: frozenset(),
    OrderStatus.REJECTED: frozenset(),
}


def _utc_now() -> datetime:
    return datetime.now(UTC)


class OrderManager:
    """Async, lock-protected registry of in-flight order state.

    Args:
        clock: Injectable UTC clock for deterministic tests.
    """

    def __init__(self, clock: Callable[[], datetime] | None = None) -> None:
        self._clock = clock or _utc_now
        self._lock = asyncio.Lock()
        self._records: dict[str, TrackedOrder] = {}
        self._aliases: dict[str, str] = {}
        self._terminal_events: dict[str, asyncio.Event] = {}

    # ── Registration ───────────────────────────────────────────────────────

    async def track(self, order: Order, reservation_id: str) -> TrackedOrder:
        """Start tracking *order* in the PENDING state.

        Args:
            order: Domain order about to be submitted; its ``order_id`` is
                the client-side identifier.
            reservation_id: Risk reservation tied to this order.

        Returns:
            The initial :class:`TrackedOrder` snapshot.

        Raises:
            DuplicateOrderError: If the client ``order_id`` is already
                tracked (idempotency-key collision).
        """
        async with self._lock:
            if order.order_id in self._records:
                raise DuplicateOrderError(
                    f"order {order.order_id} is already tracked",
                    client_order_id=order.order_id,
                )
            now = self._clock()
            record = TrackedOrder(
                client_order_id=order.order_id,
                reservation_id=reservation_id,
                symbol=order.symbol,
                side=order.side,
                quantity=order.quantity,
                created_at=now,
                updated_at=now,
            )
            self._records[order.order_id] = record
            self._aliases[order.order_id] = order.order_id
            self._terminal_events[order.order_id] = asyncio.Event()
            log.info(
                "order_tracked",
                order_id=order.order_id,
                symbol=order.symbol,
                reservation_id=reservation_id,
            )
            return record

    async def register_broker_id(self, client_order_id: str, broker_order_id: str) -> TrackedOrder:
        """Attach the broker-assigned identifier to a tracked order.

        Args:
            client_order_id: Client-side identifier used at :meth:`track`.
            broker_order_id: Broker-assigned identifier from the placement
                acknowledgement.

        Returns:
            The updated :class:`TrackedOrder` snapshot.

        Raises:
            UnknownOrderError: If ``client_order_id`` is not tracked.
        """
        async with self._lock:
            record = self._records.get(client_order_id)
            if record is None:
                raise UnknownOrderError(
                    f"order {client_order_id} is not tracked",
                    order_id=client_order_id,
                )
            updated = record.model_copy(update={"broker_order_id": broker_order_id})
            self._records[client_order_id] = updated
            self._aliases[broker_order_id] = client_order_id
            return updated

    # ── Update application ─────────────────────────────────────────────────

    async def apply_update(self, update: OrderUpdate) -> TrackedOrder | None:
        """Apply a broker lifecycle event to the tracked order.

        Resolves ``update.order_id`` through the alias map (client or
        broker id).  Stale, duplicate, or invalid updates are ignored and
        the current snapshot is returned unchanged.

        Args:
            update: Broker order lifecycle event.

        Returns:
            The (possibly unchanged) :class:`TrackedOrder` snapshot, or
            None if the update does not resolve to a tracked order.
        """
        client_id = self._aliases.get(update.order_id)
        if client_id is None:
            log.warning("order_update_unresolved", update_order_id=update.order_id)
            return None
        async with self._lock:
            record = self._records[client_id]
            if record.is_terminal:
                log.debug(
                    "order_update_after_terminal_ignored",
                    order_id=client_id,
                    terminal_status=record.status.value,
                    update_status=update.status.value,
                )
                return record
            if update.status not in ALLOWED_TRANSITIONS[record.status]:
                log.warning(
                    "order_update_invalid_transition_ignored",
                    order_id=client_id,
                    current_status=record.status.value,
                    update_status=update.status.value,
                )
                return record
            if update.filled_quantity < record.filled_quantity:
                log.warning(
                    "order_update_stale_fill_ignored",
                    order_id=client_id,
                    current_filled=str(record.filled_quantity),
                    update_filled=str(update.filled_quantity),
                )
                return record
            if update.filled_quantity > record.quantity:
                log.warning(
                    "order_update_overfill_ignored",
                    order_id=client_id,
                    quantity=str(record.quantity),
                    update_filled=str(update.filled_quantity),
                )
                return record
            updated = record.model_copy(
                update={
                    "status": update.status,
                    "filled_quantity": update.filled_quantity,
                    "average_price": update.average_price or record.average_price,
                    "updated_at": update.timestamp,
                }
            )
            self._records[client_id] = updated
            log.info(
                "order_update_applied",
                order_id=client_id,
                status=updated.status.value,
                filled_quantity=str(updated.filled_quantity),
            )
            if updated.is_terminal:
                self._terminal_events[client_id].set()
            return updated

    async def mark_rejected(self, client_order_id: str, reason: str) -> TrackedOrder:
        """Force a tracked order into REJECTED (placement failure path).

        Idempotent: an already-terminal order is returned unchanged.

        Args:
            client_order_id: Client-side identifier.
            reason: Machine-readable rejection context.

        Returns:
            The :class:`TrackedOrder` snapshot.

        Raises:
            UnknownOrderError: If ``client_order_id`` is not tracked.
        """
        async with self._lock:
            record = self._records.get(client_order_id)
            if record is None:
                raise UnknownOrderError(
                    f"order {client_order_id} is not tracked",
                    order_id=client_order_id,
                )
            if record.is_terminal:
                return record
            updated = record.model_copy(
                update={
                    "status": OrderStatus.REJECTED,
                    "failure_reason": reason,
                    "updated_at": self._clock(),
                }
            )
            self._records[client_order_id] = updated
            self._terminal_events[client_order_id].set()
            log.info("order_marked_rejected", order_id=client_order_id, reason=reason)
            return updated

    # ── Queries ────────────────────────────────────────────────────────────

    async def await_terminal(self, client_order_id: str, timeout_seconds: float) -> TrackedOrder:
        """Block until the order reaches a terminal state.

        Args:
            client_order_id: Client-side identifier.
            timeout_seconds: Maximum wait.

        Returns:
            The terminal :class:`TrackedOrder` snapshot.

        Raises:
            UnknownOrderError: If ``client_order_id`` is not tracked.
            FillTimeoutError: If no terminal state arrives in time.
        """
        event = self._terminal_events.get(client_order_id)
        if event is None:
            raise UnknownOrderError(
                f"order {client_order_id} is not tracked",
                order_id=client_order_id,
            )
        try:
            await asyncio.wait_for(event.wait(), timeout=timeout_seconds)
        except TimeoutError:
            raise FillTimeoutError(
                f"order {client_order_id} not terminal after {timeout_seconds}s",
                client_order_id=client_order_id,
                timeout_seconds=timeout_seconds,
            ) from None
        return self._records[client_order_id]

    def get(self, client_order_id: str) -> TrackedOrder | None:
        """Return the snapshot for *client_order_id*, or None."""
        return self._records.get(client_order_id)

    def open_orders(self) -> tuple[TrackedOrder, ...]:
        """Return all tracked orders not yet in a terminal state."""
        return tuple(r for r in self._records.values() if r.status not in TERMINAL_ORDER_STATUSES)
