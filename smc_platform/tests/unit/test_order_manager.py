"""Unit + property tests for the OrderManager state machine (critical path)."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from decimal import Decimal

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from smc_platform.services.execution_service.dto import (
    TERMINAL_ORDER_STATUSES,
    TrackedOrder,
)
from smc_platform.services.execution_service.exceptions import (
    DuplicateOrderError,
    FillTimeoutError,
    UnknownOrderError,
)
from smc_platform.services.execution_service.order_manager import (
    ALLOWED_TRANSITIONS,
    OrderManager,
)
from smc_platform.shared.domain.enums import OrderStatus, OrderType, Side
from smc_platform.shared.domain.order import Order
from smc_platform.shared.interfaces.dto import OrderUpdate

_NOW = datetime(2026, 6, 11, 12, 0, tzinfo=UTC)
_CLIENT_ID = "ORD:SIG-1:abcdef0123456789"
_BROKER_ID = "BYBIT-0001"
_RESERVATION_ID = _CLIENT_ID
_QTY = Decimal("1")


def _clock() -> datetime:
    return _NOW


def _order(quantity: Decimal = _QTY) -> Order:
    return Order(
        order_id=_CLIENT_ID,
        symbol="BTCUSDT",
        side=Side.BUY,
        order_type=OrderType.MARKET,
        quantity=quantity,
        price=None,
        stop_price=None,
        created_at=_NOW,
        updated_at=_NOW,
    )


def _update(
    status: OrderStatus,
    *,
    order_id: str = _CLIENT_ID,
    filled: Decimal = Decimal("0"),
    avg_price: Decimal | None = None,
) -> OrderUpdate:
    return OrderUpdate(
        order_id=order_id,
        status=status,
        timestamp=_NOW,
        filled_quantity=filled,
        average_price=avg_price,
    )


async def _tracked_manager() -> OrderManager:
    manager = OrderManager(clock=_clock)
    await manager.track(_order(), _RESERVATION_ID)
    await manager.register_broker_id(_CLIENT_ID, _BROKER_ID)
    return manager


# ════════════════════════════════════════════════════════════════════════════
# Group 1: Registration
# ════════════════════════════════════════════════════════════════════════════


class TestRegistration:
    async def test_track_registers_pending(self) -> None:
        manager = OrderManager(clock=_clock)
        record = await manager.track(_order(), _RESERVATION_ID)
        assert record.status is OrderStatus.PENDING
        assert record.client_order_id == _CLIENT_ID
        assert record.reservation_id == _RESERVATION_ID
        assert record.broker_order_id is None
        assert record.filled_quantity == 0
        assert manager.get(_CLIENT_ID) == record

    async def test_track_duplicate_raises(self) -> None:
        manager = OrderManager(clock=_clock)
        await manager.track(_order(), _RESERVATION_ID)
        with pytest.raises(DuplicateOrderError) as exc_info:
            await manager.track(_order(), _RESERVATION_ID)
        assert exc_info.value.client_order_id == _CLIENT_ID

    async def test_register_broker_id(self) -> None:
        manager = await _tracked_manager()
        record = manager.get(_CLIENT_ID)
        assert record is not None
        assert record.broker_order_id == _BROKER_ID

    async def test_register_broker_id_unknown_raises(self) -> None:
        manager = OrderManager(clock=_clock)
        with pytest.raises(UnknownOrderError):
            await manager.register_broker_id("nope", _BROKER_ID)

    async def test_get_unknown_returns_none(self) -> None:
        assert OrderManager(clock=_clock).get("nope") is None

    async def test_default_clock_is_utc(self) -> None:
        manager = OrderManager()
        record = await manager.track(_order(), _RESERVATION_ID)
        assert record.created_at.tzinfo is not None

    async def test_tracked_order_str(self) -> None:
        manager = await _tracked_manager()
        record = manager.get(_CLIENT_ID)
        assert record is not None
        assert "BTCUSDT" in str(record)
        assert "PENDING" in str(record)


# ════════════════════════════════════════════════════════════════════════════
# Group 2: Update application — happy path
# ════════════════════════════════════════════════════════════════════════════


class TestHappyPath:
    async def test_full_lifecycle(self) -> None:
        manager = await _tracked_manager()
        submitted = await manager.apply_update(_update(OrderStatus.SUBMITTED))
        assert submitted is not None and submitted.status is OrderStatus.SUBMITTED

        partial = await manager.apply_update(
            _update(OrderStatus.PARTIALLY_FILLED, filled=Decimal("0.4"), avg_price=Decimal("50000"))
        )
        assert partial is not None
        assert partial.status is OrderStatus.PARTIALLY_FILLED
        assert partial.filled_quantity == Decimal("0.4")
        assert partial.average_price == Decimal("50000")

        filled = await manager.apply_update(
            _update(OrderStatus.FILLED, filled=_QTY, avg_price=Decimal("50010"))
        )
        assert filled is not None
        assert filled.status is OrderStatus.FILLED
        assert filled.filled_quantity == _QTY
        assert filled.average_price == Decimal("50010")
        assert filled.is_terminal

    async def test_update_resolves_via_broker_id(self) -> None:
        manager = await _tracked_manager()
        record = await manager.apply_update(
            _update(OrderStatus.FILLED, order_id=_BROKER_ID, filled=_QTY)
        )
        assert record is not None
        assert record.client_order_id == _CLIENT_ID
        assert record.status is OrderStatus.FILLED

    async def test_update_without_avg_price_keeps_previous(self) -> None:
        manager = await _tracked_manager()
        await manager.apply_update(
            _update(OrderStatus.PARTIALLY_FILLED, filled=Decimal("0.4"), avg_price=Decimal("50000"))
        )
        record = await manager.apply_update(_update(OrderStatus.CANCELLED, filled=Decimal("0.4")))
        assert record is not None
        assert record.average_price == Decimal("50000")

    async def test_pending_direct_to_filled(self) -> None:
        manager = await _tracked_manager()
        record = await manager.apply_update(_update(OrderStatus.FILLED, filled=_QTY))
        assert record is not None
        assert record.status is OrderStatus.FILLED


# ════════════════════════════════════════════════════════════════════════════
# Group 3: Stale / invalid updates ignored
# ════════════════════════════════════════════════════════════════════════════


class TestIgnoredUpdates:
    async def test_unknown_order_returns_none(self) -> None:
        manager = OrderManager(clock=_clock)
        assert await manager.apply_update(_update(OrderStatus.FILLED)) is None

    async def test_terminal_absorbs_updates(self) -> None:
        manager = await _tracked_manager()
        await manager.apply_update(_update(OrderStatus.FILLED, filled=_QTY))
        record = await manager.apply_update(_update(OrderStatus.CANCELLED, filled=_QTY))
        assert record is not None
        assert record.status is OrderStatus.FILLED

    async def test_invalid_transition_ignored(self) -> None:
        manager = await _tracked_manager()
        await manager.apply_update(_update(OrderStatus.PARTIALLY_FILLED, filled=Decimal("0.4")))
        record = await manager.apply_update(_update(OrderStatus.SUBMITTED, filled=Decimal("0.4")))
        assert record is not None
        assert record.status is OrderStatus.PARTIALLY_FILLED

    async def test_decreasing_fill_ignored(self) -> None:
        manager = await _tracked_manager()
        await manager.apply_update(_update(OrderStatus.PARTIALLY_FILLED, filled=Decimal("0.6")))
        record = await manager.apply_update(
            _update(OrderStatus.PARTIALLY_FILLED, filled=Decimal("0.5"))
        )
        assert record is not None
        assert record.filled_quantity == Decimal("0.6")

    async def test_overfill_ignored(self) -> None:
        manager = await _tracked_manager()
        record = await manager.apply_update(_update(OrderStatus.FILLED, filled=Decimal("2")))
        assert record is not None
        assert record.status is OrderStatus.PENDING
        assert record.filled_quantity == 0


# ════════════════════════════════════════════════════════════════════════════
# Group 4: mark_rejected
# ════════════════════════════════════════════════════════════════════════════


class TestMarkRejected:
    async def test_mark_rejected(self) -> None:
        manager = await _tracked_manager()
        record = await manager.mark_rejected(_CLIENT_ID, "PLACEMENT_FAILED:OrderRejectedError")
        assert record.status is OrderStatus.REJECTED
        assert record.failure_reason == "PLACEMENT_FAILED:OrderRejectedError"
        # Terminal event fires immediately.
        result = await manager.await_terminal(_CLIENT_ID, timeout_seconds=0.1)
        assert result.status is OrderStatus.REJECTED

    async def test_mark_rejected_idempotent_after_terminal(self) -> None:
        manager = await _tracked_manager()
        await manager.apply_update(_update(OrderStatus.FILLED, filled=_QTY))
        record = await manager.mark_rejected(_CLIENT_ID, "too-late")
        assert record.status is OrderStatus.FILLED
        assert record.failure_reason is None

    async def test_mark_rejected_unknown_raises(self) -> None:
        manager = OrderManager(clock=_clock)
        with pytest.raises(UnknownOrderError):
            await manager.mark_rejected("nope", "reason")


# ════════════════════════════════════════════════════════════════════════════
# Group 5: await_terminal & open_orders
# ════════════════════════════════════════════════════════════════════════════


class TestAwaitTerminal:
    async def test_returns_when_filled(self) -> None:
        manager = await _tracked_manager()

        async def _fill() -> None:
            await asyncio.sleep(0.01)
            await manager.apply_update(_update(OrderStatus.FILLED, filled=_QTY))

        fill_task = asyncio.create_task(_fill())
        record = await manager.await_terminal(_CLIENT_ID, timeout_seconds=1.0)
        await fill_task
        assert record.status is OrderStatus.FILLED

    async def test_timeout_raises(self) -> None:
        manager = await _tracked_manager()
        with pytest.raises(FillTimeoutError) as exc_info:
            await manager.await_terminal(_CLIENT_ID, timeout_seconds=0.02)
        assert exc_info.value.client_order_id == _CLIENT_ID
        assert exc_info.value.timeout_seconds == 0.02

    async def test_unknown_raises(self) -> None:
        manager = OrderManager(clock=_clock)
        with pytest.raises(UnknownOrderError):
            await manager.await_terminal("nope", timeout_seconds=0.01)

    async def test_open_orders_excludes_terminal(self) -> None:
        manager = await _tracked_manager()
        assert len(manager.open_orders()) == 1
        await manager.apply_update(_update(OrderStatus.FILLED, filled=_QTY))
        assert manager.open_orders() == ()


# ════════════════════════════════════════════════════════════════════════════
# Group 6: Property tests — FSM invariants under arbitrary update sequences
# ════════════════════════════════════════════════════════════════════════════

_FILLED_GRID = [Decimal(v) for v in ("0", "0.25", "0.5", "0.75", "1", "1.5")]
_PRICE_GRID = [None, Decimal("100"), Decimal("50000")]


def _update_strategy() -> st.SearchStrategy[OrderUpdate]:
    return st.builds(
        _update,
        status=st.sampled_from(list(OrderStatus)),
        order_id=st.sampled_from([_CLIENT_ID, _BROKER_ID, "UNKNOWN-ID"]),
        filled=st.sampled_from(_FILLED_GRID),
        avg_price=st.sampled_from(_PRICE_GRID),
    )


def _assert_step_invariants(before: TrackedOrder, after: TrackedOrder) -> None:
    # Monotonic cumulative fill, capped by order quantity.
    assert after.filled_quantity >= before.filled_quantity
    assert after.filled_quantity <= after.quantity
    # Terminal absorption: once terminal, the record never changes.
    if before.status in TERMINAL_ORDER_STATUSES:
        assert after == before
    # Any status change must follow the transition table.
    if after.status is not before.status:
        assert after.status in ALLOWED_TRANSITIONS[before.status]


class TestProperties:
    @settings(
        max_examples=120,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    @given(updates=st.lists(_update_strategy(), max_size=30))
    async def test_no_sequence_violates_fsm_invariants(self, updates: list[OrderUpdate]) -> None:
        """P1: arbitrary update sequences never produce illegal state."""
        manager = await _tracked_manager()
        for update in updates:
            before = manager.get(_CLIENT_ID)
            assert before is not None
            result = await manager.apply_update(update)
            if update.order_id == "UNKNOWN-ID":
                assert result is None
            after = manager.get(_CLIENT_ID)
            assert after is not None
            _assert_step_invariants(before, after)

    @settings(
        max_examples=120,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    @given(updates=st.lists(_update_strategy(), max_size=30))
    async def test_replay_is_idempotent(self, updates: list[OrderUpdate]) -> None:
        """P2: replaying a full sequence after a terminal state changes nothing."""
        manager = await _tracked_manager()
        for update in updates:
            await manager.apply_update(update)
        snapshot = manager.get(_CLIENT_ID)
        assert snapshot is not None
        if snapshot.status in TERMINAL_ORDER_STATUSES:
            for update in updates:
                await manager.apply_update(update)
            assert manager.get(_CLIENT_ID) == snapshot
