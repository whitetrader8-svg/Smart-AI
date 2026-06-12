"""Unit tests for Bybit v5 payload mapping (pure functions, JSON fixtures)."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from smc_platform.services.execution_service.providers.bybit import mapping
from smc_platform.shared.domain.enums import (
    OrderStatus,
    OrderType,
    PositionStatus,
    Side,
    TimeInForce,
)
from smc_platform.shared.domain.order import Order
from smc_platform.shared.interfaces.exceptions import (
    DataValidationError,
    InconsistentDataError,
)

_NOW = datetime(2026, 6, 11, 12, 0, tzinfo=UTC)
_NOW_MS = str(int(_NOW.timestamp() * 1000))


def _order(
    order_type: OrderType = OrderType.MARKET,
    *,
    side: Side = Side.BUY,
    price: Decimal | None = None,
    stop_price: Decimal | None = None,
    time_in_force: TimeInForce = TimeInForce.GTC,
) -> Order:
    return Order(
        order_id="ORD:SIG-1:abc",
        symbol="BTCUSDT",
        side=side,
        order_type=order_type,
        quantity=Decimal("0.5"),
        price=price,
        stop_price=stop_price,
        time_in_force=time_in_force,
        created_at=_NOW,
        updated_at=_NOW,
    )


# ════════════════════════════════════════════════════════════════════════════
# Scalar helpers
# ════════════════════════════════════════════════════════════════════════════


class TestScalars:
    def test_to_decimal_parses_string(self) -> None:
        value = mapping.to_decimal("50000.5")
        assert value == Decimal("50000.5")
        assert isinstance(value, Decimal)

    @pytest.mark.parametrize("raw", [None, "", "0", "0.00"])
    def test_to_decimal_sentinels_return_none(self, raw: str | None) -> None:
        assert mapping.to_decimal(raw) is None

    def test_to_decimal_garbage_raises(self) -> None:
        with pytest.raises(InconsistentDataError):
            mapping.to_decimal("not-a-number")

    def test_require_decimal_allows_zero(self) -> None:
        assert mapping.require_decimal("0", "field") == Decimal("0")

    @pytest.mark.parametrize("raw", [None, ""])
    def test_require_decimal_missing_raises(self, raw: str | None) -> None:
        with pytest.raises(InconsistentDataError):
            mapping.require_decimal(raw, "field")

    def test_require_decimal_garbage_raises(self) -> None:
        with pytest.raises(InconsistentDataError):
            mapping.require_decimal("nope", "field")

    def test_ms_to_datetime_utc(self) -> None:
        parsed = mapping.ms_to_datetime(_NOW_MS)
        assert parsed == _NOW
        assert parsed.tzinfo == UTC

    @pytest.mark.parametrize("raw", [None, "", "abc"])
    def test_ms_to_datetime_invalid_raises(self, raw: str | None) -> None:
        with pytest.raises(InconsistentDataError):
            mapping.ms_to_datetime(raw)

    def test_unknown_status_raises(self) -> None:
        with pytest.raises(InconsistentDataError):
            mapping.to_order_status("Weird")

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("New", OrderStatus.SUBMITTED),
            ("PartiallyFilled", OrderStatus.PARTIALLY_FILLED),
            ("Filled", OrderStatus.FILLED),
            ("PartiallyFilledCanceled", OrderStatus.CANCELLED),
            ("Rejected", OrderStatus.REJECTED),
        ],
    )
    def test_status_mapping(self, raw: str, expected: OrderStatus) -> None:
        assert mapping.to_order_status(raw) is expected


# ════════════════════════════════════════════════════════════════════════════
# Outbound payloads
# ════════════════════════════════════════════════════════════════════════════


class TestOrderLinkId:
    def test_deterministic_and_bounded(self) -> None:
        long_id = "ORD:SIG:LONG:OB_BULL:BTCUSDT:15m:1781273185549:1781274085549478912:5f224b51"
        link_id = mapping.order_link_id(long_id)
        assert link_id == mapping.order_link_id(long_id)
        assert len(link_id) == 36

    def test_distinct_ids_do_not_collide(self) -> None:
        assert mapping.order_link_id("ORD:1") != mapping.order_link_id("ORD:2")

    @given(st.text(min_size=1, max_size=200))
    def test_always_within_bybit_limit(self, order_id: str) -> None:
        link_id = mapping.order_link_id(order_id)
        assert len(link_id) <= 45
        assert all(c in "0123456789abcdef" for c in link_id)


class TestOrderCreatePayload:
    def test_market_order(self) -> None:
        body = mapping.order_create_payload(_order(), category="linear")
        assert body == {
            "category": "linear",
            "symbol": "BTCUSDT",
            "side": "Buy",
            "orderType": "Market",
            "qty": "0.5",
            "orderLinkId": mapping.order_link_id("ORD:SIG-1:abc"),
        }
        assert len(str(body["orderLinkId"])) <= 45

    def test_market_order_with_protection(self) -> None:
        body = mapping.order_create_payload(
            _order(),
            category="linear",
            take_profit=Decimal("53000"),
            stop_loss=Decimal("49000"),
        )
        assert body["takeProfit"] == "53000"
        assert body["stopLoss"] == "49000"
        assert body["tpslMode"] == "Full"

    def test_limit_order_includes_price_and_tif(self) -> None:
        body = mapping.order_create_payload(
            _order(OrderType.LIMIT, price=Decimal("49500")), category="linear"
        )
        assert body["orderType"] == "Limit"
        assert body["price"] == "49500"
        assert body["timeInForce"] == "GTC"

    def test_stop_order_buy_triggers_on_rise(self) -> None:
        body = mapping.order_create_payload(
            _order(OrderType.STOP, stop_price=Decimal("51000")), category="linear"
        )
        assert body["orderType"] == "Market"
        assert body["triggerPrice"] == "51000"
        assert body["triggerDirection"] == 1

    def test_stop_limit_sell_triggers_on_fall(self) -> None:
        body = mapping.order_create_payload(
            _order(
                OrderType.STOP_LIMIT,
                side=Side.SELL,
                price=Decimal("48900"),
                stop_price=Decimal("49000"),
            ),
            category="linear",
        )
        assert body["orderType"] == "Limit"
        assert body["price"] == "48900"
        assert body["triggerPrice"] == "49000"
        assert body["triggerDirection"] == 2

    def test_day_tif_rejected(self) -> None:
        with pytest.raises(DataValidationError):
            mapping.order_create_payload(_order(time_in_force=TimeInForce.DAY), category="linear")


class TestOrderAmendPayload:
    def test_maps_domain_keys(self) -> None:
        body = mapping.order_amend_payload(
            category="linear",
            symbol="BTCUSDT",
            order_id="B1",
            amendments={
                "price": Decimal("50100"),
                "quantity": Decimal("0.6"),
                "stop_price": Decimal("49900"),
            },
        )
        assert body == {
            "category": "linear",
            "symbol": "BTCUSDT",
            "orderId": "B1",
            "price": "50100",
            "qty": "0.6",
            "triggerPrice": "49900",
        }

    def test_unknown_key_rejected(self) -> None:
        with pytest.raises(DataValidationError):
            mapping.order_amend_payload(
                category="linear",
                symbol="BTCUSDT",
                order_id="B1",
                amendments={"leverage": Decimal("5")},
            )


# ════════════════════════════════════════════════════════════════════════════
# Inbound payloads
# ════════════════════════════════════════════════════════════════════════════


class TestWsOrderUpdate:
    def test_prefers_order_link_id(self) -> None:
        update = mapping.ws_order_update(
            {
                "orderId": "B1",
                "orderLinkId": "ORD:SIG-1:abc",
                "orderStatus": "PartiallyFilled",
                "cumExecQty": "0.2",
                "avgPrice": "50010.5",
                "updatedTime": _NOW_MS,
            }
        )
        assert update.order_id == "ORD:SIG-1:abc"
        assert update.status is OrderStatus.PARTIALLY_FILLED
        assert update.filled_quantity == Decimal("0.2")
        assert update.average_price == Decimal("50010.5")
        assert isinstance(update.average_price, Decimal)
        assert update.timestamp == _NOW

    def test_falls_back_to_broker_id_and_empty_price(self) -> None:
        update = mapping.ws_order_update(
            {
                "orderId": "B1",
                "orderLinkId": "",
                "orderStatus": "New",
                "cumExecQty": "0",
                "avgPrice": "",
                "updatedTime": _NOW_MS,
            }
        )
        assert update.order_id == "B1"
        assert update.filled_quantity == Decimal("0")
        assert update.average_price is None


class TestWsPositionUpdate:
    def test_open_position(self) -> None:
        update = mapping.ws_position_update(
            {
                "symbol": "BTCUSDT",
                "side": "Buy",
                "size": "0.5",
                "entryPrice": "50000",
                "markPrice": "50500",
                "positionIdx": 0,
                "updatedTime": _NOW_MS,
            }
        )
        assert update is not None
        assert update.position_id == "BTCUSDT-0"
        assert update.side is Side.BUY
        assert update.quantity == Decimal("0.5")
        assert update.entry_price == Decimal("50000")
        assert update.current_price == Decimal("50500")

    def test_flat_snapshot_returns_none(self) -> None:
        update = mapping.ws_position_update(
            {
                "symbol": "BTCUSDT",
                "side": "",
                "size": "0",
                "entryPrice": "0",
                "markPrice": "50500",
                "positionIdx": 0,
                "updatedTime": _NOW_MS,
            }
        )
        assert update is None


class TestRestOrder:
    def test_limit_order(self) -> None:
        order = mapping.rest_order(
            {
                "orderId": "B1",
                "symbol": "BTCUSDT",
                "side": "Buy",
                "orderType": "Limit",
                "qty": "0.5",
                "price": "49500",
                "triggerPrice": "",
                "timeInForce": "PostOnly",
                "orderStatus": "New",
                "createdTime": _NOW_MS,
                "updatedTime": _NOW_MS,
            }
        )
        assert order.order_id == "B1"
        assert order.order_type is OrderType.LIMIT
        assert order.price == Decimal("49500")
        assert order.time_in_force is TimeInForce.GTC
        assert order.status is OrderStatus.SUBMITTED

    def test_conditional_market_becomes_stop(self) -> None:
        order = mapping.rest_order(
            {
                "orderId": "B2",
                "symbol": "BTCUSDT",
                "side": "Sell",
                "orderType": "Market",
                "qty": "0.5",
                "price": "",
                "triggerPrice": "49000",
                "timeInForce": "IOC",
                "orderStatus": "Untriggered",
                "createdTime": _NOW_MS,
                "updatedTime": _NOW_MS,
            }
        )
        assert order.order_type is OrderType.STOP
        assert order.stop_price == Decimal("49000")
        assert order.side is Side.SELL

    def test_unknown_order_type_raises(self) -> None:
        with pytest.raises(InconsistentDataError):
            mapping.rest_order({"orderType": "Iceberg", "orderId": "B3"})

    def test_unknown_side_raises(self) -> None:
        with pytest.raises(InconsistentDataError):
            mapping.rest_order({"orderType": "Market", "side": "Hold", "orderId": "B4"})


class TestRestPosition:
    def test_open_position(self) -> None:
        position = mapping.rest_position(
            {
                "symbol": "BTCUSDT",
                "side": "Sell",
                "size": "0.3",
                "avgPrice": "50000",
                "markPrice": "49500",
                "positionIdx": 0,
                "curRealisedPnl": "-12.5",
                "createdTime": _NOW_MS,
            }
        )
        assert position is not None
        assert position.position_id == "BTCUSDT-0"
        assert position.side is Side.SELL
        assert position.quantity == Decimal("0.3")
        assert position.status is PositionStatus.OPEN
        assert position.realized_pnl == Decimal("-12.5")

    def test_flat_entry_returns_none(self) -> None:
        assert (
            mapping.rest_position({"symbol": "BTCUSDT", "side": "", "size": "0", "avgPrice": "0"})
            is None
        )

    def test_missing_mark_price_falls_back_to_entry(self) -> None:
        position = mapping.rest_position(
            {
                "symbol": "BTCUSDT",
                "side": "Buy",
                "size": "0.3",
                "avgPrice": "50000",
                "markPrice": "",
                "positionIdx": 1,
                "createdTime": _NOW_MS,
            }
        )
        assert position is not None
        assert position.current_price == Decimal("50000")


class TestAccountMapping:
    def test_wallet_coin_balance(self) -> None:
        balance = mapping.wallet_coin_balance(
            {"coin": "USDT", "walletBalance": "1000.5", "locked": "100.5"}
        )
        assert balance.currency == "USDT"
        assert balance.total == Decimal("1000.5")
        assert balance.locked == Decimal("100.5")
        assert balance.available == Decimal("900")

    def test_symbol_info(self) -> None:
        info = mapping.instrument_symbol_info(
            {
                "symbol": "BTCUSDT",
                "lotSizeFilter": {
                    "minOrderQty": "0.001",
                    "qtyStep": "0.001",
                    "minNotionalValue": "5",
                },
                "priceFilter": {"tickSize": "0.1"},
                "leverageFilter": {"maxLeverage": "100.00"},
            },
            maker_fee_bps=Decimal("2"),
            taker_fee_bps=Decimal("5.5"),
        )
        assert info.symbol == "BTCUSDT"
        assert info.min_lot == Decimal("0.001")
        assert info.lot_step == Decimal("0.001")
        assert info.tick_size == Decimal("0.1")
        assert info.max_leverage == Decimal("100.00")
        assert info.margin_rate == Decimal("0.01")
        assert info.min_notional == Decimal("5")
        assert info.is_shortable is True
