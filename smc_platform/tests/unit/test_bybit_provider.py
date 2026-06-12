"""Unit tests for the Bybit REST client, private WS routing, and provider.

All HTTP traffic goes through ``httpx.MockTransport`` — no live network.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from smc_platform.services.execution_service.config import ExecutionConfig
from smc_platform.services.execution_service.providers.bybit import mapping
from smc_platform.services.execution_service.providers.bybit.provider import (
    BybitBrokerProvider,
)
from smc_platform.services.execution_service.providers.bybit.rest import (
    BybitRestClient,
    raise_for_ret_code,
)
from smc_platform.services.execution_service.providers.bybit.ws import (
    ORDER_TOPIC,
    BybitPrivateWebSocket,
)
from smc_platform.shared.domain.enums import OrderStatus, OrderType, Side
from smc_platform.shared.domain.order import Order
from smc_platform.shared.interfaces.exceptions import (
    AuthenticationError,
    InconsistentDataError,
    InsufficientBalanceError,
    OrderRejectedError,
    ProviderConnectionError,
    ProviderError,
    RateLimitError,
    SymbolNotSupportedError,
)

_NOW = datetime(2026, 6, 11, 12, 0, tzinfo=UTC)
_NOW_MS = str(int(_NOW.timestamp() * 1000))


def _clock() -> datetime:
    return _NOW


def _config(**overrides: object) -> ExecutionConfig:
    return ExecutionConfig(
        api_key=SecretStr("test-key"),
        api_secret=SecretStr("test-secret"),
        retry_backoff_base_seconds=0.001,
        **overrides,  # type: ignore[arg-type]
    )


def _ok(result: dict[str, Any]) -> httpx.Response:
    return httpx.Response(
        200, json={"retCode": 0, "retMsg": "OK", "result": result, "time": int(_NOW_MS)}
    )


def _error(ret_code: int, ret_msg: str = "boom") -> httpx.Response:
    return httpx.Response(200, json={"retCode": ret_code, "retMsg": ret_msg, "result": {}})


def _rest(
    handler: Callable[[httpx.Request], httpx.Response],
    config: ExecutionConfig | None = None,
) -> BybitRestClient:
    config = config or _config()
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url=config.rest_base_url
    )
    return BybitRestClient(config, client=client, clock=_clock)


def _order() -> Order:
    return Order(
        order_id="ORD:SIG-1:abc",
        symbol="BTCUSDT",
        side=Side.BUY,
        order_type=OrderType.MARKET,
        quantity=Decimal("0.5"),
        price=None,
        stop_price=None,
        created_at=_NOW,
        updated_at=_NOW,
    )


class _ScriptedWebSocket(BybitPrivateWebSocket):
    """WS stub: no network — items are routed in by the test directly."""

    def __init__(self, config: ExecutionConfig) -> None:
        super().__init__(config)
        self.started = False

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.started = False


# ════════════════════════════════════════════════════════════════════════════
# Group 1: REST client — signing, parsing, error mapping, retries
# ════════════════════════════════════════════════════════════════════════════


class TestRestClient:
    async def test_get_signs_request(self) -> None:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return _ok({"list": []})

        rest = _rest(handler)
        await rest.get("/v5/order/realtime", {"category": "linear", "settleCoin": "USDT"})
        request = seen[0]
        assert request.url.params["category"] == "linear"
        assert request.headers["X-BAPI-API-KEY"] == "test-key"
        assert request.headers["X-BAPI-RECV-WINDOW"] == "5000"
        timestamp = request.headers["X-BAPI-TIMESTAMP"]
        expected = hmac.new(
            b"test-secret",
            f"{timestamp}test-key5000category=linear&settleCoin=USDT".encode(),
            hashlib.sha256,
        ).hexdigest()
        assert request.headers["X-BAPI-SIGN"] == expected

    async def test_post_signs_compact_json_body(self) -> None:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return _ok({"orderId": "B1"})

        rest = _rest(handler)
        await rest.post("/v5/order/create", {"category": "linear", "symbol": "BTCUSDT"})
        request = seen[0]
        body = request.content.decode()
        assert body == '{"category":"linear","symbol":"BTCUSDT"}'
        timestamp = request.headers["X-BAPI-TIMESTAMP"]
        expected = hmac.new(
            b"test-secret", f"{timestamp}test-key5000{body}".encode(), hashlib.sha256
        ).hexdigest()
        assert request.headers["X-BAPI-SIGN"] == expected

    async def test_unsigned_get_omits_auth_headers(self) -> None:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return _ok({"timeSecond": "1760000000"})

        rest = _rest(handler)
        latency_ms = await rest.ping()
        assert latency_ms >= 0
        assert "X-BAPI-SIGN" not in seen[0].headers
        assert rest.last_heartbeat_at == _NOW

    async def test_numbers_parse_as_decimal(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=json.dumps({"retCode": 0, "retMsg": "OK", "result": {"price": 50000.1}}),
            )

        result = await _rest(handler).get("/v5/market/time", signed=False)
        assert result["price"] == Decimal("50000.1")
        assert isinstance(result["price"], Decimal)

    async def test_http_error_status_raises_connection_error(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(502, text="bad gateway")

        with pytest.raises(ProviderConnectionError):
            await _rest(handler).get("/v5/market/time", signed=False)

    async def test_get_retries_transport_errors(self) -> None:
        calls = {"count": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["count"] += 1
            if calls["count"] < 3:
                raise httpx.ConnectError("refused")
            return _ok({"ok": True})

        result = await _rest(handler).get("/v5/market/time", signed=False)
        assert result == {"ok": True}
        assert calls["count"] == 3

    async def test_get_exhausted_retries_raise(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused")

        with pytest.raises(ProviderConnectionError):
            await _rest(handler).get("/v5/market/time", signed=False)

    async def test_post_does_not_retry_transport_errors(self) -> None:
        calls = {"count": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["count"] += 1
            raise httpx.ConnectError("refused")

        with pytest.raises(ProviderConnectionError):
            await _rest(handler).post("/v5/order/create", {})
        assert calls["count"] == 1

    async def test_aclose_owned_client(self) -> None:
        config = _config()
        rest = BybitRestClient(config, clock=_clock)
        await rest.aclose()

    async def test_default_clock_signs_with_current_time(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            assert int(request.headers["X-BAPI-TIMESTAMP"]) > 0
            return _ok({})

        config = _config()
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url=config.rest_base_url
        )
        rest = BybitRestClient(config, client=client)
        await rest.get("/v5/order/realtime", {"category": "linear"})


class TestRetCodeMapping:
    @pytest.mark.parametrize("code", [10003, 10004, 10005, 10010, 33004])
    def test_auth_codes(self, code: int) -> None:
        with pytest.raises(AuthenticationError):
            raise_for_ret_code(code, "auth", "/v5/order/create")

    @pytest.mark.parametrize("code", [10006, 10018])
    def test_rate_limit_codes(self, code: int) -> None:
        with pytest.raises(RateLimitError) as exc_info:
            raise_for_ret_code(code, "slow down", "/v5/order/create")
        assert exc_info.value.retry_after_seconds > 0

    @pytest.mark.parametrize("code", [110004, 110007, 110012, 110045])
    def test_balance_codes(self, code: int) -> None:
        with pytest.raises(InsufficientBalanceError):
            raise_for_ret_code(code, "margin", "/v5/order/create")

    @pytest.mark.parametrize("code", [10029, 110025])
    def test_symbol_codes(self, code: int) -> None:
        with pytest.raises(SymbolNotSupportedError):
            raise_for_ret_code(code, "symbol", "/v5/market/instruments-info")

    def test_order_endpoint_defaults_to_rejection(self) -> None:
        with pytest.raises(OrderRejectedError) as exc_info:
            raise_for_ret_code(110094, "qty too small", "/v5/order/create")
        assert exc_info.value.reason == "110094"

    def test_other_endpoint_defaults_to_provider_error(self) -> None:
        with pytest.raises(ProviderError):
            raise_for_ret_code(99999, "weird", "/v5/account/wallet-balance")


# ════════════════════════════════════════════════════════════════════════════
# Group 2: Private WebSocket — auth signature and message routing
# ════════════════════════════════════════════════════════════════════════════


class TestWebSocket:
    def test_auth_payload_signature(self) -> None:
        ws = BybitPrivateWebSocket(_config())
        expires_ms = 1760000000000
        payload = ws.auth_payload(expires_ms)
        expected = hmac.new(
            b"test-secret", f"GET/realtime{expires_ms}".encode(), hashlib.sha256
        ).hexdigest()
        assert payload == {"op": "auth", "args": ["test-key", expires_ms, expected]}

    async def test_route_topic_items_reach_consumer(self) -> None:
        ws = _ScriptedWebSocket(_config())
        ws.route({"topic": "order", "data": [{"orderId": "B1"}, {"orderId": "B2"}]})
        stream = ws.updates(ORDER_TOPIC)
        assert (await anext(stream))["orderId"] == "B1"
        assert (await anext(stream))["orderId"] == "B2"
        assert ws.started

    def test_route_drops_control_messages(self) -> None:
        ws = BybitPrivateWebSocket(_config())
        ws.route({"op": "pong"})
        ws.route({"op": "auth", "success": True})
        ws.route({"op": "subscribe", "success": False, "ret_msg": "bad topic"})

    async def test_stop_without_start_is_safe(self) -> None:
        ws = BybitPrivateWebSocket(_config())
        await ws.stop()
        assert ws.is_connected is False

    async def test_start_and_stop_manage_background_task(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _idle(self: BybitPrivateWebSocket) -> None:
            await asyncio.sleep(3600)

        monkeypatch.setattr(BybitPrivateWebSocket, "_run_loop", _idle)
        ws = BybitPrivateWebSocket(_config())
        await ws.start()
        await ws.start()  # idempotent
        await ws.stop()
        assert ws.is_connected is False


# ════════════════════════════════════════════════════════════════════════════
# Group 3: Provider — BrokerProvider contract over mocked transport
# ════════════════════════════════════════════════════════════════════════════


def _provider(
    handler: Callable[[httpx.Request], httpx.Response],
) -> tuple[BybitBrokerProvider, _ScriptedWebSocket]:
    config = _config()
    ws = _ScriptedWebSocket(config)
    provider = BybitBrokerProvider(config, rest=_rest(handler, config), ws=ws)
    return provider, ws


_ORDER_ITEM: dict[str, Any] = {
    "orderId": "B1",
    "symbol": "BTCUSDT",
    "side": "Buy",
    "orderType": "Market",
    "qty": "0.5",
    "price": "",
    "triggerPrice": "",
    "timeInForce": "IOC",
    "orderStatus": "New",
    "createdTime": _NOW_MS,
    "updatedTime": _NOW_MS,
}

_WALLET_RESULT: dict[str, Any] = {
    "list": [
        {
            "accountType": "UNIFIED",
            "coin": [
                {"coin": "USDT", "walletBalance": "1000", "locked": "100"},
                {"coin": "BTC", "walletBalance": "0.5", "locked": "0"},
            ],
        }
    ]
}


class TestProvider:
    async def test_place_order_protected_payload_and_result(self) -> None:
        seen: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(json.loads(request.content))
            return _ok({"orderId": "B1", "orderLinkId": "ORD:SIG-1:abc"})

        provider, _ = _provider(handler)
        result = await provider.place_order_protected(
            _order(), take_profit=Decimal("53000"), stop_loss=Decimal("49000")
        )
        assert result.order_id == "B1"
        assert result.status is OrderStatus.SUBMITTED
        body = seen[0]
        assert body["orderLinkId"] == mapping.order_link_id("ORD:SIG-1:abc")
        assert len(body["orderLinkId"]) <= 45
        assert body["takeProfit"] == "53000"
        assert body["stopLoss"] == "49000"
        assert body["tpslMode"] == "Full"

    async def test_place_order_plain(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            assert "takeProfit" not in body
            return _ok({"orderId": "B1"})

        provider, _ = _provider(handler)
        result = await provider.place_order(_order())
        assert result.order_id == "B1"

    async def test_cancel_order_uses_cached_symbol(self) -> None:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            if request.url.path == "/v5/order/create":
                return _ok({"orderId": "B1"})
            return _ok({"orderId": "B1"})

        provider, _ = _provider(handler)
        await provider.place_order(_order())
        assert await provider.cancel_order("B1") is True
        cancel_body = json.loads(seen[-1].content)
        assert cancel_body == {"category": "linear", "symbol": "BTCUSDT", "orderId": "B1"}

    async def test_cancel_order_noop_when_already_terminal(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v5/order/create":
                return _ok({"orderId": "B1"})
            return _error(110001, "order not exists or too late to cancel")

        provider, _ = _provider(handler)
        await provider.place_order(_order())
        assert await provider.cancel_order("B1") is False

    async def test_cancel_order_unknown_symbol_returns_false(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return _ok({"list": []})

        provider, _ = _provider(handler)
        assert await provider.cancel_order("missing") is False

    async def test_cancel_order_real_rejection_propagates(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v5/order/create":
                return _ok({"orderId": "B1"})
            return _error(110092, "tp price is invalid")

        provider, _ = _provider(handler)
        await provider.place_order(_order())
        with pytest.raises(OrderRejectedError) as exc_info:
            await provider.cancel_order("B1")
        assert exc_info.value.reason == "110092"

    async def test_cancel_order_resolves_symbol_via_get_order(self) -> None:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            if request.url.path == "/v5/order/realtime":
                return _ok({"list": [_ORDER_ITEM]})
            return _ok({"orderId": "B1"})

        provider, _ = _provider(handler)
        assert await provider.cancel_order("B1") is True
        assert seen[0].url.path == "/v5/order/realtime"
        assert json.loads(seen[-1].content)["symbol"] == "BTCUSDT"

    async def test_amend_order_unknown_symbol_returns_false(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return _ok({"list": []})

        provider, _ = _provider(handler)
        assert await provider.amend_order("missing", price=Decimal("1")) is False

    async def test_amend_order(self) -> None:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            if request.url.path == "/v5/order/create":
                return _ok({"orderId": "B1"})
            return _ok({"orderId": "B1"})

        provider, _ = _provider(handler)
        await provider.place_order(_order())
        assert await provider.amend_order("B1", price=Decimal("50100")) is True
        amend_body = json.loads(seen[-1].content)
        assert amend_body["price"] == "50100"

    async def test_get_order_found_and_missing(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.params.get("orderId") == "B1":
                return _ok({"list": [_ORDER_ITEM]})
            return _ok({"list": []})

        provider, _ = _provider(handler)
        order = await provider.get_order("B1")
        assert order is not None
        assert order.order_id == "B1"
        assert order.symbol == "BTCUSDT"
        assert await provider.get_order("B2") is None

    async def test_get_open_orders(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.params["settleCoin"] == "USDT"
            return _ok({"list": [_ORDER_ITEM]})

        provider, _ = _provider(handler)
        orders = await provider.get_open_orders()
        assert len(orders) == 1
        assert orders[0].status is OrderStatus.SUBMITTED

    async def test_get_open_orders_with_symbol_filter(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.params["symbol"] == "BTCUSDT"
            assert "settleCoin" not in request.url.params
            return _ok({"list": []})

        provider, _ = _provider(handler)
        assert await provider.get_open_orders("BTCUSDT") == []

    async def test_get_positions_without_symbol_uses_settle_coin(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.params["settleCoin"] == "USDT"
            return _ok({"list": []})

        provider, _ = _provider(handler)
        assert await provider.get_positions() == []

    async def test_get_positions_skips_flat(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.params["symbol"] == "BTCUSDT"
            return _ok(
                {
                    "list": [
                        {
                            "symbol": "BTCUSDT",
                            "side": "Buy",
                            "size": "0.5",
                            "avgPrice": "50000",
                            "markPrice": "50500",
                            "positionIdx": 0,
                            "createdTime": _NOW_MS,
                        },
                        {"symbol": "BTCUSDT", "side": "", "size": "0", "avgPrice": "0"},
                    ]
                }
            )

        provider, _ = _provider(handler)
        positions = await provider.get_positions("BTCUSDT")
        assert len(positions) == 1
        assert positions[0].quantity == Decimal("0.5")

    async def test_get_balance(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return _ok(_WALLET_RESULT)

        provider, _ = _provider(handler)
        balance = await provider.get_balance()
        assert balance.currency == "USDT"
        assert balance.total == Decimal("1000")
        assert balance.available == Decimal("900")

    async def test_get_balance_missing_coin_raises(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return _ok({"list": [{"accountType": "UNIFIED", "coin": []}]})

        provider, _ = _provider(handler)
        with pytest.raises(InconsistentDataError):
            await provider.get_balance()

    async def test_get_account_info(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return _ok(_WALLET_RESULT)

        provider, _ = _provider(handler)
        info = await provider.get_account_info()
        assert info.account_id == "UNIFIED"
        assert info.currency == "USDT"
        assert len(info.balances) == 2

    async def test_get_account_info_empty_wallet_raises(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return _ok({"list": []})

        provider, _ = _provider(handler)
        with pytest.raises(InconsistentDataError):
            await provider.get_account_info()

    async def test_get_symbol_info(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            assert "X-BAPI-SIGN" not in request.headers
            return _ok(
                {
                    "list": [
                        {
                            "symbol": "BTCUSDT",
                            "lotSizeFilter": {
                                "minOrderQty": "0.001",
                                "qtyStep": "0.001",
                                "minNotionalValue": "5",
                            },
                            "priceFilter": {"tickSize": "0.1"},
                            "leverageFilter": {"maxLeverage": "100.00"},
                        }
                    ]
                }
            )

        provider, _ = _provider(handler)
        info = await provider.get_symbol_info("BTCUSDT")
        assert info.maker_fee_bps == Decimal("2")
        assert info.taker_fee_bps == Decimal("5.5")

    async def test_get_symbol_info_unknown_raises(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return _ok({"list": []})

        provider, _ = _provider(handler)
        with pytest.raises(SymbolNotSupportedError):
            await provider.get_symbol_info("NOPEUSDT")

    async def test_is_short_allowed_and_heartbeat(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return _ok({})

        provider, _ws = _provider(handler)
        assert await provider.is_short_allowed("BTCUSDT") is True
        assert provider.is_connected is False
        assert (await provider.last_heartbeat_at()) == datetime.fromtimestamp(0, tz=UTC)
        await provider.ping()
        assert (await provider.last_heartbeat_at()) == _NOW

    async def test_stream_order_updates_translates_link_id_to_client_id(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return _ok({"orderId": "B1"})

        provider, ws = _provider(handler)
        await provider.place_order(_order())
        # Bybit echoes back the digest link id, not the full client order_id.
        ws.route(
            {
                "topic": "order",
                "data": [
                    {
                        "orderId": "B1",
                        "orderLinkId": mapping.order_link_id("ORD:SIG-1:abc"),
                        "orderStatus": "Filled",
                        "cumExecQty": "0.5",
                        "avgPrice": "50010",
                        "updatedTime": _NOW_MS,
                    }
                ],
            }
        )
        stream = await provider.stream_order_updates()
        update = await anext(stream)
        assert update.order_id == "ORD:SIG-1:abc"
        assert update.status is OrderStatus.FILLED
        assert update.average_price == Decimal("50010")
        assert ws.started

    async def test_stream_order_updates_unknown_link_id_passes_through(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return _ok({})

        provider, ws = _provider(handler)
        ws.route(
            {
                "topic": "order",
                "data": [
                    {
                        "orderId": "B9",
                        "orderLinkId": "external-order",
                        "orderStatus": "Filled",
                        "cumExecQty": "0.5",
                        "avgPrice": "50010",
                        "updatedTime": _NOW_MS,
                    }
                ],
            }
        )
        stream = await provider.stream_order_updates()
        update = await anext(stream)
        assert update.order_id == "external-order"
        assert update.status is OrderStatus.FILLED

    async def test_stream_position_updates_skips_flat(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return _ok({})

        provider, ws = _provider(handler)
        ws.route(
            {
                "topic": "position",
                "data": [
                    {"symbol": "BTCUSDT", "side": "", "size": "0", "entryPrice": "0"},
                    {
                        "symbol": "BTCUSDT",
                        "side": "Buy",
                        "size": "0.5",
                        "entryPrice": "50000",
                        "markPrice": "50500",
                        "positionIdx": 0,
                        "updatedTime": _NOW_MS,
                    },
                ],
            }
        )
        stream = await provider.stream_position_updates()
        update = await anext(stream)
        assert update.symbol == "BTCUSDT"
        assert update.quantity == Decimal("0.5")

    async def test_aclose(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return _ok({})

        provider, ws = _provider(handler)
        await provider.aclose()
        assert ws.started is False
