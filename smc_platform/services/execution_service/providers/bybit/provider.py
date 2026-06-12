"""BybitBrokerProvider — Bybit v5 USDT linear perpetuals backend.

Implements the :class:`BrokerProvider` contract over the signed REST client
and the private WebSocket, plus the :class:`SupportsProtectiveOrders`
capability (TP/SL attached to the entry order, ``tpslMode=Full``).
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from datetime import datetime
from decimal import Decimal

import structlog

from smc_platform.shared.domain.enums import OrderStatus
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
    InconsistentDataError,
    OrderRejectedError,
    SymbolNotSupportedError,
)

from ...config import ExecutionConfig
from . import mapping
from .rest import BybitRestClient
from .ws import ORDER_TOPIC, POSITION_TOPIC, BybitPrivateWebSocket

log = structlog.get_logger(__name__)

_ACCOUNT_TYPE = "UNIFIED"
# Order already in a terminal state / unknown — cancel is a no-op, not an error.
_CANCEL_NOOP_RET_CODES = frozenset({"110001"})


class BybitBrokerProvider(BrokerProvider):
    """Bybit v5 implementation of the broker contract (category=linear).

    Args:
        config: Execution configuration.
        rest: Injectable REST client (tests pass a mock-transport client).
        ws: Injectable private WebSocket client.
        clock: Injectable UTC clock, forwarded to the REST client.
    """

    def __init__(
        self,
        config: ExecutionConfig,
        *,
        rest: BybitRestClient | None = None,
        ws: BybitPrivateWebSocket | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._config = config
        self._rest = rest or BybitRestClient(config, clock=clock)
        self._ws = ws or BybitPrivateWebSocket(config)
        self._symbol_by_order_id: dict[str, str] = {}
        # orderLinkId (≤45-char digest) → client order_id; lets WS order
        # updates resolve back to the internal id (see mapping.order_link_id).
        self._client_id_by_link_id: dict[str, str] = {}

    async def aclose(self) -> None:
        """Close the WebSocket and the owned HTTP client."""
        await self._ws.stop()
        await self._rest.aclose()

    # ── Connection ─────────────────────────────────────────────────────────

    @property
    def is_connected(self) -> bool:
        return self._ws.is_connected

    async def ping(self) -> float:
        return await self._rest.ping()

    async def last_heartbeat_at(self) -> datetime:
        return self._rest.last_heartbeat_at

    async def is_short_allowed(self, symbol: str) -> bool:
        # Linear perpetuals are inherently shortable.
        return True

    # ── Order management ───────────────────────────────────────────────────

    async def place_order(self, order: Order) -> OrderResult:
        self._register_link_id(order)
        return await self._place(
            mapping.order_create_payload(order, category=self._config.category)
        )

    async def place_order_protected(
        self,
        order: Order,
        *,
        take_profit: Decimal,
        stop_loss: Decimal,
    ) -> OrderResult:
        """Submit *order* with TP/SL attached (``tpslMode=Full``).

        Args:
            order: Fully specified order with client-side ``order_id``.
            take_profit: Take-profit trigger price.
            stop_loss: Stop-loss trigger price.

        Returns:
            :class:`OrderResult` with the broker-assigned ``order_id``.
        """
        self._register_link_id(order)
        payload = mapping.order_create_payload(
            order,
            category=self._config.category,
            take_profit=take_profit,
            stop_loss=stop_loss,
        )
        return await self._place(payload)

    def _register_link_id(self, order: Order) -> None:
        """Remember the digest → client-id pair before the order leaves us.

        Registered ahead of the REST call so WS updates that race the
        placement acknowledgement still translate to the client ``order_id``.
        """
        self._client_id_by_link_id[mapping.order_link_id(order.order_id)] = order.order_id

    async def _place(self, payload: dict[str, object]) -> OrderResult:
        result = await self._rest.post("/v5/order/create", payload)
        broker_order_id = str(result["orderId"])
        self._symbol_by_order_id[broker_order_id] = str(payload["symbol"])
        log.info(
            "bybit_order_placed",
            broker_order_id=broker_order_id,
            order_link_id=payload.get("orderLinkId"),
            symbol=payload["symbol"],
        )
        return OrderResult(order_id=broker_order_id, status=OrderStatus.SUBMITTED)

    async def cancel_order(self, order_id: str) -> bool:
        symbol = await self._resolve_symbol(order_id)
        if symbol is None:
            return False
        try:
            await self._rest.post(
                "/v5/order/cancel",
                {"category": self._config.category, "symbol": symbol, "orderId": order_id},
            )
        except OrderRejectedError as exc:
            if exc.reason in _CANCEL_NOOP_RET_CODES:
                log.info("bybit_cancel_noop", broker_order_id=order_id, reason=exc.reason)
                return False
            raise
        return True

    async def amend_order(self, order_id: str, **kwargs: object) -> bool:
        symbol = await self._resolve_symbol(order_id)
        if symbol is None:
            return False
        payload = mapping.order_amend_payload(
            category=self._config.category,
            symbol=symbol,
            order_id=order_id,
            amendments=kwargs,
        )
        await self._rest.post("/v5/order/amend", payload)
        return True

    async def get_order(self, order_id: str) -> Order | None:
        result = await self._rest.get(
            "/v5/order/realtime",
            {
                "category": self._config.category,
                "orderId": order_id,
                "settleCoin": self._config.settle_coin,
            },
        )
        items = result.get("list", [])
        if not items:
            return None
        order = mapping.rest_order(items[0])
        self._symbol_by_order_id[order.order_id] = order.symbol
        return order

    async def get_open_orders(self, symbol: str | None = None) -> list[Order]:
        params: dict[str, str] = {"category": self._config.category, "openOnly": "0"}
        if symbol is None:
            params["settleCoin"] = self._config.settle_coin
        else:
            params["symbol"] = symbol
        result = await self._rest.get("/v5/order/realtime", params)
        return [mapping.rest_order(item) for item in result.get("list", [])]

    # ── Positions & account ────────────────────────────────────────────────

    async def get_positions(self, symbol: str | None = None) -> list[Position]:
        params: dict[str, str] = {"category": self._config.category}
        if symbol is None:
            params["settleCoin"] = self._config.settle_coin
        else:
            params["symbol"] = symbol
        result = await self._rest.get("/v5/position/list", params)
        positions = (mapping.rest_position(item) for item in result.get("list", []))
        return [p for p in positions if p is not None]

    async def get_balance(self) -> Balance:
        for coin in self._wallet_coins(await self._wallet()):
            if str(coin.get("coin")) == self._config.settle_coin:
                return mapping.wallet_coin_balance(coin)
        raise InconsistentDataError(
            f"wallet balance for {self._config.settle_coin} not found in account snapshot"
        )

    async def get_symbol_info(self, symbol: str) -> SymbolInfo:
        result = await self._rest.get(
            "/v5/market/instruments-info",
            {"category": self._config.category, "symbol": symbol},
            signed=False,
        )
        items = result.get("list", [])
        if not items:
            raise SymbolNotSupportedError(f"symbol {symbol} is not listed on Bybit linear")
        return mapping.instrument_symbol_info(
            items[0],
            maker_fee_bps=self._config.default_maker_fee_bps,
            taker_fee_bps=self._config.default_taker_fee_bps,
        )

    async def get_account_info(self) -> AccountInfo:
        account = await self._wallet()
        balances = tuple(mapping.wallet_coin_balance(coin) for coin in self._wallet_coins(account))
        return AccountInfo(
            account_id=str(account.get("accountType", _ACCOUNT_TYPE)),
            currency=self._config.settle_coin,
            balances=balances,
        )

    # ── Streaming updates ──────────────────────────────────────────────────

    async def stream_order_updates(self) -> AsyncIterator[OrderUpdate]:
        await self._ws.start()

        async def _generate() -> AsyncIterator[OrderUpdate]:
            async for item in self._ws.updates(ORDER_TOPIC):
                update = mapping.ws_order_update(item)
                client_id = self._client_id_by_link_id.get(update.order_id)
                if client_id is not None:
                    update = update.model_copy(update={"order_id": client_id})
                yield update

        return _generate()

    async def stream_position_updates(self) -> AsyncIterator[PositionUpdate]:
        await self._ws.start()

        async def _generate() -> AsyncIterator[PositionUpdate]:
            async for item in self._ws.updates(POSITION_TOPIC):
                update = mapping.ws_position_update(item)
                if update is not None:
                    yield update

        return _generate()

    # ── Internals ──────────────────────────────────────────────────────────

    async def _resolve_symbol(self, order_id: str) -> str | None:
        symbol = self._symbol_by_order_id.get(order_id)
        if symbol is not None:
            return symbol
        order = await self.get_order(order_id)
        if order is None:
            log.warning("bybit_order_symbol_unresolved", broker_order_id=order_id)
            return None
        return order.symbol

    async def _wallet(self) -> dict[str, object]:
        result = await self._rest.get("/v5/account/wallet-balance", {"accountType": _ACCOUNT_TYPE})
        accounts = result.get("list", [])
        if not accounts:
            raise InconsistentDataError("empty wallet-balance response")
        account: dict[str, object] = accounts[0]
        return account

    @staticmethod
    def _wallet_coins(account: dict[str, object]) -> list[dict[str, object]]:
        coins = account.get("coin", [])
        return list(coins) if isinstance(coins, list) else []
