"""Pure mapping functions between domain models and Bybit v5 payloads.

All numeric fields in Bybit v5 responses are JSON strings; they are parsed
straight into ``Decimal`` — float never enters the pipeline.  Unknown or
malformed broker payloads raise :class:`InconsistentDataError` rather than
being silently coerced.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from smc_platform.shared.domain.enums import (
    OrderStatus,
    OrderType,
    PositionStatus,
    Side,
    TimeInForce,
)
from smc_platform.shared.domain.order import Order
from smc_platform.shared.domain.position import Position
from smc_platform.shared.interfaces.dto import (
    Balance,
    OrderUpdate,
    PositionUpdate,
    SymbolInfo,
)
from smc_platform.shared.interfaces.exceptions import (
    DataValidationError,
    InconsistentDataError,
)

_SIDE_TO_BYBIT: Mapping[Side, str] = {Side.BUY: "Buy", Side.SELL: "Sell"}
_BYBIT_TO_SIDE: Mapping[str, Side] = {"Buy": Side.BUY, "Sell": Side.SELL}

_TIF_TO_BYBIT: Mapping[TimeInForce, str] = {
    TimeInForce.GTC: "GTC",
    TimeInForce.IOC: "IOC",
    TimeInForce.FOK: "FOK",
    # TimeInForce.DAY intentionally absent — Bybit has no session-bound TIF.
}
_BYBIT_TO_TIF: Mapping[str, TimeInForce] = {
    "GTC": TimeInForce.GTC,
    "IOC": TimeInForce.IOC,
    "FOK": TimeInForce.FOK,
    "PostOnly": TimeInForce.GTC,
}

_BYBIT_TO_STATUS: Mapping[str, OrderStatus] = {
    "Created": OrderStatus.SUBMITTED,
    "New": OrderStatus.SUBMITTED,
    "Untriggered": OrderStatus.SUBMITTED,
    "Triggered": OrderStatus.SUBMITTED,
    "PartiallyFilled": OrderStatus.PARTIALLY_FILLED,
    "Filled": OrderStatus.FILLED,
    "Cancelled": OrderStatus.CANCELLED,
    "PartiallyFilledCanceled": OrderStatus.CANCELLED,
    "Deactivated": OrderStatus.CANCELLED,
    "Expired": OrderStatus.CANCELLED,
    "Rejected": OrderStatus.REJECTED,
}

# Bybit triggerDirection: 1 = trigger on rise, 2 = trigger on fall.
_TRIGGER_DIRECTION_RISE = 1
_TRIGGER_DIRECTION_FALL = 2

# Bybit caps orderLinkId at 45 characters; internal order ids are longer
# structured strings, so they are compressed to a fixed-length digest prefix.
_ORDER_LINK_ID_LENGTH = 36


def order_link_id(order_id: str) -> str:
    """Derive the Bybit ``orderLinkId`` for a client *order_id*.

    Bybit rejects ``orderLinkId`` values longer than 45 characters
    (retCode=10001) while internal order ids are ~80-character structured
    strings.  A truncated SHA-256 digest is deterministic, so the broker-side
    idempotency guarantee is preserved: resubmitting the same intent always
    produces the same link id.

    Args:
        order_id: Internal client order identifier of any length.

    Returns:
        Lowercase hex digest prefix, exactly 36 characters.
    """
    return hashlib.sha256(order_id.encode()).hexdigest()[:_ORDER_LINK_ID_LENGTH]


def to_decimal(value: object) -> Decimal | None:
    """Parse a Bybit numeric string; empty / zero / missing → None.

    Args:
        value: Raw field from a Bybit payload.

    Returns:
        The parsed ``Decimal`` or None for absent/zero sentinel values.

    Raises:
        InconsistentDataError: If the value is non-empty but unparseable.
    """
    if value is None or value == "":
        return None
    try:
        parsed = Decimal(str(value))
    except InvalidOperation as exc:
        raise InconsistentDataError(f"unparseable decimal field: {value!r}") from exc
    if parsed == 0:
        return None
    return parsed


def require_decimal(value: object, field: str) -> Decimal:
    """Parse a mandatory Bybit numeric string.

    Args:
        value: Raw field from a Bybit payload.
        field: Field name for error context.

    Returns:
        The parsed ``Decimal`` (zero allowed).

    Raises:
        InconsistentDataError: If the value is missing or unparseable.
    """
    if value is None or value == "":
        raise InconsistentDataError(f"missing required decimal field: {field}")
    try:
        return Decimal(str(value))
    except InvalidOperation as exc:
        raise InconsistentDataError(f"unparseable decimal field {field}: {value!r}") from exc


def ms_to_datetime(value: object) -> datetime:
    """Convert a Bybit millisecond timestamp (str or int) to UTC datetime.

    Raises:
        InconsistentDataError: If the value is missing or unparseable.
    """
    if value is None or value == "":
        raise InconsistentDataError("missing timestamp field")
    try:
        millis = int(str(value))
    except ValueError as exc:
        raise InconsistentDataError(f"unparseable timestamp: {value!r}") from exc
    return datetime.fromtimestamp(millis / 1000, tz=UTC)


def to_order_status(raw: str) -> OrderStatus:
    """Map a Bybit ``orderStatus`` string onto :class:`OrderStatus`.

    Raises:
        InconsistentDataError: If the status is unknown.
    """
    status = _BYBIT_TO_STATUS.get(raw)
    if status is None:
        raise InconsistentDataError(f"unknown Bybit order status: {raw!r}")
    return status


# ── Outbound: domain → Bybit payloads ───────────────────────────────────────


def order_create_payload(
    order: Order,
    *,
    category: str,
    take_profit: Decimal | None = None,
    stop_loss: Decimal | None = None,
) -> dict[str, object]:
    """Build the ``POST /v5/order/create`` body for *order*.

    A digest of the client ``order_id`` (see :func:`order_link_id`) is sent
    as ``orderLinkId`` (Bybit's idempotency key), so duplicate submissions of
    the same intent are rejected broker-side.

    Args:
        order: Domain order to submit.
        category: Bybit product category (``linear``).
        take_profit: Optional TP trigger attached to the entry order.
        stop_loss: Optional SL trigger attached to the entry order.

    Returns:
        JSON-serialisable request body (Decimals rendered as strings).

    Raises:
        DataValidationError: If the order uses features Bybit cannot
            express (e.g. ``TimeInForce.DAY``).
    """
    if order.time_in_force not in _TIF_TO_BYBIT:
        raise DataValidationError(f"time_in_force {order.time_in_force} is not supported by Bybit")
    body: dict[str, object] = {
        "category": category,
        "symbol": order.symbol,
        "side": _SIDE_TO_BYBIT[order.side],
        "orderType": "Market"
        if order.order_type in {OrderType.MARKET, OrderType.STOP}
        else "Limit",
        "qty": str(order.quantity),
        "orderLinkId": order_link_id(order.order_id),
    }
    if order.order_type in {OrderType.LIMIT, OrderType.STOP_LIMIT}:
        # Validated non-None by the Order model for these types.
        body["price"] = str(order.price)
        body["timeInForce"] = _TIF_TO_BYBIT[order.time_in_force]
    if order.order_type in {OrderType.STOP, OrderType.STOP_LIMIT}:
        body["triggerPrice"] = str(order.stop_price)
        body["triggerDirection"] = (
            _TRIGGER_DIRECTION_RISE if order.side is Side.BUY else _TRIGGER_DIRECTION_FALL
        )
    if take_profit is not None:
        body["takeProfit"] = str(take_profit)
    if stop_loss is not None:
        body["stopLoss"] = str(stop_loss)
    if take_profit is not None or stop_loss is not None:
        body["tpslMode"] = "Full"
    return body


def order_amend_payload(
    *,
    category: str,
    symbol: str,
    order_id: str,
    amendments: Mapping[str, object],
) -> dict[str, object]:
    """Build the ``POST /v5/order/amend`` body.

    Args:
        category: Bybit product category.
        symbol: Trading pair of the order being amended.
        order_id: Broker-assigned order identifier.
        amendments: Domain-keyed fields (``price``, ``quantity``,
            ``stop_price``) with their new values.

    Returns:
        JSON-serialisable request body.

    Raises:
        DataValidationError: If an amendment key is not supported.
    """
    key_map = {"price": "price", "quantity": "qty", "stop_price": "triggerPrice"}
    body: dict[str, object] = {"category": category, "symbol": symbol, "orderId": order_id}
    for key, value in amendments.items():
        bybit_key = key_map.get(key)
        if bybit_key is None:
            raise DataValidationError(f"unsupported amend field: {key!r}")
        body[bybit_key] = str(value)
    return body


# ── Inbound: Bybit payloads → domain / DTOs ─────────────────────────────────


def ws_order_update(item: Mapping[str, Any]) -> OrderUpdate:
    """Map a private-WS ``order`` topic item onto :class:`OrderUpdate`.

    Prefers ``orderLinkId`` (digest of our client id, translated back to the
    client ``order_id`` by the provider) so updates resolve even when they
    race ahead of the REST placement acknowledgement.
    """
    order_id = item.get("orderLinkId") or item["orderId"]
    return OrderUpdate(
        order_id=str(order_id),
        status=to_order_status(str(item["orderStatus"])),
        timestamp=ms_to_datetime(item.get("updatedTime")),
        filled_quantity=to_decimal(item.get("cumExecQty")) or Decimal("0"),
        average_price=to_decimal(item.get("avgPrice")),
    )


def ws_position_update(item: Mapping[str, Any]) -> PositionUpdate | None:
    """Map a private-WS ``position`` topic item onto :class:`PositionUpdate`.

    Returns:
        None for flat/closing snapshots (size 0 or no side) which carry no
        mark-to-market information.
    """
    side = _BYBIT_TO_SIDE.get(str(item.get("side", "")))
    size = to_decimal(item.get("size"))
    entry = to_decimal(item.get("entryPrice"))
    mark = to_decimal(item.get("markPrice"))
    if side is None or size is None or entry is None or mark is None:
        return None
    symbol = str(item["symbol"])
    return PositionUpdate(
        position_id=f"{symbol}-{item.get('positionIdx', 0)}",
        symbol=symbol,
        side=side,
        quantity=size,
        entry_price=entry,
        current_price=mark,
        timestamp=ms_to_datetime(item.get("updatedTime")),
    )


def rest_order(item: Mapping[str, Any]) -> Order:
    """Map a ``GET /v5/order/realtime`` list item onto a domain :class:`Order`."""
    has_trigger = to_decimal(item.get("triggerPrice")) is not None
    raw_type = str(item.get("orderType", ""))
    if raw_type == "Limit":
        order_type = OrderType.STOP_LIMIT if has_trigger else OrderType.LIMIT
    elif raw_type == "Market":
        order_type = OrderType.STOP if has_trigger else OrderType.MARKET
    else:
        raise InconsistentDataError(f"unknown Bybit order type: {raw_type!r}")
    raw_side = str(item.get("side", ""))
    side = _BYBIT_TO_SIDE.get(raw_side)
    if side is None:
        raise InconsistentDataError(f"unknown Bybit side: {raw_side!r}")
    return Order(
        order_id=str(item["orderId"]),
        symbol=str(item["symbol"]),
        side=side,
        order_type=order_type,
        quantity=require_decimal(item.get("qty"), "qty"),
        price=to_decimal(item.get("price")),
        stop_price=to_decimal(item.get("triggerPrice")),
        time_in_force=_BYBIT_TO_TIF.get(str(item.get("timeInForce", "")), TimeInForce.GTC),
        status=to_order_status(str(item["orderStatus"])),
        created_at=ms_to_datetime(item.get("createdTime")),
        updated_at=ms_to_datetime(item.get("updatedTime")),
    )


def rest_position(item: Mapping[str, Any]) -> Position | None:
    """Map a ``GET /v5/position/list`` item onto a domain :class:`Position`.

    Returns:
        None for flat entries (size 0 / sideless), which Bybit includes in
        list responses.
    """
    side = _BYBIT_TO_SIDE.get(str(item.get("side", "")))
    size = to_decimal(item.get("size"))
    entry = to_decimal(item.get("avgPrice"))
    if side is None or size is None or entry is None:
        return None
    mark = to_decimal(item.get("markPrice")) or entry
    symbol = str(item["symbol"])
    return Position(
        position_id=f"{symbol}-{item.get('positionIdx', 0)}",
        symbol=symbol,
        side=side,
        quantity=size,
        entry_price=entry,
        current_price=mark,
        status=PositionStatus.OPEN,
        opened_at=ms_to_datetime(item.get("createdTime")),
        realized_pnl=require_decimal(item.get("curRealisedPnl", "0") or "0", "curRealisedPnl"),
    )


def wallet_coin_balance(item: Mapping[str, Any]) -> Balance:
    """Map a wallet-balance ``coin`` entry onto :class:`Balance`."""
    total = require_decimal(item.get("walletBalance"), "walletBalance")
    locked = to_decimal(item.get("locked")) or Decimal("0")
    available = max(total - locked, Decimal("0"))
    return Balance(
        currency=str(item["coin"]),
        available=available,
        locked=locked,
        total=total,
    )


def instrument_symbol_info(
    item: Mapping[str, Any],
    *,
    maker_fee_bps: Decimal,
    taker_fee_bps: Decimal,
) -> SymbolInfo:
    """Map an ``instruments-info`` item onto :class:`SymbolInfo`.

    Args:
        item: One entry of ``result.list``.
        maker_fee_bps: Fee schedule (not present in instruments-info).
        taker_fee_bps: Fee schedule (not present in instruments-info).
    """
    lot = item.get("lotSizeFilter", {})
    price = item.get("priceFilter", {})
    leverage = item.get("leverageFilter", {})
    max_leverage = require_decimal(leverage.get("maxLeverage"), "maxLeverage")
    return SymbolInfo(
        symbol=str(item["symbol"]),
        min_lot=require_decimal(lot.get("minOrderQty"), "minOrderQty"),
        lot_step=require_decimal(lot.get("qtyStep"), "qtyStep"),
        tick_size=require_decimal(price.get("tickSize"), "tickSize"),
        max_leverage=max_leverage,
        maker_fee_bps=maker_fee_bps,
        taker_fee_bps=taker_fee_bps,
        margin_rate=Decimal("1") / max_leverage,
        is_shortable=True,
        min_notional=to_decimal(lot.get("minNotionalValue")) or Decimal("0"),
    )
