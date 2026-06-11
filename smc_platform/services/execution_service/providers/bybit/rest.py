"""Bybit v5 signed REST client.

Thin async transport over ``httpx`` implementing the Bybit v5 HMAC-SHA256
authentication scheme.  Responsibilities:

* request signing (``timestamp + api_key + recv_window + payload``);
* Decimal-safe JSON parsing (``parse_float=Decimal`` — float never enters);
* mapping Bybit ``retCode`` values onto the shared provider exception
  hierarchy;
* heartbeat bookkeeping for ``EmergencyProtection`` disconnect detection;
* bounded exponential-backoff retries for idempotent (GET) requests.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from urllib.parse import urlencode

import httpx
import structlog

from smc_platform.shared.interfaces.exceptions import (
    AuthenticationError,
    InsufficientBalanceError,
    OrderRejectedError,
    ProviderConnectionError,
    ProviderError,
    RateLimitError,
    SymbolNotSupportedError,
)

from ...config import ExecutionConfig

log = structlog.get_logger(__name__)

_EPOCH = datetime.fromtimestamp(0, tz=UTC)
_MS_PER_SECOND = 1000
_DEFAULT_RETRY_AFTER_SECONDS = 1.0

# Bybit v5 retCode families.  https://bybit-exchange.github.io/docs/v5/error
_AUTH_RET_CODES = frozenset({10003, 10004, 10005, 10010, 33004})
_RATE_LIMIT_RET_CODES = frozenset({10006, 10018})
_BALANCE_RET_CODES = frozenset({110004, 110007, 110012, 110045})
_SYMBOL_RET_CODES = frozenset({10029, 110025})

_ORDER_PATH_PREFIXES = ("/v5/order", "/v5/position")


def _utc_now() -> datetime:
    return datetime.now(UTC)


def raise_for_ret_code(ret_code: int, ret_msg: str, path: str) -> None:
    """Map a non-zero Bybit ``retCode`` onto a provider exception.

    Args:
        ret_code: Bybit return code.
        ret_msg: Bybit return message.
        path: Request path — order/position endpoints reject with
            :class:`OrderRejectedError` by default.

    Raises:
        AuthenticationError: Credential / signature failures.
        RateLimitError: Request quota exceeded.
        InsufficientBalanceError: Margin too low.
        SymbolNotSupportedError: Unknown or untradeable symbol.
        OrderRejectedError: Any other failure on an order/position endpoint.
        ProviderError: Any other failure elsewhere.
    """
    message = f"Bybit retCode={ret_code}: {ret_msg}"
    if ret_code in _AUTH_RET_CODES:
        raise AuthenticationError(message)
    if ret_code in _RATE_LIMIT_RET_CODES:
        raise RateLimitError(message, retry_after_seconds=_DEFAULT_RETRY_AFTER_SECONDS)
    if ret_code in _BALANCE_RET_CODES:
        raise InsufficientBalanceError(message)
    if ret_code in _SYMBOL_RET_CODES:
        raise SymbolNotSupportedError(message)
    if path.startswith(_ORDER_PATH_PREFIXES):
        raise OrderRejectedError(message, reason=str(ret_code))
    raise ProviderError(message)


class BybitRestClient:
    """Signed async HTTP client for the Bybit v5 REST API.

    Args:
        config: Execution configuration (credentials, URLs, timeouts).
        client: Injectable ``httpx.AsyncClient`` (tests use
            ``httpx.MockTransport``).  When omitted, an owned client bound
            to :attr:`ExecutionConfig.rest_base_url` is created.
        clock: Injectable UTC clock for deterministic signing in tests.
    """

    def __init__(
        self,
        config: ExecutionConfig,
        *,
        client: httpx.AsyncClient | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._config = config
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=config.rest_base_url,
            timeout=config.request_timeout_seconds,
        )
        self._clock = clock or _utc_now
        self._last_heartbeat = _EPOCH

    @property
    def last_heartbeat_at(self) -> datetime:
        """UTC timestamp of the most recent successful exchange."""
        return self._last_heartbeat

    async def aclose(self) -> None:
        """Close the underlying HTTP client if owned."""
        if self._owns_client:
            await self._client.aclose()

    # ── Signing ────────────────────────────────────────────────────────────

    def sign(self, timestamp_ms: str, payload: str) -> str:
        """Compute the v5 request signature.

        Args:
            timestamp_ms: Request timestamp in milliseconds (string).
            payload: Query string (GET) or compact JSON body (POST).

        Returns:
            Hex-encoded HMAC-SHA256 signature.
        """
        message = (
            f"{timestamp_ms}"
            f"{self._config.api_key.get_secret_value()}"
            f"{self._config.recv_window_ms}"
            f"{payload}"
        )
        return hmac.new(
            self._config.api_secret.get_secret_value().encode(),
            message.encode(),
            hashlib.sha256,
        ).hexdigest()

    def _auth_headers(self, payload: str) -> dict[str, str]:
        timestamp_ms = str(int(self._clock().timestamp() * _MS_PER_SECOND))
        return {
            "X-BAPI-API-KEY": self._config.api_key.get_secret_value(),
            "X-BAPI-TIMESTAMP": timestamp_ms,
            "X-BAPI-RECV-WINDOW": str(self._config.recv_window_ms),
            "X-BAPI-SIGN": self.sign(timestamp_ms, payload),
        }

    # ── Requests ───────────────────────────────────────────────────────────

    async def get(
        self,
        path: str,
        params: Mapping[str, str] | None = None,
        *,
        signed: bool = True,
    ) -> dict[str, Any]:
        """Issue a GET request with bounded transport retries.

        Args:
            path: API path, e.g. ``/v5/order/realtime``.
            params: Query parameters.
            signed: Whether to attach authentication headers.

        Returns:
            The ``result`` object of the Bybit response envelope.

        Raises:
            ProviderConnectionError: Transport failure after all retries,
                or a non-2xx HTTP status.
        """
        query = urlencode(params or {})
        url = f"{path}?{query}" if query else path
        headers = self._auth_headers(query) if signed else {}
        last_error: httpx.TransportError | None = None
        for attempt in range(self._config.max_retries + 1):
            try:
                response = await self._client.get(url, headers=headers)
            except httpx.TransportError as exc:
                last_error = exc
                delay = self._config.retry_backoff_base_seconds * (2**attempt)
                log.warning(
                    "bybit_get_transport_retry",
                    path=path,
                    attempt=attempt,
                    delay_seconds=delay,
                    error=str(exc),
                )
                await asyncio.sleep(delay)
                continue
            return self._parse(response, path)
        raise ProviderConnectionError(
            f"GET {path} failed after {self._config.max_retries + 1} attempts: {last_error}"
        ) from last_error

    async def post(self, path: str, body: Mapping[str, object]) -> dict[str, Any]:
        """Issue a signed POST request (no transport retries — not idempotent).

        Args:
            path: API path, e.g. ``/v5/order/create``.
            body: JSON-serialisable request body.

        Returns:
            The ``result`` object of the Bybit response envelope.

        Raises:
            ProviderConnectionError: On transport failure or non-2xx status.
        """
        body_str = json.dumps(body, separators=(",", ":"))
        headers = self._auth_headers(body_str)
        headers["Content-Type"] = "application/json"
        try:
            response = await self._client.post(path, content=body_str, headers=headers)
        except httpx.TransportError as exc:
            raise ProviderConnectionError(f"POST {path} transport failure: {exc}") from exc
        return self._parse(response, path)

    async def ping(self) -> float:
        """Measure round-trip latency via the public server-time endpoint.

        Returns:
            Latency in milliseconds.

        Raises:
            ProviderConnectionError: If the endpoint is unreachable.
        """
        started = time.perf_counter()
        await self.get("/v5/market/time", signed=False)
        return (time.perf_counter() - started) * _MS_PER_SECOND

    # ── Response handling ──────────────────────────────────────────────────

    def _parse(self, response: httpx.Response, path: str) -> dict[str, Any]:
        if response.status_code != httpx.codes.OK:
            raise ProviderConnectionError(
                f"{path} returned HTTP {response.status_code}: {response.text[:200]}"
            )
        data: dict[str, Any] = json.loads(response.text, parse_float=Decimal)
        ret_code = int(data.get("retCode", -1))
        if ret_code != 0:
            raise_for_ret_code(ret_code, str(data.get("retMsg", "")), path)
        self._last_heartbeat = self._clock()
        result: dict[str, Any] = data.get("result", {})
        return result
