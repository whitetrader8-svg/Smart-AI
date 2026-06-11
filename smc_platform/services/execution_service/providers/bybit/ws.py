"""Bybit v5 private WebSocket client.

Maintains an authenticated connection to ``/v5/private``, subscribes to the
``order`` and ``position`` topics, and fans incoming items out into
per-topic queues consumed by :class:`BybitBrokerProvider` streams.

Connection management (auth handshake, application-level ping every
<= 20 s, reconnect with exponential backoff) runs in a single background
task; consumers only ever see raw topic items.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import time
from collections.abc import AsyncIterator
from contextlib import suppress
from decimal import Decimal
from typing import Any

import structlog
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import WebSocketException

from ...config import ExecutionConfig

log = structlog.get_logger(__name__)

ORDER_TOPIC = "order"
POSITION_TOPIC = "position"
_TOPICS = (ORDER_TOPIC, POSITION_TOPIC)
_MS_PER_SECOND = 1000


class BybitPrivateWebSocket:
    """Private-stream client with auth, keepalive, and auto-reconnect.

    Args:
        config: Execution configuration (credentials, URLs, backoff knobs).
    """

    def __init__(self, config: ExecutionConfig) -> None:
        self._config = config
        self._queues: dict[str, asyncio.Queue[dict[str, Any]]] = {
            topic: asyncio.Queue() for topic in _TOPICS
        }
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._connected = False

    @property
    def is_connected(self) -> bool:
        """True while the socket is open and authenticated."""
        return self._connected

    # ── Lifecycle ──────────────────────────────────────────────────────────

    async def start(self) -> None:
        """Launch the background connection loop (idempotent)."""
        if self._task is not None:
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._run_loop(), name="bybit-private-ws")

    async def stop(self) -> None:
        """Stop the connection loop and close the socket."""
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        self._connected = False

    async def updates(self, topic: str) -> AsyncIterator[dict[str, Any]]:
        """Yield raw items for *topic*, starting the connection if needed.

        Args:
            topic: ``order`` or ``position``.

        Raises:
            KeyError: If the topic is not subscribed by this client.
        """
        queue = self._queues[topic]
        await self.start()
        while True:
            yield await queue.get()

    # ── Protocol helpers (pure, unit-testable) ─────────────────────────────

    def auth_payload(self, expires_ms: int) -> dict[str, object]:
        """Build the ``auth`` op for the private stream.

        Args:
            expires_ms: Signature expiry as a Unix-millisecond timestamp.

        Returns:
            JSON-serialisable auth message.
        """
        signature = hmac.new(
            self._config.api_secret.get_secret_value().encode(),
            f"GET/realtime{expires_ms}".encode(),
            hashlib.sha256,
        ).hexdigest()
        return {
            "op": "auth",
            "args": [self._config.api_key.get_secret_value(), expires_ms, signature],
        }

    def route(self, message: dict[str, Any]) -> None:
        """Fan a parsed WS message out to the matching topic queue.

        Non-topic messages (auth/subscribe acks, pong) are logged and
        dropped; failed auth/subscribe acks are logged as errors.
        """
        topic = str(message.get("topic", ""))
        if topic in self._queues:
            for item in message.get("data", []):
                self._queues[topic].put_nowait(item)
            return
        op = message.get("op")
        if op in {"auth", "subscribe"} and message.get("success") is False:
            log.error("bybit_ws_op_failed", op=op, ret_msg=message.get("ret_msg"))
            return
        log.debug("bybit_ws_control_message", op=op)

    # ── Connection loop (live network — exercised against testnet) ─────────

    async def _run_loop(self) -> None:  # pragma: no cover — live network loop
        backoff = self._config.ws_reconnect_initial_seconds
        while not self._stop_event.is_set():
            try:
                async with connect(self._config.ws_private_url) as ws:
                    await self._handshake(ws)
                    self._connected = True
                    backoff = self._config.ws_reconnect_initial_seconds
                    log.info("bybit_ws_connected", url=self._config.ws_private_url)
                    await self._consume(ws)
            except (OSError, WebSocketException, TimeoutError):
                log.exception("bybit_ws_disconnected")
            finally:
                self._connected = False
            if self._stop_event.is_set():
                break
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, self._config.ws_reconnect_max_seconds)

    async def _handshake(self, ws: ClientConnection) -> None:  # pragma: no cover — live network
        expires_ms = int(time.time() * _MS_PER_SECOND) + self._config.ws_auth_window_ms
        await ws.send(json.dumps(self.auth_payload(expires_ms)))
        await ws.send(json.dumps({"op": "subscribe", "args": list(_TOPICS)}))

    async def _consume(self, ws: ClientConnection) -> None:  # pragma: no cover — live network
        ping_interval = self._config.ws_ping_interval_seconds
        while not self._stop_event.is_set():
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=ping_interval)
            except TimeoutError:
                await ws.send(json.dumps({"op": "ping"}))
                continue
            if isinstance(raw, bytes):
                raw = raw.decode()
            self.route(json.loads(raw, parse_float=Decimal))
