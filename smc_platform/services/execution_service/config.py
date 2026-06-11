"""Execution Service configuration.

A single frozen Pydantic v2 model holds every knob that affects order
placement, fill tracking, and the Bybit transport layer (REST + private
WebSocket).  Credentials are sourced from the environment via
:meth:`ExecutionConfig.from_env` — never from TOML presets.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, Field, SecretStr

from smc_platform.shared.interfaces.exceptions import AuthenticationError

ENV_API_KEY = "BYBIT_API_KEY"
ENV_API_SECRET = "BYBIT_API_SECRET"  # nosec B105 — env var name, not a credential

_MAINNET_REST_URL = "https://api.bybit.com"
_TESTNET_REST_URL = "https://api-testnet.bybit.com"
_MAINNET_WS_PRIVATE_URL = "wss://stream.bybit.com/v5/private"
_TESTNET_WS_PRIVATE_URL = "wss://stream-testnet.bybit.com/v5/private"


class ExecutionConfig(BaseModel, frozen=True):
    """Immutable configuration for the Execution Service.

    Args:
        api_key: Bybit API key (use :meth:`from_env` in production).
        api_secret: Bybit API secret.
        testnet: If True (default), all REST/WS endpoints target the Bybit
            testnet.  Mainnet must be enabled explicitly.
        category: Bybit v5 product category.  Only USDT linear perpetuals
            are supported in this iteration.
        settle_coin: Settlement coin for linear contracts; used for
            balance lookups and as the ``settleCoin`` filter on order and
            position queries.
        recv_window_ms: Bybit ``X-BAPI-RECV-WINDOW`` in milliseconds.
        request_timeout_seconds: Per-request HTTP timeout.
        fill_timeout_seconds: How long :class:`ExecutionEngine` waits for a
            terminal order state before cancelling and releasing the risk
            reservation.
        max_retries: Transport-level retries for idempotent (GET) requests.
        retry_backoff_base_seconds: Exponential backoff base between
            retries: ``base * 2**attempt``.
        ws_ping_interval_seconds: Cadence of application-level ``ping``
            ops on the private WebSocket (Bybit requires <= 20 s).
        ws_reconnect_initial_seconds: Initial reconnect backoff after a
            WebSocket disconnect.
        ws_reconnect_max_seconds: Reconnect backoff ceiling.
        ws_auth_window_ms: Validity window for the WebSocket auth
            signature (``expires = now + window``).
        default_maker_fee_bps: Maker fee reported in :class:`SymbolInfo`
            (Bybit's instruments endpoint does not include fees).
        default_taker_fee_bps: Taker fee reported in :class:`SymbolInfo`.
    """

    api_key: SecretStr
    api_secret: SecretStr
    testnet: bool = True
    category: Literal["linear"] = "linear"
    settle_coin: str = Field(default="USDT", min_length=1)

    # ── REST transport ─────────────────────────────────────────────────────
    recv_window_ms: int = Field(default=5000, ge=100, le=60_000)
    request_timeout_seconds: float = Field(default=10.0, gt=0, le=120)
    max_retries: int = Field(default=3, ge=0, le=10)
    retry_backoff_base_seconds: float = Field(default=0.5, gt=0, le=30)

    # ── Fill tracking ──────────────────────────────────────────────────────
    fill_timeout_seconds: float = Field(default=30.0, gt=0, le=3600)

    # ── WebSocket transport ────────────────────────────────────────────────
    ws_ping_interval_seconds: float = Field(default=20.0, gt=0, le=20)
    ws_reconnect_initial_seconds: float = Field(default=1.0, gt=0, le=60)
    ws_reconnect_max_seconds: float = Field(default=30.0, gt=0, le=600)
    ws_auth_window_ms: int = Field(default=10_000, ge=1000, le=60_000)

    # ── Fee schedule (not exposed by instruments-info) ─────────────────────
    default_maker_fee_bps: Decimal = Field(default=Decimal("2"), ge=0)
    default_taker_fee_bps: Decimal = Field(default=Decimal("5.5"), ge=0)

    @property
    def rest_base_url(self) -> str:
        """REST base URL for the configured environment."""
        return _TESTNET_REST_URL if self.testnet else _MAINNET_REST_URL

    @property
    def ws_private_url(self) -> str:
        """Private WebSocket URL for the configured environment."""
        return _TESTNET_WS_PRIVATE_URL if self.testnet else _MAINNET_WS_PRIVATE_URL

    @classmethod
    def from_env(
        cls,
        *,
        env: Mapping[str, str] | None = None,
        **overrides: Any,
    ) -> ExecutionConfig:
        """Build a config with credentials sourced from the environment.

        Args:
            env: Environment mapping; defaults to ``os.environ``.
            **overrides: Any non-credential field override.

        Returns:
            A fully validated :class:`ExecutionConfig`.

        Raises:
            AuthenticationError: If either credential variable is missing
                or empty.
        """
        source = os.environ if env is None else env
        api_key = source.get(ENV_API_KEY, "")
        api_secret = source.get(ENV_API_SECRET, "")
        if not api_key or not api_secret:
            raise AuthenticationError(
                f"{ENV_API_KEY} and {ENV_API_SECRET} environment variables must be set"
            )
        return cls(api_key=SecretStr(api_key), api_secret=SecretStr(api_secret), **overrides)
