"""Abstract MarketDataProvider interface."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from datetime import datetime

from smc_platform.shared.domain.candle import Candle
from smc_platform.shared.domain.types import UTCDatetime

from .dto import Quote, ValidationReport


class MarketDataProvider(ABC):
    """Contract for all market data sources (exchange, data vendor, replay).

    Implementations must guarantee:
    - Only closed (completed) candles are yielded or returned.
    - Timestamps are monotonically increasing within any result set.
    - All Decimal fields use the platform's configured decimal context.
    """

    # ── Provider metadata ──────────────────────────────────────────────────────

    @property
    @abstractmethod
    def supported_timeframes(self) -> frozenset[str]:  # pragma: no cover
        """Timeframes this provider can supply, e.g. ``frozenset(["1h", "4h"])``."""

    @property
    @abstractmethod
    def supported_symbols(self) -> frozenset[str] | None:  # pragma: no cover
        """Symbols available on this provider, or ``None`` meaning "any symbol"."""

    @property
    @abstractmethod
    def max_history_bars(self) -> int | None:  # pragma: no cover
        """Maximum number of historical bars available, or ``None`` for unlimited."""

    @property
    @abstractmethod
    def is_connected(self) -> bool:  # pragma: no cover
        """True while the underlying connection or session is active."""

    @abstractmethod
    async def last_heartbeat_at(self) -> datetime:  # pragma: no cover
        """UTC timestamp of the most recent successful data exchange.

        Used by ``EmergencyProtection`` to detect data-feed disconnects.
        Returns ``datetime.fromtimestamp(0, UTC)`` if never seen.
        """

    # ── Data access ────────────────────────────────────────────────────────────

    @abstractmethod
    async def get_historical_candles(
        self,
        symbol: str,
        timeframe: str,
        start: UTCDatetime,
        end: UTCDatetime,
        limit: int | None = None,
    ) -> list[Candle]:  # pragma: no cover
        """Fetch closed OHLCV candles for a time range.

        Args:
            symbol: Trading pair, e.g. ``BTCUSDT``.
            timeframe: Candle interval, e.g. ``1h``.
            start: Range start (inclusive, UTC).
            end: Range end (inclusive, UTC).
            limit: If set, return only the last *limit* candles within the range.

        Returns:
            List of closed Candle objects sorted by timestamp ascending.

        Raises:
            InconsistentDataError: If returned timestamps are not strictly
                monotonically increasing.
            SymbolNotSupportedError: If *symbol* is not available.
            ProviderConnectionError: If the provider is not reachable.
        """

    @abstractmethod
    async def stream_candles(
        self,
        symbol: str,
        timeframe: str,
    ) -> AsyncIterator[Candle]:  # pragma: no cover
        """Open a live stream of closed candles.

        Yields only completed candles (no partial bars).  On reconnect the
        implementation must fetch and re-yield any candles missed during the
        outage before resuming the live stream.

        Usage::

            stream = await provider.stream_candles("BTCUSDT", "1h")
            async for candle in stream:
                process(candle)

        Args:
            symbol: Trading pair.
            timeframe: Candle interval.

        Returns:
            An :class:`AsyncIterator` of closed :class:`Candle` objects.

        Raises:
            SymbolNotSupportedError: If *symbol* is not available.
            ProviderConnectionError: If the provider is not reachable.
        """

    @abstractmethod
    async def get_current_quote(self, symbol: str) -> Quote:  # pragma: no cover
        """Fetch the current best bid/ask for a symbol.

        Args:
            symbol: Trading pair.

        Returns:
            :class:`Quote` with bid, ask, and timestamp.

        Raises:
            SymbolNotSupportedError: If *symbol* is not available.
            ProviderConnectionError: If the provider is not reachable.
        """

    @abstractmethod
    async def validate_data(self, candles: list[Candle]) -> ValidationReport:  # pragma: no cover
        """Run data-quality checks over a candle series.

        Checks performed:
        - Duplicate timestamps.
        - Non-monotonic timestamps.
        - OHLC price invariants (low ≤ open, close ≤ high).
        - Unexpected gaps (missing bars for the declared timeframe).

        Args:
            candles: Ordered candle series to validate.

        Returns:
            :class:`ValidationReport` with ``valid=True`` if no issues found,
            otherwise ``valid=False`` with a list of :class:`ValidationIssue`.
        """
