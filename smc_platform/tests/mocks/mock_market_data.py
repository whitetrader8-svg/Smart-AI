"""In-memory MarketDataProvider stub for tests."""

from collections.abc import AsyncGenerator, AsyncIterator
from datetime import UTC, datetime

from smc_platform.shared.domain.candle import Candle
from smc_platform.shared.domain.types import UTCDatetime
from smc_platform.shared.interfaces.dto import Quote, ValidationIssue, ValidationReport
from smc_platform.shared.interfaces.exceptions import InconsistentDataError
from smc_platform.shared.interfaces.market_data import MarketDataProvider


class MockMarketDataProvider(MarketDataProvider):
    """Deterministic MarketDataProvider backed by a fixed candle list.

    Args:
        candles: Candles to serve. Defaults to an empty list.
    """

    def __init__(self, candles: list[Candle] | None = None) -> None:
        self._candles: list[Candle] = candles or []
        self._connected: bool = True
        self._last_heartbeat: datetime = datetime.now(UTC)

    async def last_heartbeat_at(self) -> datetime:
        return self._last_heartbeat

    def set_heartbeat(self, ts: datetime) -> None:
        """Force heartbeat timestamp (test helper)."""
        self._last_heartbeat = ts

    def disconnect(self) -> None:
        """Simulate disconnect (test helper)."""
        self._connected = False

    # ── Properties ─────────────────────────────────────────────────────────────

    @property
    def supported_timeframes(self) -> frozenset[str]:
        return frozenset({"1m", "5m", "15m", "1h", "4h", "1d"})

    @property
    def supported_symbols(self) -> frozenset[str] | None:
        return None  # accepts any symbol

    @property
    def max_history_bars(self) -> int | None:
        return None

    @property
    def is_connected(self) -> bool:
        return self._connected

    # ── Data access ────────────────────────────────────────────────────────────

    async def get_historical_candles(
        self,
        symbol: str,
        timeframe: str,
        start: UTCDatetime,
        end: UTCDatetime,
        limit: int | None = None,
    ) -> list[Candle]:
        """Return stored candles filtered by symbol/timeframe/range."""
        result = sorted(
            (
                c
                for c in self._candles
                if c.symbol == symbol and c.timeframe == timeframe and start <= c.timestamp <= end
            ),
            key=lambda c: c.timestamp,
        )
        if limit is not None:
            result = result[-limit:]
        for i in range(1, len(result)):
            if result[i].timestamp <= result[i - 1].timestamp:
                raise InconsistentDataError(
                    f"Non-monotonic timestamp at index {i}: "
                    f"{result[i - 1].timestamp} >= {result[i].timestamp}"
                )
        return result

    async def stream_candles(
        self,
        symbol: str,
        timeframe: str,
    ) -> AsyncIterator[Candle]:
        """Yield stored candles for symbol/timeframe in timestamp order."""
        candles = sorted(
            (c for c in self._candles if c.symbol == symbol and c.timeframe == timeframe),
            key=lambda c: c.timestamp,
        )

        async def _gen() -> AsyncGenerator[Candle, None]:
            for candle in candles:
                yield candle

        return _gen()

    async def get_current_quote(self, symbol: str) -> Quote:
        """Return a synthetic quote derived from the last candle's close price."""
        matching = [c for c in self._candles if c.symbol == symbol]
        if matching:
            last = max(matching, key=lambda c: c.timestamp)
            spread = last.close * self._tick_spread_factor
            return Quote(
                bid=last.close - spread,
                ask=last.close + spread,
                timestamp=last.timestamp,
            )

        from decimal import Decimal

        now = datetime.now(UTC)
        return Quote(bid=Decimal("1"), ask=Decimal("2"), timestamp=now)

    async def validate_data(self, candles: list[Candle]) -> ValidationReport:
        """Check for duplicates and non-monotonic timestamps."""
        issues: list[ValidationIssue] = []
        seen: set[datetime] = set()
        for i, candle in enumerate(candles):
            if candle.timestamp in seen:
                issues.append(
                    ValidationIssue(
                        index=i,
                        code="DUPLICATE_TIMESTAMP",
                        description=f"Duplicate timestamp: {candle.timestamp}",
                    )
                )
            seen.add(candle.timestamp)
            if i > 0 and candle.timestamp <= candles[i - 1].timestamp:
                issues.append(
                    ValidationIssue(
                        index=i,
                        code="NON_MONOTONIC",
                        description=(
                            f"Timestamp {candle.timestamp} ≤ "
                            f"previous {candles[i - 1].timestamp}"
                        ),
                    )
                )
        return ValidationReport(valid=len(issues) == 0, issues=tuple(issues))

    _tick_spread_factor = __import__("decimal").Decimal("0.0001")
