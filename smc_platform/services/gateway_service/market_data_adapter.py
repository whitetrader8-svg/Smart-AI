"""Market-data adapter that delegates heartbeat to the live broker.

The Risk Manager emergency watcher only needs ``last_heartbeat_at()`` from
the market-data provider in v1.  Full kline streaming is deferred until a
background candle loop is added.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import datetime

from smc_platform.shared.domain.candle import Candle
from smc_platform.shared.domain.types import UTCDatetime
from smc_platform.shared.interfaces.broker import BrokerProvider
from smc_platform.shared.interfaces.dto import Quote, ValidationReport
from smc_platform.shared.interfaces.market_data import MarketDataProvider


class BrokerBackedMarketDataProvider(MarketDataProvider):
    """Thin :class:`MarketDataProvider` backed by a :class:`BrokerProvider`.

    Heartbeat reflects the broker's last successful REST/WS exchange so the
    emergency ``DATA_DISCONNECTED`` trigger stays coupled to live connectivity.
    Data-access methods are stubbed — not required for the webhook path.
    """

    def __init__(self, broker: BrokerProvider) -> None:
        self._broker = broker

    @property
    def supported_timeframes(self) -> frozenset[str]:
        return frozenset({"1m", "5m", "15m", "30m", "1h", "4h", "1d"})

    @property
    def supported_symbols(self) -> frozenset[str] | None:
        return None

    @property
    def max_history_bars(self) -> int | None:
        return None

    @property
    def is_connected(self) -> bool:
        return self._broker.is_connected

    async def last_heartbeat_at(self) -> datetime:
        return await self._broker.last_heartbeat_at()

    async def get_historical_candles(
        self,
        symbol: str,
        timeframe: str,
        start: UTCDatetime,
        end: UTCDatetime,
        limit: int | None = None,
    ) -> list[Candle]:
        raise NotImplementedError("live kline history is not implemented in gateway v1")

    async def stream_candles(
        self,
        symbol: str,
        timeframe: str,
    ) -> AsyncIterator[Candle]:
        async def _stub() -> AsyncIterator[Candle]:
            raise NotImplementedError("live kline streaming is not implemented in gateway v1")
            yield  # pragma: no cover — satisfies async generator type

        return _stub()

    async def get_current_quote(self, symbol: str) -> Quote:
        raise NotImplementedError("live quotes are not implemented in gateway v1")

    async def validate_data(self, candles: list[Candle]) -> ValidationReport:
        return ValidationReport(valid=True, issues=())
