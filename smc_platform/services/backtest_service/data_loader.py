"""Binance public klines REST loader + local JSON cache.

Endpoint: ``https://api.binance.com/api/v3/klines``
- No authentication required for public market data.
- Rate limit: 1200 req/min weight; one ``klines`` call costs 1-2 weight.
- Max ``limit`` per call: 1500 candles.

Response shape (each kline is a 12-element list):
    [
      0  open_time_ms,
      1  open_str,
      2  high_str,
      3  low_str,
      4  close_str,
      5  volume_str,
      6  close_time_ms,
      7  quote_asset_volume,
      8  number_of_trades,
      9  taker_buy_base_asset_volume,
      10 taker_buy_quote_asset_volume,
      11 ignore,
    ]
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx

from smc_platform.shared.domain.candle import Candle

from .exceptions import DataLoadError

_BINANCE_URL = "https://api.binance.com/api/v3/klines"
_MAX_LIMIT = 1500  # Binance max candles per request

_TF_TO_MS: dict[str, int] = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "6h": 21_600_000,
    "8h": 28_800_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
    "3d": 259_200_000,
    "1w": 604_800_000,
}


class BinanceDataLoader:
    """Load historical klines from Binance, paginating as needed.

    Args:
        client: Optional ``httpx.AsyncClient`` to reuse.  If omitted, a new one
            is created per call (less efficient — pass one in for production).
        request_timeout_seconds: Per-request timeout.
        retry_attempts: How many times to retry a single request on transient errors.
        sleep_between_pages_seconds: Politeness delay between paged requests.
    """

    def __init__(
        self,
        client: httpx.AsyncClient | None = None,
        request_timeout_seconds: float = 30.0,
        retry_attempts: int = 3,
        sleep_between_pages_seconds: float = 0.1,
    ) -> None:
        self._owned_client = client is None
        self._client = client or httpx.AsyncClient(timeout=request_timeout_seconds)
        self._timeout = request_timeout_seconds
        self._retries = retry_attempts
        self._sleep = sleep_between_pages_seconds

    async def load(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime,
    ) -> list[Candle]:
        """Fetch closed candles in ``[start, end)``.

        Returns:
            Ordered list of ``Candle`` (oldest first).

        Raises:
            DataLoadError: On non-recoverable HTTP / parse failures, or
                unsupported timeframe.
        """
        if timeframe not in _TF_TO_MS:
            raise DataLoadError(f"Unsupported timeframe: {timeframe}")
        if start >= end:
            return []

        start_ms = int(start.timestamp() * 1000)
        end_ms = int(end.timestamp() * 1000)
        all_klines: list[list[Any]] = []
        cursor = start_ms

        while cursor < end_ms:
            batch = await self._fetch_page(symbol, timeframe, cursor, end_ms)
            if not batch:
                break
            all_klines.extend(batch)
            # Advance cursor past the last open_time
            last_open_ms = int(batch[-1][0])
            advance_ms = _TF_TO_MS[timeframe]
            new_cursor = last_open_ms + advance_ms
            if new_cursor <= cursor:
                break  # safety against infinite loop
            cursor = new_cursor
            # Continue paginating until cursor passes end_ms or batch is empty.
            # Binance may return fewer than ``limit`` rows even when more data
            # exists in the range — never use page size as a termination signal.
            await asyncio.sleep(self._sleep)

        return [self._kline_to_candle(k, symbol, timeframe) for k in all_klines]

    async def _fetch_page(
        self, symbol: str, timeframe: str, start_ms: int, end_ms: int
    ) -> list[list[Any]]:
        params: dict[str, str | int] = {
            "symbol": symbol,
            "interval": timeframe,
            "startTime": start_ms,
            "endTime": end_ms,
            "limit": _MAX_LIMIT,
        }
        last_exc: Exception | None = None
        for attempt in range(self._retries):
            try:
                resp = await self._client.get(_BINANCE_URL, params=params)
                resp.raise_for_status()
                data = resp.json()
                if not isinstance(data, list):
                    raise DataLoadError(f"Unexpected payload: {data!r}")
                return data
            except httpx.HTTPError as e:  # network/transient
                last_exc = e
                if attempt < self._retries - 1:
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue
        raise DataLoadError(
            f"Failed to fetch {symbol} {timeframe} after {self._retries} attempts: {last_exc}"
        )

    @staticmethod
    def _kline_to_candle(kline: list[Any], symbol: str, timeframe: str) -> Candle:
        return Candle(
            symbol=symbol,
            timeframe=timeframe,
            timestamp=datetime.fromtimestamp(int(kline[0]) / 1000, tz=UTC),
            open=Decimal(str(kline[1])),
            high=Decimal(str(kline[2])),
            low=Decimal(str(kline[3])),
            close=Decimal(str(kline[4])),
            volume=Decimal(str(kline[5])),
        )

    async def close(self) -> None:
        """Close the owned HTTP client if we created one."""
        if self._owned_client:
            await self._client.aclose()

    # ── File persistence ─────────────────────────────────────────────────────

    @staticmethod
    async def save_to_file(candles: list[Candle], path: Path) -> None:
        """Serialise candles to JSON.  Preserves ``Decimal`` via str round-trip."""
        path.parent.mkdir(parents=True, exist_ok=True)
        data = [
            {
                "symbol": c.symbol,
                "timeframe": c.timeframe,
                "timestamp": c.timestamp.isoformat(),
                "open": str(c.open),
                "high": str(c.high),
                "low": str(c.low),
                "close": str(c.close),
                "volume": str(c.volume),
            }
            for c in candles
        ]
        path.write_text(json.dumps(data, indent=2))

    @staticmethod
    async def load_from_file(path: Path) -> list[Candle]:
        """Inverse of ``save_to_file``."""
        if not path.exists():
            raise DataLoadError(f"File not found: {path}")
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError as e:
            raise DataLoadError(f"Invalid JSON in {path}: {e}") from e
        return [
            Candle(
                symbol=d["symbol"],
                timeframe=d["timeframe"],
                timestamp=datetime.fromisoformat(d["timestamp"]).astimezone(UTC),
                open=Decimal(d["open"]),
                high=Decimal(d["high"]),
                low=Decimal(d["low"]),
                close=Decimal(d["close"]),
                volume=Decimal(d["volume"]),
            )
            for d in data
        ]


# ── Synthetic generator for offline use ─────────────────────────────────────


def generate_synthetic_candles(
    symbol: str,
    timeframe: str,
    start: datetime,
    n: int,
    seed: int = 42,
    start_price: Decimal = Decimal("100.0"),
    drift: Decimal = Decimal("0.0001"),
    vol: Decimal = Decimal("0.01"),
) -> list[Candle]:
    """Generate a deterministic random-walk candle series for offline backtests.

    Uses a simple geometric random walk for the close, and constructs O/H/L
    around close with bounded spread.  Volume is constant.
    """
    import random

    if timeframe not in _TF_TO_MS:
        raise DataLoadError(f"Unsupported timeframe: {timeframe}")
    step = timedelta(milliseconds=_TF_TO_MS[timeframe])
    # B311: pseudo-random is *intended* — synthetic backtest data, not security.
    rng = random.Random(seed)  # nosec B311
    candles: list[Candle] = []
    price = start_price
    ts = start
    for _ in range(n):
        # log-normal style increment via uniform — bounded but realistic shape
        change = Decimal(str(rng.uniform(-float(vol), float(vol)))) + drift
        new_close = max(Decimal("0.01"), price * (Decimal("1") + change))
        # OHL around close
        body_hi = max(price, new_close)
        body_lo = min(price, new_close)
        spread = body_hi * Decimal(str(rng.uniform(0.001, 0.005)))
        high = body_hi + spread
        low = max(Decimal("0.01"), body_lo - spread)
        candle = Candle(
            symbol=symbol,
            timeframe=timeframe,
            timestamp=ts,
            open=price,
            high=high,
            low=low,
            close=new_close,
            volume=Decimal("100"),
        )
        candles.append(candle)
        price = new_close
        ts = ts + step
    return candles
