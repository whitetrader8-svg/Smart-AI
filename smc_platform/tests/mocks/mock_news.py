"""In-memory NewsProvider stub for tests."""
from collections.abc import AsyncGenerator, AsyncIterator

from smc_platform.shared.domain.enums import Confidence
from smc_platform.shared.domain.types import UTCDatetime
from smc_platform.shared.interfaces.dto import NewsEvent
from smc_platform.shared.interfaces.news import NewsProvider


class MockNewsProvider(NewsProvider):
    """Deterministic NewsProvider backed by a fixed event list.

    Args:
        events: Events to serve. Defaults to an empty list.
    """

    def __init__(self, events: list[NewsEvent] | None = None) -> None:
        self._events: list[NewsEvent] = events or []

    async def get_events(
        self,
        start: UTCDatetime,
        end: UTCDatetime,
        impact_filter: Confidence | None = None,
        currency_filter: list[str] | None = None,
    ) -> list[NewsEvent]:
        """Return stored events filtered by time range and optional criteria."""
        result = [
            e
            for e in self._events
            if start <= e.timestamp <= end
            and (impact_filter is None or e.impact == impact_filter)
            and (currency_filter is None or e.currency in currency_filter)
        ]
        return sorted(result, key=lambda e: e.timestamp)

    async def stream_events(self) -> AsyncIterator[NewsEvent]:
        """Yield all stored events in timestamp order."""
        events = sorted(self._events, key=lambda e: e.timestamp)

        async def _gen() -> AsyncGenerator[NewsEvent, None]:
            for event in events:
                yield event

        return _gen()
