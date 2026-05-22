"""Abstract NewsProvider interface."""
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from smc_platform.shared.domain.enums import Confidence
from smc_platform.shared.domain.types import UTCDatetime

from .dto import NewsEvent


class NewsProvider(ABC):
    """Contract for macro-economic and fundamental news sources."""

    @abstractmethod
    async def get_events(
        self,
        start: UTCDatetime,
        end: UTCDatetime,
        impact_filter: Confidence | None = None,
        currency_filter: list[str] | None = None,
    ) -> list[NewsEvent]:  # pragma: no cover
        """Fetch historical or scheduled news events for a time range.

        Args:
            start: Range start (inclusive, UTC).
            end: Range end (inclusive, UTC).
            impact_filter: If set, return only events with this impact level.
            currency_filter: If set, return only events for the listed currencies.

        Returns:
            List of :class:`NewsEvent` objects sorted by timestamp ascending.

        Raises:
            ProviderConnectionError: If the provider is not reachable.
        """

    @abstractmethod
    async def stream_events(self) -> AsyncIterator[NewsEvent]:  # pragma: no cover
        """Open a live stream of incoming news events.

        Usage::

            stream = await provider.stream_events()
            async for event in stream:
                handle(event)

        Returns:
            An :class:`AsyncIterator` of :class:`NewsEvent` objects as they arrive.

        Raises:
            ProviderConnectionError: If the provider is not reachable.
        """
