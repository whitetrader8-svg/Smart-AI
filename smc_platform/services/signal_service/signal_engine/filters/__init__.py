"""Signal Engine filters — relevance, hard, and news (DI)."""

from .hard import apply_hard_filters
from .news import (
    InMemoryNewsProvider,
    NewsBlackoutResult,
    NewsEvent,
    NewsProvider,
    StubNewsProvider,
)
from .relevance import is_triggering_event

__all__ = [
    "InMemoryNewsProvider",
    "NewsBlackoutResult",
    "NewsEvent",
    "NewsProvider",
    "StubNewsProvider",
    "apply_hard_filters",
    "is_triggering_event",
]
