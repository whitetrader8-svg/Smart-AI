"""Signal Engine — critical-path module for SMC signal generation."""

from .config import SignalEngineConfig
from .dto import (
    DirectionLiteral,
    NoTradeReason,
    NoTradeRecord,
    SignalFeatures,
    SignalSetup,
    TradingSignal,
)
from .exceptions import InvalidSignalEngineConfigError, SignalEngineError
from .filters import (
    InMemoryNewsProvider,
    NewsBlackoutResult,
    NewsEvent,
    NewsProvider,
    StubNewsProvider,
)
from .pipeline import SignalEngine

__all__ = [
    "DirectionLiteral",
    "InMemoryNewsProvider",
    "InvalidSignalEngineConfigError",
    "NewsBlackoutResult",
    "NewsEvent",
    "NewsProvider",
    "NoTradeReason",
    "NoTradeRecord",
    "SignalEngine",
    "SignalEngineConfig",
    "SignalEngineError",
    "SignalFeatures",
    "SignalSetup",
    "StubNewsProvider",
    "TradingSignal",
]
