"""Execution Service public surface.

Imports of this package should restrict themselves to the names re-exported
here.  Internal symbols (anything not in :data:`__all__`) are subject to
breaking changes between iterations.
"""

from .config import ExecutionConfig
from .dto import ExecutionReport, TrackedOrder
from .engine import ExecutionEngine
from .exceptions import (
    DuplicateOrderError,
    ExecutionError,
    FillTimeoutError,
    UnknownOrderError,
)
from .interfaces import ReservationLifecycle, SupportsProtectiveOrders
from .order_manager import ALLOWED_TRANSITIONS, OrderManager
from .providers.bybit import BybitBrokerProvider

__all__ = [
    "ALLOWED_TRANSITIONS",
    "BybitBrokerProvider",
    "DuplicateOrderError",
    "ExecutionConfig",
    "ExecutionEngine",
    "ExecutionError",
    "ExecutionReport",
    "FillTimeoutError",
    "OrderManager",
    "ReservationLifecycle",
    "SupportsProtectiveOrders",
    "TrackedOrder",
    "UnknownOrderError",
]
