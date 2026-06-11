"""Execution Service exception hierarchy.

All execution-level errors inherit from :class:`ExecutionError` so callers
can catch the entire family with a single except clause.  Provider-level
failures (connectivity, rejections, rate limits) are *not* duplicated here —
they propagate as ``smc_platform.shared.interfaces.exceptions`` types.
"""


class ExecutionError(Exception):
    """Base class for all execution-service errors."""


class DuplicateOrderError(ExecutionError):
    """An order with the same client ``order_id`` is already tracked.

    Args:
        message: Human-readable description.
        client_order_id: The duplicated client order identifier.
    """

    def __init__(self, message: str, client_order_id: str) -> None:
        super().__init__(message)
        self.client_order_id = client_order_id


class UnknownOrderError(ExecutionError):
    """The referenced order is not tracked by the :class:`OrderManager`.

    Args:
        message: Human-readable description.
        order_id: The unresolved order identifier (client or broker side).
    """

    def __init__(self, message: str, order_id: str) -> None:
        super().__init__(message)
        self.order_id = order_id


class FillTimeoutError(ExecutionError):
    """The order did not reach a terminal state within the allotted time.

    Args:
        message: Human-readable description.
        client_order_id: Client order identifier that timed out.
        timeout_seconds: The timeout that elapsed.
    """

    def __init__(self, message: str, client_order_id: str, timeout_seconds: float) -> None:
        super().__init__(message)
        self.client_order_id = client_order_id
        self.timeout_seconds = timeout_seconds
