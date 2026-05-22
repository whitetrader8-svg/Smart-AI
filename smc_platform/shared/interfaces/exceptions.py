"""Provider exception hierarchy for the SMC trading platform.

All provider-level errors inherit from ProviderError so callers can catch
the entire family with a single except clause.

Note: ConnectionError intentionally shadows Python's built-in within this
module. Use ``builtins.ConnectionError`` if you need both in the same scope.
"""


class ProviderError(Exception):
    """Base class for all provider-related errors."""


class ConnectionError(ProviderError):
    """Provider is unreachable or the connection was lost."""


class AuthenticationError(ProviderError):
    """Credentials are missing, invalid, or expired."""


class RateLimitError(ProviderError):
    """Request quota exceeded; caller should back off.

    Args:
        message: Human-readable description.
        retry_after_seconds: Minimum wait before retrying.
    """

    def __init__(self, message: str, retry_after_seconds: float) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class OrderRejectedError(ProviderError):
    """Broker refused to accept or execute an order.

    Args:
        message: Human-readable description.
        reason: Machine-readable rejection code from the broker.
    """

    def __init__(self, message: str, reason: str) -> None:
        super().__init__(message)
        self.reason = reason


class InsufficientBalanceError(ProviderError):
    """Account balance is too low to place or maintain the order."""


class SymbolNotSupportedError(ProviderError):
    """The requested symbol is not available on this provider."""


class InconsistentDataError(ProviderError):
    """Returned market data violates expected invariants (e.g. non-monotonic timestamps)."""


class DataValidationError(ProviderError):
    """Input data failed structural or domain validation before being sent."""
