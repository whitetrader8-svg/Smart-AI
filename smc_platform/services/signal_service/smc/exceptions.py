"""SMC Engine exception hierarchy."""


class SMCError(Exception):
    """Base exception for all SMC engine errors."""


class IdempotencyError(SMCError):
    """Raised when a candle with an already-processed timestamp is submitted."""


class InsufficientHistoryError(SMCError):
    """Raised when there are not enough bars to initialise ATR or run detection."""


class InvalidStateError(SMCError):
    """Raised when a candle's symbol or timeframe does not match the engine."""
