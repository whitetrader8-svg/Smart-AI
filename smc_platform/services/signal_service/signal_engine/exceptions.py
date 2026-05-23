"""Signal Engine exception hierarchy."""


class SignalEngineError(Exception):
    """Base exception for Signal Engine errors."""


class InvalidSignalEngineConfigError(SignalEngineError):
    """Raised when ``SignalEngineConfig`` fails internal validation."""
