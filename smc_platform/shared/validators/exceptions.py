"""Exception hierarchy for data validation errors."""


class ValidationError(Exception):
    """Base class for all data validation errors."""


class LookaheadBiasError(ValidationError):
    """Raised when an attempt to use future (unclosed) data is detected."""


class DataGapError(ValidationError):
    """Raised when a critical gap in a time-series is detected."""


class CorruptedDataError(ValidationError):
    """Raised when OHLC invariants or price sanity checks are violated."""
