"""Backtest service exception hierarchy.

Note the naming: ``BacktestError`` (here) is the *raised* exception type.
``BacktestErrorRecord`` (in ``dto.py``) is a non-raising audit-trail DTO that
captures a single error that occurred *during* a run without halting it.
"""


class BacktestError(Exception):
    """Base exception for the Backtest service."""


class InsufficientDataError(BacktestError):
    """Not enough candles to bootstrap the SMC engine (ATR period, etc.)."""


class DataLoadError(BacktestError):
    """Raised when ``BinanceDataLoader`` (or file loader) cannot fetch data."""


class LookaheadBiasError(BacktestError):
    """Raised when the engine detects a candle whose timestamp is not strictly
    increasing — guards against accidental use of future data."""
