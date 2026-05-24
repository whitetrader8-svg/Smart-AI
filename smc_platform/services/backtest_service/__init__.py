"""Backtest service — naive bar-level engine for signal validation."""

from .config import BacktestConfig
from .data_loader import BinanceDataLoader, generate_synthetic_candles
from .dto import (
    BacktestErrorRecord,
    BacktestMetrics,
    BacktestResult,
    BacktestRun,
    ConfidenceMetrics,
    EntryResult,
    EquityPoint,
    ExitResult,
    ScoreBucketMetrics,
    SimulatedTrade,
    iter_score_buckets,
    score_bucket_for,
)
from .engine import NaiveBacktestEngine
from .exceptions import (
    BacktestError,
    DataLoadError,
    InsufficientDataError,
    LookaheadBiasError,
)
from .fill_model import NaiveFillModel
from .reporting import (
    equity_curve_csv,
    markdown_report,
    text_summary,
    trades_csv,
)

__all__ = [
    "BacktestConfig",
    "BacktestError",
    "BacktestErrorRecord",
    "BacktestMetrics",
    "BacktestResult",
    "BacktestRun",
    "BinanceDataLoader",
    "ConfidenceMetrics",
    "DataLoadError",
    "EntryResult",
    "EquityPoint",
    "ExitResult",
    "InsufficientDataError",
    "LookaheadBiasError",
    "NaiveBacktestEngine",
    "NaiveFillModel",
    "ScoreBucketMetrics",
    "SimulatedTrade",
    "equity_curve_csv",
    "generate_synthetic_candles",
    "iter_score_buckets",
    "markdown_report",
    "score_bucket_for",
    "text_summary",
    "trades_csv",
]
