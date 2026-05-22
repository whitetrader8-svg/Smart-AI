"""Anomaly data models for market data quality signals."""
from decimal import Decimal
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel

from smc_platform.shared.domain.types import UTCDatetime


class AnomalyType(StrEnum):
    """Categories of detected market data anomalies."""

    PRICE_SPIKE = "PRICE_SPIKE"
    VOLUME_SPIKE = "VOLUME_SPIKE"
    GAP = "GAP"
    ATR_SPIKE = "ATR_SPIKE"
    ZERO_VOLUME = "ZERO_VOLUME"


class Anomaly(BaseModel, frozen=True):
    """A single detected anomaly in a market data series.

    Attributes:
        anomaly_type: Category of the anomaly.
        severity: Impact level — INFO, WARNING, or CRITICAL.
        timestamp: UTC timestamp of the affected candle.
        symbol: Trading pair the anomaly belongs to.
        description: Human-readable explanation.
        metric_value: Observed statistic that triggered the anomaly.
        threshold: Configured threshold that was exceeded.
    """

    anomaly_type: AnomalyType
    severity: Literal["INFO", "WARNING", "CRITICAL"]
    timestamp: UTCDatetime
    symbol: str
    description: str
    metric_value: Decimal
    threshold: Decimal
