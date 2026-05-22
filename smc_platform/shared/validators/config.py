"""Configuration model for DataValidator."""
from pydantic import BaseModel, Field


class ValidationConfig(BaseModel, frozen=True):
    """Tuning parameters for :class:`~smc_platform.shared.validators.DataValidator`.

    Attributes:
        max_gap_ratio: Maximum allowed ratio of actual_delta / expected_delta
            before a gap warning is raised. Must be > 1.0.
        critical_gap_ratio: Ratio above which a gap becomes a critical error
            rather than a warning. Must be > 1.0.
        price_spike_zscore: Z-score threshold for price-change anomaly detection.
        volume_spike_zscore: Z-score threshold for volume anomaly detection.
        allow_zero_volume: When True, zero-volume candles do not produce issues.
        weekend_aware: When True, gaps that span Saturday/Sunday are permitted
            (common for FX and equity markets).
        lookback_for_stats: Number of recent candles used as the statistical
            baseline for anomaly detection.
        strict_mode: When True any issue (including warnings) makes the report
            invalid, and CRITICAL anomalies from detect_anomalies are promoted
            to error-level issues inside the ValidationReport.
    """

    max_gap_ratio: float = Field(default=1.5, gt=1.0)
    critical_gap_ratio: float = Field(default=10.0, gt=1.0)
    price_spike_zscore: float = Field(default=5.0, gt=0.0)
    volume_spike_zscore: float = Field(default=5.0, gt=0.0)
    allow_zero_volume: bool = False
    weekend_aware: bool = True
    lookback_for_stats: int = Field(default=100, ge=10)
    strict_mode: bool = True
