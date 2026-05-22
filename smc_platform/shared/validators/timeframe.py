"""Timeframe utilities: validation, conversion, and boundary alignment."""
from datetime import UTC, datetime, timedelta
from typing import ClassVar

from smc_platform.shared.validators.exceptions import ValidationError


class Timeframe:
    """Registry and converter for candle timeframe strings.

    All supported timeframes follow the convention ``<N><unit>`` where
    *unit* is one of ``m`` (minute), ``h`` (hour), ``d`` (day),
    ``w`` (week), or ``M`` (calendar month, approximated as 30 days).
    """

    SUPPORTED: ClassVar[frozenset[str]] = frozenset(
        {
            "1m", "3m", "5m", "15m", "30m",
            "1h", "2h", "4h", "6h", "8h", "12h",
            "1d", "3d", "1w", "1M",
        }
    )

    _SECONDS: ClassVar[dict[str, int]] = {
        "1m": 60,
        "3m": 180,
        "5m": 300,
        "15m": 900,
        "30m": 1800,
        "1h": 3600,
        "2h": 7200,
        "4h": 14400,
        "6h": 21600,
        "8h": 28800,
        "12h": 43200,
        "1d": 86400,
        "3d": 259200,
        "1w": 604800,
        "1M": 2592000,  # 30-day approximation
    }

    @staticmethod
    def to_seconds(tf: str) -> int:
        """Return the duration of one candle in seconds.

        Args:
            tf: Timeframe string, e.g. ``"1h"``.

        Returns:
            Duration in whole seconds.

        Raises:
            ValidationError: If *tf* is not a supported timeframe.
        """
        Timeframe.validate(tf)
        return Timeframe._SECONDS[tf]

    @staticmethod
    def to_timedelta(tf: str) -> timedelta:
        """Return the duration of one candle as a :class:`~datetime.timedelta`.

        Args:
            tf: Timeframe string.

        Returns:
            Equivalent :class:`~datetime.timedelta`.

        Raises:
            ValidationError: If *tf* is not a supported timeframe.
        """
        return timedelta(seconds=Timeframe.to_seconds(tf))

    @staticmethod
    def validate(tf: str) -> None:
        """Assert that *tf* is a recognised timeframe string.

        Args:
            tf: Timeframe string to check.

        Raises:
            ValidationError: If *tf* is not in :attr:`SUPPORTED`.
        """
        if tf not in Timeframe.SUPPORTED:
            supported = ", ".join(sorted(Timeframe.SUPPORTED))
            raise ValidationError(
                f"Unsupported timeframe {tf!r}. Supported: {supported}"
            )

    @staticmethod
    def align_to_boundary(ts: datetime, tf: str) -> datetime:
        """Round *ts* down to the opening boundary of its containing candle.

        Args:
            ts: A UTC-aware :class:`~datetime.datetime`.
            tf: Timeframe string.

        Returns:
            UTC-aware :class:`~datetime.datetime` at the candle's open time.

        Raises:
            ValidationError: If *tf* is not a supported timeframe.
        """
        Timeframe.validate(tf)
        if tf == "1M":
            return ts.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        if tf == "1w":
            days_back = ts.weekday()  # 0 = Monday
            return (ts - timedelta(days=days_back)).replace(
                hour=0, minute=0, second=0, microsecond=0
            )
        seconds = Timeframe._SECONDS[tf]
        epoch = datetime(1970, 1, 1, tzinfo=UTC)
        total_secs = int((ts - epoch).total_seconds())
        aligned_secs = (total_secs // seconds) * seconds
        return epoch + timedelta(seconds=aligned_secs)
