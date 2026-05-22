"""Unit tests for shared/validators — DataValidator, Timeframe, anomaly detection."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from smc_platform.shared.domain.candle import Candle
from smc_platform.shared.validators.anomaly import AnomalyType
from smc_platform.shared.validators.config import ValidationConfig
from smc_platform.shared.validators.data_validator import DataValidator
from smc_platform.shared.validators.exceptions import (
    CorruptedDataError,
    DataGapError,
    LookaheadBiasError,
    ValidationError,
)
from smc_platform.shared.validators.timeframe import Timeframe

# ── Fixtures / helpers ──────────────────────────────────────────────────────

# A fixed "now" used across look-ahead tests so results are deterministic.
_NOW = datetime(2024, 6, 1, 12, 0, 0, tzinfo=UTC)

# Candles placed safely in the past relative to _NOW.
_BASE = datetime(2020, 1, 1, 0, 0, 0, tzinfo=UTC)


def _candle(
    ts: datetime,
    symbol: str = "BTCUSDT",
    timeframe: str = "1h",
    open_: Decimal = Decimal("100"),
    high: Decimal = Decimal("105"),
    low: Decimal = Decimal("95"),
    close: Decimal = Decimal("101"),
    volume: Decimal = Decimal("10"),
) -> Candle:
    """Construct a valid Candle with sensible defaults."""
    return Candle(
        symbol=symbol,
        timeframe=timeframe,
        timestamp=ts,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=volume,
    )


def _series(
    n: int,
    start: datetime = _BASE,
    timeframe: str = "1h",
    symbol: str = "BTCUSDT",
) -> list[Candle]:
    """Build a perfectly spaced candle series of length *n*."""
    delta = Timeframe.to_timedelta(timeframe)
    return [_candle(start + i * delta, symbol=symbol, timeframe=timeframe) for i in range(n)]


def _validator(
    strict: bool = False,
    allow_zero_vol: bool = True,
    weekend_aware: bool = True,
    max_gap: float = 1.5,
) -> DataValidator:
    """Create a DataValidator pinned to _NOW for deterministic look-ahead tests."""
    cfg = ValidationConfig(
        strict_mode=strict,
        allow_zero_volume=allow_zero_vol,
        weekend_aware=weekend_aware,
        max_gap_ratio=max_gap,
        lookback_for_stats=10,
    )
    return DataValidator(config=cfg, _now=lambda: _NOW)


# ═══════════════════════════════════════════════════════════════════════════
# TestTimeframe
# ═══════════════════════════════════════════════════════════════════════════


class TestTimeframe:
    def test_to_seconds_1m(self) -> None:
        assert Timeframe.to_seconds("1m") == 60

    def test_to_seconds_1h(self) -> None:
        assert Timeframe.to_seconds("1h") == 3600

    def test_to_seconds_1d(self) -> None:
        assert Timeframe.to_seconds("1d") == 86400

    def test_to_seconds_1w(self) -> None:
        assert Timeframe.to_seconds("1w") == 604800

    def test_to_seconds_1M(self) -> None:
        assert Timeframe.to_seconds("1M") == 2592000

    def test_to_seconds_all_supported(self) -> None:
        expected = {
            "1m": 60, "3m": 180, "5m": 300, "15m": 900, "30m": 1800,
            "1h": 3600, "2h": 7200, "4h": 14400, "6h": 21600,
            "8h": 28800, "12h": 43200,
            "1d": 86400, "3d": 259200, "1w": 604800, "1M": 2592000,
        }
        for tf, secs in expected.items():
            assert Timeframe.to_seconds(tf) == secs

    def test_to_seconds_unsupported_raises(self) -> None:
        with pytest.raises(ValidationError, match="Unsupported timeframe"):
            Timeframe.to_seconds("2m")

    def test_to_timedelta_1h(self) -> None:
        assert Timeframe.to_timedelta("1h") == timedelta(hours=1)

    def test_validate_supported_no_raise(self) -> None:
        Timeframe.validate("4h")  # must not raise

    def test_validate_unsupported_raises(self) -> None:
        with pytest.raises(ValidationError):
            Timeframe.validate("99x")

    def test_align_to_boundary_1m(self) -> None:
        ts = datetime(2024, 1, 1, 10, 37, 45, tzinfo=UTC)
        aligned = Timeframe.align_to_boundary(ts, "1m")
        assert aligned == datetime(2024, 1, 1, 10, 37, 0, tzinfo=UTC)

    def test_align_to_boundary_1h(self) -> None:
        ts = datetime(2024, 1, 1, 10, 37, 45, tzinfo=UTC)
        aligned = Timeframe.align_to_boundary(ts, "1h")
        assert aligned == datetime(2024, 1, 1, 10, 0, 0, tzinfo=UTC)

    def test_align_to_boundary_1d(self) -> None:
        ts = datetime(2024, 1, 15, 10, 37, tzinfo=UTC)
        aligned = Timeframe.align_to_boundary(ts, "1d")
        assert aligned == datetime(2024, 1, 15, 0, 0, 0, tzinfo=UTC)

    def test_align_to_boundary_1w(self) -> None:
        # 2024-01-15 is a Monday → boundary is the same day
        ts = datetime(2024, 1, 17, 10, 0, tzinfo=UTC)  # Wednesday
        aligned = Timeframe.align_to_boundary(ts, "1w")
        assert aligned.weekday() == 0  # Monday

    def test_align_to_boundary_1M(self) -> None:
        ts = datetime(2024, 3, 22, 15, 30, tzinfo=UTC)
        aligned = Timeframe.align_to_boundary(ts, "1M")
        assert aligned == datetime(2024, 3, 1, 0, 0, 0, tzinfo=UTC)

    def test_align_already_on_boundary(self) -> None:
        ts = datetime(2024, 1, 1, 10, 0, 0, tzinfo=UTC)
        assert Timeframe.align_to_boundary(ts, "1h") == ts


# ═══════════════════════════════════════════════════════════════════════════
# TestValidationConfig
# ═══════════════════════════════════════════════════════════════════════════


class TestValidationConfig:
    def test_defaults(self) -> None:
        cfg = ValidationConfig()
        assert cfg.max_gap_ratio == 1.5
        assert cfg.price_spike_zscore == 5.0
        assert cfg.strict_mode is True

    def test_invalid_max_gap_ratio(self) -> None:
        import pydantic

        with pytest.raises(pydantic.ValidationError):
            ValidationConfig(max_gap_ratio=0.5)  # must be > 1.0


# ═══════════════════════════════════════════════════════════════════════════
# TestValidatorBasic
# ═══════════════════════════════════════════════════════════════════════════


class TestValidatorBasic:
    def test_empty_list_is_invalid(self) -> None:
        v = _validator()
        report = v.validate_candles([])
        assert not report.valid
        assert any(i.code == "EMPTY_SERIES" for i in report.issues)

    def test_single_valid_candle_ok(self) -> None:
        v = _validator()
        report = v.validate_candles([_candle(_BASE)])
        assert report.valid

    def test_mixed_symbols_invalid(self) -> None:
        c1 = _candle(_BASE, symbol="BTCUSDT")
        c2 = _candle(_BASE + timedelta(hours=1), symbol="ETHUSDT")
        report = _validator().validate_candles([c1, c2])
        assert not report.valid
        assert any(i.code == "MIXED_SYMBOLS" for i in report.issues)

    def test_mixed_timeframes_invalid(self) -> None:
        c1 = _candle(_BASE, timeframe="1h")
        c2 = _candle(_BASE + timedelta(hours=4), timeframe="4h")
        report = _validator().validate_candles([c1, c2])
        assert not report.valid
        assert any(i.code == "MIXED_TIMEFRAMES" for i in report.issues)

    def test_two_valid_candles_ok(self) -> None:
        candles = _series(2)
        assert _validator().validate_candles(candles).valid

    def test_perfect_sequence_ten_candles_ok(self) -> None:
        assert _validator().validate_candles(_series(10)).valid


# ═══════════════════════════════════════════════════════════════════════════
# TestMonotonicity
# ═══════════════════════════════════════════════════════════════════════════


class TestMonotonicity:
    def test_correct_order_valid(self) -> None:
        assert _validator().validate_candles(_series(5)).valid

    def test_reverse_order_invalid(self) -> None:
        candles = list(reversed(_series(3)))
        report = _validator().validate_candles(candles)
        assert not report.valid
        assert any(i.code == "NON_MONOTONIC_TIMESTAMP" for i in report.issues)

    def test_duplicate_timestamp_invalid(self) -> None:
        ts = _BASE
        c1 = _candle(ts)
        c2 = _candle(ts)  # same timestamp
        report = _validator().validate_candles([c1, c2])
        assert not report.valid
        assert any(i.code == "DUPLICATE_TIMESTAMP" for i in report.issues)

    def test_microsecond_difference_valid(self) -> None:
        c1 = _candle(_BASE)
        c2 = _candle(_BASE + timedelta(microseconds=1))
        # gap is below expected 1h delta → GAP warning, but timestamps are distinct
        report = _validator().validate_candles([c1, c2])
        assert not any(i.code == "DUPLICATE_TIMESTAMP" for i in report.issues)

    def test_out_of_order_single_pair_invalid(self) -> None:
        c1 = _candle(_BASE + timedelta(hours=1))
        c2 = _candle(_BASE)
        report = _validator().validate_candles([c1, c2])
        assert any(i.code == "NON_MONOTONIC_TIMESTAMP" for i in report.issues)


# ═══════════════════════════════════════════════════════════════════════════
# TestGaps
# ═══════════════════════════════════════════════════════════════════════════


class TestGaps:
    def test_perfect_1m_sequence_valid(self) -> None:
        candles = _series(5, timeframe="1m")
        assert _validator().validate_candles(candles).valid

    def test_one_missing_bar_is_warning_not_error(self) -> None:
        # Two consecutive candles with a 2-bar gap (ratio = 2.0 > max_gap_ratio 1.5)
        c1 = _candle(_BASE, timeframe="1m")
        c2 = _candle(_BASE + timedelta(minutes=2), timeframe="1m")  # skip 1 bar
        v = _validator(strict=False)
        report = v.validate_candles([c1, c2])
        # Should have a GAP warning but still be valid in non-strict mode
        assert any(i.code == "GAP" for i in report.issues)
        assert report.valid

    def test_ten_missing_bars_is_critical_error(self) -> None:
        c1 = _candle(_BASE, timeframe="1m")
        c2 = _candle(_BASE + timedelta(minutes=11), timeframe="1m")  # ratio ≈ 11
        report = _validator().validate_candles([c1, c2])
        assert any(i.code == "CRITICAL_GAP" for i in report.issues)
        assert not report.valid

    def test_weekend_gap_aware_accepted(self) -> None:
        # Friday 21:00 UTC → Monday 21:00 UTC (standard FX weekend closure)
        fri = datetime(2024, 1, 5, 21, 0, tzinfo=UTC)   # Friday
        mon = datetime(2024, 1, 8, 21, 0, tzinfo=UTC)   # Monday
        c1 = _candle(fri, timeframe="1h")
        c2 = _candle(mon, timeframe="1h")
        report = _validator(weekend_aware=True).validate_candles([c1, c2])
        assert not any(i.code in ("GAP", "CRITICAL_GAP") for i in report.issues)

    def test_weekend_gap_not_aware_flagged(self) -> None:
        fri = datetime(2024, 1, 5, 21, 0, tzinfo=UTC)
        mon = datetime(2024, 1, 8, 21, 0, tzinfo=UTC)
        c1 = _candle(fri, timeframe="1h")
        c2 = _candle(mon, timeframe="1h")
        report = _validator(weekend_aware=False).validate_candles([c1, c2])
        assert any(i.code in ("GAP", "CRITICAL_GAP") for i in report.issues)

    def test_gap_below_ratio_no_issue(self) -> None:
        # Exactly 1 bar apart → ratio 1.0 ≤ max_gap_ratio 1.5
        candles = _series(2, timeframe="1h")
        report = _validator().validate_candles(candles)
        assert not any(i.code == "GAP" for i in report.issues)


# ═══════════════════════════════════════════════════════════════════════════
# TestLookahead
# ═══════════════════════════════════════════════════════════════════════════


class TestLookahead:
    """Look-ahead tests use _NOW as the injected clock."""

    def test_all_candles_in_past_valid(self) -> None:
        # Last candle closes at _BASE + 1h, well before _NOW
        candles = _series(3)
        assert _validator().validate_candles(candles).valid

    def test_last_candle_in_future_flagged(self) -> None:
        future_ts = _NOW + timedelta(hours=1)
        candles = [_candle(future_ts, timeframe="1h")]
        report = _validator().validate_candles(candles)
        assert any(i.code == "LOOKAHEAD_BIAS" for i in report.issues)

    def test_last_candle_not_yet_closed_flagged(self) -> None:
        # Candle opened at _NOW — closes at _NOW + 1h which is after _NOW
        candles = [_candle(_NOW, timeframe="1h")]
        report = _validator().validate_candles(candles)
        assert any(i.code == "LOOKAHEAD_BIAS" for i in report.issues)

    def test_boundary_candle_exactly_closed_valid(self) -> None:
        # Candle opens at _NOW - 1h, closes exactly at _NOW → допустимо
        ts = _NOW - timedelta(hours=1)
        candles = [_candle(ts, timeframe="1h")]
        report = _validator().validate_candles(candles)
        assert not any(i.code == "LOOKAHEAD_BIAS" for i in report.issues)

    def test_one_second_before_close_flagged(self) -> None:
        # Opens at _NOW - 59m59s → closes at _NOW + 1s → still open
        ts = _NOW - timedelta(minutes=59, seconds=59)
        candles = [_candle(ts, timeframe="1h")]
        report = _validator().validate_candles(candles)
        assert any(i.code == "LOOKAHEAD_BIAS" for i in report.issues)


# ═══════════════════════════════════════════════════════════════════════════
# TestOHLC
# ═══════════════════════════════════════════════════════════════════════════


class TestOHLC:
    """OHLC tests use model_construct to bypass Pydantic's own validators."""

    def _bad(self, **kwargs: Decimal) -> Candle:
        defaults: dict[str, object] = dict(
            symbol="BTCUSDT",
            timeframe="1h",
            timestamp=_BASE,
            open=Decimal("100"),
            high=Decimal("110"),
            low=Decimal("90"),
            close=Decimal("105"),
            volume=Decimal("1"),
        )
        defaults.update(kwargs)
        return Candle.model_construct(**defaults)

    def test_valid_ohlc_no_issues(self) -> None:
        report = _validator().validate_candles([_candle(_BASE)])
        assert not any(i.code == "OHLC_VIOLATION" for i in report.issues)

    def test_low_greater_than_open(self) -> None:
        c = self._bad(low=Decimal("105"), open=Decimal("100"))
        report = _validator().validate_candles([c])
        assert any(i.code == "OHLC_VIOLATION" for i in report.issues)

    def test_low_greater_than_close(self) -> None:
        c = self._bad(low=Decimal("108"), close=Decimal("105"))
        report = _validator().validate_candles([c])
        assert any(i.code == "OHLC_VIOLATION" for i in report.issues)

    def test_high_less_than_open(self) -> None:
        c = self._bad(high=Decimal("95"), open=Decimal("100"))
        report = _validator().validate_candles([c])
        assert any(i.code == "OHLC_VIOLATION" for i in report.issues)

    def test_high_less_than_close(self) -> None:
        c = self._bad(high=Decimal("95"), close=Decimal("105"))
        report = _validator().validate_candles([c])
        assert any(i.code == "OHLC_VIOLATION" for i in report.issues)

    def test_negative_volume_invalid(self) -> None:
        c = self._bad(volume=Decimal("-1"))
        report = _validator().validate_candles([c])
        assert any(i.code == "NEGATIVE_VOLUME" for i in report.issues)
        assert not report.valid

    def test_zero_price_invalid(self) -> None:
        c = self._bad(open=Decimal("0"))
        report = _validator().validate_candles([c])
        assert any(i.code == "NON_POSITIVE_PRICE" for i in report.issues)
        assert not report.valid

    def test_negative_price_invalid(self) -> None:
        c = self._bad(low=Decimal("-5"))
        report = _validator().validate_candles([c])
        assert any(i.code == "NON_POSITIVE_PRICE" for i in report.issues)
        assert not report.valid


# ═══════════════════════════════════════════════════════════════════════════
# TestVolume
# ═══════════════════════════════════════════════════════════════════════════


class TestVolume:
    def test_zero_volume_not_allowed_produces_warning(self) -> None:
        c = _candle(_BASE, volume=Decimal("0"))
        v = _validator(strict=False, allow_zero_vol=False)
        report = v.validate_candles([c])
        assert any(i.code == "ZERO_VOLUME" for i in report.issues)
        assert report.valid  # warning only in non-strict

    def test_zero_volume_allowed_no_issue(self) -> None:
        c = _candle(_BASE, volume=Decimal("0"))
        v = _validator(allow_zero_vol=True)
        report = v.validate_candles([c])
        assert not any(i.code == "ZERO_VOLUME" for i in report.issues)

    def test_positive_volume_no_issue(self) -> None:
        report = _validator().validate_candles([_candle(_BASE, volume=Decimal("100"))])
        assert not any(i.code in ("ZERO_VOLUME", "NEGATIVE_VOLUME") for i in report.issues)


# ═══════════════════════════════════════════════════════════════════════════
# TestStreaming
# ═══════════════════════════════════════════════════════════════════════════


class TestStreaming:
    def test_valid_candle_no_previous_ok(self) -> None:
        report = _validator().validate_streaming_candle(_candle(_BASE), None)
        assert report.valid

    def test_valid_candle_with_previous_ok(self) -> None:
        prev = _candle(_BASE)
        curr = _candle(_BASE + timedelta(hours=1))
        report = _validator().validate_streaming_candle(curr, prev)
        assert report.valid

    def test_candle_from_past_invalid(self) -> None:
        prev = _candle(_BASE + timedelta(hours=2))
        old = _candle(_BASE + timedelta(hours=1))
        report = _validator().validate_streaming_candle(old, prev)
        assert not report.valid
        assert any(i.code == "NON_MONOTONIC_TIMESTAMP" for i in report.issues)

    def test_same_timestamp_as_previous_invalid(self) -> None:
        prev = _candle(_BASE)
        curr = _candle(_BASE)
        report = _validator().validate_streaming_candle(curr, prev)
        assert any(i.code == "NON_MONOTONIC_TIMESTAMP" for i in report.issues)

    def test_unclosed_streaming_candle_flagged(self) -> None:
        future_candle = _candle(_NOW, timeframe="1h")  # closes at _NOW + 1h
        report = _validator().validate_streaming_candle(future_candle, None)
        assert any(i.code == "LOOKAHEAD_BIAS" for i in report.issues)

    def test_streaming_gap_flagged(self) -> None:
        prev = _candle(_BASE, timeframe="1m")
        curr = _candle(_BASE + timedelta(minutes=11), timeframe="1m")  # 11x gap
        v = _validator(strict=False)
        report = v.validate_streaming_candle(curr, prev)
        assert any(i.code in ("GAP", "CRITICAL_GAP") for i in report.issues)


# ═══════════════════════════════════════════════════════════════════════════
# TestAnomalyDetection
# ═══════════════════════════════════════════════════════════════════════════


class TestAnomalyDetection:
    def _base_candles(self, n: int = 30) -> list[Candle]:
        """Build a stable candle series (small, consistent price moves)."""
        candles = []
        price = Decimal("100")
        for i in range(n):
            ts = _BASE + i * timedelta(hours=1)
            candles.append(
                _candle(
                    ts,
                    open_=price,
                    high=price + Decimal("1"),
                    low=price - Decimal("1"),
                    close=price + Decimal("0.1"),
                    volume=Decimal("1000"),
                )
            )
            price += Decimal("0.1")
        return candles

    def test_price_spike_critical_anomaly(self) -> None:
        candles = self._base_candles(30)
        # Inject a 10-sigma price spike on the last candle
        last = candles[-1]
        spiked = Candle.model_construct(
            symbol=last.symbol,
            timeframe=last.timeframe,
            timestamp=last.timestamp,
            open=last.open,
            high=last.open + Decimal("5000"),
            low=last.low,
            close=last.open + Decimal("4900"),
            volume=last.volume,
        )
        candles[-1] = spiked
        cfg = ValidationConfig(
            price_spike_zscore=2.0,
            strict_mode=False,
            allow_zero_volume=True,
            lookback_for_stats=30,
        )
        v = DataValidator(config=cfg, _now=lambda: _NOW)
        anomalies = v.detect_anomalies(candles)
        price_anomalies = [a for a in anomalies if a.anomaly_type == AnomalyType.PRICE_SPIKE]
        assert price_anomalies
        assert any(a.severity == "CRITICAL" for a in price_anomalies)

    def test_zero_volume_warning_anomaly(self) -> None:
        candles = self._base_candles(10)
        zero_vol = Candle.model_construct(
            **{**candles[5].__dict__, "volume": Decimal("0")}
        )
        candles[5] = zero_vol
        cfg = ValidationConfig(
            allow_zero_volume=False, strict_mode=False, lookback_for_stats=10
        )
        v = DataValidator(config=cfg, _now=lambda: _NOW)
        anomalies = v.detect_anomalies(candles)
        zero_vol_anomalies = [a for a in anomalies if a.anomaly_type == AnomalyType.ZERO_VOLUME]
        assert zero_vol_anomalies
        assert all(a.severity == "WARNING" for a in zero_vol_anomalies)

    def test_atr_spike_warning_anomaly(self) -> None:
        candles = self._base_candles(20)
        # Replace last candle with massive ATR
        last = candles[-1]
        big_atr = Candle.model_construct(
            symbol=last.symbol,
            timeframe=last.timeframe,
            timestamp=last.timestamp,
            open=last.open,
            high=last.open + Decimal("2000"),
            low=last.open - Decimal("2000"),
            close=last.open,
            volume=last.volume,
        )
        candles[-1] = big_atr
        cfg = ValidationConfig(
            price_spike_zscore=2.0,
            strict_mode=False,
            allow_zero_volume=True,
            lookback_for_stats=20,
        )
        v = DataValidator(config=cfg, _now=lambda: _NOW)
        anomalies = v.detect_anomalies(candles)
        atr_anomalies = [a for a in anomalies if a.anomaly_type == AnomalyType.ATR_SPIKE]
        assert atr_anomalies
        assert all(a.severity == "WARNING" for a in atr_anomalies)

    def test_short_series_returns_empty(self) -> None:
        assert _validator().detect_anomalies([]) == []
        assert _validator().detect_anomalies([_candle(_BASE)]) == []

    def test_stable_series_no_anomalies(self) -> None:
        cfg = ValidationConfig(
            strict_mode=False, allow_zero_volume=True, lookback_for_stats=10
        )
        v = DataValidator(config=cfg, _now=lambda: _NOW)
        anomalies = v.detect_anomalies(self._base_candles(15))
        price_spikes = [a for a in anomalies if a.anomaly_type == AnomalyType.PRICE_SPIKE]
        assert not price_spikes


# ═══════════════════════════════════════════════════════════════════════════
# TestStrictMode
# ═══════════════════════════════════════════════════════════════════════════


class TestStrictMode:
    def test_warning_in_non_strict_mode_valid(self) -> None:
        c1 = _candle(_BASE, timeframe="1m")
        c2 = _candle(_BASE + timedelta(minutes=2), timeframe="1m")  # GAP ratio=2.0
        v = _validator(strict=False)
        report = v.validate_candles([c1, c2])
        assert report.valid
        assert any(i.code == "GAP" for i in report.issues)

    def test_warning_in_strict_mode_invalid(self) -> None:
        c1 = _candle(_BASE, timeframe="1m")
        c2 = _candle(_BASE + timedelta(minutes=2), timeframe="1m")
        v = _validator(strict=True)
        report = v.validate_candles([c1, c2])
        assert not report.valid

    def test_critical_anomaly_promoted_in_strict_mode(self) -> None:
        # Build a series where detect_anomalies will return a CRITICAL spike
        candles = []
        price = Decimal("100")
        for i in range(12):
            ts = _BASE + i * timedelta(hours=1)
            candles.append(_candle(ts, open_=price, high=price + Decimal("1"),
                                   low=price - Decimal("1"), close=price))
            price += Decimal("0.1")
        # Massive spike on last candle
        last = candles[-1]
        candles[-1] = Candle.model_construct(
            symbol=last.symbol, timeframe=last.timeframe, timestamp=last.timestamp,
            open=last.open, high=last.open + Decimal("9999"),
            low=last.low, close=last.open + Decimal("9998"),
            volume=last.volume,
        )
        cfg = ValidationConfig(
            strict_mode=True,
            price_spike_zscore=1.0,
            allow_zero_volume=True,
            lookback_for_stats=12,
        )
        v = DataValidator(config=cfg, _now=lambda: _NOW)
        report = v.validate_candles(candles)
        assert any(i.code == "ANOMALY_CRITICAL" for i in report.issues)
        assert not report.valid

    def test_no_issues_strict_mode_valid(self) -> None:
        candles = _series(3)
        cfg = ValidationConfig(strict_mode=True, allow_zero_volume=True, lookback_for_stats=10)
        v = DataValidator(config=cfg, _now=lambda: _NOW)
        report = v.validate_candles(candles)
        assert report.valid


# ═══════════════════════════════════════════════════════════════════════════
# TestExceptionClasses
# ═══════════════════════════════════════════════════════════════════════════


class TestExceptionClasses:
    def test_lookahead_bias_error_is_validation_error(self) -> None:
        err = LookaheadBiasError("future data")
        assert isinstance(err, ValidationError)

    def test_data_gap_error_is_validation_error(self) -> None:
        assert isinstance(DataGapError("gap"), ValidationError)

    def test_corrupted_data_error_is_validation_error(self) -> None:
        assert isinstance(CorruptedDataError("bad"), ValidationError)

    def test_raise_lookahead_bias(self) -> None:
        with pytest.raises(LookaheadBiasError):
            raise LookaheadBiasError("attempted look-ahead")


# ═══════════════════════════════════════════════════════════════════════════
# Hypothesis property-based tests
# ═══════════════════════════════════════════════════════════════════════════

_pos_decimal = st.decimals(
    min_value="1", max_value="10000", allow_nan=False, allow_infinity=False, places=2
)


def _build_candle(ts: datetime, symbol: str, timeframe: str, price: Decimal) -> Candle:
    spread = max(price * Decimal("0.001"), Decimal("0.01"))
    return Candle(
        symbol=symbol,
        timeframe=timeframe,
        timestamp=ts,
        open=price,
        high=price + spread,
        low=price - spread,
        close=price,
        volume=Decimal("100"),
    )


@st.composite
def valid_candle_series(draw: st.DrawFn) -> list[Candle]:
    """Strategy that produces a valid, monotonic candle series in the past."""
    n = draw(st.integers(min_value=1, max_value=15))
    price = draw(_pos_decimal)
    # Anchor far enough in the past: _BASE is 2020-01-01, well before _NOW 2024-06-01
    candles = [
        _build_candle(_BASE + i * timedelta(hours=1), "BTCUSDT", "1h", price)
        for i in range(n)
    ]
    return candles


class TestHypothesis:
    @given(valid_candle_series())
    @settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
    def test_valid_series_always_reports_valid(self, candles: list[Candle]) -> None:
        cfg = ValidationConfig(strict_mode=False, allow_zero_volume=True, lookback_for_stats=10)
        v = DataValidator(config=cfg, _now=lambda: _NOW)
        report = v.validate_candles(candles)
        assert report.valid, f"Unexpected issues: {report.issues}"

    @given(valid_candle_series())
    @settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
    def test_duplicate_timestamp_always_detected(self, candles: list[Candle]) -> None:
        assume(len(candles) >= 2)
        # Duplicate the first timestamp onto the second candle
        mutated = list(candles)
        mutated[1] = Candle.model_construct(
            symbol=candles[1].symbol,
            timeframe=candles[1].timeframe,
            timestamp=candles[0].timestamp,  # duplicate
            open=candles[1].open,
            high=candles[1].high,
            low=candles[1].low,
            close=candles[1].close,
            volume=candles[1].volume,
        )
        cfg = ValidationConfig(strict_mode=False, allow_zero_volume=True, lookback_for_stats=10)
        v = DataValidator(config=cfg, _now=lambda: _NOW)
        report = v.validate_candles(mutated)
        assert not report.valid or any(
            i.code in ("DUPLICATE_TIMESTAMP", "NON_MONOTONIC_TIMESTAMP")
            for i in report.issues
        )


# ═══════════════════════════════════════════════════════════════════════════
# TestEdgeCases — coverage for defensive/rarely-triggered branches
# ═══════════════════════════════════════════════════════════════════════════


class TestEdgeCases:
    """Tests that exercise paths not covered by the main scenario tests."""

    # ── Unsupported timeframe ───────────────────────────────────────────────

    def test_unsupported_timeframe_skips_gap_and_lookahead(self) -> None:
        # Candle with timeframe "90m" — Timeframe.SUPPORTED does not include it.
        # Both gap detection and look-ahead checks should silently skip via
        # the except ValidationError branches.
        c1 = Candle.model_construct(
            symbol="BTCUSDT", timeframe="90m", timestamp=_BASE,
            open=Decimal("100"), high=Decimal("105"),
            low=Decimal("95"), close=Decimal("101"), volume=Decimal("10"),
        )
        c2 = Candle.model_construct(
            symbol="BTCUSDT", timeframe="90m",
            timestamp=_BASE + timedelta(minutes=90),
            open=Decimal("101"), high=Decimal("106"),
            low=Decimal("96"), close=Decimal("102"), volume=Decimal("10"),
        )
        report = _validator().validate_candles([c1, c2])
        # No gap or look-ahead issues — those checks were skipped gracefully
        assert not any(i.code in ("GAP", "CRITICAL_GAP", "LOOKAHEAD_BIAS") for i in report.issues)

    def test_unsupported_timeframe_streaming_skips_lookahead_and_gap(self) -> None:
        prev = Candle.model_construct(
            symbol="BTCUSDT", timeframe="90m", timestamp=_BASE,
            open=Decimal("100"), high=Decimal("105"),
            low=Decimal("95"), close=Decimal("101"), volume=Decimal("10"),
        )
        curr = Candle.model_construct(
            symbol="BTCUSDT", timeframe="90m",
            timestamp=_BASE + timedelta(minutes=90),
            open=Decimal("101"), high=Decimal("106"),
            low=Decimal("96"), close=Decimal("102"), volume=Decimal("10"),
        )
        report = _validator().validate_streaming_candle(curr, prev)
        assert not any(i.code in ("LOOKAHEAD_BIAS", "GAP", "CRITICAL_GAP") for i in report.issues)

    # ── Weekend gap too large to qualify ───────────────────────────────────

    def test_weekend_gap_too_large_is_not_weekend(self) -> None:
        # Friday → the following Saturday (8 days later) — spans two weekends,
        # exceeds the 3-day tolerance so should still be flagged.
        fri = datetime(2024, 1, 5, 21, 0, tzinfo=UTC)   # Friday
        next_sat = datetime(2024, 1, 13, 21, 0, tzinfo=UTC)  # Saturday +8 days
        c1 = _candle(fri, timeframe="1h")
        c2 = _candle(next_sat, timeframe="1h")
        report = _validator(weekend_aware=True, strict=False).validate_candles([c1, c2])
        assert any(i.code in ("GAP", "CRITICAL_GAP") for i in report.issues)

    # ── Open/close gap between consecutive candles ──────────────────────────

    def test_open_close_gap_over_threshold_flagged(self) -> None:
        # close[0]=100, open[1]=107 → 7% gap > 5% threshold
        c1 = _candle(_BASE, close=Decimal("100"))
        c2 = _candle(_BASE + timedelta(hours=1), open_=Decimal("107"),
                     high=Decimal("110"), low=Decimal("95"), close=Decimal("108"))
        report = _validator(strict=False).validate_candles([c1, c2])
        assert any(i.code == "OPEN_CLOSE_GAP" for i in report.issues)

    def test_open_close_gap_within_threshold_no_issue(self) -> None:
        # close[0]=100, open[1]=102 → 2% gap < 5% → no flag
        c1 = _candle(_BASE, close=Decimal("100"))
        c2 = _candle(_BASE + timedelta(hours=1), open_=Decimal("102"),
                     high=Decimal("106"), low=Decimal("95"), close=Decimal("103"))
        report = _validator(strict=False).validate_candles([c1, c2])
        assert not any(i.code == "OPEN_CLOSE_GAP" for i in report.issues)

    # ── Volume spike anomaly ────────────────────────────────────────────────

    def test_volume_spike_anomaly_detected(self) -> None:
        # 9 candles with volume=10, then one with volume=10000 (massive spike)
        candles = []
        for i in range(9):
            candles.append(_candle(_BASE + i * timedelta(hours=1), volume=Decimal("10")))
        candles.append(
            _candle(_BASE + 9 * timedelta(hours=1), volume=Decimal("10000"))
        )
        cfg = ValidationConfig(
            volume_spike_zscore=2.0,
            strict_mode=False,
            allow_zero_volume=True,
            lookback_for_stats=10,
        )
        v = DataValidator(config=cfg, _now=lambda: _NOW)
        anomalies = v.detect_anomalies(candles)
        vol_anomalies = [a for a in anomalies if a.anomaly_type == AnomalyType.VOLUME_SPIKE]
        assert vol_anomalies
