"""Core DataValidator: validates market data candle series."""
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Literal

from smc_platform.shared.domain.candle import Candle
from smc_platform.shared.interfaces.dto import ValidationIssue, ValidationReport
from smc_platform.shared.validators.anomaly import Anomaly, AnomalyType
from smc_platform.shared.validators.config import ValidationConfig
from smc_platform.shared.validators.exceptions import ValidationError
from smc_platform.shared.validators.timeframe import Timeframe

# Issue codes that are informational warnings (do not cause valid=False in
# non-strict mode).
_WARNING_CODES: frozenset[str] = frozenset(
    {"GAP", "ZERO_VOLUME", "OPEN_CLOSE_GAP"}
)

# Code used when a CRITICAL anomaly is promoted to an error issue.
_ANOMALY_CRITICAL_CODE = "ANOMALY_CRITICAL"

# Percentage threshold for close/open consistency check (check 10).
_OPEN_CLOSE_GAP_PCT = Decimal("5")


# ── Internal helpers ────────────────────────────────────────────────────────


def _is_weekend_gap(prev: datetime, curr: datetime, expected_delta: timedelta) -> bool:
    """Return True if the gap from *prev* to *curr* is a normal weekend closure.

    A gap qualifies when the previous candle closes on Friday/Saturday/Sunday
    and the next opens on Sunday/Monday/Tuesday, with an overall gap no larger
    than the expected delta plus three calendar days.

    Args:
        prev: Timestamp of the earlier candle.
        curr: Timestamp of the later candle.
        expected_delta: Normal candle duration for this timeframe.

    Returns:
        True when the gap is plausibly explained by a weekend.
    """
    actual = curr - prev
    if actual > expected_delta + timedelta(days=3):
        return False
    prev_wd = prev.weekday()  # 0 = Mon … 4 = Fri, 5 = Sat, 6 = Sun
    curr_wd = curr.weekday()
    return prev_wd >= 4 and curr_wd <= 1  # Fri/Sat/Sun → Mon/Tue


def _check_ohlc(candle: Candle, index: int) -> list[ValidationIssue]:
    """Return OHLC-invariant and price-positivity issues for *candle*.

    Pydantic already enforces ordering at construction time; these checks
    act as a defence-in-depth layer for data that may have bypassed normal
    construction (e.g. loaded from a cache via model_construct).

    Args:
        candle: The candle to inspect.
        index: Position in the series (used in ValidationIssue.index).

    Returns:
        List of detected :class:`ValidationIssue` objects (may be empty).
    """
    issues: list[ValidationIssue] = []
    for name, val in (
        ("open", candle.open),
        ("high", candle.high),
        ("low", candle.low),
        ("close", candle.close),
    ):
        if val <= Decimal("0"):
            issues.append(
                ValidationIssue(
                    index=index,
                    code="NON_POSITIVE_PRICE",
                    description=f"{name}={val} is not positive at index {index}",
                )
            )
    if candle.low > candle.open:
        issues.append(
            ValidationIssue(
                index=index,
                code="OHLC_VIOLATION",
                description=f"low ({candle.low}) > open ({candle.open}) at index {index}",
            )
        )
    if candle.low > candle.close:
        issues.append(
            ValidationIssue(
                index=index,
                code="OHLC_VIOLATION",
                description=f"low ({candle.low}) > close ({candle.close}) at index {index}",
            )
        )
    if candle.high < candle.open:
        issues.append(
            ValidationIssue(
                index=index,
                code="OHLC_VIOLATION",
                description=f"high ({candle.high}) < open ({candle.open}) at index {index}",
            )
        )
    if candle.high < candle.close:
        issues.append(
            ValidationIssue(
                index=index,
                code="OHLC_VIOLATION",
                description=f"high ({candle.high}) < close ({candle.close}) at index {index}",
            )
        )
    return issues


def _decimal_sqrt(value: Decimal) -> Decimal:
    """Return ``sqrt(value)`` using the active decimal context.

    Args:
        value: Non-negative Decimal.

    Returns:
        Square root, or ``Decimal("0")`` when *value* ≤ 0.
    """
    if value <= Decimal("0"):
        return Decimal("0")
    return value.sqrt()


def _zscore_series(values: list[Decimal]) -> list[Decimal]:
    """Compute absolute z-scores for a list of Decimal values.

    Args:
        values: Input series (at least two elements for a meaningful result).

    Returns:
        List of non-negative z-scores; all zeros when std is zero or the
        series has fewer than two elements.
    """
    if len(values) < 2:  # pragma: no cover
        return [Decimal("0")] * len(values)
    n = Decimal(len(values))
    total = Decimal("0")
    for v in values:
        total += v
    mean = total / n
    var = Decimal("0")
    for v in values:
        var += (v - mean) ** 2
    var /= n
    std = _decimal_sqrt(var)
    if std == Decimal("0"):
        return [Decimal("0")] * len(values)
    return [abs(v - mean) / std for v in values]


# ── Main class ──────────────────────────────────────────────────────────────


class DataValidator:
    """Validates market-data candle series against configurable quality rules.

    Args:
        config: Validation configuration. A default-valued
            :class:`ValidationConfig` is used when omitted.
        _now: Injectable clock — returns the current UTC datetime.
            Intended for deterministic testing; production code should leave
            this as ``None``.
    """

    def __init__(
        self,
        config: ValidationConfig | None = None,
        _now: Callable[[], datetime] | None = None,
    ) -> None:
        self._config: ValidationConfig = config if config is not None else ValidationConfig()
        self._now: Callable[[], datetime] = (
            _now if _now is not None else lambda: datetime.now(UTC)
        )

    # ── Public API ──────────────────────────────────────────────────────────

    def validate_candles(self, candles: list[Candle]) -> ValidationReport:
        """Run full validation on a batch of candles.

        Checks performed (in order):

        1. Non-empty sequence.
        2. Uniform symbol and timeframe.
        3. Strictly monotonic timestamps.
        4. No duplicate timestamps.
        5. Gap detection against the expected timeframe delta.
        6. OHLC price invariants and positivity.
        7. Volume non-negativity; zero-volume warning.
        8. Look-ahead bias (last candle must already be closed).
        9. Price sanity (no non-positive prices — covered under check 6).
        10. Close/open consistency between consecutive candles.

        In ``strict_mode``, CRITICAL anomalies from :meth:`detect_anomalies`
        are also promoted to error-level issues.

        Args:
            candles: Candle series to validate.

        Returns:
            :class:`ValidationReport` summarising all detected issues.
        """
        issues: list[ValidationIssue] = []

        # 1. Non-empty
        if not candles:
            return ValidationReport(
                valid=False,
                issues=(
                    ValidationIssue(
                        code="EMPTY_SERIES",
                        description="Candle list must not be empty",
                    ),
                ),
            )

        # 2. Uniform symbol and timeframe
        symbol = candles[0].symbol
        timeframe = candles[0].timeframe
        for i, c in enumerate(candles):
            if c.symbol != symbol:
                issues.append(
                    ValidationIssue(
                        index=i,
                        code="MIXED_SYMBOLS",
                        description=(
                            f"Expected symbol {symbol!r}, found {c.symbol!r} at index {i}"
                        ),
                    )
                )
            if c.timeframe != timeframe:
                issues.append(
                    ValidationIssue(
                        index=i,
                        code="MIXED_TIMEFRAMES",
                        description=(
                            f"Expected timeframe {timeframe!r}, "
                            f"found {c.timeframe!r} at index {i}"
                        ),
                    )
                )
        if issues:
            return ValidationReport(valid=False, issues=tuple(issues))

        # 3 & 4. Monotonicity and duplicates
        for i in range(1, len(candles)):
            if candles[i].timestamp == candles[i - 1].timestamp:
                issues.append(
                    ValidationIssue(
                        index=i,
                        code="DUPLICATE_TIMESTAMP",
                        description=(
                            f"Duplicate timestamp {candles[i].timestamp} at index {i}"
                        ),
                    )
                )
            elif candles[i].timestamp < candles[i - 1].timestamp:
                issues.append(
                    ValidationIssue(
                        index=i,
                        code="NON_MONOTONIC_TIMESTAMP",
                        description=(
                            f"Timestamp at index {i} ({candles[i].timestamp}) "
                            f"precedes index {i - 1} ({candles[i - 1].timestamp})"
                        ),
                    )
                )

        # 5. Gap detection
        try:
            expected_delta = Timeframe.to_timedelta(timeframe)
            for i in range(1, len(candles)):
                actual = candles[i].timestamp - candles[i - 1].timestamp
                if actual <= timedelta(0):
                    continue  # already reported above
                ratio = actual / expected_delta
                if ratio > self._config.max_gap_ratio:
                    if self._config.weekend_aware and _is_weekend_gap(
                        candles[i - 1].timestamp, candles[i].timestamp, expected_delta
                    ):
                        continue
                    code = (
                        "CRITICAL_GAP"
                        if ratio > self._config.critical_gap_ratio
                        else "GAP"
                    )
                    issues.append(
                        ValidationIssue(
                            index=i,
                            code=code,
                            description=(
                                f"Gap of {actual} at index {i} is "
                                f"{ratio:.1f}x the expected {expected_delta}"
                            ),
                        )
                    )
        except ValidationError:
            pass  # unsupported timeframe — skip gap check

        # 6. OHLC invariants and price positivity
        for i, c in enumerate(candles):
            issues.extend(_check_ohlc(c, i))

        # 7. Volume
        for i, c in enumerate(candles):
            if c.volume < Decimal("0"):
                issues.append(
                    ValidationIssue(
                        index=i,
                        code="NEGATIVE_VOLUME",
                        description=f"Volume {c.volume} is negative at index {i}",
                    )
                )
            elif c.volume == Decimal("0") and not self._config.allow_zero_volume:
                issues.append(
                    ValidationIssue(
                        index=i,
                        code="ZERO_VOLUME",
                        description=f"Zero volume at index {i}",
                    )
                )

        # 8. Look-ahead bias
        try:
            expected_delta = Timeframe.to_timedelta(timeframe)
            last = candles[-1]
            now = self._now()
            if last.timestamp + expected_delta > now:
                issues.append(
                    ValidationIssue(
                        index=len(candles) - 1,
                        code="LOOKAHEAD_BIAS",
                        description=(
                            f"Last candle at {last.timestamp} may not be closed "
                            f"(closes at {last.timestamp + expected_delta}, now={now})"
                        ),
                    )
                )
        except ValidationError:
            pass

        # 10. Close/open consistency between consecutive candles
        for i in range(1, len(candles)):
            prev_close = candles[i - 1].close
            curr_open = candles[i].open
            if prev_close > Decimal("0"):
                gap_pct = abs(curr_open - prev_close) / prev_close * Decimal("100")
                if gap_pct > _OPEN_CLOSE_GAP_PCT:
                    issues.append(
                        ValidationIssue(
                            index=i,
                            code="OPEN_CLOSE_GAP",
                            description=(
                                f"Close/open gap of {gap_pct:.2f}% between "
                                f"index {i - 1} close ({prev_close}) and "
                                f"index {i} open ({curr_open})"
                            ),
                        )
                    )

        # strict_mode: promote CRITICAL anomalies to issues
        if self._config.strict_mode:
            for anomaly in self.detect_anomalies(candles):
                if anomaly.severity == "CRITICAL":
                    issues.append(
                        ValidationIssue(
                            code=_ANOMALY_CRITICAL_CODE,
                            description=(
                                f"{anomaly.anomaly_type}: {anomaly.description}"
                            ),
                        )
                    )

        return ValidationReport(valid=self._is_valid(issues), issues=tuple(issues))

    def validate_streaming_candle(
        self,
        new_candle: Candle,
        previous: Candle | None,
    ) -> ValidationReport:
        """Validate a single candle arriving via a live stream.

        Lightweight fast-path — no statistical analysis.

        Args:
            new_candle: The newly arrived candle.
            previous: The immediately preceding candle, or ``None`` when this
                is the first candle in the stream.

        Returns:
            :class:`ValidationReport` with any detected issues.
        """
        issues: list[ValidationIssue] = []

        # OHLC invariants and price positivity
        issues.extend(_check_ohlc(new_candle, 0))

        # Timestamp ordering
        if previous is not None and new_candle.timestamp <= previous.timestamp:
            issues.append(
                ValidationIssue(
                    index=0,
                    code="NON_MONOTONIC_TIMESTAMP",
                    description=(
                        f"Streaming candle timestamp {new_candle.timestamp} "
                        f"is not strictly after previous {previous.timestamp}"
                    ),
                )
            )

        # Closed-candle check (look-ahead)
        try:
            delta = Timeframe.to_timedelta(new_candle.timeframe)
            now = self._now()
            if new_candle.timestamp + delta > now:
                issues.append(
                    ValidationIssue(
                        index=0,
                        code="LOOKAHEAD_BIAS",
                        description=(
                            f"Candle at {new_candle.timestamp} not yet closed "
                            f"(closes at {new_candle.timestamp + delta}, now={now})"
                        ),
                    )
                )
        except ValidationError:
            pass

        # Gap from previous
        if previous is not None:
            try:
                delta = Timeframe.to_timedelta(new_candle.timeframe)
                actual = new_candle.timestamp - previous.timestamp
                if actual > timedelta(0):
                    ratio = actual / delta
                    is_weekend = self._config.weekend_aware and _is_weekend_gap(
                        previous.timestamp, new_candle.timestamp, delta
                    )
                    if ratio > self._config.max_gap_ratio and not is_weekend:
                        code = (
                            "CRITICAL_GAP"
                            if ratio > self._config.critical_gap_ratio
                            else "GAP"
                        )
                        issues.append(
                            ValidationIssue(
                                index=0,
                                code=code,
                                description=(
                                    f"Gap of {actual} is {ratio:.1f}x "
                                    f"the expected {delta}"
                                ),
                            )
                        )
            except ValidationError:
                pass

        return ValidationReport(valid=self._is_valid(issues), issues=tuple(issues))

    def detect_anomalies(self, candles: list[Candle]) -> list[Anomaly]:
        """Detect statistical anomalies in a candle series.

        Non-blocking — never raises; returns an empty list when the series is
        too short for analysis.

        Detections:
        - Price-change z-score spikes.
        - Volume z-score spikes.
        - ATR (high - low) regime changes.
        - Zero-volume candles (when not explicitly permitted).

        Args:
            candles: Candle series to analyse.

        Returns:
            List of :class:`Anomaly` instances for audit and alerting.
            An empty list means no anomalies were detected.
        """
        if len(candles) < 2:
            return []

        anomalies: list[Anomaly] = []
        lookback = min(self._config.lookback_for_stats, len(candles))
        window = candles[-lookback:]

        price_thr = Decimal(str(self._config.price_spike_zscore))
        vol_thr = Decimal(str(self._config.volume_spike_zscore))

        # ── Price-change z-scores ───────────────────────────────────────────
        closes = [c.close for c in window]
        changes: list[Decimal] = []
        for i in range(1, len(closes)):
            if closes[i - 1] > Decimal("0"):
                changes.append(closes[i] / closes[i - 1] - Decimal("1"))
        if len(changes) >= 2:
            zscores = _zscore_series(changes)
            for j, z in enumerate(zscores):
                if z > price_thr:
                    candle = window[j + 1]
                    sev: Literal["INFO", "WARNING", "CRITICAL"] = (
                        "CRITICAL" if z > price_thr * Decimal("2") else "WARNING"
                    )
                    anomalies.append(
                        Anomaly(
                            anomaly_type=AnomalyType.PRICE_SPIKE,
                            severity=sev,
                            timestamp=candle.timestamp,
                            symbol=candle.symbol,
                            description=(
                                f"Price change z-score {float(z):.2f} "
                                f"exceeds threshold {float(price_thr):.1f}"
                            ),
                            metric_value=z,
                            threshold=price_thr,
                        )
                    )

        # ── Volume z-scores ─────────────────────────────────────────────────
        volumes = [c.volume for c in window]
        if sum(1 for v in volumes if v > Decimal("0")) >= 2:
            vol_zscores = _zscore_series(volumes)
            for j, z in enumerate(vol_zscores):
                if z > vol_thr:
                    candle = window[j]
                    sev_v: Literal["INFO", "WARNING", "CRITICAL"] = (
                        "CRITICAL" if z > vol_thr * Decimal("2") else "WARNING"
                    )
                    anomalies.append(
                        Anomaly(
                            anomaly_type=AnomalyType.VOLUME_SPIKE,
                            severity=sev_v,
                            timestamp=candle.timestamp,
                            symbol=candle.symbol,
                            description=(
                                f"Volume z-score {float(z):.2f} "
                                f"exceeds threshold {float(vol_thr):.1f}"
                            ),
                            metric_value=z,
                            threshold=vol_thr,
                        )
                    )

        # ── ATR z-scores ────────────────────────────────────────────────────
        if len(window) >= 3:
            atrs = [c.high - c.low for c in window]
            atr_zscores = _zscore_series(atrs)
            for j, z in enumerate(atr_zscores):
                if z > price_thr:
                    candle = window[j]
                    anomalies.append(
                        Anomaly(
                            anomaly_type=AnomalyType.ATR_SPIKE,
                            severity="WARNING",
                            timestamp=candle.timestamp,
                            symbol=candle.symbol,
                            description=(
                                f"ATR z-score {float(z):.2f} signals "
                                f"volatility regime change"
                            ),
                            metric_value=z,
                            threshold=price_thr,
                        )
                    )

        # ── Zero-volume candles ─────────────────────────────────────────────
        if not self._config.allow_zero_volume:
            for c in window:
                if c.volume == Decimal("0"):
                    anomalies.append(
                        Anomaly(
                            anomaly_type=AnomalyType.ZERO_VOLUME,
                            severity="WARNING",
                            timestamp=c.timestamp,
                            symbol=c.symbol,
                            description="Zero volume on liquid market candle",
                            metric_value=Decimal("0"),
                            threshold=Decimal("0"),
                        )
                    )

        return anomalies

    # ── Private helpers ─────────────────────────────────────────────────────

    def _is_valid(self, issues: list[ValidationIssue]) -> bool:
        """Return True when the issue list does not constitute a failure.

        Args:
            issues: All issues collected during a validation pass.

        Returns:
            False if any error-level issue is present.
            In ``strict_mode``, also False when any warning is present.
        """
        if not issues:
            return True
        if self._config.strict_mode:
            return False
        # Non-strict: only error codes (not in _WARNING_CODES) cause failure.
        return all(issue.code in _WARNING_CODES for issue in issues)
