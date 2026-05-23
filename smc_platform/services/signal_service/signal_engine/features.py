"""Step 4 — feature extraction.

Features used by ``rule_based_score``:

- ``impulse_atr_ratio`` — pulled from the structure's metadata (OBs only carry it)
- ``structure_age_bars`` — derived from ``formed_at`` and current time via
  the timeframe-to-seconds map
- ``distance_to_entry_atr`` — ``|current_price - entry| / ATR``
- ``htf_trend_alignment`` — HTF trend (from memory) matches setup direction
- ``fvg_present_in_zone`` — another FVG/IFVG overlaps the setup zone
- ``sweep_recently`` — a SWEEP fired within ``sweep_lookback_bars``
"""

from datetime import datetime
from decimal import Decimal

from smc_platform.services.signal_service.memory.dto import StructureView
from smc_platform.shared.domain.enums import Trend
from smc_platform.shared.validators.timeframe import Timeframe

from .config import SignalEngineConfig
from .dto import SignalFeatures, SignalSetup


def _safe_decimal(value: str | None) -> Decimal:
    if value is None:
        return Decimal("0")
    try:
        return Decimal(value)
    except (ArithmeticError, ValueError):  # pragma: no cover — defensive
        # Guards against malformed metadata.  Memory always serialises
        # numeric fields via ``str(Decimal(...))`` so this branch is
        # unreachable through the normal pipeline.
        return Decimal("0")


def _age_in_bars(formed_at: datetime, now: datetime, timeframe: str) -> int:
    seconds_per_bar = Timeframe.to_seconds(timeframe)
    elapsed = (now - formed_at).total_seconds()
    if elapsed <= 0:
        return 0
    return int(elapsed // seconds_per_bar)


def extract_features(
    setup: SignalSetup,
    structure: StructureView,
    *,
    now: datetime,
    current_price: Decimal,
    atr: Decimal,
    htf_trend: Trend,
    fvg_in_zone: bool,
    sweep_recently: bool,
    config: SignalEngineConfig,
) -> SignalFeatures:
    """Build a ``SignalFeatures`` instance from setup + market context."""
    impulse_ratio = _safe_decimal(structure.metadata.get("impulse_atr_ratio"))
    age_bars = _age_in_bars(setup.formed_at, now, setup.timeframe)
    distance = abs(current_price - setup.entry) / atr if atr > Decimal("0") else Decimal("0")

    if setup.direction == "LONG":
        htf_aligned = htf_trend == Trend.BULLISH
    else:
        htf_aligned = htf_trend == Trend.BEARISH

    return SignalFeatures(
        impulse_atr_ratio=impulse_ratio,
        structure_age_bars=age_bars,
        distance_to_entry_atr=distance,
        htf_trend_alignment=htf_aligned,
        fvg_present_in_zone=fvg_in_zone,
        sweep_recently=sweep_recently,
    )
