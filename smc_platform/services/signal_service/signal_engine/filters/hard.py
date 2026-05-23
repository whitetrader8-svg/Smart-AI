"""Step 6 — hard filters: RR, session, news, HTF alignment.

Each filter returns either ``None`` (pass) or a ``NoTradeReason`` (reject).
Filters are evaluated in the order most likely to reject (cheapest first).
"""

from datetime import UTC, datetime

from ..config import SignalEngineConfig
from ..dto import NoTradeReason, SignalFeatures, SignalSetup
from .news import NewsBlackoutResult


def apply_hard_filters(
    setup: SignalSetup,
    features: SignalFeatures,
    config: SignalEngineConfig,
    now: datetime,
    news_result: NewsBlackoutResult,
) -> NoTradeReason | None:
    """Run all hard filters; return first failing reason or ``None`` if all pass.

    Args:
        setup: Built ``SignalSetup`` (entry/SL/TP already validated).
        features: Computed ``SignalFeatures``.
        config: Engine config (knobs for thresholds and switches).
        now: Reference time for the session check.
        news_result: Pre-computed news-blackout query result.
    """
    if setup.rr < config.min_rr:
        return NoTradeReason.RR_BELOW_MIN

    if config.require_htf_alignment and not features.htf_trend_alignment:
        return NoTradeReason.HTF_TREND_MISALIGNED

    hour = now.astimezone(UTC).hour
    in_session = any(start <= hour < end for start, end in config.session_utc_ranges)
    if not in_session:
        return NoTradeReason.SESSION_CLOSED

    if news_result.is_blackout:
        return NoTradeReason.NEWS_BLACKOUT

    return None
