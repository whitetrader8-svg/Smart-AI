"""Main ``SignalEngine`` orchestrator — full pipeline from event to outcome.

Pipeline (Iteration 6)
----------------------
1. Track sweeps (always — regardless of trigger status).
2. Relevance filter: triggering_events whitelist.
3. Look up structure in Structure Memory.
4. Build setup (entry / SL / TP / RR).
5. Compute features (impulse / age / distance / HTF alignment / confluence).
6. Apply hard filters (RR / session / news / HTF if required).
7. Compute rule_based_score and final_score.
8. Threshold check.
9. Dedup check via ``StructureMemory.dedup_signal`` (idempotency_key + window).
10. Emit ``TradingSignal`` or return ``NoTradeRecord``.

Design notes
------------
- ``dedup_signal`` runs at the *end* of the pipeline — that means rejected
  signals pay the cost of features/filters/scoring.  This is intentional for
  Iteration 6: the audit trail (``NoTradeRecord.features`` / ``.setup``) needs
  those intermediate results.  Future optimization: pre-check dedup against
  recently-emitted ``(structure_id, direction)`` keys.
- Performance breakdown is recorded in milliseconds per pipeline stage and
  embedded in every result.  Use ``processing_breakdown`` to localise CI
  regressions.
"""

from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from time import perf_counter
from typing import Any

import structlog

from smc_platform.services.signal_service.memory import (
    SignalDedupRequest,
    StructureMemory,
    StructureQuery,
)
from smc_platform.services.signal_service.smc.events import (
    BearishIFVGEvent,
    BearishOBEvent,
    BearishSweepEvent,
    BullishIFVGEvent,
    BullishOBEvent,
    BullishSweepEvent,
    SMCEvent,
)
from smc_platform.shared.domain.enums import Trend

from .config import SignalEngineConfig
from .dto import (
    NoTradeReason,
    NoTradeRecord,
    SignalFeatures,
    SignalSetup,
    TradingSignal,
)
from .features import extract_features
from .filters import (
    NewsProvider,
    StubNewsProvider,
    apply_hard_filters,
    is_triggering_event,
)
from .scoring import final_score, rule_based_score
from .setup_builder import build_setup

log = structlog.get_logger(__name__)


# Event types that produce setups — used to derive the structure id from an event.
_OB_EVENTS = (BullishOBEvent, BearishOBEvent)
_IFVG_EVENTS = (BullishIFVGEvent, BearishIFVGEvent)
_SWEEP_EVENTS = (BullishSweepEvent, BearishSweepEvent)


def _now_utc() -> datetime:  # pragma: no cover — default clock factory
    return datetime.now(UTC)


class SignalEngine:
    """Signal Engine — pipeline orchestrator with DI for News and Memory."""

    def __init__(
        self,
        symbol: str,
        config: SignalEngineConfig,
        memory: StructureMemory,
        news_provider: NewsProvider | None = None,
        clock: Callable[[], datetime] = _now_utc,
    ) -> None:
        self._symbol = symbol
        self._config = config
        self._memory = memory
        self._news: NewsProvider = news_provider or StubNewsProvider()
        self._clock = clock
        # Bounded sweep tracker — (formed_at, timeframe) tuples for confluence
        self._recent_sweeps: deque[tuple[datetime, str]] = deque(maxlen=200)

    # ── Public API ────────────────────────────────────────────────────────────

    @property
    def symbol(self) -> str:
        return self._symbol

    async def process_event(
        self,
        event: SMCEvent,
        *,
        current_price: Decimal,
        current_atr: Decimal,
    ) -> TradingSignal | NoTradeRecord:
        """Run the pipeline for one SMC event.

        Args:
            event: The SMC event to evaluate.
            current_price: Current market price (drives distance feature).
            current_atr: Current ATR (drives SL buffer + feature scaling).

        Returns:
            ``TradingSignal`` on emit, ``NoTradeRecord`` with explicit reason
            otherwise.
        """
        pipeline_start = perf_counter()
        breakdown: dict[str, Decimal] = {}

        # Stage A — track sweep events (always, regardless of trigger status)
        if isinstance(event, _SWEEP_EVENTS):
            self._recent_sweeps.append((event.formed_at, event.timeframe))

        # Stage 1 — relevance filter
        t0 = perf_counter()
        if not is_triggering_event(event, self._config):
            self._record_ms(breakdown, "relevance", t0)
            return self._no_trade(
                reason=NoTradeReason.IRRELEVANT_EVENT,
                event=event,
                structure_id=None,
                details={"event_type": event.event_type},
                pipeline_start=pipeline_start,
                breakdown=breakdown,
            )
        self._record_ms(breakdown, "relevance", t0)

        # Stage 2 — locate the structure in memory
        t0 = perf_counter()
        structure_id = self._derive_structure_id(event)
        structures = await self._memory.query(StructureQuery(symbol=self._symbol))
        structure = next((s for s in structures if s.structure_id == structure_id), None)
        self._record_ms(breakdown, "memory_lookup", t0)
        if structure is None:
            return self._no_trade(
                reason=NoTradeReason.STRUCTURE_NOT_FOUND,
                event=event,
                structure_id=structure_id,
                details={"queried_id": structure_id},
                pipeline_start=pipeline_start,
                breakdown=breakdown,
            )

        # Stage 3 — build setup
        t0 = perf_counter()
        setup = build_setup(structure, current_atr, self._config)
        self._record_ms(breakdown, "setup_build", t0)
        if setup is None:
            return self._no_trade(
                reason=NoTradeReason.INVALID_SETUP,
                event=event,
                structure_id=structure_id,
                details={"reason": "risk_non_positive_or_unsupported_type"},
                pipeline_start=pipeline_start,
                breakdown=breakdown,
            )

        # Stage 4 — features (HTF trend + confluence queries against memory)
        t0 = perf_counter()
        htf_trend = await self._htf_trend(setup.timeframe, setup.direction)
        fvg_in_zone = await self._fvg_present_in_zone(setup)
        sweep_recent = self._sweep_within_lookback(setup.timeframe, self._clock())
        features = extract_features(
            setup,
            structure,
            now=self._clock(),
            current_price=current_price,
            atr=current_atr,
            htf_trend=htf_trend,
            fvg_in_zone=fvg_in_zone,
            sweep_recently=sweep_recent,
            config=self._config,
        )
        self._record_ms(breakdown, "features", t0)

        # Stage 5 — hard filters
        t0 = perf_counter()
        news_result = await self._news.is_blackout(
            symbol=self._symbol,
            at_time=self._clock(),
            minutes_before=self._config.news_minutes_before,
            minutes_after=self._config.news_minutes_after,
            block_impact=self._config.news_block_impact,
        )
        filter_reason = apply_hard_filters(
            setup, features, self._config, self._clock(), news_result
        )
        self._record_ms(breakdown, "filters", t0)
        if filter_reason is not None:
            details: dict[str, Any] = {}
            if filter_reason == NoTradeReason.NEWS_BLACKOUT and news_result.blocking_event:
                details["blocking_event_id"] = news_result.blocking_event.event_id
            return self._no_trade(
                reason=filter_reason,
                event=event,
                structure_id=structure_id,
                details=details,
                pipeline_start=pipeline_start,
                breakdown=breakdown,
                setup=setup,
                features=features,
            )

        # Stage 6 — scoring
        t0 = perf_counter()
        rule_s = rule_based_score(features, setup.rr, self._config)
        final_s = final_score(rule_s, None, self._config)
        self._record_ms(breakdown, "scoring", t0)

        # Stage 7 — threshold
        if final_s < self._config.signal_threshold:
            return self._no_trade(
                reason=NoTradeReason.SCORE_BELOW_THRESHOLD,
                event=event,
                structure_id=structure_id,
                details={"final_score": str(final_s)},
                pipeline_start=pipeline_start,
                breakdown=breakdown,
                setup=setup,
                features=features,
            )

        # Stage 8 — dedup (idempotency_key + time-window)
        t0 = perf_counter()
        formed_at_ns = int(setup.formed_at.timestamp() * 1_000_000_000)
        idempotency_key = f"{setup.direction}:{structure_id}:{formed_at_ns}"
        dedup_resp = await self._memory.dedup_signal(
            SignalDedupRequest(
                structure_id=structure_id,
                symbol=self._symbol,
                direction=setup.direction,
                requested_at=self._clock(),
                idempotency_key=idempotency_key,
            )
        )
        self._record_ms(breakdown, "dedup", t0)
        if not dedup_resp.allowed:
            reason = (
                NoTradeReason.DEDUP_DUPLICATE
                if dedup_resp.reason == "idempotency_key_duplicate"
                else NoTradeReason.DEDUP_WINDOW
            )
            return self._no_trade(
                reason=reason,
                event=event,
                structure_id=structure_id,
                details={"dedup_reason": dedup_resp.reason or ""},
                pipeline_start=pipeline_start,
                breakdown=breakdown,
                setup=setup,
                features=features,
            )

        # Stage 9 — emit
        signal_id = f"SIG:{setup.direction}:{structure_id}:{formed_at_ns}"
        now = self._clock()
        total_ms = self._elapsed_ms(pipeline_start)
        signal = TradingSignal(
            signal_id=signal_id,
            symbol=self._symbol,
            timeframe=setup.timeframe,
            direction=setup.direction,
            entry=setup.entry,
            stop_loss=setup.stop_loss,
            take_profit=setup.take_profit,
            rr=setup.rr,
            rule_score=rule_s,
            ml_prob=None,
            final_score=final_s,
            setup=setup,
            features=features,
            structure_ids=[structure_id],
            created_at=now,
            idempotency_key=idempotency_key,
            processing_time_ms=total_ms,
            processing_breakdown=dict(breakdown),
        )
        log.info(
            "signal_emitted",
            symbol=self._symbol,
            signal_id=signal_id,
            direction=setup.direction,
            score=str(final_s),
        )
        return signal

    # ── Internals ─────────────────────────────────────────────────────────────

    def _derive_structure_id(self, event: SMCEvent) -> str:
        if isinstance(event, _OB_EVENTS):
            return event.ob_id
        if isinstance(event, _IFVG_EVENTS):
            # Mirror the IFVG id scheme used by the memory cache
            kind = "IFVG_BULL" if isinstance(event, BullishIFVGEvent) else "IFVG_BEAR"
            return f"{kind}:{event.original_fvg_id}"
        # FVG events use fvg_id (only reachable when whitelisted)
        return getattr(event, "fvg_id", "")

    async def _htf_trend(self, timeframe: str, direction: str) -> Trend:
        htf = self._config.get_htf_for(timeframe)
        if htf is None:
            return Trend.RANGE
        return await self._memory.get_trend_context(htf)

    async def _fvg_present_in_zone(self, setup: SignalSetup) -> bool:
        lo = min(setup.entry, setup.stop_loss, setup.take_profit)
        hi = max(setup.entry, setup.stop_loss, setup.take_profit)
        results = await self._memory.query(
            StructureQuery(
                symbol=self._symbol,
                timeframe=setup.timeframe,
                structure_types=frozenset({"FVG_BULL", "FVG_BEAR", "IFVG_BULL", "IFVG_BEAR"}),
                price_zone=(lo, hi),
            )
        )
        return any(s.structure_id != setup.structure_id for s in results)

    def _sweep_within_lookback(self, timeframe: str, now: datetime) -> bool:
        from smc_platform.shared.validators.timeframe import Timeframe

        if not self._recent_sweeps:
            return False
        try:
            seconds_per_bar = Timeframe.to_seconds(timeframe)
        except Exception:  # pragma: no cover — unknown timeframe
            return False
        window_seconds = self._config.sweep_lookback_bars * seconds_per_bar
        cutoff = now.timestamp() - window_seconds
        for ts, tf in reversed(self._recent_sweeps):
            if tf != timeframe:
                continue
            if ts.timestamp() >= cutoff:
                return True
        return False

    def _no_trade(
        self,
        *,
        reason: NoTradeReason,
        event: SMCEvent,
        structure_id: str | None,
        details: dict[str, Any],
        pipeline_start: float,
        breakdown: dict[str, Decimal],
        setup: SignalSetup | None = None,
        features: SignalFeatures | None = None,
    ) -> NoTradeRecord:
        total_ms = self._elapsed_ms(pipeline_start)
        return NoTradeRecord(
            reason=reason,
            event_id=event.event_id,
            structure_id=structure_id,
            symbol=self._symbol,
            timeframe=event.timeframe,
            details=details,
            features=features,
            setup=setup,
            timestamp=self._clock(),
            processing_time_ms=total_ms,
            processing_breakdown=dict(breakdown),
        )

    @staticmethod
    def _record_ms(breakdown: dict[str, Decimal], stage: str, start: float) -> None:
        elapsed_ms = (perf_counter() - start) * 1000.0
        breakdown[stage] = Decimal(f"{elapsed_ms:.4f}")

    @staticmethod
    def _elapsed_ms(start: float) -> Decimal:
        elapsed_ms = (perf_counter() - start) * 1000.0
        return Decimal(f"{elapsed_ms:.4f}")
