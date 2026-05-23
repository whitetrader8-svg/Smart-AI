"""Test suite for the Signal Engine (≥80 tests, 9 groups + hypothesis).

Critical-path module — every line covered, property tests required.

Convention
----------
- ``_make_engine()`` builds a wired engine with InMemoryRepository + StubNews +
  fixed clock at ``_NOW``.  Tests can advance the clock via the returned
  ``clock_holder``.
- ``_seed_ob_bull(memory)`` etc. inject structures directly into memory cache
  to avoid going through the full SMC pipeline when not under test.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from smc_platform.services.signal_service.memory import (
    InMemoryRepository,
    StructureMemory,
    StructureMemoryConfig,
)
from smc_platform.services.signal_service.signal_engine import (
    InMemoryNewsProvider,
    NewsEvent,
    NewsProvider,
    NoTradeReason,
    NoTradeRecord,
    SignalEngine,
    SignalEngineConfig,
    StubNewsProvider,
    TradingSignal,
)
from smc_platform.services.signal_service.smc.events import (
    BearishBOSEvent,
    BearishCHoCHEvent,
    BearishFVGEvent,
    BearishIFVGEvent,
    BearishOBEvent,
    BearishSweepEvent,
    BullishBOSEvent,
    BullishCHoCHEvent,
    BullishFVGEvent,
    BullishIFVGEvent,
    BullishOBEvent,
    BullishSweepEvent,
    OBMitigatedEvent,
    SwingHighEvent,
)
from smc_platform.shared.domain.enums import Trend

# ── Helpers ───────────────────────────────────────────────────────────────────

_NOW = datetime(2026, 6, 1, 10, 0, 0, tzinfo=UTC)  # inside default session window
_SYM = "BTCUSDT"
_TF = "1h"


def _at(minutes: int) -> datetime:
    return _NOW + timedelta(minutes=minutes)


def _cfg(**overrides: object) -> SignalEngineConfig:
    defaults: dict[str, object] = {
        "signal_threshold": Decimal("0.001"),  # permissive — emit on anything > 0
        "min_rr": Decimal("1.5"),
        "weight_rule": Decimal("1.0"),
        "weight_ml": Decimal("0.0"),
        "session_utc_ranges": [(0, 24)],  # always-on by default for tests
    }
    defaults.update(overrides)
    return SignalEngineConfig(**defaults)  # type: ignore[arg-type]


async def _make_engine(
    *,
    config: SignalEngineConfig | None = None,
    news_events: list[NewsEvent] | None = None,
    clock_at: datetime = _NOW,
) -> tuple[SignalEngine, StructureMemory, list[datetime]]:
    """Build a wired engine + memory + clock holder."""
    cfg = config or _cfg()
    mem_cfg = StructureMemoryConfig(snapshot_every_n_events=10_000)  # type: ignore[call-arg]
    repo = InMemoryRepository()
    holder = [clock_at]

    def _clock() -> datetime:
        return holder[0]

    memory = StructureMemory(_SYM, mem_cfg, repo, clock=_clock)
    await memory.initialize()
    news: NewsProvider
    if news_events is not None:  # noqa: SIM108 — explicit branching for mypy Protocol inference
        news = InMemoryNewsProvider(news_events)
    else:
        news = StubNewsProvider()
    engine = SignalEngine(_SYM, cfg, memory, news_provider=news, clock=_clock)
    return engine, memory, holder


# ── Event factories ───────────────────────────────────────────────────────────


def _ob_bull_event(
    ob_id: str = "OB:1",
    minute: int = 0,
    impulse: Decimal = Decimal("2.5"),
    high: Decimal = Decimal("110"),
    low: Decimal = Decimal("100"),
    tf: str = _TF,
) -> BullishOBEvent:
    return BullishOBEvent(
        event_id=f"OB_BULL:{ob_id}:{minute}",
        event_type="OB_BULL",
        symbol=_SYM,
        timeframe=tf,
        formed_at=_at(minute),
        confirmed_at=_at(minute + 1),
        ob_id=ob_id,
        high=high,
        low=low,
        impulse_atr_ratio=impulse,
        originated_bos_id="bos:1",
    )


def _ob_bear_event(
    ob_id: str = "OB:bear",
    minute: int = 0,
    high: Decimal = Decimal("100"),
    low: Decimal = Decimal("90"),
    tf: str = _TF,
) -> BearishOBEvent:
    return BearishOBEvent(
        event_id=f"OB_BEAR:{ob_id}:{minute}",
        event_type="OB_BEAR",
        symbol=_SYM,
        timeframe=tf,
        formed_at=_at(minute),
        confirmed_at=_at(minute + 1),
        ob_id=ob_id,
        high=high,
        low=low,
        impulse_atr_ratio=Decimal("2.5"),
        originated_bos_id="bos:bear",
    )


def _ifvg_bull_event(orig: str = "FVG:1", minute: int = 0) -> BullishIFVGEvent:
    return BullishIFVGEvent(
        event_id=f"IFVG_BULL:{orig}:{minute}",
        event_type="IFVG_BULL",
        symbol=_SYM,
        timeframe=_TF,
        formed_at=_at(minute),
        confirmed_at=_at(minute + 1),
        original_fvg_id=orig,
        high=Decimal("107"),
        low=Decimal("105"),
    )


def _ifvg_bear_event(orig: str = "FVG:b", minute: int = 0) -> BearishIFVGEvent:
    return BearishIFVGEvent(
        event_id=f"IFVG_BEAR:{orig}:{minute}",
        event_type="IFVG_BEAR",
        symbol=_SYM,
        timeframe=_TF,
        formed_at=_at(minute),
        confirmed_at=_at(minute + 1),
        original_fvg_id=orig,
        high=Decimal("95"),
        low=Decimal("93"),
    )


def _fvg_bull_event(fvg_id: str = "FVG:u") -> BullishFVGEvent:
    return BullishFVGEvent(
        event_id=f"FVG_BULL:{fvg_id}",
        event_type="FVG_BULL",
        symbol=_SYM,
        timeframe=_TF,
        formed_at=_NOW,
        confirmed_at=_NOW,
        fvg_id=fvg_id,
        high=Decimal("107"),
        low=Decimal("105"),
        gap_size=Decimal("2"),
        gap_atr_ratio=Decimal("1"),
    )


def _bos_bull_event(tf: str = _TF, minute: int = 0) -> BullishBOSEvent:
    return BullishBOSEvent(
        event_id=f"BOS_BULL:{tf}:{minute}",
        event_type="BOS_BULL",
        symbol=_SYM,
        timeframe=tf,
        formed_at=_at(minute),
        confirmed_at=_at(minute),
        broken_level=Decimal("100"),
        breaking_price=Decimal("105"),
        prior_trend=Trend.BULLISH,
    )


def _bos_bear_event(tf: str = _TF) -> BearishBOSEvent:
    return BearishBOSEvent(
        event_id=f"BOS_BEAR:{tf}",
        event_type="BOS_BEAR",
        symbol=_SYM,
        timeframe=tf,
        formed_at=_NOW,
        confirmed_at=_NOW,
        broken_level=Decimal("100"),
        breaking_price=Decimal("95"),
        prior_trend=Trend.BEARISH,
    )


def _choch_bull_event(tf: str = _TF) -> BullishCHoCHEvent:
    return BullishCHoCHEvent(
        event_id=f"CHOCH_BULL:{tf}",
        event_type="CHOCH_BULL",
        symbol=_SYM,
        timeframe=tf,
        formed_at=_NOW,
        confirmed_at=_NOW,
        broken_level=Decimal("100"),
        breaking_price=Decimal("105"),
        new_trend=Trend.BULLISH,
    )


def _choch_bear_event(tf: str = _TF) -> BearishCHoCHEvent:
    return BearishCHoCHEvent(
        event_id=f"CHOCH_BEAR:{tf}",
        event_type="CHOCH_BEAR",
        symbol=_SYM,
        timeframe=tf,
        formed_at=_NOW,
        confirmed_at=_NOW,
        broken_level=Decimal("100"),
        breaking_price=Decimal("95"),
        new_trend=Trend.BEARISH,
    )


def _sweep_bull_event(minute: int = 0, tf: str = _TF) -> BullishSweepEvent:
    return BullishSweepEvent(
        event_id=f"SWEEP_BULL:{tf}:{minute}",
        event_type="SWEEP_BULL",
        symbol=_SYM,
        timeframe=tf,
        formed_at=_at(minute),
        confirmed_at=_at(minute),
        swept_level=Decimal("100"),
        recovery_close=Decimal("105"),
        lookback_bars=20,
    )


def _sweep_bear_event(minute: int = 0) -> BearishSweepEvent:
    return BearishSweepEvent(
        event_id=f"SWEEP_BEAR:{minute}",
        event_type="SWEEP_BEAR",
        symbol=_SYM,
        timeframe=_TF,
        formed_at=_at(minute),
        confirmed_at=_at(minute),
        swept_level=Decimal("100"),
        recovery_close=Decimal("95"),
        lookback_bars=20,
    )


def _swing_high_event(price: Decimal = Decimal("120")) -> SwingHighEvent:
    return SwingHighEvent(
        event_id="SWING_HIGH:1",
        event_type="SWING_HIGH",
        symbol=_SYM,
        timeframe=_TF,
        formed_at=_NOW,
        confirmed_at=_NOW,
        price=price,
    )


def _ob_mitigated_event() -> OBMitigatedEvent:
    return OBMitigatedEvent(
        event_id="OB_MITIGATED:1",
        event_type="OB_MITIGATED",
        symbol=_SYM,
        timeframe=_TF,
        formed_at=_NOW,
        confirmed_at=_NOW,
        original_ob_id="OB:1",
        mitigation_price=Decimal("100"),
    )


# ── Direct memory seeding helpers (skip the SMC event pipeline) ──────────────


def _seed_ob_bull(memory: StructureMemory, ob_id: str = "OB:1", tf: str = _TF) -> None:
    # Build a StructureView mirroring what apply_event would produce
    from smc_platform.services.signal_service.memory.dto import StructureView

    view = StructureView(
        structure_id=ob_id,
        structure_type="OB_BULL",
        symbol=_SYM,
        timeframe=tf,
        price_high=Decimal("110"),
        price_low=Decimal("100"),
        created_at=_at(0),
        last_updated_at=_at(1),
        metadata={"impulse_atr_ratio": "2.4", "originated_bos_id": "bos"},
    )
    memory._cache._structures[ob_id] = view


def _seed_ob_bear(memory: StructureMemory, ob_id: str = "OB:bear") -> None:
    from smc_platform.services.signal_service.memory.dto import StructureView

    view = StructureView(
        structure_id=ob_id,
        structure_type="OB_BEAR",
        symbol=_SYM,
        timeframe=_TF,
        price_high=Decimal("100"),
        price_low=Decimal("90"),
        created_at=_at(0),
        last_updated_at=_at(1),
        metadata={"impulse_atr_ratio": "2.4", "originated_bos_id": "bos"},
    )
    memory._cache._structures[ob_id] = view


def _seed_ifvg_bull(memory: StructureMemory, orig: str = "FVG:1") -> None:
    from smc_platform.services.signal_service.memory.dto import StructureView

    sid = f"IFVG_BULL:{orig}"
    view = StructureView(
        structure_id=sid,
        structure_type="IFVG_BULL",
        symbol=_SYM,
        timeframe=_TF,
        price_high=Decimal("107"),
        price_low=Decimal("105"),
        created_at=_at(0),
        last_updated_at=_at(1),
        metadata={"original_fvg_id": orig},
    )
    memory._cache._structures[sid] = view


def _seed_ifvg_bear(memory: StructureMemory, orig: str = "FVG:b") -> None:
    from smc_platform.services.signal_service.memory.dto import StructureView

    sid = f"IFVG_BEAR:{orig}"
    view = StructureView(
        structure_id=sid,
        structure_type="IFVG_BEAR",
        symbol=_SYM,
        timeframe=_TF,
        price_high=Decimal("95"),
        price_low=Decimal("93"),
        created_at=_at(0),
        last_updated_at=_at(1),
        metadata={"original_fvg_id": orig},
    )
    memory._cache._structures[sid] = view


# ═══════════════════════════════════════════════════════════════════════════════
# Group 1 — Config & Initialization (9 tests)
# ═══════════════════════════════════════════════════════════════════════════════


class TestConfig:
    def test_default_config_loads(self) -> None:
        cfg = SignalEngineConfig()  # type: ignore[call-arg]
        assert cfg.signal_threshold == Decimal("0.6")
        assert cfg.min_rr == Decimal("1.5")
        assert "OB_BULL" in cfg.triggering_events

    def test_default_triggering_events_excludes_unfilled_fvgs(self) -> None:
        cfg = SignalEngineConfig()  # type: ignore[call-arg]
        assert "FVG_BULL" not in cfg.triggering_events
        assert "FVG_BEAR" not in cfg.triggering_events
        assert "IFVG_BULL" in cfg.triggering_events
        assert "IFVG_BEAR" in cfg.triggering_events

    def test_weight_sum_must_be_one(self) -> None:
        with pytest.raises(Exception, match=r"must equal 1\.0"):
            SignalEngineConfig(weight_rule=Decimal("0.7"), weight_ml=Decimal("0.2"))  # type: ignore[call-arg]

    def test_weight_sum_one_with_ml_slot(self) -> None:
        cfg = SignalEngineConfig(weight_rule=Decimal("0.7"), weight_ml=Decimal("0.3"))  # type: ignore[call-arg]
        assert cfg.weight_rule + cfg.weight_ml == Decimal("1.0")

    def test_session_validation_rejects_bad_range(self) -> None:
        with pytest.raises(Exception, match="session_utc_ranges"):
            SignalEngineConfig(session_utc_ranges=[(10, 5)])  # type: ignore[call-arg]

    def test_session_validation_rejects_negative(self) -> None:
        with pytest.raises(Exception, match="session_utc_ranges"):
            SignalEngineConfig(session_utc_ranges=[(-1, 5)])  # type: ignore[call-arg]

    def test_get_htf_for_known_timeframe(self) -> None:
        cfg = SignalEngineConfig()  # type: ignore[call-arg]
        assert cfg.get_htf_for("1h") == "4h"
        assert cfg.get_htf_for("15m") == "4h"

    def test_get_htf_for_unknown_returns_none(self) -> None:
        cfg = SignalEngineConfig()  # type: ignore[call-arg]
        assert cfg.get_htf_for("2w") is None

    async def test_engine_initialises(self) -> None:
        engine, memory, _ = await _make_engine()
        assert engine.symbol == _SYM
        assert memory.symbol == _SYM


# ═══════════════════════════════════════════════════════════════════════════════
# Group 2 — Relevance filter (8 tests)
# ═══════════════════════════════════════════════════════════════════════════════


class TestRelevance:
    async def test_bos_bull_irrelevant(self) -> None:
        engine, _, _ = await _make_engine()
        result = await engine.process_event(
            _bos_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, NoTradeRecord)
        assert result.reason == NoTradeReason.IRRELEVANT_EVENT

    async def test_bos_bear_irrelevant(self) -> None:
        engine, _, _ = await _make_engine()
        result = await engine.process_event(
            _bos_bear_event(), current_price=Decimal("95"), current_atr=Decimal("5")
        )
        assert result.reason == NoTradeReason.IRRELEVANT_EVENT  # type: ignore[union-attr]

    async def test_choch_irrelevant(self) -> None:
        engine, _, _ = await _make_engine()
        result = await engine.process_event(
            _choch_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert result.reason == NoTradeReason.IRRELEVANT_EVENT  # type: ignore[union-attr]

    async def test_swing_irrelevant(self) -> None:
        engine, _, _ = await _make_engine()
        result = await engine.process_event(
            _swing_high_event(), current_price=Decimal("120"), current_atr=Decimal("5")
        )
        assert result.reason == NoTradeReason.IRRELEVANT_EVENT  # type: ignore[union-attr]

    async def test_sweep_irrelevant_but_tracked(self) -> None:
        engine, _, _ = await _make_engine()
        result = await engine.process_event(
            _sweep_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert result.reason == NoTradeReason.IRRELEVANT_EVENT  # type: ignore[union-attr]
        # But the sweep is recorded internally
        assert len(engine._recent_sweeps) == 1

    async def test_ob_mitigated_irrelevant(self) -> None:
        engine, _, _ = await _make_engine()
        result = await engine.process_event(
            _ob_mitigated_event(),
            current_price=Decimal("100"),
            current_atr=Decimal("5"),
        )
        assert result.reason == NoTradeReason.IRRELEVANT_EVENT  # type: ignore[union-attr]

    async def test_fvg_irrelevant_by_default(self) -> None:
        engine, _, _ = await _make_engine()
        result = await engine.process_event(
            _fvg_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert result.reason == NoTradeReason.IRRELEVANT_EVENT  # type: ignore[union-attr]

    async def test_fvg_relevant_when_explicitly_enabled(self) -> None:
        cfg = _cfg(
            triggering_events=frozenset(
                {"OB_BULL", "OB_BEAR", "IFVG_BULL", "IFVG_BEAR", "FVG_BULL"}
            )
        )
        engine, memory, _ = await _make_engine(config=cfg)
        # Seed corresponding FVG in memory
        from smc_platform.services.signal_service.memory.dto import StructureView

        memory._cache._structures["FVG:u"] = StructureView(
            structure_id="FVG:u",
            structure_type="FVG_BULL",
            symbol=_SYM,
            timeframe=_TF,
            price_high=Decimal("107"),
            price_low=Decimal("105"),
            created_at=_NOW,
            last_updated_at=_NOW,
            metadata={"gap_size": "2", "gap_atr_ratio": "1"},
        )
        result = await engine.process_event(
            _fvg_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        # No longer IRRELEVANT — either a TradingSignal was emitted, or some
        # later filter rejected (but NOT IRRELEVANT_EVENT).
        if isinstance(result, NoTradeRecord):
            assert result.reason != NoTradeReason.IRRELEVANT_EVENT
        else:
            assert isinstance(result, TradingSignal)


# ═══════════════════════════════════════════════════════════════════════════════
# Group 3 — Setup builder (15 tests)
# ═══════════════════════════════════════════════════════════════════════════════


class TestSetupBuilder:
    async def test_ob_bull_midpoint_entry(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, TradingSignal)
        # entry = (110+100)/2 = 105
        assert result.entry == Decimal("105")

    async def test_ob_bull_sl_below_low_with_buffer(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("4")
        )
        assert isinstance(result, TradingSignal)
        # SL = ob_low - 0.25*ATR = 100 - 1 = 99
        assert result.stop_loss == Decimal("99")

    async def test_ob_bull_tp_at_fixed_rr(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("4")
        )
        assert isinstance(result, TradingSignal)
        # entry=105, SL=99, risk=6; TP = entry + 2.0*risk = 105 + 12 = 117
        assert result.take_profit == Decimal("117")
        assert result.rr == Decimal("2.0")

    async def test_ob_bear_midpoint_entry(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bear(memory)
        result = await engine.process_event(
            _ob_bear_event(), current_price=Decimal("95"), current_atr=Decimal("4")
        )
        assert isinstance(result, TradingSignal)
        # entry = (100+90)/2 = 95
        assert result.entry == Decimal("95")
        assert result.direction == "SHORT"

    async def test_ob_bear_sl_above_high_with_buffer(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bear(memory)
        result = await engine.process_event(
            _ob_bear_event(), current_price=Decimal("95"), current_atr=Decimal("4")
        )
        assert isinstance(result, TradingSignal)
        # SL = high + 0.25*ATR = 100 + 1 = 101
        assert result.stop_loss == Decimal("101")

    async def test_ob_bear_tp_below_entry(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bear(memory)
        result = await engine.process_event(
            _ob_bear_event(), current_price=Decimal("95"), current_atr=Decimal("4")
        )
        assert isinstance(result, TradingSignal)
        # entry=95, SL=101, risk=6; TP = entry - 2.0*risk = 95 - 12 = 83
        assert result.take_profit == Decimal("83")

    async def test_ifvg_bull_entry_at_low(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ifvg_bull(memory)
        result = await engine.process_event(
            _ifvg_bull_event(), current_price=Decimal("106"), current_atr=Decimal("2")
        )
        assert isinstance(result, TradingSignal)
        # IFVG_BULL entry = zone_low = 105
        assert result.entry == Decimal("105")
        assert result.direction == "LONG"

    async def test_ifvg_bear_entry_at_high(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ifvg_bear(memory)
        result = await engine.process_event(
            _ifvg_bear_event(), current_price=Decimal("94"), current_atr=Decimal("2")
        )
        assert isinstance(result, TradingSignal)
        assert result.entry == Decimal("95")
        assert result.direction == "SHORT"

    async def test_setup_quality_hints_populated(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, TradingSignal)
        hints = result.setup.setup_quality_hints
        assert "structure_high" in hints
        assert "structure_low" in hints
        assert "structure_height_atr" in hints
        assert "risk_atr_ratio" in hints

    async def test_ob_bull_edge_entry_when_midpoint_disabled(self) -> None:
        cfg = _cfg(use_ob_midpoint_entry=False)
        engine, memory, _ = await _make_engine(config=cfg)
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, TradingSignal)
        # entry = ob_high = 110
        assert result.entry == Decimal("110")

    async def test_structure_not_found(self) -> None:
        # No structure seeded — should report STRUCTURE_NOT_FOUND
        engine, _, _ = await _make_engine()
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, NoTradeRecord)
        assert result.reason == NoTradeReason.STRUCTURE_NOT_FOUND

    async def test_invalid_setup_zero_atr(self) -> None:
        # ATR=0 → SL buffer=0 → risk depends, but for OB_BULL with entry=midpoint:
        # entry=105, SL=100 - 0 = 100, risk=5 → still valid
        # Force invalid: provide a degenerate structure with high==low
        engine, memory, _ = await _make_engine()
        from smc_platform.services.signal_service.memory.dto import StructureView

        memory._cache._structures["DEG"] = StructureView(
            structure_id="DEG",
            structure_type="OB_BULL",
            symbol=_SYM,
            timeframe=_TF,
            price_high=Decimal("100"),
            price_low=Decimal("100"),  # degenerate
            created_at=_NOW,
            last_updated_at=_NOW,
            metadata={},
        )
        # With midpoint entry, entry=100, SL = 100 - 0 = 100 → risk=0 → INVALID
        result = await engine.process_event(
            BullishOBEvent(
                event_id="DEG_EV",
                event_type="OB_BULL",
                symbol=_SYM,
                timeframe=_TF,
                formed_at=_NOW,
                confirmed_at=_NOW,
                ob_id="DEG",
                high=Decimal("100"),
                low=Decimal("100"),
                impulse_atr_ratio=Decimal("1"),
                originated_bos_id="x",
            ),
            current_price=Decimal("100"),
            current_atr=Decimal("0"),
        )
        assert isinstance(result, NoTradeRecord)
        assert result.reason == NoTradeReason.INVALID_SETUP

    async def test_rr_field_matches_config(self) -> None:
        cfg = _cfg(tp_extension_rr=Decimal("3.0"))
        engine, memory, _ = await _make_engine(config=cfg)
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("4")
        )
        assert isinstance(result, TradingSignal)
        assert result.rr == Decimal("3.0")
        # entry=105, SL=99, risk=6 → TP = 105 + 18 = 123
        assert result.take_profit == Decimal("123")

    async def test_setup_timeframe_matches_structure(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, TradingSignal)
        assert result.setup.timeframe == _TF

    async def test_setup_formed_at_drives_idempotency_key(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, TradingSignal)
        # idempotency_key uses structure.created_at (=_at(0)), not event's formed_at
        ts_ns = int(_at(0).timestamp() * 1_000_000_000)
        assert result.idempotency_key == f"LONG:OB:1:{ts_ns}"

    async def test_fvg_bear_triggers_when_enabled(self) -> None:
        """Cover FVG_BEAR setup-builder branch when whitelisted."""
        cfg = _cfg(
            triggering_events=frozenset(
                {"OB_BULL", "OB_BEAR", "IFVG_BULL", "IFVG_BEAR", "FVG_BEAR"}
            )
        )
        engine, memory, _ = await _make_engine(config=cfg)
        from smc_platform.services.signal_service.memory.dto import StructureView

        memory._cache._structures["FVG:bear"] = StructureView(
            structure_id="FVG:bear",
            structure_type="FVG_BEAR",
            symbol=_SYM,
            timeframe=_TF,
            price_high=Decimal("95"),
            price_low=Decimal("93"),
            created_at=_NOW,
            last_updated_at=_NOW,
            metadata={"gap_size": "2", "gap_atr_ratio": "1"},
        )
        # Construct bearish FVG event with that fvg_id
        ev = BearishFVGEvent(
            event_id="FVG_BEAR:bear",
            event_type="FVG_BEAR",
            symbol=_SYM,
            timeframe=_TF,
            formed_at=_NOW,
            confirmed_at=_NOW,
            fvg_id="FVG:bear",
            high=Decimal("95"),
            low=Decimal("93"),
            gap_size=Decimal("2"),
            gap_atr_ratio=Decimal("1"),
        )
        result = await engine.process_event(
            ev, current_price=Decimal("94"), current_atr=Decimal("2")
        )
        assert isinstance(result, TradingSignal)
        assert result.direction == "SHORT"


# ═══════════════════════════════════════════════════════════════════════════════
# Group 4 — Features extraction (10 tests)
# ═══════════════════════════════════════════════════════════════════════════════


class TestFeatures:
    async def test_impulse_atr_ratio_from_metadata(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, TradingSignal)
        # Seeded OB has impulse_atr_ratio=2.4 in metadata
        assert result.features.impulse_atr_ratio == Decimal("2.4")

    async def test_structure_age_starts_zero(self) -> None:
        engine, memory, _ = await _make_engine(clock_at=_at(0))
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, TradingSignal)
        assert result.features.structure_age_bars == 0

    async def test_structure_age_advances_with_time(self) -> None:
        engine, memory, holder = await _make_engine(clock_at=_at(0))
        _seed_ob_bull(memory)
        # Advance 3 hours = 3 bars on 1h timeframe
        holder[0] = _at(180)
        result = await engine.process_event(
            _ob_bull_event(minute=1),
            current_price=Decimal("105"),
            current_atr=Decimal("5"),
        )
        assert isinstance(result, TradingSignal)
        assert result.features.structure_age_bars == 3

    async def test_distance_to_entry_zero_when_price_equals_entry(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, TradingSignal)
        assert result.features.distance_to_entry_atr == Decimal("0")

    async def test_distance_to_entry_scales_with_atr(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("115"), current_atr=Decimal("5")
        )
        assert isinstance(result, TradingSignal)
        # |115 - 105| / 5 = 2
        assert result.features.distance_to_entry_atr == Decimal("2")

    async def test_htf_alignment_bullish_setup_bullish_htf(self) -> None:
        engine, memory, _ = await _make_engine()
        # Set HTF (4h) trend to BULLISH
        await memory.apply(_bos_bull_event(tf="4h", minute=0))
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, TradingSignal)
        assert result.features.htf_trend_alignment is True

    async def test_htf_misalignment_bullish_setup_bearish_htf(self) -> None:
        engine, memory, _ = await _make_engine()
        await memory.apply(_bos_bear_event(tf="4h"))
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, TradingSignal)
        assert result.features.htf_trend_alignment is False

    async def test_sweep_recently_true_after_sweep_event(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        # Process a sweep first
        await engine.process_event(
            _sweep_bull_event(minute=0),
            current_price=Decimal("100"),
            current_atr=Decimal("5"),
        )
        # Then OB event same timeframe
        result = await engine.process_event(
            _ob_bull_event(minute=1),
            current_price=Decimal("105"),
            current_atr=Decimal("5"),
        )
        assert isinstance(result, TradingSignal)
        assert result.features.sweep_recently is True

    async def test_sweep_not_recent_after_lookback_window(self) -> None:
        cfg = _cfg(sweep_lookback_bars=2)  # 2 bars = 2h on 1h tf
        engine, memory, holder = await _make_engine(config=cfg)
        _seed_ob_bull(memory)
        await engine.process_event(
            _sweep_bull_event(minute=0),
            current_price=Decimal("100"),
            current_atr=Decimal("5"),
        )
        # Advance 3 hours — outside 2-bar window
        holder[0] = _at(180)
        result = await engine.process_event(
            _ob_bull_event(minute=181),
            current_price=Decimal("105"),
            current_atr=Decimal("5"),
        )
        assert isinstance(result, TradingSignal)
        assert result.features.sweep_recently is False

    async def test_fvg_present_in_zone_detected(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)  # OB zone [100, 110]
        # Seed an FVG inside the OB's TP zone
        from smc_platform.services.signal_service.memory.dto import StructureView

        memory._cache._structures["FVG:overlap"] = StructureView(
            structure_id="FVG:overlap",
            structure_type="FVG_BULL",
            symbol=_SYM,
            timeframe=_TF,
            price_high=Decimal("115"),
            price_low=Decimal("113"),
            created_at=_NOW,
            last_updated_at=_NOW,
            metadata={},
        )
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, TradingSignal)
        assert result.features.fvg_present_in_zone is True

    async def test_htf_unknown_timeframe_defaults_to_range(self) -> None:
        """No HTF mapping for the setup's timeframe → trend = RANGE → unaligned."""
        cfg = _cfg(htf_alignment_map={})  # empty map → get_htf_for returns None
        engine, memory, _ = await _make_engine(config=cfg)
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, TradingSignal)
        # RANGE != BULLISH → htf_trend_alignment is False
        assert result.features.htf_trend_alignment is False

    async def test_sweep_on_different_timeframe_not_counted(self) -> None:
        """Sweep on 15m must not contribute to confluence for 1h setup."""
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        # Record a sweep on 15m (different from setup's 1h)
        await engine.process_event(
            _sweep_bull_event(minute=0, tf="15m"),
            current_price=Decimal("100"),
            current_atr=Decimal("5"),
        )
        # Now 1h setup
        result = await engine.process_event(
            _ob_bull_event(minute=1),
            current_price=Decimal("105"),
            current_atr=Decimal("5"),
        )
        assert isinstance(result, TradingSignal)
        assert result.features.sweep_recently is False


# ═══════════════════════════════════════════════════════════════════════════════
# Group 5 — Hard filters (12 tests)
# ═══════════════════════════════════════════════════════════════════════════════


class TestHardFilters:
    async def test_rr_below_min_rejects(self) -> None:
        cfg = _cfg(min_rr=Decimal("3.0"), tp_extension_rr=Decimal("2.0"))
        engine, memory, _ = await _make_engine(config=cfg)
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, NoTradeRecord)
        assert result.reason == NoTradeReason.RR_BELOW_MIN

    async def test_rr_at_minimum_accepts(self) -> None:
        cfg = _cfg(min_rr=Decimal("2.0"), tp_extension_rr=Decimal("2.0"))
        engine, memory, _ = await _make_engine(config=cfg)
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, TradingSignal)

    async def test_session_closed_rejects(self) -> None:
        cfg = _cfg(session_utc_ranges=[(0, 1)])  # 1-hour window
        engine, memory, _ = await _make_engine(config=cfg)  # _NOW is 10:00 UTC
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, NoTradeRecord)
        assert result.reason == NoTradeReason.SESSION_CLOSED

    async def test_session_open_accepts(self) -> None:
        cfg = _cfg(session_utc_ranges=[(9, 11)])  # 10:00 UTC inside
        engine, memory, _ = await _make_engine(config=cfg)
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, TradingSignal)

    async def test_news_blackout_rejects(self) -> None:
        # Schedule a HIGH-impact news event 5 minutes from now
        news = [
            NewsEvent(
                event_id="N1",
                name="CPI",
                impact="HIGH",
                at_time=_NOW + timedelta(minutes=5),
                affected_symbols=frozenset({_SYM}),
            )
        ]
        engine, memory, _ = await _make_engine(news_events=news)
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, NoTradeRecord)
        assert result.reason == NoTradeReason.NEWS_BLACKOUT
        assert "blocking_event_id" in result.details

    async def test_news_low_impact_does_not_block(self) -> None:
        news = [
            NewsEvent(
                event_id="N2",
                name="Trivial",
                impact="LOW",
                at_time=_NOW,
                affected_symbols=frozenset({_SYM}),
            )
        ]
        engine, memory, _ = await _make_engine(news_events=news)
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, TradingSignal)

    async def test_htf_misaligned_with_require_true_rejects(self) -> None:
        cfg = _cfg(require_htf_alignment=True)
        engine, memory, _ = await _make_engine(config=cfg)
        # HTF bearish, setup bullish → misalignment
        await memory.apply(_bos_bear_event(tf="4h"))
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, NoTradeRecord)
        assert result.reason == NoTradeReason.HTF_TREND_MISALIGNED

    async def test_htf_misaligned_with_require_false_passes(self) -> None:
        cfg = _cfg(require_htf_alignment=False)
        engine, memory, _ = await _make_engine(config=cfg)
        await memory.apply(_bos_bear_event(tf="4h"))
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, TradingSignal)

    async def test_no_trade_carries_features_when_setup_built(self) -> None:
        cfg = _cfg(min_rr=Decimal("99"))  # always fails RR
        engine, memory, _ = await _make_engine(config=cfg)
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, NoTradeRecord)
        assert result.features is not None
        assert result.setup is not None

    async def test_no_trade_no_features_when_structure_missing(self) -> None:
        engine, _, _ = await _make_engine()
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, NoTradeRecord)
        assert result.features is None
        assert result.setup is None

    async def test_news_global_event_blocks_all_symbols(self) -> None:
        news = [
            NewsEvent(
                event_id="GLOBAL",
                name="FOMC",
                impact="HIGH",
                at_time=_NOW,
                affected_symbols=frozenset(),  # empty = global
            )
        ]
        engine, memory, _ = await _make_engine(news_events=news)
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, NoTradeRecord)
        assert result.reason == NoTradeReason.NEWS_BLACKOUT

    async def test_news_other_symbol_does_not_block(self) -> None:
        news = [
            NewsEvent(
                event_id="ETH_ONLY",
                name="ETH update",
                impact="HIGH",
                at_time=_NOW,
                affected_symbols=frozenset({"ETHUSDT"}),
            )
        ]
        engine, memory, _ = await _make_engine(news_events=news)
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, TradingSignal)

    async def test_news_provider_reports_next_event_when_outside_window(self) -> None:
        """News provider populates ``next_event_in_minutes`` for future events
        that don't qualify for blackout (covers the next-event accumulation
        branch in InMemoryNewsProvider)."""
        future_event = NewsEvent(
            event_id="FUT",
            name="FOMC",
            impact="HIGH",
            at_time=_NOW + timedelta(hours=5),  # well outside default 15-min window
            affected_symbols=frozenset({_SYM}),
        )
        provider = InMemoryNewsProvider([future_event])
        result = await provider.is_blackout(
            symbol=_SYM,
            at_time=_NOW,
            minutes_before=15,
            minutes_after=15,
            block_impact=frozenset({"HIGH"}),
        )
        assert result.is_blackout is False
        assert result.next_event_in_minutes is not None
        assert result.next_event_in_minutes > Decimal("0")


# ═══════════════════════════════════════════════════════════════════════════════
# Group 6 — Scoring (10 tests)
# ═══════════════════════════════════════════════════════════════════════════════


class TestScoring:
    async def test_rule_score_in_unit_interval(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, TradingSignal)
        assert Decimal("0") <= result.rule_score <= Decimal("1")

    async def test_final_score_in_unit_interval(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, TradingSignal)
        assert Decimal("0") <= result.final_score <= Decimal("1")

    async def test_final_equals_rule_when_alpha_zero(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, TradingSignal)
        assert result.final_score == result.rule_score
        assert result.ml_prob is None

    async def test_impulse_component_clips_at_one(self) -> None:
        from smc_platform.services.signal_service.signal_engine.dto import SignalFeatures
        from smc_platform.services.signal_service.signal_engine.scoring import (
            rule_based_score,
        )

        cfg = _cfg()
        feats = SignalFeatures(
            impulse_atr_ratio=Decimal("100"),  # huge — clip to 1
            structure_age_bars=0,
            distance_to_entry_atr=Decimal("0"),
            htf_trend_alignment=False,
            fvg_present_in_zone=False,
            sweep_recently=False,
        )
        score = rule_based_score(feats, Decimal("2.0"), cfg)
        # impulse=1.0 x 0.30 + freshness=1.0 x 0.20 + rr=(2-1.5)/2=0.25 x 0.20 + 0 + 0
        # = 0.30 + 0.20 + 0.05 = 0.55
        assert score == Decimal("0.55")

    async def test_age_component_zero_when_too_old(self) -> None:
        from smc_platform.services.signal_service.signal_engine.dto import SignalFeatures
        from smc_platform.services.signal_service.signal_engine.scoring import (
            rule_based_score,
        )

        cfg = _cfg()
        feats = SignalFeatures(
            impulse_atr_ratio=Decimal("0"),
            structure_age_bars=200,
            distance_to_entry_atr=Decimal("0"),
            htf_trend_alignment=False,
            fvg_present_in_zone=False,
            sweep_recently=False,
        )
        # freshness = clip(1 - 200/100, 0, 1) = 0
        score = rule_based_score(feats, Decimal("0"), cfg)
        assert score == Decimal("0")

    async def test_htf_alignment_contributes_weight(self) -> None:
        from smc_platform.services.signal_service.signal_engine.dto import SignalFeatures
        from smc_platform.services.signal_service.signal_engine.scoring import (
            rule_based_score,
        )

        cfg = _cfg()
        feats = SignalFeatures(
            impulse_atr_ratio=Decimal("0"),
            structure_age_bars=200,
            distance_to_entry_atr=Decimal("0"),
            htf_trend_alignment=True,
            fvg_present_in_zone=False,
            sweep_recently=False,
        )
        score = rule_based_score(feats, Decimal("0"), cfg)
        assert score == cfg.w_htf_align  # 0.20

    async def test_confluence_full(self) -> None:
        from smc_platform.services.signal_service.signal_engine.dto import SignalFeatures
        from smc_platform.services.signal_service.signal_engine.scoring import (
            rule_based_score,
        )

        cfg = _cfg()
        feats = SignalFeatures(
            impulse_atr_ratio=Decimal("0"),
            structure_age_bars=200,
            distance_to_entry_atr=Decimal("0"),
            htf_trend_alignment=False,
            fvg_present_in_zone=True,
            sweep_recently=True,
        )
        score = rule_based_score(feats, Decimal("0"), cfg)
        assert score == cfg.w_confluence  # 0.10

    async def test_score_below_threshold_rejects(self) -> None:
        cfg = _cfg(signal_threshold=Decimal("0.99"))  # impossibly high
        engine, memory, _ = await _make_engine(config=cfg)
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(impulse=Decimal("1.0")),
            current_price=Decimal("105"),
            current_atr=Decimal("5"),
        )
        assert isinstance(result, NoTradeRecord)
        assert result.reason == NoTradeReason.SCORE_BELOW_THRESHOLD
        assert "final_score" in result.details

    async def test_ml_slot_in_signal_is_none(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, TradingSignal)
        assert result.ml_prob is None

    async def test_ml_weight_changes_final_score(self) -> None:
        from smc_platform.services.signal_service.signal_engine.scoring import (
            final_score,
        )

        cfg = _cfg(weight_rule=Decimal("0.5"), weight_ml=Decimal("0.5"))
        # With ml_prob=0.8, rule=0.4 → final = 0.5*0.4 + 0.5*0.8 = 0.6
        result = final_score(Decimal("0.4"), Decimal("0.8"), cfg)
        assert result == Decimal("0.6")


# ═══════════════════════════════════════════════════════════════════════════════
# Group 7 — Threshold + dedup (10 tests)
# ═══════════════════════════════════════════════════════════════════════════════


class TestThresholdAndDedup:
    async def test_first_emission_succeeds(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, TradingSignal)

    async def test_second_emission_blocked_by_idempotency_key(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        # First event → signal
        r1 = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(r1, TradingSignal)
        # Second event same structure → caught by preflight (Iter 6.5 fast path)
        # or full dedup if preflight is disabled.
        r2 = await engine.process_event(
            _ob_bull_event(minute=2),  # different event_id, same structure
            current_price=Decimal("105"),
            current_atr=Decimal("5"),
        )
        assert isinstance(r2, NoTradeRecord)
        assert r2.reason in (
            NoTradeReason.DEDUP_DUPLICATE_PREFLIGHT,
            NoTradeReason.DEDUP_DUPLICATE,
        )

    async def test_idempotency_key_deterministic(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        r1 = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(r1, TradingSignal)
        # Compute expected key
        ts_ns = int(_at(0).timestamp() * 1_000_000_000)
        assert r1.idempotency_key == f"LONG:OB:1:{ts_ns}"

    async def test_idempotency_key_differs_per_direction(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        _seed_ob_bear(memory)
        r1 = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        r2 = await engine.process_event(
            _ob_bear_event(), current_price=Decimal("95"), current_atr=Decimal("4")
        )
        assert isinstance(r1, TradingSignal)
        assert isinstance(r2, TradingSignal)
        assert r1.idempotency_key != r2.idempotency_key
        assert r1.idempotency_key.startswith("LONG:")
        assert r2.idempotency_key.startswith("SHORT:")

    async def test_signal_id_format(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        r = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(r, TradingSignal)
        assert r.signal_id.startswith("SIG:LONG:OB:1:")

    async def test_dedup_window_blocks_after_idempotency_clears(self) -> None:
        # Different structures sharing same direction within window — still blocked
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        _seed_ob_bull(memory, ob_id="OB:1")  # same id — single structure

        r1 = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(r1, TradingSignal)
        # Second emission attempt — same structure → blocked.  With Iter 6.5
        # preflight enabled, this is now caught on the fast path.
        r2 = await engine.process_event(
            _ob_bull_event(minute=10),
            current_price=Decimal("105"),
            current_atr=Decimal("5"),
        )
        assert isinstance(r2, NoTradeRecord)
        assert r2.reason in (
            NoTradeReason.DEDUP_DUPLICATE_PREFLIGHT,
            NoTradeReason.DEDUP_DUPLICATE,
            NoTradeReason.DEDUP_WINDOW,
        )

    async def test_different_structures_both_emit(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory, ob_id="OB:A")
        _seed_ob_bull(memory, ob_id="OB:B")
        r1 = await engine.process_event(
            _ob_bull_event(ob_id="OB:A"),
            current_price=Decimal("105"),
            current_atr=Decimal("5"),
        )
        r2 = await engine.process_event(
            _ob_bull_event(ob_id="OB:B", minute=5),
            current_price=Decimal("105"),
            current_atr=Decimal("5"),
        )
        assert isinstance(r1, TradingSignal)
        assert isinstance(r2, TradingSignal)
        assert r1.signal_id != r2.signal_id

    async def test_signal_includes_structure_ids(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        r = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(r, TradingSignal)
        assert r.structure_ids == ["OB:1"]

    async def test_dedup_uses_structure_formed_at_not_event_formed_at(self) -> None:
        """Two events with different formed_at on same structure → blocked."""
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        # Event A at minute=0
        r1 = await engine.process_event(
            _ob_bull_event(minute=0),
            current_price=Decimal("105"),
            current_atr=Decimal("5"),
        )
        # Event B different minute (different event ts) but same structure
        r2 = await engine.process_event(
            _ob_bull_event(minute=20),
            current_price=Decimal("105"),
            current_atr=Decimal("5"),
        )
        assert isinstance(r1, TradingSignal)
        assert isinstance(r2, NoTradeRecord)

    async def test_processing_breakdown_populated(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        r = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(r, TradingSignal)
        bd = r.processing_breakdown
        # All key stages recorded
        for stage in (
            "relevance",
            "memory_lookup",
            "setup_build",
            "features",
            "filters",
            "scoring",
            "dedup",
        ):
            assert stage in bd
            assert bd[stage] >= Decimal("0")
        assert r.processing_time_ms > Decimal("0")


# ═══════════════════════════════════════════════════════════════════════════════
# Group 8 — Full pipeline (10 tests)
# ═══════════════════════════════════════════════════════════════════════════════


class TestFullPipeline:
    async def test_end_to_end_ob_bull_to_signal(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, TradingSignal)
        assert result.symbol == _SYM
        assert result.direction == "LONG"
        assert result.rr > Decimal("0")

    async def test_end_to_end_ob_bear_to_signal(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bear(memory)
        result = await engine.process_event(
            _ob_bear_event(), current_price=Decimal("95"), current_atr=Decimal("4")
        )
        assert isinstance(result, TradingSignal)
        assert result.direction == "SHORT"

    async def test_end_to_end_ifvg_to_signal(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ifvg_bull(memory)
        result = await engine.process_event(
            _ifvg_bull_event(),
            current_price=Decimal("106"),
            current_atr=Decimal("2"),
        )
        assert isinstance(result, TradingSignal)

    async def test_no_trade_when_session_closed(self) -> None:
        cfg = _cfg(session_utc_ranges=[(0, 1)])
        engine, memory, _ = await _make_engine(config=cfg)
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, NoTradeRecord)
        assert result.processing_breakdown["filters"] > Decimal("0")

    async def test_no_trade_when_news_blackout(self) -> None:
        news = [
            NewsEvent(
                event_id="N1",
                name="CPI",
                impact="HIGH",
                at_time=_NOW,
                affected_symbols=frozenset(),
            )
        ]
        engine, memory, _ = await _make_engine(news_events=news)
        _seed_ob_bull(memory)
        result = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(result, NoTradeRecord)
        assert result.reason == NoTradeReason.NEWS_BLACKOUT

    async def test_signal_created_at_uses_clock(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        r = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(r, TradingSignal)
        assert r.created_at == _NOW

    async def test_multiple_events_independent_processing(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory, ob_id="OB:A")
        _seed_ob_bull(memory, ob_id="OB:B")
        _seed_ob_bull(memory, ob_id="OB:C")
        results = [
            await engine.process_event(
                _ob_bull_event(ob_id=oid, minute=i),
                current_price=Decimal("105"),
                current_atr=Decimal("5"),
            )
            for i, oid in enumerate(["OB:A", "OB:B", "OB:C"])
        ]
        signals = [r for r in results if isinstance(r, TradingSignal)]
        assert len(signals) == 3

    async def test_signal_features_propagated(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        r = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert isinstance(r, TradingSignal)
        assert r.features.impulse_atr_ratio == Decimal("2.4")
        assert r.setup.entry == r.entry

    async def test_no_trade_record_includes_event_id(self) -> None:
        engine, _, _ = await _make_engine()
        ev = _bos_bull_event()
        r = await engine.process_event(ev, current_price=Decimal("100"), current_atr=Decimal("5"))
        assert isinstance(r, NoTradeRecord)
        assert r.event_id == ev.event_id

    async def test_concurrent_event_processing(self) -> None:
        engine, memory, _ = await _make_engine()
        for i in range(10):
            _seed_ob_bull(memory, ob_id=f"OB:{i}")
        tasks = [
            engine.process_event(
                _ob_bull_event(ob_id=f"OB:{i}", minute=i),
                current_price=Decimal("105"),
                current_atr=Decimal("5"),
            )
            for i in range(10)
        ]
        results = await asyncio.gather(*tasks)
        signals = [r for r in results if isinstance(r, TradingSignal)]
        # All distinct structures — all should emit
        assert len(signals) == 10
        assert len({s.signal_id for s in signals}) == 10


# ═══════════════════════════════════════════════════════════════════════════════
# Group 9 — Hypothesis property tests (5 properties)
# ═══════════════════════════════════════════════════════════════════════════════


_HEALTH = [HealthCheck.too_slow, HealthCheck.function_scoped_fixture]


@settings(max_examples=100, suppress_health_check=_HEALTH)
@given(
    st.builds(
        lambda atr_int, price_int: (
            Decimal(atr_int) / Decimal("10"),
            Decimal(price_int) / Decimal("10"),
        ),
        atr_int=st.integers(min_value=10, max_value=200),
        price_int=st.integers(min_value=900, max_value=1200),
    )
)
async def test_hypothesis_emit_always_calls_dedup(
    atr_and_price: tuple[Decimal, Decimal],
) -> None:
    """Property (a): every emitted signal must have a recorded dedup call.

    Verified by checking that ``memory._fired_signals`` contains the signal's
    idempotency_key whenever a TradingSignal is returned.
    """
    atr, price = atr_and_price
    engine, memory, _ = await _make_engine()
    _seed_ob_bull(memory)
    result = await engine.process_event(_ob_bull_event(), current_price=price, current_atr=atr)
    if isinstance(result, TradingSignal):
        # Dedup recorded
        fired = memory._cache._fired_signals
        assert any(r.idempotency_key == result.idempotency_key for r in fired)


@settings(max_examples=100, suppress_health_check=_HEALTH)
@given(
    st.builds(
        lambda ar, age: (Decimal(ar) / Decimal("10"), age),
        ar=st.integers(min_value=0, max_value=500),
        age=st.integers(min_value=0, max_value=300),
    )
)
async def test_hypothesis_rule_score_in_unit_interval(
    impulse_age: tuple[Decimal, int],
) -> None:
    """Property (b): rule_based_score ∈ [0, 1] for any valid features."""
    from smc_platform.services.signal_service.signal_engine.dto import SignalFeatures
    from smc_platform.services.signal_service.signal_engine.scoring import (
        rule_based_score,
    )

    impulse, age = impulse_age
    cfg = _cfg()
    feats = SignalFeatures(
        impulse_atr_ratio=impulse,
        structure_age_bars=age,
        distance_to_entry_atr=Decimal("0"),
        htf_trend_alignment=False,
        fvg_present_in_zone=False,
        sweep_recently=False,
    )
    score = rule_based_score(feats, Decimal("2.0"), cfg)
    assert Decimal("0") <= score <= Decimal("1"), f"out of bounds: {score}"


@settings(max_examples=100, suppress_health_check=_HEALTH)
@given(
    st.builds(
        lambda hi, lo, atr_x: (Decimal(hi), Decimal(lo), Decimal(atr_x) / Decimal("10")),
        hi=st.integers(min_value=110, max_value=200),
        lo=st.integers(min_value=50, max_value=100),
        atr_x=st.integers(min_value=10, max_value=100),
    )
)
async def test_hypothesis_rr_always_positive(hlatr: tuple[Decimal, Decimal, Decimal]) -> None:
    """Property (c): emitted signal always has rr > 0."""
    hi, lo, atr = hlatr
    engine, memory, _ = await _make_engine()
    from smc_platform.services.signal_service.memory.dto import StructureView

    memory._cache._structures["OB:1"] = StructureView(
        structure_id="OB:1",
        structure_type="OB_BULL",
        symbol=_SYM,
        timeframe=_TF,
        price_high=hi,
        price_low=lo,
        created_at=_at(0),
        last_updated_at=_at(1),
        metadata={"impulse_atr_ratio": "2.4", "originated_bos_id": "bos"},
    )
    result = await engine.process_event(
        _ob_bull_event(), current_price=(hi + lo) / Decimal("2"), current_atr=atr
    )
    if isinstance(result, TradingSignal):
        assert result.rr > Decimal("0")


@settings(max_examples=100, suppress_health_check=_HEALTH)
@given(
    st.builds(
        lambda atr_int: Decimal(atr_int) / Decimal("10"),
        atr_int=st.integers(min_value=10, max_value=500),
    )
)
async def test_hypothesis_idempotency_key_deterministic(atr: Decimal) -> None:
    """Property (d): same input → same idempotency_key (across fresh engines)."""
    # First engine
    e1, m1, _ = await _make_engine()
    _seed_ob_bull(m1)
    r1 = await e1.process_event(_ob_bull_event(), current_price=Decimal("105"), current_atr=atr)
    # Second engine (fresh)
    e2, m2, _ = await _make_engine()
    _seed_ob_bull(m2)
    r2 = await e2.process_event(_ob_bull_event(), current_price=Decimal("105"), current_atr=atr)
    if isinstance(r1, TradingSignal) and isinstance(r2, TradingSignal):
        assert r1.idempotency_key == r2.idempotency_key


@settings(max_examples=100, suppress_health_check=_HEALTH)
@given(
    st.builds(
        lambda n, price_int, atr_int: (
            n,
            Decimal(price_int) / Decimal("10"),
            Decimal(atr_int) / Decimal("10"),
        ),
        n=st.integers(min_value=2, max_value=20),
        price_int=st.integers(min_value=900, max_value=1200),
        atr_int=st.integers(min_value=10, max_value=100),
    )
)
async def test_hypothesis_two_layer_dedup_at_most_one_signal(
    n_price_atr: tuple[int, Decimal, Decimal],
) -> None:
    """Property (e): at most one TradingSignal per (direction, structure_id)
    regardless of repeated triggering events (idempotency_key + dedup_window).

    Search space combines retry count + market context to give Hypothesis
    100 distinct example space.
    """
    n, price, atr = n_price_atr
    engine, memory, _ = await _make_engine()
    _seed_ob_bull(memory)
    results = []
    for i in range(n):
        r = await engine.process_event(
            _ob_bull_event(minute=i),
            current_price=price,
            current_atr=atr,
        )
        results.append(r)
    signals = [r for r in results if isinstance(r, TradingSignal)]
    # Exactly one signal regardless of how many triggers we fired
    assert len(signals) == 1


# ═══════════════════════════════════════════════════════════════════════════════
# Group 10 — Iter 6.5: O(1) memory lookup
# ═══════════════════════════════════════════════════════════════════════════════


class TestO1MemoryLookup:
    async def test_get_structure_returns_view_by_id(self) -> None:
        _, memory, _ = await _make_engine()
        _seed_ob_bull(memory, ob_id="OB:abc")
        result = await memory.get_structure("OB:abc")
        assert result is not None
        assert result.structure_id == "OB:abc"

    async def test_get_structure_returns_none_when_missing(self) -> None:
        _, memory, _ = await _make_engine()
        result = await memory.get_structure("OB:does_not_exist")
        assert result is None

    async def test_get_structure_returns_none_after_eviction(self) -> None:
        _, memory, _ = await _make_engine()
        _seed_ob_bull(memory, ob_id="OB:ephemeral")
        # Simulate eviction (mitigation)
        memory._cache._structures.pop("OB:ephemeral", None)
        result = await memory.get_structure("OB:ephemeral")
        assert result is None


# ═══════════════════════════════════════════════════════════════════════════════
# Group 11 — Iter 6.5: HTF cache (TTL)
# ═══════════════════════════════════════════════════════════════════════════════


class TestHtfCache:
    async def test_first_call_is_cache_miss(self) -> None:
        engine, memory, _ = await _make_engine()
        await memory.apply(_bos_bull_event(tf="4h"))
        _seed_ob_bull(memory)
        await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        s = engine.stats
        assert s.htf_cache_misses == 1
        assert s.htf_cache_hits == 0

    async def test_second_call_within_ttl_is_cache_hit(self) -> None:
        engine, memory, _ = await _make_engine()
        await memory.apply(_bos_bull_event(tf="4h"))
        _seed_ob_bull(memory, ob_id="OB:A")
        _seed_ob_bull(memory, ob_id="OB:B")
        await engine.process_event(
            _ob_bull_event(ob_id="OB:A"),
            current_price=Decimal("105"),
            current_atr=Decimal("5"),
        )
        await engine.process_event(
            _ob_bull_event(ob_id="OB:B", minute=5),
            current_price=Decimal("105"),
            current_atr=Decimal("5"),
        )
        s = engine.stats
        assert s.htf_cache_hits >= 1
        assert s.htf_cache_misses == 1

    async def test_cache_miss_after_ttl_expired(self) -> None:
        engine, memory, holder = await _make_engine()
        await memory.apply(_bos_bull_event(tf="4h"))
        _seed_ob_bull(memory, ob_id="OB:A")
        _seed_ob_bull(memory, ob_id="OB:B")
        await engine.process_event(
            _ob_bull_event(ob_id="OB:A"),
            current_price=Decimal("105"),
            current_atr=Decimal("5"),
        )
        # 4h TTL → advance 5h to expire
        holder[0] = _NOW + timedelta(hours=5)
        await engine.process_event(
            _ob_bull_event(ob_id="OB:B", minute=1),
            current_price=Decimal("105"),
            current_atr=Decimal("5"),
        )
        s = engine.stats
        assert s.htf_cache_misses == 2  # both calls re-fetched

    async def test_unknown_timeframe_returns_range_not_cached(self) -> None:
        cfg = _cfg(htf_alignment_map={})
        engine, memory, _ = await _make_engine(config=cfg)
        _seed_ob_bull(memory)
        await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        # Unknown HTF → RANGE returned, no cache write
        s = engine.stats
        assert s.htf_cache_misses == 0
        assert s.htf_cache_hits == 0

    async def test_cache_ttl_override_honoured(self) -> None:
        cfg = _cfg(htf_cache_ttl_override_seconds=60)  # 1 min override
        engine, memory, holder = await _make_engine(config=cfg)
        await memory.apply(_bos_bull_event(tf="4h"))
        _seed_ob_bull(memory, ob_id="OB:A")
        _seed_ob_bull(memory, ob_id="OB:B")
        await engine.process_event(
            _ob_bull_event(ob_id="OB:A"),
            current_price=Decimal("105"),
            current_atr=Decimal("5"),
        )
        # Advance 2 minutes — past override
        holder[0] = _NOW + timedelta(minutes=2)
        await engine.process_event(
            _ob_bull_event(ob_id="OB:B", minute=1),
            current_price=Decimal("105"),
            current_atr=Decimal("5"),
        )
        s = engine.stats
        assert s.htf_cache_misses == 2  # override expired

    async def test_cache_disabled_no_cache_writes(self) -> None:
        cfg = _cfg(enable_htf_cache=False)
        engine, memory, _ = await _make_engine(config=cfg)
        await memory.apply(_bos_bull_event(tf="4h"))
        _seed_ob_bull(memory, ob_id="OB:A")
        _seed_ob_bull(memory, ob_id="OB:B")
        await engine.process_event(
            _ob_bull_event(ob_id="OB:A"),
            current_price=Decimal("105"),
            current_atr=Decimal("5"),
        )
        await engine.process_event(
            _ob_bull_event(ob_id="OB:B", minute=5),
            current_price=Decimal("105"),
            current_atr=Decimal("5"),
        )
        s = engine.stats
        # No cache hits OR misses — bypass entirely
        assert s.htf_cache_hits == 0
        assert s.htf_cache_misses == 0


# ═══════════════════════════════════════════════════════════════════════════════
# Group 12 — Iter 6.5: Preflight dedup ring
# ═══════════════════════════════════════════════════════════════════════════════


class TestPreflightDedup:
    async def test_preflight_blocks_second_emit_same_key(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        r1 = await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        r2 = await engine.process_event(
            _ob_bull_event(minute=2),
            current_price=Decimal("105"),
            current_atr=Decimal("5"),
        )
        assert isinstance(r1, TradingSignal)
        assert isinstance(r2, NoTradeRecord)
        assert r2.reason == NoTradeReason.DEDUP_DUPLICATE_PREFLIGHT

    async def test_preflight_reason_distinguishable(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        r2 = await engine.process_event(
            _ob_bull_event(minute=2),
            current_price=Decimal("105"),
            current_atr=Decimal("5"),
        )
        assert isinstance(r2, NoTradeRecord)
        assert r2.reason.value == "DEDUP_DUPLICATE_PREFLIGHT"

    async def test_preflight_no_features_in_record(self) -> None:
        """Audit-trail contract: preflight skips features/setup intentionally."""
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        r2 = await engine.process_event(
            _ob_bull_event(minute=2),
            current_price=Decimal("105"),
            current_atr=Decimal("5"),
        )
        assert isinstance(r2, NoTradeRecord)
        assert r2.features is None
        assert r2.setup is None
        # Minimal audit in details
        assert r2.details["preflight_hit"] is True
        assert "preflight_key" in r2.details
        assert "ring_size_at_hit" in r2.details

    async def test_preflight_disabled_falls_back_to_full_dedup(self) -> None:
        cfg = _cfg(enable_preflight_dedup=False)
        engine, memory, _ = await _make_engine(config=cfg)
        _seed_ob_bull(memory)
        await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        r2 = await engine.process_event(
            _ob_bull_event(minute=2),
            current_price=Decimal("105"),
            current_atr=Decimal("5"),
        )
        assert isinstance(r2, NoTradeRecord)
        # Falls through to slow path → DEDUP_DUPLICATE (memory side)
        assert r2.reason == NoTradeReason.DEDUP_DUPLICATE

    async def test_preflight_ring_bounded(self) -> None:
        """FIFO eviction at buffer_size."""
        cfg = _cfg(preflight_dedup_buffer_size=10)
        engine, memory, _ = await _make_engine(config=cfg)
        # Emit 15 distinct structures — ring should retain only last 10
        for i in range(15):
            _seed_ob_bull(memory, ob_id=f"OB:{i}")
            await engine.process_event(
                _ob_bull_event(ob_id=f"OB:{i}", minute=i),
                current_price=Decimal("105"),
                current_atr=Decimal("5"),
            )
        assert len(engine._emitted_keys) == 10

    async def test_preflight_different_keys_both_emit(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory, ob_id="OB:A")
        _seed_ob_bull(memory, ob_id="OB:B")
        r1 = await engine.process_event(
            _ob_bull_event(ob_id="OB:A"),
            current_price=Decimal("105"),
            current_atr=Decimal("5"),
        )
        r2 = await engine.process_event(
            _ob_bull_event(ob_id="OB:B", minute=5),
            current_price=Decimal("105"),
            current_atr=Decimal("5"),
        )
        assert isinstance(r1, TradingSignal)
        assert isinstance(r2, TradingSignal)

    async def test_preflight_records_after_emit(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        assert len(engine._emitted_keys) == 0
        await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert len(engine._emitted_keys) == 1

    async def test_preflight_stats_incremented(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        await engine.process_event(
            _ob_bull_event(minute=2),
            current_price=Decimal("105"),
            current_atr=Decimal("5"),
        )
        s = engine.stats
        assert s.preflight_dedup_hits == 1
        assert s.emitted_signals == 1


# ═══════════════════════════════════════════════════════════════════════════════
# Group 13 — Iter 6.5: SignalEngineStats observability
# ═══════════════════════════════════════════════════════════════════════════════


class TestStats:
    async def test_initial_stats_all_zero(self) -> None:
        engine, _, _ = await _make_engine()
        s = engine.stats
        assert s.total_events_processed == 0
        assert s.htf_cache_hits == 0
        assert s.htf_cache_misses == 0
        assert s.preflight_dedup_hits == 0
        assert s.full_dedup_hits == 0
        assert s.emitted_signals == 0

    async def test_total_events_processed_counted(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        for i in range(5):
            await engine.process_event(
                _ob_bull_event(minute=i),
                current_price=Decimal("105"),
                current_atr=Decimal("5"),
            )
        assert engine.stats.total_events_processed == 5

    async def test_htf_cache_hit_rate(self) -> None:
        from smc_platform.services.signal_service.signal_engine import SignalEngineStats

        s = SignalEngineStats(
            total_events_processed=0,
            htf_cache_hits=80,
            htf_cache_misses=20,
            preflight_dedup_hits=0,
            full_dedup_hits=0,
            emitted_signals=0,
        )
        assert s.htf_cache_hit_rate == Decimal("0.8")

    async def test_htf_cache_hit_rate_zero_when_no_lookups(self) -> None:
        engine, _, _ = await _make_engine()
        assert engine.stats.htf_cache_hit_rate == Decimal("0")

    async def test_preflight_efficiency(self) -> None:
        from smc_platform.services.signal_service.signal_engine import SignalEngineStats

        s = SignalEngineStats(
            total_events_processed=0,
            htf_cache_hits=0,
            htf_cache_misses=0,
            preflight_dedup_hits=95,
            full_dedup_hits=5,
            emitted_signals=0,
        )
        assert s.preflight_efficiency == Decimal("0.95")

    async def test_preflight_efficiency_zero_when_no_dedup(self) -> None:
        engine, _, _ = await _make_engine()
        assert engine.stats.preflight_efficiency == Decimal("0")

    async def test_reset_stats_zeroes_counters(self) -> None:
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        await engine.process_event(
            _ob_bull_event(), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        assert engine.stats.total_events_processed == 1
        await engine.reset_stats()
        assert engine.stats.total_events_processed == 0
        assert engine.stats.emitted_signals == 0


# ═══════════════════════════════════════════════════════════════════════════════
# Group 14 — Iter 6.5: Concurrent safety (the critical regression test)
# ═══════════════════════════════════════════════════════════════════════════════


class TestConcurrentSafety:
    async def test_1000_concurrent_calls_exactly_one_emit(self) -> None:
        """1000 concurrent process_event for the same event → exactly 1 signal,
        999 deduped (mix of PREFLIGHT / DUPLICATE depending on the race)."""
        engine, memory, _ = await _make_engine()
        _seed_ob_bull(memory)
        # Pre-build the event once (immutable)
        ev = _ob_bull_event()
        tasks = [
            engine.process_event(ev, current_price=Decimal("105"), current_atr=Decimal("5"))
            for _ in range(1000)
        ]
        results = await asyncio.gather(*tasks)
        emitted = [r for r in results if isinstance(r, TradingSignal)]
        no_trades = [r for r in results if isinstance(r, NoTradeRecord)]
        assert len(emitted) == 1
        assert len(no_trades) == 999
        # Every rejection must be a dedup reason
        for r in no_trades:
            assert r.reason in {
                NoTradeReason.DEDUP_DUPLICATE_PREFLIGHT,
                NoTradeReason.DEDUP_DUPLICATE,
            }


# ═══════════════════════════════════════════════════════════════════════════════
# Group 15 — Iter 6.5: Property tests
# ═══════════════════════════════════════════════════════════════════════════════


@settings(max_examples=100, suppress_health_check=_HEALTH)
@given(
    st.builds(
        lambda atr_int, price_int: (
            Decimal(atr_int) / Decimal("10"),
            Decimal(price_int) / Decimal("10"),
        ),
        atr_int=st.integers(min_value=10, max_value=300),
        price_int=st.integers(min_value=900, max_value=1200),
    )
)
async def test_hypothesis_preflight_key_equals_final_idempotency_key(
    atr_price: tuple[Decimal, Decimal],
) -> None:
    """Critical invariant: the preflight key computed before ``build_setup``
    must equal the final ``TradingSignal.idempotency_key`` for every emit.

    If violated → preflight would let legitimate-looking dedup events through.
    """
    atr, price = atr_price
    engine, memory, _ = await _make_engine()
    _seed_ob_bull(memory)
    # Compute candidate manually (mirror pipeline)
    structure = await memory.get_structure("OB:1")
    assert structure is not None
    formed_at_ns = int(structure.created_at.timestamp() * 1_000_000_000)
    expected_preflight_key = f"LONG:OB:1:{formed_at_ns}"

    result = await engine.process_event(_ob_bull_event(), current_price=price, current_atr=atr)
    if isinstance(result, TradingSignal):
        assert result.idempotency_key == expected_preflight_key


@settings(max_examples=100, suppress_health_check=_HEALTH)
@given(
    st.builds(
        lambda atr_int: Decimal(atr_int) / Decimal("10"),
        atr_int=st.integers(min_value=10, max_value=200),
    )
)
async def test_hypothesis_preflight_and_full_dedup_same_outcome(atr: Decimal) -> None:
    """Property: enabling vs disabling preflight must give the same emit/no-emit
    verdict for identical inputs (different reason codes are fine).
    """
    # Engine A: preflight ON (default)
    e_a, m_a, _ = await _make_engine()
    _seed_ob_bull(m_a)
    # Engine B: preflight OFF
    cfg_b = _cfg(enable_preflight_dedup=False)
    e_b, m_b, _ = await _make_engine(config=cfg_b)
    _seed_ob_bull(m_b)

    for i in range(3):
        ev = _ob_bull_event(minute=i)
        r_a = await e_a.process_event(ev, current_price=Decimal("105"), current_atr=atr)
        r_b = await e_b.process_event(ev, current_price=Decimal("105"), current_atr=atr)
        # Same outcome class
        assert isinstance(r_a, TradingSignal) == isinstance(r_b, TradingSignal)
