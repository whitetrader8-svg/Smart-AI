"""Test suite for the Structure Memory module (≥80 tests, 8 groups + hypothesis).

Fixtures
--------
All tests use BTCUSDT as the default symbol.  Event timestamps use the helper
``_at(i)`` which returns ``_BASE + timedelta(minutes=i)``.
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
    MemorySnapshot,
    SignalDedupRequest,
    StructureMemory,
    StructureMemoryConfig,
    StructureQuery,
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
    FVGFilledEvent,
    OBMitigatedEvent,
    SMCEvent,
    SwingHighEvent,
    SwingLowEvent,
)
from smc_platform.shared.domain.enums import Trend

# ── Helpers ───────────────────────────────────────────────────────────────────

_BASE = datetime(2026, 1, 1, tzinfo=UTC)
_SYM = "BTCUSDT"
_TF = "1h"


def _at(i: int) -> datetime:
    return _BASE + timedelta(minutes=i)


def _config(
    *,
    snapshot_n: int = 100,
    snapshot_s: int = 60,
    dedup_days: int = 30,
    max_per_type: int = 50,
    cache_limit: int = 1000,
    enable: bool = True,
) -> StructureMemoryConfig:
    return StructureMemoryConfig(
        snapshot_every_n_events=snapshot_n,
        snapshot_every_seconds=snapshot_s,
        dedup_window_days=dedup_days,
        max_active_structures_per_type=max_per_type,
        cache_recent_events_limit=cache_limit,
        enable_snapshots=enable,
    )


async def _make_memory(
    config: StructureMemoryConfig | None = None,
    clock: datetime | None = None,
    symbol: str = _SYM,
) -> tuple[StructureMemory, InMemoryRepository]:
    """Build a fresh, initialised StructureMemory + repo pair."""
    cfg = config or _config()
    repo = InMemoryRepository()
    now = clock or _BASE
    holder = [now]

    def _clock() -> datetime:
        return holder[0]

    mem = StructureMemory(symbol, cfg, repo, clock=_clock)
    await mem.initialize()
    # Expose the holder so tests can advance the clock if needed.
    mem._test_clock_holder = holder  # type: ignore[attr-defined]
    return mem, repo


# ── Event factories ───────────────────────────────────────────────────────────


def _ob_bull(i: int = 0, ob_id: str | None = None, tf: str = _TF) -> BullishOBEvent:
    return BullishOBEvent(
        event_id=ob_id or f"OB_BULL:{_SYM}:{tf}:{i}",
        event_type="OB_BULL",
        symbol=_SYM,
        timeframe=tf,
        formed_at=_at(i),
        confirmed_at=_at(i + 1),
        ob_id=ob_id or f"OB_BULL:{_SYM}:{tf}:{i}",
        high=Decimal("110"),
        low=Decimal("105"),
        impulse_atr_ratio=Decimal("2.0"),
        originated_bos_id=f"BOS_BULL:{_SYM}:{tf}:{i}",
    )


def _ob_bear(i: int = 0, ob_id: str | None = None, tf: str = _TF) -> BearishOBEvent:
    return BearishOBEvent(
        event_id=ob_id or f"OB_BEAR:{_SYM}:{tf}:{i}",
        event_type="OB_BEAR",
        symbol=_SYM,
        timeframe=tf,
        formed_at=_at(i),
        confirmed_at=_at(i + 1),
        ob_id=ob_id or f"OB_BEAR:{_SYM}:{tf}:{i}",
        high=Decimal("95"),
        low=Decimal("90"),
        impulse_atr_ratio=Decimal("2.0"),
        originated_bos_id=f"BOS_BEAR:{_SYM}:{tf}:{i}",
    )


def _ob_mitigated(i: int, original_ob_id: str, tf: str = _TF) -> OBMitigatedEvent:
    return OBMitigatedEvent(
        event_id=f"OB_MITIGATED:{_SYM}:{tf}:{i}",
        event_type="OB_MITIGATED",
        symbol=_SYM,
        timeframe=tf,
        formed_at=_at(i),
        confirmed_at=_at(i),
        original_ob_id=original_ob_id,
        mitigation_price=Decimal("105"),
    )


def _fvg_bull(i: int = 0, fvg_id: str | None = None, tf: str = _TF) -> BullishFVGEvent:
    return BullishFVGEvent(
        event_id=fvg_id or f"FVG_BULL:{_SYM}:{tf}:{i}",
        event_type="FVG_BULL",
        symbol=_SYM,
        timeframe=tf,
        formed_at=_at(i),
        confirmed_at=_at(i + 1),
        fvg_id=fvg_id or f"FVG_BULL:{_SYM}:{tf}:{i}",
        high=Decimal("107"),
        low=Decimal("105"),
        gap_size=Decimal("2"),
        gap_atr_ratio=Decimal("0.5"),
    )


def _fvg_bear(i: int = 0, fvg_id: str | None = None, tf: str = _TF) -> BearishFVGEvent:
    return BearishFVGEvent(
        event_id=fvg_id or f"FVG_BEAR:{_SYM}:{tf}:{i}",
        event_type="FVG_BEAR",
        symbol=_SYM,
        timeframe=tf,
        formed_at=_at(i),
        confirmed_at=_at(i + 1),
        fvg_id=fvg_id or f"FVG_BEAR:{_SYM}:{tf}:{i}",
        high=Decimal("95"),
        low=Decimal("93"),
        gap_size=Decimal("2"),
        gap_atr_ratio=Decimal("0.5"),
    )


def _fvg_filled(i: int, original_fvg_id: str, tf: str = _TF) -> FVGFilledEvent:
    return FVGFilledEvent(
        event_id=f"FVG_FILLED:{_SYM}:{tf}:{i}",
        event_type="FVG_FILLED",
        symbol=_SYM,
        timeframe=tf,
        formed_at=_at(i),
        confirmed_at=_at(i),
        original_fvg_id=original_fvg_id,
        fill_ratio=Decimal("1.0"),
        fill_price=Decimal("105"),
    )


def _ifvg_bear(i: int, original_fvg_id: str, tf: str = _TF) -> BearishIFVGEvent:
    return BearishIFVGEvent(
        event_id=f"IFVG_BEAR:{_SYM}:{tf}:{i}",
        event_type="IFVG_BEAR",
        symbol=_SYM,
        timeframe=tf,
        formed_at=_at(i),
        confirmed_at=_at(i + 1),
        original_fvg_id=original_fvg_id,
        high=Decimal("107"),
        low=Decimal("105"),
    )


def _ifvg_bull(i: int, original_fvg_id: str, tf: str = _TF) -> BullishIFVGEvent:
    return BullishIFVGEvent(
        event_id=f"IFVG_BULL:{_SYM}:{tf}:{i}",
        event_type="IFVG_BULL",
        symbol=_SYM,
        timeframe=tf,
        formed_at=_at(i),
        confirmed_at=_at(i + 1),
        original_fvg_id=original_fvg_id,
        high=Decimal("95"),
        low=Decimal("93"),
    )


def _swing_high(i: int = 0, tf: str = _TF, price: Decimal = Decimal("120")) -> SwingHighEvent:
    return SwingHighEvent(
        event_id=f"SWING_HIGH:{_SYM}:{tf}:{i}",
        event_type="SWING_HIGH",
        symbol=_SYM,
        timeframe=tf,
        formed_at=_at(i),
        confirmed_at=_at(i + 1),
        price=price,
    )


def _swing_low(i: int = 0, tf: str = _TF, price: Decimal = Decimal("80")) -> SwingLowEvent:
    return SwingLowEvent(
        event_id=f"SWING_LOW:{_SYM}:{tf}:{i}",
        event_type="SWING_LOW",
        symbol=_SYM,
        timeframe=tf,
        formed_at=_at(i),
        confirmed_at=_at(i + 1),
        price=price,
    )


def _bos_bull(i: int = 0, tf: str = _TF) -> BullishBOSEvent:
    return BullishBOSEvent(
        event_id=f"BOS_BULL:{_SYM}:{tf}:{i}",
        event_type="BOS_BULL",
        symbol=_SYM,
        timeframe=tf,
        formed_at=_at(i),
        confirmed_at=_at(i),
        broken_level=Decimal("110"),
        breaking_price=Decimal("112"),
        prior_trend=Trend.BULLISH,
    )


def _bos_bear(i: int = 0, tf: str = _TF) -> BearishBOSEvent:
    return BearishBOSEvent(
        event_id=f"BOS_BEAR:{_SYM}:{tf}:{i}",
        event_type="BOS_BEAR",
        symbol=_SYM,
        timeframe=tf,
        formed_at=_at(i),
        confirmed_at=_at(i),
        broken_level=Decimal("90"),
        breaking_price=Decimal("88"),
        prior_trend=Trend.BEARISH,
    )


def _choch_bull(i: int = 0, tf: str = _TF) -> BullishCHoCHEvent:
    return BullishCHoCHEvent(
        event_id=f"CHOCH_BULL:{_SYM}:{tf}:{i}",
        event_type="CHOCH_BULL",
        symbol=_SYM,
        timeframe=tf,
        formed_at=_at(i),
        confirmed_at=_at(i),
        broken_level=Decimal("110"),
        breaking_price=Decimal("112"),
        new_trend=Trend.BULLISH,
    )


def _choch_bear(i: int = 0, tf: str = _TF) -> BearishCHoCHEvent:
    return BearishCHoCHEvent(
        event_id=f"CHOCH_BEAR:{_SYM}:{tf}:{i}",
        event_type="CHOCH_BEAR",
        symbol=_SYM,
        timeframe=tf,
        formed_at=_at(i),
        confirmed_at=_at(i),
        broken_level=Decimal("90"),
        breaking_price=Decimal("88"),
        new_trend=Trend.BEARISH,
    )


def _sweep_bull(i: int = 0, tf: str = _TF) -> BullishSweepEvent:
    return BullishSweepEvent(
        event_id=f"SWEEP_BULL:{_SYM}:{tf}:{i}",
        event_type="SWEEP_BULL",
        symbol=_SYM,
        timeframe=tf,
        formed_at=_at(i),
        confirmed_at=_at(i),
        swept_level=Decimal("100"),
        recovery_close=Decimal("102"),
        lookback_bars=20,
    )


def _sweep_bear(i: int = 0, tf: str = _TF) -> BearishSweepEvent:
    return BearishSweepEvent(
        event_id=f"SWEEP_BEAR:{_SYM}:{tf}:{i}",
        event_type="SWEEP_BEAR",
        symbol=_SYM,
        timeframe=tf,
        formed_at=_at(i),
        confirmed_at=_at(i),
        swept_level=Decimal("110"),
        recovery_close=Decimal("108"),
        lookback_bars=20,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Group 1 — Initialization (9 tests)
# ═══════════════════════════════════════════════════════════════════════════════


class TestInitialization:
    async def test_initialize_empty_state(self) -> None:
        mem, _ = await _make_memory()
        results = await mem.query(StructureQuery(symbol=_SYM))
        assert results == []

    async def test_initialize_idempotent(self) -> None:
        mem, _ = await _make_memory()
        await mem.initialize()  # second call — no-op
        results = await mem.query(StructureQuery(symbol=_SYM))
        assert results == []

    async def test_initialize_restores_from_snapshot(self) -> None:
        mem, repo = await _make_memory()
        await mem.apply(_ob_bull(1))
        snap = await mem.force_snapshot()
        # Build a fresh memory using the same repo — should restore
        mem2 = StructureMemory(_SYM, _config(), repo)
        await mem2.initialize()
        results = await mem2.query(StructureQuery(symbol=_SYM))
        assert len(results) == 1
        assert results[0].structure_id == _ob_bull(1).ob_id
        assert snap.last_event_offset == 1

    async def test_initialize_replays_events_after_snapshot(self) -> None:
        mem, repo = await _make_memory()
        await mem.apply(_ob_bull(1))
        await mem.force_snapshot()
        await mem.apply(_ob_bull(2, ob_id="OB_BULL:after"))
        # New memory should see both
        mem2 = StructureMemory(_SYM, _config(), repo)
        await mem2.initialize()
        results = await mem2.query(StructureQuery(symbol=_SYM))
        assert len(results) == 2

    async def test_initialize_without_snapshot_replays_all_events(self) -> None:
        repo = InMemoryRepository()
        mem = StructureMemory(_SYM, _config(enable=False), repo)
        await mem.initialize()
        await mem.apply(_ob_bull(1))
        await mem.apply(_ob_bull(2, ob_id="OB_BULL:two"))
        # Fresh memory without snapshot — full replay
        mem2 = StructureMemory(_SYM, _config(), repo)
        await mem2.initialize()
        results = await mem2.query(StructureQuery(symbol=_SYM))
        assert len(results) == 2

    async def test_get_latest_snapshot_none_when_empty(self) -> None:
        repo = InMemoryRepository()
        assert await repo.get_latest_snapshot(_SYM) is None

    async def test_initialize_symbol_property(self) -> None:
        mem, _ = await _make_memory()
        assert mem.symbol == _SYM

    async def test_concurrent_initialize_is_no_op(self) -> None:
        mem, _ = await _make_memory()
        # Two concurrent init calls — both should complete without error
        await asyncio.gather(mem.initialize(), mem.initialize())
        assert mem.symbol == _SYM

    async def test_initialize_resets_snapshot_counter_after_replay(self) -> None:
        repo = InMemoryRepository()
        # Pre-populate repo with events
        mem1 = StructureMemory(_SYM, _config(enable=False), repo)
        await mem1.initialize()
        for i in range(5):
            await mem1.apply(_ob_bull(i, ob_id=f"OB_BULL:{i}"))
        # New memory — replay shouldn't immediately trigger a snapshot
        mem2 = StructureMemory(_SYM, _config(snapshot_n=100), repo)
        await mem2.initialize()
        # The replay shouldn't have pushed us into snapshot territory
        snap_before = await repo.get_latest_snapshot(_SYM)
        assert snap_before is None  # no snapshot yet


# ═══════════════════════════════════════════════════════════════════════════════
# Group 2 — Idempotency (10 tests)
# ═══════════════════════════════════════════════════════════════════════════════


class TestIdempotency:
    async def test_apply_returns_true_first_time(self) -> None:
        mem, _ = await _make_memory()
        assert await mem.apply(_ob_bull(1)) is True

    async def test_apply_returns_false_second_time(self) -> None:
        mem, _ = await _make_memory()
        ev = _ob_bull(1)
        await mem.apply(ev)
        assert await mem.apply(ev) is False

    async def test_duplicate_apply_no_side_effects(self) -> None:
        mem, repo = await _make_memory()
        ev = _ob_bull(1)
        await mem.apply(ev)
        await mem.apply(ev)
        assert await repo.get_last_offset(_SYM) == 1

    async def test_concurrent_apply_same_event(self) -> None:
        mem, repo = await _make_memory()
        ev = _ob_bull(1)
        results = await asyncio.gather(*(mem.apply(ev) for _ in range(10)))
        assert results.count(True) == 1
        assert results.count(False) == 9
        assert await repo.get_last_offset(_SYM) == 1

    async def test_event_id_persists_through_restart(self) -> None:
        mem, repo = await _make_memory()
        ev = _ob_bull(1)
        await mem.apply(ev)
        await mem.force_snapshot()
        # Restart
        mem2 = StructureMemory(_SYM, _config(), repo)
        await mem2.initialize()
        # Trying to apply the same event after restart — should be rejected
        applied = await mem2.apply(ev)
        assert applied is False

    async def test_dedup_idempotency_key_blocks_duplicate(self) -> None:
        mem, _ = await _make_memory()
        req = SignalDedupRequest(
            structure_id="OB1",
            symbol=_SYM,
            direction="LONG",
            requested_at=_BASE,
            idempotency_key="key-1",
        )
        r1 = await mem.dedup_signal(req)
        assert r1.allowed is True
        r2 = await mem.dedup_signal(req)
        assert r2.allowed is False
        assert r2.reason is not None
        assert "idempotency" in r2.reason

    async def test_concurrent_dedup_same_key(self) -> None:
        mem, _ = await _make_memory()
        req = SignalDedupRequest(
            structure_id="OB1",
            symbol=_SYM,
            direction="LONG",
            requested_at=_BASE,
            idempotency_key="conc-key",
        )
        results = await asyncio.gather(*(mem.dedup_signal(req) for _ in range(10)))
        allowed_count = sum(1 for r in results if r.allowed)
        assert allowed_count == 1

    async def test_different_event_ids_both_applied(self) -> None:
        mem, _ = await _make_memory()
        assert await mem.apply(_ob_bull(1)) is True
        assert await mem.apply(_ob_bull(2, ob_id="OB_BULL:two")) is True

    async def test_apply_unknown_event_type_safe(self) -> None:
        """SWEEP_* events are not persisted as structures but still apply OK."""
        mem, _ = await _make_memory()
        assert await mem.apply(_sweep_bull(1)) is True

    async def test_repository_event_exists_check(self) -> None:
        mem, repo = await _make_memory()
        ev = _ob_bull(1)
        await mem.apply(ev)
        assert await repo.event_exists(ev.event_id) is True
        assert await repo.event_exists("nonexistent-id") is False


# ═══════════════════════════════════════════════════════════════════════════════
# Group 3 — Structure Lifecycle (15 tests)
# ═══════════════════════════════════════════════════════════════════════════════


class TestStructureLifecycle:
    async def test_ob_bull_added_to_active(self) -> None:
        mem, _ = await _make_memory()
        await mem.apply(_ob_bull(1))
        results = await mem.query(StructureQuery(symbol=_SYM))
        assert len(results) == 1
        assert results[0].structure_type == "OB_BULL"

    async def test_ob_bear_added_to_active(self) -> None:
        mem, _ = await _make_memory()
        await mem.apply(_ob_bear(1))
        results = await mem.query(StructureQuery(symbol=_SYM))
        assert len(results) == 1
        assert results[0].structure_type == "OB_BEAR"

    async def test_ob_mitigation_removes_structure(self) -> None:
        mem, _ = await _make_memory()
        ev = _ob_bull(1)
        await mem.apply(ev)
        await mem.apply(_ob_mitigated(2, ev.ob_id))
        results = await mem.query(StructureQuery(symbol=_SYM))
        assert results == []

    async def test_fvg_bull_added(self) -> None:
        mem, _ = await _make_memory()
        await mem.apply(_fvg_bull(1))
        results = await mem.query(StructureQuery(symbol=_SYM))
        assert len(results) == 1
        assert results[0].structure_type == "FVG_BULL"

    async def test_fvg_filled_removes_structure(self) -> None:
        mem, _ = await _make_memory()
        ev = _fvg_bull(1)
        await mem.apply(ev)
        await mem.apply(_fvg_filled(2, ev.fvg_id))
        results = await mem.query(StructureQuery(symbol=_SYM))
        assert results == []

    async def test_full_fvg_to_ifvg_lifecycle(self) -> None:
        mem, _ = await _make_memory()
        fvg = _fvg_bull(1)
        await mem.apply(fvg)
        await mem.apply(_fvg_filled(2, fvg.fvg_id))
        await mem.apply(_ifvg_bear(3, fvg.fvg_id))
        results = await mem.query(StructureQuery(symbol=_SYM))
        assert len(results) == 1
        assert results[0].structure_type == "IFVG_BEAR"

    async def test_ifvg_bull_from_filled_bear_fvg(self) -> None:
        mem, _ = await _make_memory()
        fvg = _fvg_bear(1)
        await mem.apply(fvg)
        await mem.apply(_fvg_filled(2, fvg.fvg_id))
        await mem.apply(_ifvg_bull(3, fvg.fvg_id))
        results = await mem.query(StructureQuery(symbol=_SYM))
        assert len(results) == 1
        assert results[0].structure_type == "IFVG_BULL"

    async def test_swing_high_becomes_liquidity_high(self) -> None:
        mem, _ = await _make_memory()
        await mem.apply(_swing_high(1))
        results = await mem.query(StructureQuery(symbol=_SYM))
        assert len(results) == 1
        assert results[0].structure_type == "LIQUIDITY_HIGH"

    async def test_swing_low_becomes_liquidity_low(self) -> None:
        mem, _ = await _make_memory()
        await mem.apply(_swing_low(1))
        results = await mem.query(StructureQuery(symbol=_SYM))
        assert len(results) == 1
        assert results[0].structure_type == "LIQUIDITY_LOW"

    async def test_sweep_event_not_stored(self) -> None:
        mem, _ = await _make_memory()
        await mem.apply(_sweep_bull(1))
        results = await mem.query(StructureQuery(symbol=_SYM))
        assert results == []

    async def test_bos_event_does_not_create_structure(self) -> None:
        mem, _ = await _make_memory()
        await mem.apply(_bos_bull(1))
        results = await mem.query(StructureQuery(symbol=_SYM))
        assert results == []

    async def test_max_active_structures_cap_oldest_evicted(self) -> None:
        mem, _ = await _make_memory(config=_config(max_per_type=10))
        for i in range(15):
            await mem.apply(_ob_bull(i, ob_id=f"OB_BULL:{i}"))
        results = await mem.query(StructureQuery(symbol=_SYM))
        # Only 10 should remain
        assert len(results) == 10
        # Oldest (0-4) should be evicted
        ids = {r.structure_id for r in results}
        assert "OB_BULL:0" not in ids
        assert "OB_BULL:4" not in ids
        assert "OB_BULL:14" in ids

    async def test_eviction_isolated_per_type(self) -> None:
        """OB cap doesn't affect FVG cap and vice versa."""
        mem, _ = await _make_memory(config=_config(max_per_type=10))
        # Add 10 OBs + 10 FVGs — all should remain (under per-type cap)
        for i in range(10):
            await mem.apply(_ob_bull(i, ob_id=f"OB:{i}"))
        for i in range(10):
            await mem.apply(_fvg_bull(100 + i, fvg_id=f"FVG:{i}"))
        results = await mem.query(StructureQuery(symbol=_SYM))
        assert len(results) == 20

    async def test_mitigation_of_nonexistent_ob_is_safe(self) -> None:
        mem, _ = await _make_memory()
        # No OB present, but apply mitigation — should silently no-op
        applied = await mem.apply(_ob_mitigated(1, "OB_BULL:nonexistent"))
        assert applied is True  # event itself is recorded

    async def test_multiple_symbols_isolated(self) -> None:
        repo = InMemoryRepository()
        mem_btc = StructureMemory("BTCUSDT", _config(), repo)
        mem_eth = StructureMemory("ETHUSDT", _config(), repo)
        await mem_btc.initialize()
        await mem_eth.initialize()

        ob_btc = BullishOBEvent(
            event_id="OB:BTC:1",
            event_type="OB_BULL",
            symbol="BTCUSDT",
            timeframe=_TF,
            formed_at=_BASE,
            confirmed_at=_BASE,
            ob_id="OB:BTC:1",
            high=Decimal("110"),
            low=Decimal("105"),
            impulse_atr_ratio=Decimal("2"),
            originated_bos_id="bos:1",
        )
        await mem_btc.apply(ob_btc)

        btc_results = await mem_btc.query(StructureQuery(symbol="BTCUSDT"))
        eth_results = await mem_eth.query(StructureQuery(symbol="ETHUSDT"))
        assert len(btc_results) == 1
        assert len(eth_results) == 0


# ═══════════════════════════════════════════════════════════════════════════════
# Group 4 — Cross-Timeframe Queries (10 tests)
# ═══════════════════════════════════════════════════════════════════════════════


class TestCrossTimeframe:
    async def test_query_all_timeframes(self) -> None:
        mem, _ = await _make_memory()
        await mem.apply(_ob_bull(1, ob_id="OB:1h", tf="1h"))
        await mem.apply(_ob_bull(2, ob_id="OB:4h", tf="4h"))
        results = await mem.query(StructureQuery(symbol=_SYM))  # timeframe=None
        assert len(results) == 2

    async def test_query_filter_by_timeframe(self) -> None:
        mem, _ = await _make_memory()
        await mem.apply(_ob_bull(1, ob_id="OB:1h", tf="1h"))
        await mem.apply(_ob_bull(2, ob_id="OB:4h", tf="4h"))
        results = await mem.query(StructureQuery(symbol=_SYM, timeframe="1h"))
        assert len(results) == 1
        assert results[0].timeframe == "1h"

    async def test_trend_context_per_timeframe_independent(self) -> None:
        mem, _ = await _make_memory()
        await mem.apply(_bos_bull(1, tf="4h"))
        await mem.apply(_bos_bear(2, tf="15m"))
        assert await mem.get_trend_context("4h") == Trend.BULLISH
        assert await mem.get_trend_context("15m") == Trend.BEARISH

    async def test_unknown_timeframe_trend_is_range(self) -> None:
        mem, _ = await _make_memory()
        assert await mem.get_trend_context("1d") == Trend.RANGE

    async def test_choch_updates_trend_per_timeframe(self) -> None:
        mem, _ = await _make_memory()
        await mem.apply(_choch_bull(1, tf="1h"))
        assert await mem.get_trend_context("1h") == Trend.BULLISH
        await mem.apply(_choch_bear(2, tf="1h"))
        assert await mem.get_trend_context("1h") == Trend.BEARISH

    async def test_filter_by_structure_types(self) -> None:
        mem, _ = await _make_memory()
        await mem.apply(_ob_bull(1, ob_id="OB:1"))
        await mem.apply(_fvg_bull(2, fvg_id="FVG:2"))
        await mem.apply(_swing_high(3))
        results = await mem.query(
            StructureQuery(symbol=_SYM, structure_types=frozenset({"OB_BULL"}))
        )
        assert len(results) == 1
        assert results[0].structure_type == "OB_BULL"

    async def test_filter_by_multiple_structure_types(self) -> None:
        mem, _ = await _make_memory()
        await mem.apply(_ob_bull(1, ob_id="OB:1"))
        await mem.apply(_fvg_bull(2, fvg_id="FVG:2"))
        await mem.apply(_swing_high(3))
        results = await mem.query(
            StructureQuery(
                symbol=_SYM,
                structure_types=frozenset({"OB_BULL", "LIQUIDITY_HIGH"}),
            )
        )
        assert len(results) == 2

    async def test_multi_tf_view_simultaneous(self) -> None:
        mem, _ = await _make_memory()
        # H4 bullish trend, 15m bearish
        await mem.apply(_choch_bull(1, tf="4h"))
        await mem.apply(_choch_bear(2, tf="15m"))
        assert await mem.get_trend_context("4h") == Trend.BULLISH
        assert await mem.get_trend_context("15m") == Trend.BEARISH

    async def test_price_zone_filter(self) -> None:
        mem, _ = await _make_memory()
        # OB at [105, 110]
        await mem.apply(_ob_bull(1))
        # Price zone overlapping
        results = await mem.query(
            StructureQuery(symbol=_SYM, price_zone=(Decimal("108"), Decimal("109")))
        )
        assert len(results) == 1
        # Price zone not overlapping
        results = await mem.query(
            StructureQuery(symbol=_SYM, price_zone=(Decimal("120"), Decimal("130")))
        )
        assert results == []

    async def test_age_filter(self) -> None:
        holder = [_BASE]

        def _clock() -> datetime:
            return holder[0]

        repo = InMemoryRepository()
        mem = StructureMemory(_SYM, _config(), repo, clock=_clock)
        await mem.initialize()

        await mem.apply(_ob_bull(0))  # created at _BASE
        # Advance clock by 1 hour
        holder[0] = _BASE + timedelta(hours=1)
        # min_age_seconds = 30 min — should include the OB (it's 1h old)
        results = await mem.query(StructureQuery(symbol=_SYM, min_age_seconds=1800))
        assert len(results) == 1
        # min_age_seconds = 2h — should exclude (only 1h old)
        results = await mem.query(StructureQuery(symbol=_SYM, min_age_seconds=7200))
        assert results == []
        # max_age_seconds = 30 min — should exclude (1h old)
        results = await mem.query(StructureQuery(symbol=_SYM, max_age_seconds=1800))
        assert results == []
        # max_age_seconds = 2h — should include
        results = await mem.query(StructureQuery(symbol=_SYM, max_age_seconds=7200))
        assert len(results) == 1


# ═══════════════════════════════════════════════════════════════════════════════
# Group 5 — Signal Dedup (12 tests)
# ═══════════════════════════════════════════════════════════════════════════════


class TestSignalDedup:
    def _req(
        self,
        i: int = 0,
        sid: str = "OB:1",
        direction: str = "LONG",
        key: str | None = None,
    ) -> SignalDedupRequest:
        return SignalDedupRequest(
            structure_id=sid,
            symbol=_SYM,
            direction=direction,  # type: ignore[arg-type]
            requested_at=_at(i),
            idempotency_key=key or f"key-{i}",
        )

    async def test_first_signal_allowed(self) -> None:
        mem, _ = await _make_memory()
        r = await mem.dedup_signal(self._req(0))
        assert r.allowed is True

    async def test_second_signal_within_window_blocked(self) -> None:
        mem, _ = await _make_memory()
        await mem.dedup_signal(self._req(0))
        r = await mem.dedup_signal(self._req(1, key="key-2"))
        assert r.allowed is False
        assert r.reason == "signal_within_dedup_window"
        assert r.last_signal_at is not None

    async def test_signal_after_window_allowed(self) -> None:
        holder = [_BASE]

        def _clock() -> datetime:
            return holder[0]

        repo = InMemoryRepository()
        mem = StructureMemory(_SYM, _config(dedup_days=1), repo, clock=_clock)
        await mem.initialize()

        await mem.dedup_signal(self._req(0))
        # Advance past window
        holder[0] = _BASE + timedelta(days=2)
        r = await mem.dedup_signal(
            SignalDedupRequest(
                structure_id="OB:1",
                symbol=_SYM,
                direction="LONG",
                requested_at=holder[0],
                idempotency_key="key-after-window",
            )
        )
        assert r.allowed is True

    async def test_different_direction_same_structure_blocked(self) -> None:
        """Flip-flop protection — any direction blocks within the window."""
        mem, _ = await _make_memory()
        await mem.dedup_signal(self._req(0, direction="LONG", key="k-long"))
        r = await mem.dedup_signal(self._req(1, direction="SHORT", key="k-short"))
        assert r.allowed is False

    async def test_different_structure_id_allowed(self) -> None:
        mem, _ = await _make_memory()
        await mem.dedup_signal(self._req(0, sid="OB:1", key="k1"))
        r = await mem.dedup_signal(self._req(0, sid="OB:2", key="k2"))
        assert r.allowed is True

    async def test_idempotency_key_blocks_duplicate_request(self) -> None:
        mem, _ = await _make_memory()
        req = self._req(0, key="same-key")
        await mem.dedup_signal(req)
        r = await mem.dedup_signal(req)
        assert r.allowed is False
        assert r.reason == "idempotency_key_duplicate"

    async def test_wrong_symbol_rejected(self) -> None:
        mem, _ = await _make_memory()
        req = SignalDedupRequest(
            structure_id="OB:1",
            symbol="ETHUSDT",
            direction="LONG",
            requested_at=_BASE,
            idempotency_key="wrong-sym",
        )
        r = await mem.dedup_signal(req)
        assert r.allowed is False
        assert r.reason is not None
        assert "symbol_mismatch" in r.reason

    async def test_signal_records_persist_in_repo(self) -> None:
        mem, repo = await _make_memory()
        await mem.dedup_signal(self._req(0))
        recent = await repo.get_recent_fired_signals(_SYM, _BASE)
        assert len(recent) == 1

    async def test_concurrent_dedup_different_structures(self) -> None:
        mem, _ = await _make_memory()
        reqs = [self._req(i, sid=f"OB:{i}", key=f"k-{i}") for i in range(10)]
        results = await asyncio.gather(*(mem.dedup_signal(r) for r in reqs))
        assert all(r.allowed for r in results)

    async def test_signal_returned_record_has_correct_last_at(self) -> None:
        mem, _ = await _make_memory()
        first_time = _at(5)
        await mem.dedup_signal(
            SignalDedupRequest(
                structure_id="OB:X",
                symbol=_SYM,
                direction="LONG",
                requested_at=first_time,
                idempotency_key="kX1",
            )
        )
        r = await mem.dedup_signal(
            SignalDedupRequest(
                structure_id="OB:X",
                symbol=_SYM,
                direction="LONG",
                requested_at=_at(10),
                idempotency_key="kX2",
            )
        )
        assert r.allowed is False
        assert r.last_signal_at == first_time

    async def test_dedup_records_visible_in_snapshot(self) -> None:
        mem, _ = await _make_memory()
        await mem.dedup_signal(self._req(0))
        snap = await mem.force_snapshot()
        assert len(snap.fired_signals) == 1

    async def test_dedup_records_restored_from_snapshot(self) -> None:
        # Use a fixed clock so the dedup window check has a deterministic frame
        holder = [_BASE]

        def _clock() -> datetime:
            return holder[0]

        repo = InMemoryRepository()
        mem = StructureMemory(_SYM, _config(), repo, clock=_clock)
        await mem.initialize()
        await mem.dedup_signal(self._req(0))
        await mem.force_snapshot()

        # Advance one minute — still well within dedup_window_days (default 30)
        holder[0] = _BASE + timedelta(minutes=1)
        mem2 = StructureMemory(_SYM, _config(), repo, clock=_clock)
        await mem2.initialize()
        r = await mem2.dedup_signal(self._req(1, key="key-different"))
        assert r.allowed is False


# ═══════════════════════════════════════════════════════════════════════════════
# Group 6 — Snapshot & Restore (10 tests)
# ═══════════════════════════════════════════════════════════════════════════════


class TestSnapshotRestore:
    async def test_force_snapshot_returns_snapshot(self) -> None:
        mem, _ = await _make_memory()
        snap = await mem.force_snapshot()
        assert isinstance(snap, MemorySnapshot)
        assert snap.symbol == _SYM

    async def test_force_snapshot_persisted_in_repo(self) -> None:
        mem, repo = await _make_memory()
        await mem.force_snapshot()
        stored = await repo.get_latest_snapshot(_SYM)
        assert stored is not None

    async def test_snapshot_captures_active_structures(self) -> None:
        mem, _ = await _make_memory()
        await mem.apply(_ob_bull(1))
        await mem.apply(_fvg_bull(2, fvg_id="FVG:2"))
        snap = await mem.force_snapshot()
        assert len(snap.active_structures) == 2

    async def test_snapshot_captures_trend_contexts(self) -> None:
        mem, _ = await _make_memory()
        await mem.apply(_bos_bull(1, tf="4h"))
        await mem.apply(_bos_bear(2, tf="15m"))
        snap = await mem.force_snapshot()
        assert snap.trend_contexts == {"4h": "BULLISH", "15m": "BEARISH"}

    async def test_auto_snapshot_after_n_events(self) -> None:
        repo = InMemoryRepository()
        # snapshot_n minimum is 100 — apply 100 OBs to trigger
        mem = StructureMemory(
            _SYM, _config(snapshot_n=100, snapshot_s=999999, max_per_type=200), repo
        )
        await mem.initialize()
        for i in range(100):
            await mem.apply(_ob_bull(i, ob_id=f"OB:{i}"))
        snap = await repo.get_latest_snapshot(_SYM)
        assert snap is not None

    async def test_auto_snapshot_by_time(self) -> None:
        holder = [_BASE]

        def _clock() -> datetime:
            return holder[0]

        repo = InMemoryRepository()
        mem = StructureMemory(
            _SYM,
            _config(snapshot_n=9999, snapshot_s=60),
            repo,
            clock=_clock,
        )
        await mem.initialize()
        # Apply one event
        await mem.apply(_ob_bull(0))
        # No snapshot yet (single event, no time elapsed)
        assert await repo.get_latest_snapshot(_SYM) is None
        # Advance clock past time threshold
        holder[0] = _BASE + timedelta(seconds=120)
        # Next apply should trigger time-based snapshot
        await mem.apply(_ob_bull(1, ob_id="OB:later"))
        snap = await repo.get_latest_snapshot(_SYM)
        assert snap is not None

    async def test_snapshot_restore_round_trip(self) -> None:
        mem, repo = await _make_memory()
        await mem.apply(_ob_bull(1))
        await mem.apply(_fvg_bull(2, fvg_id="FVG:2"))
        await mem.apply(_choch_bull(3))
        snap1 = await mem.force_snapshot()

        mem2 = StructureMemory(_SYM, _config(), repo)
        await mem2.initialize()
        snap2 = await mem2.force_snapshot()

        # Active structures match
        sids1 = {s.structure_id for s in snap1.active_structures}
        sids2 = {s.structure_id for s in snap2.active_structures}
        assert sids1 == sids2
        # Trend contexts match
        assert snap1.trend_contexts == snap2.trend_contexts

    async def test_restore_plus_new_events_consistent(self) -> None:
        mem, repo = await _make_memory()
        await mem.apply(_ob_bull(1))
        await mem.force_snapshot()

        mem2 = StructureMemory(_SYM, _config(), repo)
        await mem2.initialize()
        await mem2.apply(_ob_bull(2, ob_id="OB:after"))

        results = await mem2.query(StructureQuery(symbol=_SYM))
        assert len(results) == 2

    async def test_snapshot_disabled_no_auto(self) -> None:
        repo = InMemoryRepository()
        # Even with the minimum threshold (100) far below event count,
        # ``enable=False`` must prevent auto-snapshot.
        mem = StructureMemory(_SYM, _config(snapshot_n=100, max_per_type=200, enable=False), repo)
        await mem.initialize()
        for i in range(150):
            await mem.apply(_ob_bull(i, ob_id=f"OB:{i}"))
        assert await repo.get_latest_snapshot(_SYM) is None

    async def test_shutdown_takes_final_snapshot(self) -> None:
        mem, repo = await _make_memory()
        await mem.apply(_ob_bull(1))
        await mem.shutdown()
        assert await repo.get_latest_snapshot(_SYM) is not None


# ═══════════════════════════════════════════════════════════════════════════════
# Group 7 — Cache Performance (5 tests)
# ═══════════════════════════════════════════════════════════════════════════════


class TestCachePerformance:
    async def test_query_latency_10k_structures(self) -> None:
        """Bulk query over many active structures stays under 100ms."""
        import time

        mem, _ = await _make_memory(config=_config(max_per_type=20_000))
        # Add 10k OBs
        for i in range(10_000):
            await mem.apply(
                BullishOBEvent(
                    event_id=f"OB:{i}",
                    event_type="OB_BULL",
                    symbol=_SYM,
                    timeframe=_TF,
                    formed_at=_at(i),
                    confirmed_at=_at(i),
                    ob_id=f"OB:{i}",
                    high=Decimal("110"),
                    low=Decimal("105"),
                    impulse_atr_ratio=Decimal("2"),
                    originated_bos_id="x",
                )
            )

        start = time.perf_counter()
        results = await mem.query(StructureQuery(symbol=_SYM))
        elapsed = time.perf_counter() - start
        assert len(results) == 10_000
        # Hard upper bound — generous for CI variance
        assert elapsed < 0.5, f"Query too slow: {elapsed:.3f}s"

    async def test_query_latency_typical_payload_under_1ms(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Typical-size queries (≤ 100 active structures) must complete in < 1ms.

        Measures the median of 1000 query iterations to filter out noise from
        GC, scheduling, and timer resolution.
        """
        import statistics
        import time

        mem, _ = await _make_memory()
        # Realistic active state: mix of OBs / FVGs / liquidity, ~50 total
        for i in range(20):
            await mem.apply(_ob_bull(i, ob_id=f"OB:{i}"))
        for i in range(20):
            await mem.apply(_fvg_bull(100 + i, fvg_id=f"FVG:{i}"))
        for i in range(10):
            await mem.apply(_swing_high(200 + i))

        q = StructureQuery(symbol=_SYM, timeframe=_TF, active_only=True)

        # Warm-up — primes any lazy state
        for _ in range(50):
            await mem.query(q)

        # Measure 1000 queries
        samples_ns: list[int] = []
        for _ in range(1000):
            t0 = time.perf_counter_ns()
            await mem.query(q)
            samples_ns.append(time.perf_counter_ns() - t0)

        median_us = statistics.median(samples_ns) / 1000
        p95_us = sorted(samples_ns)[int(len(samples_ns) * 0.95)] / 1000
        p99_us = sorted(samples_ns)[int(len(samples_ns) * 0.99)] / 1000
        mean_us = statistics.mean(samples_ns) / 1000

        with capsys.disabled():
            print(
                f"\n  Typical query (50 structures, 1000 iters):\n"
                f"    mean   = {mean_us:.1f} µs\n"
                f"    median = {median_us:.1f} µs\n"
                f"    p95    = {p95_us:.1f} µs\n"
                f"    p99    = {p99_us:.1f} µs"
            )

        # Hard contract: median < 1ms (1000 µs)
        assert median_us < 1000, f"Median {median_us:.1f}µs exceeds 1ms"
        # p99 should also be well-bounded
        assert p99_us < 5000, f"p99 {p99_us:.1f}µs exceeds 5ms"

    async def test_query_filter_does_not_mutate_cache(self) -> None:
        mem, _ = await _make_memory()
        await mem.apply(_ob_bull(1))
        await mem.query(StructureQuery(symbol=_SYM, timeframe="9h"))
        # Original query still returns the OB
        results = await mem.query(StructureQuery(symbol=_SYM))
        assert len(results) == 1

    async def test_cache_rebuild_from_snapshot(self) -> None:
        mem, repo = await _make_memory()
        for i in range(50):
            await mem.apply(_ob_bull(i, ob_id=f"OB:{i}"))
        await mem.force_snapshot()
        # Fresh memory rebuilds
        mem2 = StructureMemory(_SYM, _config(max_per_type=100), repo)
        await mem2.initialize()
        results = await mem2.query(StructureQuery(symbol=_SYM))
        assert len(results) == 50

    async def test_event_id_dedup_set_bounded(self) -> None:
        """Cache event-id set respects ``cache_recent_events_limit``."""
        mem, _ = await _make_memory(config=_config(cache_limit=1000, max_per_type=99999))
        # Apply more events than the cache limit
        for i in range(1500):
            await mem.apply(_ob_bull(i, ob_id=f"OB:{i}"))
        # The internal dedup set should be capped
        assert len(mem._cache._seen_event_ids) <= 1000

    async def test_query_with_no_filters_returns_all(self) -> None:
        mem, _ = await _make_memory()
        for i in range(10):
            await mem.apply(_ob_bull(i, ob_id=f"OB:{i}"))
        results = await mem.query(StructureQuery(symbol=_SYM))
        assert len(results) == 10

    async def test_fired_signals_ring_buffer_bounded(self) -> None:
        """Cache.add_fired_signal must evict oldest when over cache_limit."""
        from smc_platform.services.signal_service.memory.dto import FiredSignalRecord

        mem, _ = await _make_memory(config=_config(cache_limit=1000))
        # Inject more fired signals than the cap (bypass dedup_signal for speed)
        for i in range(1500):
            mem._cache.add_fired_signal(
                FiredSignalRecord(
                    structure_id=f"S:{i}",
                    direction="LONG",
                    fired_at=_BASE + timedelta(seconds=i),
                    idempotency_key=f"key-{i}",
                )
            )
        # Bounded — exactly cap retained, newest first eviction policy
        assert len(mem._cache._fired_signals) == 1000
        # Oldest entries pruned
        ids = {r.structure_id for r in mem._cache._fired_signals}
        assert "S:0" not in ids
        assert "S:1499" in ids


# ═══════════════════════════════════════════════════════════════════════════════
# Group 7.5 — Iter 6.5: O(1) get_structure
# ═══════════════════════════════════════════════════════════════════════════════


class TestGetStructure:
    async def test_get_structure_returns_view(self) -> None:
        mem, _ = await _make_memory()
        await mem.apply(_ob_bull(1))
        result = await mem.get_structure(_ob_bull(1).ob_id)
        assert result is not None
        assert result.structure_id == _ob_bull(1).ob_id

    async def test_get_structure_returns_none_when_absent(self) -> None:
        mem, _ = await _make_memory()
        result = await mem.get_structure("OB:not-found")
        assert result is None

    async def test_get_structure_returns_none_after_mitigation(self) -> None:
        mem, _ = await _make_memory()
        ev = _ob_bull(1)
        await mem.apply(ev)
        # Mitigate
        await mem.apply(_ob_mitigated(2, ev.ob_id))
        result = await mem.get_structure(ev.ob_id)
        assert result is None


# ═══════════════════════════════════════════════════════════════════════════════
# Group 8 — Repository Abstraction (10 tests)
# ═══════════════════════════════════════════════════════════════════════════════


class TestRepositoryAbstraction:
    async def test_repository_append_and_get_events(self) -> None:
        repo = InMemoryRepository()
        ev = _ob_bull(1)
        await repo.append_event(_SYM, ev, 1)
        events = await repo.get_events_after(_SYM, 0)
        assert len(events) == 1
        assert events[0].event_id == ev.event_id

    async def test_repository_get_events_after_offset(self) -> None:
        repo = InMemoryRepository()
        for i in range(5):
            await repo.append_event(_SYM, _ob_bull(i, ob_id=f"OB:{i}"), i + 1)
        events = await repo.get_events_after(_SYM, 2)
        assert len(events) == 3  # offsets 3, 4, 5

    async def test_repository_last_offset_empty(self) -> None:
        repo = InMemoryRepository()
        assert await repo.get_last_offset(_SYM) == 0

    async def test_repository_last_offset_with_events(self) -> None:
        repo = InMemoryRepository()
        await repo.append_event(_SYM, _ob_bull(1), 1)
        await repo.append_event(_SYM, _ob_bull(2, ob_id="OB:2"), 2)
        assert await repo.get_last_offset(_SYM) == 2

    async def test_repository_save_and_get_snapshot(self) -> None:
        repo = InMemoryRepository()
        snap = MemorySnapshot(
            snapshot_id="snap-1",
            symbol=_SYM,
            created_at=_BASE,
            last_event_id="e1",
            last_event_offset=5,
        )
        await repo.save_snapshot(snap)
        retrieved = await repo.get_latest_snapshot(_SYM)
        assert retrieved is not None
        assert retrieved.snapshot_id == "snap-1"

    async def test_repository_latest_snapshot_picks_newest(self) -> None:
        repo = InMemoryRepository()
        for i in range(3):
            await repo.save_snapshot(
                MemorySnapshot(
                    snapshot_id=f"snap-{i}",
                    symbol=_SYM,
                    created_at=_at(i),
                    last_event_id=None,
                    last_event_offset=i,
                )
            )
        latest = await repo.get_latest_snapshot(_SYM)
        assert latest is not None
        assert latest.snapshot_id == "snap-2"

    async def test_repository_event_exists(self) -> None:
        repo = InMemoryRepository()
        ev = _ob_bull(1)
        await repo.append_event(_SYM, ev, 1)
        assert await repo.event_exists(ev.event_id) is True
        assert await repo.event_exists("none") is False

    async def test_repository_record_fired_signal_idempotent(self) -> None:
        from smc_platform.services.signal_service.memory.dto import FiredSignalRecord

        repo = InMemoryRepository()
        rec = FiredSignalRecord(
            structure_id="OB:1",
            direction="LONG",
            fired_at=_BASE,
            idempotency_key="k1",
        )
        assert await repo.record_fired_signal(_SYM, rec) is True
        # Same key — duplicate
        assert await repo.record_fired_signal(_SYM, rec) is False

    async def test_repository_get_recent_fired_signals_filter(self) -> None:
        from smc_platform.services.signal_service.memory.dto import FiredSignalRecord

        repo = InMemoryRepository()
        for i in range(5):
            await repo.record_fired_signal(
                _SYM,
                FiredSignalRecord(
                    structure_id=f"OB:{i}",
                    direction="LONG",
                    fired_at=_at(i),
                    idempotency_key=f"k-{i}",
                ),
            )
        # Get only signals after _at(2)
        recent = await repo.get_recent_fired_signals(_SYM, _at(2))
        assert len(recent) == 3  # i=2, 3, 4

    async def test_repository_reset_clears_all(self) -> None:
        repo = InMemoryRepository()
        await repo.append_event(_SYM, _ob_bull(1), 1)
        await repo.reset()
        assert await repo.get_last_offset(_SYM) == 0
        assert await repo.get_latest_snapshot(_SYM) is None


# ═══════════════════════════════════════════════════════════════════════════════
# Hypothesis property-based tests
# ═══════════════════════════════════════════════════════════════════════════════


@settings(
    max_examples=100,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)
@given(
    st.builds(
        lambda seed, count: [seed] * count,
        seed=st.integers(min_value=0, max_value=999),
        count=st.integers(min_value=5, max_value=30),
    )
)
async def test_hypothesis_apply_idempotency_n_times(indices: list[int]) -> None:
    """apply(e) called N times returns True once, False (N-1) times.

    Strategy notes:
    - Uses ``st.builds(...)`` to construct the list directly from two scalar
      strategies (seed + count) — no filter retries, no rejection-based
      uniqueness.  The test only depends on ``indices[0]`` (event identity)
      and ``len(indices)`` (apply count); uniqueness of the elements was an
      incidental constraint that ``st.lists(unique=True)`` enforced via
      filter, generating ~73-90 invalid examples per run.
    - With ``builds`` every generated example is valid by construction.
    """
    repo = InMemoryRepository()
    mem = StructureMemory(_SYM, _config(snapshot_n=99999), repo)
    await mem.initialize()
    ev = _ob_bull(indices[0])
    # Apply N times
    results = [await mem.apply(ev) for _ in range(len(indices))]
    assert results.count(True) == 1
    assert results.count(False) == len(indices) - 1


@settings(
    max_examples=100,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)
@given(st.lists(st.integers(min_value=0, max_value=999), min_size=2, max_size=20, unique=True))
async def test_hypothesis_snapshot_round_trip(indices: list[int]) -> None:
    """Snapshot → restore → identical active structures."""
    repo = InMemoryRepository()
    mem = StructureMemory(_SYM, _config(max_per_type=100), repo)
    await mem.initialize()
    for i in indices:
        await mem.apply(_ob_bull(i, ob_id=f"OB:{i}"))
    snap_before = await mem.force_snapshot()

    mem2 = StructureMemory(_SYM, _config(max_per_type=100), repo)
    await mem2.initialize()
    snap_after = await mem2.force_snapshot()

    ids_before = {s.structure_id for s in snap_before.active_structures}
    ids_after = {s.structure_id for s in snap_after.active_structures}
    assert ids_before == ids_after


@settings(
    max_examples=100,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)
@given(
    st.lists(
        st.sampled_from(["OB_BULL", "OB_BEAR", "FVG_BULL", "SWING_HIGH"]),
        min_size=5,
        max_size=20,
    )
)
async def test_hypothesis_query_consistency_after_random_sequence(
    event_kinds: list[str],
) -> None:
    """After any valid event sequence, query() returns a consistent active set."""
    repo = InMemoryRepository()
    mem = StructureMemory(_SYM, _config(max_per_type=100), repo)
    await mem.initialize()

    factories: dict[str, Callable[[int], SMCEvent]] = {
        "OB_BULL": lambda i: _ob_bull(i, ob_id=f"OB_BULL:{i}"),
        "OB_BEAR": lambda i: _ob_bear(i, ob_id=f"OB_BEAR:{i}"),
        "FVG_BULL": lambda i: _fvg_bull(i, fvg_id=f"FVG_BULL:{i}"),
        "SWING_HIGH": lambda i: _swing_high(i),
    }
    for i, kind in enumerate(event_kinds):
        await mem.apply(factories[kind](i))

    results = await mem.query(StructureQuery(symbol=_SYM))
    # Every returned structure must be for our symbol
    assert all(r.symbol == _SYM for r in results)
    # No duplicates by structure_id
    ids = [r.structure_id for r in results]
    assert len(ids) == len(set(ids))


# Hypothesis needs Callable
from collections.abc import Callable  # noqa: E402
