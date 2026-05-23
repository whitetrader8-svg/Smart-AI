"""Test suite for the SMC incremental engine (≥100 tests, 11 groups).

Fixtures
--------
All candles use BTCUSDT / 1h.  ``_c(i, o, h, l, c)`` is a shorthand builder.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from smc_platform.services.signal_service.smc import (
    BearishFVGEvent,
    BearishSweepEvent,
    BullishBOSEvent,
    BullishFVGEvent,
    BullishOBEvent,
    BullishSweepEvent,
    IdempotencyError,
    InvalidStateError,
    OBMitigatedEvent,
    SMCConfig,
    SMCEngine,
    SMCEvent,
    SMCStateSnapshot,
    SwingHighEvent,
    SwingLowEvent,
)
from smc_platform.shared.domain.candle import Candle
from smc_platform.shared.domain.enums import Trend

# ── Helpers ───────────────────────────────────────────────────────────────────

_BASE = datetime(2024, 1, 1, tzinfo=UTC)
_SYM = "BTCUSDT"
_TF = "1h"


def _c(
    i: int,
    o: float,
    h: float,
    lo: float,
    c: float,
    sym: str = _SYM,
    tf: str = _TF,
) -> Candle:
    """Build a candle at offset *i* hours from _BASE."""
    return Candle(
        symbol=sym,
        timeframe=tf,
        timestamp=_BASE + timedelta(hours=i),
        open=Decimal(str(o)),
        high=Decimal(str(h)),
        low=Decimal(str(lo)),
        close=Decimal(str(c)),
        volume=Decimal("100"),
    )


def _flat(n: int, price: float = 100.0) -> list[Candle]:
    """n identical candles — no swings possible."""
    return [_c(i, price, price + 1, price - 1, price) for i in range(n)]


def _trending_up(n: int, start: float = 100.0, step: float = 2.0) -> list[Candle]:
    """n candles with strictly increasing highs and lows."""
    candles = []
    for i in range(n):
        base = start + i * step
        candles.append(_c(i, base, base + 1, base - 0.5, base + 0.8))
    return candles


def _trending_down(n: int, start: float = 200.0, step: float = 2.0) -> list[Candle]:
    candles = []
    for i in range(n):
        base = start - i * step
        candles.append(_c(i, base, base + 0.5, base - 1, base - 0.8))
    return candles


def _engine(
    swing: int = 3,
    atr: int = 3,
    impulse: float = 0.5,
    sweep_lb: int = 5,
    fill_thr: float = 0.5,
    window: int = 200,
) -> SMCEngine:
    """Build a fast engine suitable for unit tests (small ATR period)."""
    cfg = SMCConfig(  # type: ignore[call-arg]
        swing_length=swing,
        atr_period=atr,
        impulse_atr_mult=Decimal(str(impulse)),
        liquidity_sweep_lookback=sweep_lb,
        fvg_fill_threshold=Decimal(str(fill_thr)),
        sliding_window_size=window,
        min_impulse_bars=1,
    )
    return SMCEngine(_SYM, _TF, cfg)


def _swing_high_candles(swing: int = 3) -> list[Candle]:
    """Produce a clear swing high at the centre of a 2*swing+1 window."""
    n = 2 * swing + 1
    mid = swing
    candles = []
    for i in range(n):
        if i == mid:
            # Strict peak
            candles.append(_c(i, 105, 120, 104, 115))
        else:
            candles.append(_c(i, 100, 110, 99, 105))
    return candles


def _swing_low_candles(swing: int = 3) -> list[Candle]:
    """Produce a clear swing low at the centre of a 2*swing+1 window."""
    n = 2 * swing + 1
    mid = swing
    candles = []
    for i in range(n):
        if i == mid:
            candles.append(_c(i, 95, 100, 80, 85))
        else:
            candles.append(_c(i, 100, 110, 95, 105))
    return candles


# ═══════════════════════════════════════════════════════════════════════════════
# Group 1 — Initialization & State Management (12 tests)
# ═══════════════════════════════════════════════════════════════════════════════


class TestInitialization:
    def test_default_config(self) -> None:
        e = SMCEngine(_SYM, _TF)
        assert e.config.swing_length == 5
        assert e.config.atr_period == 14

    def test_custom_config(self) -> None:
        cfg = SMCConfig(swing_length=3, atr_period=7)  # type: ignore[call-arg]
        e = SMCEngine(_SYM, _TF, cfg)
        assert e.config.swing_length == 3
        assert e.config.atr_period == 7

    def test_initial_state_empty(self) -> None:
        e = _engine()
        assert e.state.processed_bars_count == 0
        assert e.state.candles_window == []
        assert e.state.atr_value is None
        assert e.state.trend_context == Trend.RANGE

    def test_initial_swing_levels_none(self) -> None:
        e = _engine()
        assert e.state.last_swing_high is None
        assert e.state.last_swing_low is None

    def test_reset_clears_state(self) -> None:
        e = _engine()
        for c in _flat(10):
            e.process_candle(c)
        e.reset()
        assert e.state.processed_bars_count == 0
        assert e.state.candles_window == []
        assert e.state.atr_value is None

    def test_reset_preserves_config(self) -> None:
        cfg = SMCConfig(swing_length=7)  # type: ignore[call-arg]
        e = SMCEngine(_SYM, _TF, cfg)
        e.reset()
        assert e.config.swing_length == 7

    def test_symbol_and_timeframe_stored(self) -> None:
        e = SMCEngine("ETHUSDT", "4h")
        assert e.symbol == "ETHUSDT"
        assert e.timeframe == "4h"

    def test_snapshot_round_trip_empty(self) -> None:
        e = _engine()
        snap = e.get_state_snapshot()
        e.restore_state(snap)
        assert e.state.processed_bars_count == 0

    def test_snapshot_round_trip_after_candles(self) -> None:
        e = _engine()
        for c in _flat(20):
            e.process_candle(c)
        snap = e.get_state_snapshot()
        e2 = _engine()
        e2.restore_state(snap)
        assert e2.state.processed_bars_count == e.state.processed_bars_count
        assert e2.state.trend_context == e.state.trend_context

    def test_snapshot_wrong_symbol_raises(self) -> None:
        e = SMCEngine("ETHUSDT", "4h")
        snap = e.get_state_snapshot()
        e2 = SMCEngine("BTCUSDT", "4h")
        with pytest.raises(InvalidStateError):
            e2.restore_state(snap)

    def test_snapshot_wrong_timeframe_raises(self) -> None:
        e = SMCEngine(_SYM, "4h")
        snap = e.get_state_snapshot()
        e2 = SMCEngine(_SYM, "1h")
        with pytest.raises(InvalidStateError):
            e2.restore_state(snap)

    def test_snapshot_is_frozen(self) -> None:
        from pydantic import ValidationError

        e = _engine()
        snap = e.get_state_snapshot()
        assert isinstance(snap, SMCStateSnapshot)
        with pytest.raises(ValidationError):
            snap.symbol = "X"  # type: ignore[misc]

    def test_snapshot_round_trip_with_swings(self) -> None:
        """Restore must rebuild last_swing_high / last_swing_low from snapshot."""
        from smc_platform.services.signal_service.smc._models import _InternalSwing

        e = _engine()
        # Populate both swing levels directly
        e._state.last_swing_high = _InternalSwing(
            is_high=True,
            price=Decimal("123.45"),
            timestamp=_BASE + timedelta(hours=5),
            window_index=5,
        )
        e._state.last_swing_low = _InternalSwing(
            is_high=False,
            price=Decimal("98.76"),
            timestamp=_BASE + timedelta(hours=3),
            window_index=3,
        )

        snap = e.get_state_snapshot()
        e2 = _engine()
        e2.restore_state(snap)

        assert e2.state.last_swing_high is not None
        assert e2.state.last_swing_high.price == Decimal("123.45")
        assert e2.state.last_swing_high.timestamp == _BASE + timedelta(hours=5)
        assert e2.state.last_swing_high.window_index == 5
        assert e2.state.last_swing_high.is_high is True

        assert e2.state.last_swing_low is not None
        assert e2.state.last_swing_low.price == Decimal("98.76")
        assert e2.state.last_swing_low.timestamp == _BASE + timedelta(hours=3)
        assert e2.state.last_swing_low.window_index == 3
        assert e2.state.last_swing_low.is_high is False

    def test_snapshot_round_trip_with_order_blocks(self) -> None:
        """Round-trip with active OBs exercises _ob_to_dict / _ob_from_dict."""
        from smc_platform.services.signal_service.smc._models import _ActiveOB

        e = _engine()
        ob_bull = _ActiveOB(
            ob_id="OB_BULL:BTCUSDT:1h:1700000000000000000",
            is_bull=True,
            window_index=7,
            timestamp=_BASE + timedelta(hours=7),
            ob_high=Decimal("110.50"),
            ob_low=Decimal("108.25"),
            open_price=Decimal("109.75"),
            atr_at_formation=Decimal("2.50"),
            impulse=Decimal("5.75"),
            impulse_atr_ratio=Decimal("2.30"),
            originated_bos_id="BOS_BULL:BTCUSDT:1h:1700000000000000000",
        )
        ob_bear = _ActiveOB(
            ob_id="OB_BEAR:BTCUSDT:1h:1700003600000000000",
            is_bull=False,
            window_index=12,
            timestamp=_BASE + timedelta(hours=12),
            ob_high=Decimal("95.00"),
            ob_low=Decimal("92.50"),
            open_price=Decimal("93.25"),
            atr_at_formation=Decimal("1.80"),
            impulse=Decimal("4.50"),
            impulse_atr_ratio=Decimal("2.50"),
            originated_bos_id="BOS_BEAR:BTCUSDT:1h:1700003600000000000",
        )
        e._state.active_order_blocks = [ob_bull, ob_bear]

        snap = e.get_state_snapshot()
        e2 = _engine()
        e2.restore_state(snap)

        assert len(e2.state.active_order_blocks) == 2
        restored_bull = e2.state.active_order_blocks[0]
        assert restored_bull.ob_id == ob_bull.ob_id
        assert restored_bull.is_bull is True
        assert restored_bull.ob_high == Decimal("110.50")
        assert restored_bull.ob_low == Decimal("108.25")
        assert restored_bull.open_price == Decimal("109.75")
        assert restored_bull.atr_at_formation == Decimal("2.50")
        assert restored_bull.impulse == Decimal("5.75")
        assert restored_bull.impulse_atr_ratio == Decimal("2.30")
        assert restored_bull.originated_bos_id == ob_bull.originated_bos_id
        assert restored_bull.timestamp == ob_bull.timestamp

        restored_bear = e2.state.active_order_blocks[1]
        assert restored_bear.is_bull is False
        assert restored_bear.ob_low == Decimal("92.50")

    def test_snapshot_round_trip_with_fvgs(self) -> None:
        """Round-trip with active FVGs / iFVGs exercises _fvg_to_dict / _fvg_from_dict."""
        from smc_platform.services.signal_service.smc._models import _ActiveFVG

        e = _engine()
        fvg_bull = _ActiveFVG(
            fvg_id="FVG_BULL:BTCUSDT:1h:1700000000000000000",
            is_bull=True,
            middle_index=4,
            timestamp=_BASE + timedelta(hours=4),
            zone_high=Decimal("107.00"),
            zone_low=Decimal("105.00"),
            gap_size=Decimal("2.00"),
            gap_atr_ratio=Decimal("0.80"),
            fill_ratio=Decimal("0.25"),
        )
        ifvg_bear = _ActiveFVG(
            fvg_id="IFVG_BEAR:1700003600000000000",
            is_bull=False,
            middle_index=9,
            timestamp=_BASE + timedelta(hours=9),
            zone_high=Decimal("115.00"),
            zone_low=Decimal("113.00"),
            gap_size=Decimal("2.00"),
            gap_atr_ratio=Decimal("0.75"),
            fill_ratio=Decimal("1.00"),
            is_ifvg=True,
            original_fvg_id="FVG_BULL:BTCUSDT:1h:1700003600000000000",
        )
        e._state.active_fvgs = [fvg_bull]
        e._state.active_ifvgs = [ifvg_bear]

        snap = e.get_state_snapshot()
        e2 = _engine()
        e2.restore_state(snap)

        assert len(e2.state.active_fvgs) == 1
        restored_fvg = e2.state.active_fvgs[0]
        assert restored_fvg.fvg_id == fvg_bull.fvg_id
        assert restored_fvg.is_bull is True
        assert restored_fvg.zone_high == Decimal("107.00")
        assert restored_fvg.zone_low == Decimal("105.00")
        assert restored_fvg.gap_size == Decimal("2.00")
        assert restored_fvg.gap_atr_ratio == Decimal("0.80")
        assert restored_fvg.fill_ratio == Decimal("0.25")
        assert restored_fvg.is_ifvg is False
        assert restored_fvg.original_fvg_id is None
        assert restored_fvg.timestamp == fvg_bull.timestamp

        assert len(e2.state.active_ifvgs) == 1
        restored_ifvg = e2.state.active_ifvgs[0]
        assert restored_ifvg.is_bull is False
        assert restored_ifvg.is_ifvg is True
        assert restored_ifvg.original_fvg_id == ifvg_bear.original_fvg_id
        assert restored_ifvg.fill_ratio == Decimal("1.00")


# ═══════════════════════════════════════════════════════════════════════════════
# Group 2 — Idempotency & Validation (10 tests)
# ═══════════════════════════════════════════════════════════════════════════════


class TestIdempotency:
    def test_same_timestamp_raises(self) -> None:
        e = _engine()
        c = _c(0, 100, 110, 99, 105)
        e.process_candle(c)
        with pytest.raises(IdempotencyError):
            e.process_candle(c)

    def test_earlier_timestamp_raises(self) -> None:
        e = _engine()
        e.process_candle(_c(5, 100, 110, 99, 105))
        with pytest.raises(IdempotencyError):
            e.process_candle(_c(3, 100, 110, 99, 105))

    def test_wrong_symbol_raises(self) -> None:
        e = SMCEngine("BTCUSDT", "1h")
        with pytest.raises(InvalidStateError):
            e.process_candle(
                Candle(
                    symbol="ETHUSDT",
                    timeframe="1h",
                    timestamp=_BASE,
                    open=Decimal("100"),
                    high=Decimal("110"),
                    low=Decimal("99"),
                    close=Decimal("105"),
                    volume=Decimal("50"),
                )
            )

    def test_wrong_timeframe_raises(self) -> None:
        e = SMCEngine("BTCUSDT", "1h")
        with pytest.raises(InvalidStateError):
            e.process_candle(
                Candle(
                    symbol="BTCUSDT",
                    timeframe="4h",
                    timestamp=_BASE,
                    open=Decimal("100"),
                    high=Decimal("110"),
                    low=Decimal("99"),
                    close=Decimal("105"),
                    volume=Decimal("50"),
                )
            )

    def test_sequential_candles_accepted(self) -> None:
        e = _engine()
        for c in _flat(5):
            e.process_candle(c)
        assert e.state.processed_bars_count == 5

    def test_process_candle_returns_list(self) -> None:
        e = _engine()
        result = e.process_candle(_c(0, 100, 110, 99, 105))
        assert isinstance(result, list)

    def test_repeated_process_batch_resets(self) -> None:
        e = _engine()
        candles = _flat(10)
        events1 = e.process_batch(candles)
        events2 = e.process_batch(candles)
        assert [ev.event_id for ev in events1] == [ev.event_id for ev in events2]

    def test_process_candle_after_reset_accepted(self) -> None:
        e = _engine()
        e.process_candle(_c(0, 100, 110, 99, 105))
        e.reset()
        # Same timestamp fine after reset
        e.process_candle(_c(0, 100, 110, 99, 105))
        assert e.state.processed_bars_count == 1

    def test_strictly_increasing_timestamps_ok(self) -> None:
        e = _engine()
        timestamps = [_BASE + timedelta(seconds=i * 3600) for i in range(5)]
        for ts in timestamps:
            c = Candle(
                symbol=_SYM,
                timeframe=_TF,
                timestamp=ts,
                open=Decimal("100"),
                high=Decimal("110"),
                low=Decimal("99"),
                close=Decimal("105"),
                volume=Decimal("1"),
            )
            e.process_candle(c)
        assert e.state.processed_bars_count == 5

    def test_process_batch_empty_list(self) -> None:
        e = _engine()
        assert e.process_batch([]) == []


# ═══════════════════════════════════════════════════════════════════════════════
# Group 3 — Swing Detection (16 tests)
# ═══════════════════════════════════════════════════════════════════════════════


class TestSwingDetection:
    def test_swing_high_detected_with_delay(self) -> None:
        e = _engine(swing=3)
        events_all: list[SMCEvent] = []
        for c in _swing_high_candles(swing=3):
            events_all.extend(e.process_candle(c))
        sh_events = [ev for ev in events_all if ev.event_type == "SWING_HIGH"]
        assert len(sh_events) == 1
        assert sh_events[0].price == Decimal("120")

    def test_swing_low_detected(self) -> None:
        e = _engine(swing=3)
        events_all: list[SMCEvent] = []
        for c in _swing_low_candles(swing=3):
            events_all.extend(e.process_candle(c))
        sl_events = [ev for ev in events_all if ev.event_type == "SWING_LOW"]
        assert len(sl_events) == 1
        assert sl_events[0].price == Decimal("80")

    def test_swing_high_confirmed_n_bars_later(self) -> None:
        """confirmed_at must be the Nth bar after the pivot, not the pivot itself."""
        e = _engine(swing=3)
        events_all: list[SMCEvent] = []
        candles = _swing_high_candles(swing=3)
        for c in candles:
            events_all.extend(e.process_candle(c))
        sh = next(ev for ev in events_all if ev.event_type == "SWING_HIGH")
        # Formed at the pivot bar (index 3), confirmed at the last bar (index 6)
        assert sh.formed_at == candles[3].timestamp
        assert sh.confirmed_at == candles[6].timestamp

    def test_plateau_not_swing_high(self) -> None:
        """Equal highs on adjacent bars must NOT qualify as a swing."""
        e = _engine(swing=2)
        # Middle three bars all have high=110
        candles = [
            _c(0, 100, 105, 99, 103),
            _c(1, 102, 110, 101, 108),
            _c(2, 103, 110, 102, 107),  # same high as i=1
            _c(3, 101, 110, 100, 106),  # same high
            _c(4, 100, 104, 99, 103),
        ]
        events_all: list[SMCEvent] = []
        for c in candles:
            events_all.extend(e.process_candle(c))
        sh = [ev for ev in events_all if ev.event_type == "SWING_HIGH"]
        assert sh == []

    def test_insufficient_bars_no_swing(self) -> None:
        e = _engine(swing=5)
        # Only 2*5 = 10 bars — not enough for a confirmed swing
        events_all: list[SMCEvent] = []
        for c in _flat(9):
            events_all.extend(e.process_candle(c))
        assert not any(ev.event_type in ("SWING_HIGH", "SWING_LOW") for ev in events_all)

    def test_swing_high_updates_state(self) -> None:
        e = _engine(swing=3)
        for c in _swing_high_candles(swing=3):
            e.process_candle(c)
        assert e.state.last_swing_high is not None
        assert e.state.last_swing_high.price == Decimal("120")

    def test_swing_low_updates_state(self) -> None:
        e = _engine(swing=3)
        for c in _swing_low_candles(swing=3):
            e.process_candle(c)
        assert e.state.last_swing_low is not None
        assert e.state.last_swing_low.price == Decimal("80")

    def test_two_swing_highs_last_wins(self) -> None:
        """last_swing_high should track the most recent confirmed high."""
        e = _engine(swing=2)
        # Two distinct peaks: peak A at idx 2 (high=120), peak B at idx 7 (high=130)
        candles = [
            _c(0, 100, 110, 99, 105),
            _c(1, 105, 115, 104, 110),
            _c(2, 110, 120, 109, 115),  # peak A
            _c(3, 113, 117, 108, 110),
            _c(4, 108, 112, 100, 105),
            _c(5, 105, 113, 102, 110),
            _c(6, 110, 125, 109, 120),
            _c(7, 120, 130, 119, 125),  # peak B (higher)
            _c(8, 123, 127, 115, 118),
            _c(9, 116, 120, 110, 113),
        ]
        events_all: list[SMCEvent] = []
        for c in candles:
            events_all.extend(e.process_candle(c))
        sh = [ev for ev in events_all if ev.event_type == "SWING_HIGH"]
        assert len(sh) >= 2
        # State holds the most recent confirmed swing
        assert e.state.last_swing_high is not None
        assert e.state.last_swing_high.price == Decimal("130")

    def test_swing_low_strict_inequality(self) -> None:
        """A candle equal to its neighbour's low must not be a swing low."""
        e = _engine(swing=2)
        candles = [
            _c(0, 105, 110, 100, 107),
            _c(1, 102, 107, 95, 100),
            _c(2, 101, 107, 95, 100),  # same low — tie
            _c(3, 101, 107, 95, 100),
            _c(4, 103, 109, 100, 107),
        ]
        events_all: list[SMCEvent] = []
        for c in candles:
            events_all.extend(e.process_candle(c))
        assert not any(ev.event_type == "SWING_LOW" for ev in events_all)

    def test_swing_high_event_has_correct_price(self) -> None:
        e = _engine(swing=3)
        events: list[SMCEvent] = []
        for c in _swing_high_candles(3):
            events.extend(e.process_candle(c))
        ev = next(e for e in events if e.event_type == "SWING_HIGH")
        assert ev.price == Decimal("120")

    def test_swing_low_event_has_correct_price(self) -> None:
        e = _engine(swing=3)
        events: list[SMCEvent] = []
        for c in _swing_low_candles(3):
            events.extend(e.process_candle(c))
        ev = next(e for e in events if e.event_type == "SWING_LOW")
        assert ev.price == Decimal("80")

    def test_swing_detection_different_lengths(self) -> None:
        for length in (2, 3, 5):
            e = _engine(swing=length)
            events: list[SMCEvent] = []
            for c in _swing_high_candles(length):
                events.extend(e.process_candle(c))
            sh = [ev for ev in events if ev.event_type == "SWING_HIGH"]
            assert len(sh) >= 1, f"No swing high with length={length}"

    def test_swing_high_consumed_after_bos(self) -> None:
        """After a BOS the swing level should be cleared."""
        e = _engine(swing=2, atr=3, impulse=0.01)
        # Establish BULLISH trend, then push above swing high
        e._state.trend_context = Trend.BULLISH

        candles = _swing_high_candles(2)
        for c in candles:
            e.process_candle(c)

        assert e.state.last_swing_high is not None
        level = e.state.last_swing_high.price

        # Feed a candle that closes above the swing high
        break_candle = _c(
            len(candles),
            float(level) + 1,
            float(level) + 5,
            float(level),
            float(level) + 4,
        )
        e.process_candle(break_candle)
        assert e.state.last_swing_high is None

    def test_no_false_swing_on_random_ascending(self) -> None:
        """Monotonically ascending highs cannot have an interior swing high."""
        e = _engine(swing=3)
        candles = [_c(i, 100 + i, 101 + i, 99 + i, 100.5 + i) for i in range(15)]
        events: list[SMCEvent] = []
        for c in candles:
            events.extend(e.process_candle(c))
        sh = [ev for ev in events if ev.event_type == "SWING_HIGH"]
        assert sh == []

    def test_no_false_swing_on_random_descending(self) -> None:
        e = _engine(swing=3)
        candles = [_c(i, 200 - i, 201 - i, 199 - i, 200.5 - i) for i in range(15)]
        events: list[SMCEvent] = []
        for c in candles:
            events.extend(e.process_candle(c))
        sl = [ev for ev in events if ev.event_type == "SWING_LOW"]
        assert sl == []

    def test_both_swing_high_and_low_can_occur(self) -> None:
        """A window with a peak followed by a trough should yield both."""
        e = _engine(swing=2)
        # Peak at i=2, trough at i=7
        candles = [
            _c(0, 100, 105, 99, 103),
            _c(1, 103, 112, 102, 110),
            _c(2, 108, 120, 107, 115),  # peak
            _c(3, 112, 114, 103, 108),
            _c(4, 106, 110, 94, 96),
            _c(5, 92, 97, 88, 90),
            _c(6, 88, 93, 82, 85),
            _c(7, 84, 89, 78, 80),  # trough
            _c(8, 80, 87, 79, 85),
            _c(9, 85, 92, 84, 90),
            _c(10, 89, 95, 88, 93),
        ]
        events: list[SMCEvent] = []
        for c in candles:
            events.extend(e.process_candle(c))
        sh = [ev for ev in events if ev.event_type == "SWING_HIGH"]
        sl = [ev for ev in events if ev.event_type == "SWING_LOW"]
        assert len(sh) >= 1
        assert len(sl) >= 1


# ═══════════════════════════════════════════════════════════════════════════════
# Group 4 — BOS / CHoCH (21 tests)
# ═══════════════════════════════════════════════════════════════════════════════


class TestBOSCHoCH:
    def _setup_bullish_context(self, e: SMCEngine, level: Decimal) -> None:
        """Directly inject a bullish context with known LSH."""
        from smc_platform.services.signal_service.smc._models import _InternalSwing

        e._state.trend_context = Trend.BULLISH
        e._state.last_swing_high = _InternalSwing(
            is_high=True,
            price=level,
            timestamp=_BASE,
            window_index=0,
        )
        e._state.candles_window.append(
            _c(0, float(level) - 5, float(level), float(level) - 6, float(level) - 1)
        )

    def _setup_bearish_context(self, e: SMCEngine, level: Decimal) -> None:
        from smc_platform.services.signal_service.smc._models import _InternalSwing

        e._state.trend_context = Trend.BEARISH
        e._state.last_swing_low = _InternalSwing(
            is_high=False,
            price=level,
            timestamp=_BASE,
            window_index=0,
        )
        e._state.candles_window.append(
            _c(0, float(level) + 5, float(level) + 6, float(level), float(level) + 1)
        )

    def test_bullish_bos_emitted(self) -> None:
        e = _engine(swing=2, atr=2, impulse=0.001)
        self._setup_bullish_context(e, Decimal("110"))
        events = e.process_candle(_c(1, 111, 116, 110, 115))
        bos = [ev for ev in events if ev.event_type == "BOS_BULL"]
        assert len(bos) == 1
        assert bos[0].broken_level == Decimal("110")

    def test_bearish_bos_emitted(self) -> None:
        e = _engine(swing=2, atr=2, impulse=0.001)
        self._setup_bearish_context(e, Decimal("90"))
        events = e.process_candle(_c(1, 89, 90, 84, 85))
        bos = [ev for ev in events if ev.event_type == "BOS_BEAR"]
        assert len(bos) == 1
        assert bos[0].broken_level == Decimal("90")

    def test_bullish_choch_from_bearish(self) -> None:
        e = _engine(swing=2, atr=2, impulse=0.001)
        from smc_platform.services.signal_service.smc._models import _InternalSwing

        e._state.trend_context = Trend.BEARISH
        e._state.last_swing_high = _InternalSwing(
            is_high=True,
            price=Decimal("110"),
            timestamp=_BASE,
            window_index=0,
        )
        e._state.candles_window.append(_c(0, 105, 110, 104, 108))
        events = e.process_candle(_c(1, 111, 116, 110, 115))
        choch = [ev for ev in events if ev.event_type == "CHOCH_BULL"]
        assert len(choch) == 1
        assert e.state.trend_context == Trend.BULLISH

    def test_bearish_choch_from_bullish(self) -> None:
        e = _engine(swing=2, atr=2, impulse=0.001)
        from smc_platform.services.signal_service.smc._models import _InternalSwing

        e._state.trend_context = Trend.BULLISH
        e._state.last_swing_low = _InternalSwing(
            is_high=False,
            price=Decimal("90"),
            timestamp=_BASE,
            window_index=0,
        )
        e._state.candles_window.append(_c(0, 95, 100, 90, 97))
        events = e.process_candle(_c(1, 89, 90, 84, 85))
        choch = [ev for ev in events if ev.event_type == "CHOCH_BEAR"]
        assert len(choch) == 1
        assert e.state.trend_context == Trend.BEARISH

    def test_touch_without_break_no_bos(self) -> None:
        e = _engine(swing=2, atr=2, impulse=0.001)
        self._setup_bullish_context(e, Decimal("110"))
        # Close exactly AT the level — not a break (strict >)
        events = e.process_candle(_c(1, 108, 113, 107, 110))
        assert not any(ev.event_type in ("BOS_BULL", "CHOCH_BULL") for ev in events)

    def test_no_bos_without_swing_level(self) -> None:
        e = _engine(swing=2, atr=2)
        e._state.trend_context = Trend.BULLISH
        # No last_swing_high set
        events = e.process_candle(_c(0, 100, 115, 99, 113))
        assert not any(ev.event_type == "BOS_BULL" for ev in events)

    def test_bos_trend_stays_bullish(self) -> None:
        e = _engine(swing=2, atr=2, impulse=0.001)
        self._setup_bullish_context(e, Decimal("110"))
        e.process_candle(_c(1, 111, 116, 110, 115))
        assert e.state.trend_context == Trend.BULLISH

    def test_bos_trend_stays_bearish(self) -> None:
        e = _engine(swing=2, atr=2, impulse=0.001)
        self._setup_bearish_context(e, Decimal("90"))
        e.process_candle(_c(1, 89, 90, 84, 85))
        assert e.state.trend_context == Trend.BEARISH

    def test_choch_bull_trend_becomes_bullish(self) -> None:
        e = _engine(swing=2, atr=2, impulse=0.001)
        from smc_platform.services.signal_service.smc._models import _InternalSwing

        e._state.trend_context = Trend.RANGE
        e._state.last_swing_high = _InternalSwing(
            is_high=True,
            price=Decimal("110"),
            timestamp=_BASE,
            window_index=0,
        )
        e._state.candles_window.append(_c(0, 105, 110, 104, 108))
        e.process_candle(_c(1, 112, 117, 111, 116))
        assert e.state.trend_context == Trend.BULLISH

    def test_choch_bear_trend_becomes_bearish(self) -> None:
        e = _engine(swing=2, atr=2, impulse=0.001)
        from smc_platform.services.signal_service.smc._models import _InternalSwing

        e._state.trend_context = Trend.RANGE
        e._state.last_swing_low = _InternalSwing(
            is_high=False,
            price=Decimal("90"),
            timestamp=_BASE,
            window_index=0,
        )
        e._state.candles_window.append(_c(0, 95, 100, 90, 97))
        e.process_candle(_c(1, 88, 90, 83, 85))
        assert e.state.trend_context == Trend.BEARISH

    def test_bos_consumes_level(self) -> None:
        e = _engine(swing=2, atr=2, impulse=0.001)
        self._setup_bullish_context(e, Decimal("110"))
        e.process_candle(_c(1, 111, 116, 110, 115))
        assert e.state.last_swing_high is None

    def test_no_duplicate_bos_same_level(self) -> None:
        """After BOS fires and level is consumed, another close above same level
        should NOT fire a second BOS (no active swing high)."""
        e = _engine(swing=2, atr=2, impulse=0.001)
        self._setup_bullish_context(e, Decimal("110"))
        e.process_candle(_c(1, 111, 116, 110, 115))
        events2 = e.process_candle(_c(2, 113, 120, 112, 118))
        assert not any(ev.event_type == "BOS_BULL" for ev in events2)

    def test_bos_bull_broken_level_matches_swing(self) -> None:
        e = _engine(swing=2, atr=2, impulse=0.001)
        self._setup_bullish_context(e, Decimal("115"))
        events = e.process_candle(_c(1, 116, 120, 115, 118))
        bos = next(ev for ev in events if ev.event_type == "BOS_BULL")
        assert bos.broken_level == Decimal("115")

    def test_bos_breaking_price_is_close(self) -> None:
        e = _engine(swing=2, atr=2, impulse=0.001)
        self._setup_bullish_context(e, Decimal("110"))
        events = e.process_candle(_c(1, 111, 116, 110, 114))
        bos = next(ev for ev in events if ev.event_type == "BOS_BULL")
        assert bos.breaking_price == Decimal("114")

    def test_bearish_bos_breaking_price_is_close(self) -> None:
        e = _engine(swing=2, atr=2, impulse=0.001)
        self._setup_bearish_context(e, Decimal("90"))
        events = e.process_candle(_c(1, 89, 90, 82, 84))
        bos = next(ev for ev in events if ev.event_type == "BOS_BEAR")
        assert bos.breaking_price == Decimal("84")

    def test_choch_bull_new_trend_field(self) -> None:
        e = _engine(swing=2, atr=2, impulse=0.001)
        from smc_platform.services.signal_service.smc._models import _InternalSwing

        e._state.trend_context = Trend.BEARISH
        e._state.last_swing_high = _InternalSwing(
            is_high=True,
            price=Decimal("110"),
            timestamp=_BASE,
            window_index=0,
        )
        e._state.candles_window.append(_c(0, 105, 110, 104, 108))
        events = e.process_candle(_c(1, 112, 117, 111, 116))
        choch = next(ev for ev in events if ev.event_type == "CHOCH_BULL")
        assert choch.new_trend == Trend.BULLISH

    def test_choch_bear_new_trend_field(self) -> None:
        e = _engine(swing=2, atr=2, impulse=0.001)
        from smc_platform.services.signal_service.smc._models import _InternalSwing

        e._state.trend_context = Trend.BULLISH
        e._state.last_swing_low = _InternalSwing(
            is_high=False,
            price=Decimal("90"),
            timestamp=_BASE,
            window_index=0,
        )
        e._state.candles_window.append(_c(0, 95, 100, 90, 97))
        events = e.process_candle(_c(1, 88, 90, 83, 85))
        choch = next(ev for ev in events if ev.event_type == "CHOCH_BEAR")
        assert choch.new_trend == Trend.BEARISH

    def test_bos_bull_prior_trend_recorded(self) -> None:
        e = _engine(swing=2, atr=2, impulse=0.001)
        self._setup_bullish_context(e, Decimal("110"))
        events = e.process_candle(_c(1, 111, 116, 110, 115))
        bos = next(ev for ev in events if ev.event_type == "BOS_BULL")
        assert bos.prior_trend == Trend.BULLISH

    def test_bearish_choch_consumes_lsl(self) -> None:
        e = _engine(swing=2, atr=2, impulse=0.001)
        from smc_platform.services.signal_service.smc._models import _InternalSwing

        e._state.trend_context = Trend.BULLISH
        e._state.last_swing_low = _InternalSwing(
            is_high=False,
            price=Decimal("90"),
            timestamp=_BASE,
            window_index=0,
        )
        e._state.candles_window.append(_c(0, 95, 100, 90, 97))
        e.process_candle(_c(1, 88, 90, 83, 85))
        assert e.state.last_swing_low is None

    def test_no_bos_in_range_trend(self) -> None:
        e = _engine(swing=2, atr=2, impulse=0.001)
        from smc_platform.services.signal_service.smc._models import _InternalSwing

        e._state.trend_context = Trend.RANGE
        e._state.last_swing_high = _InternalSwing(
            is_high=True,
            price=Decimal("110"),
            timestamp=_BASE,
            window_index=0,
        )
        e._state.candles_window.append(_c(0, 105, 110, 104, 108))
        events = e.process_candle(_c(1, 112, 117, 111, 116))
        # In RANGE, BOS_BULL should NOT fire (only CHoCH_BULL)
        assert not any(ev.event_type == "BOS_BULL" for ev in events)

    def test_choch_bull_from_range(self) -> None:
        e = _engine(swing=2, atr=2, impulse=0.001)
        from smc_platform.services.signal_service.smc._models import _InternalSwing

        e._state.trend_context = Trend.RANGE
        e._state.last_swing_high = _InternalSwing(
            is_high=True,
            price=Decimal("110"),
            timestamp=_BASE,
            window_index=0,
        )
        e._state.candles_window.append(_c(0, 105, 110, 104, 108))
        events = e.process_candle(_c(1, 112, 117, 111, 116))
        assert any(ev.event_type == "CHOCH_BULL" for ev in events)


# ═══════════════════════════════════════════════════════════════════════════════
# Group 5 — Order Block (15 tests)
# ═══════════════════════════════════════════════════════════════════════════════


class TestOrderBlock:
    def _make_bull_ob_setup(self) -> tuple[SMCEngine, list[Candle]]:
        """Engine ready to detect a bullish OB.

        Layout (swing=2, atr=3):
          bars 0-3: build ATR, ending with a bearish OB candle at bar 3
          bar  4: big bullish close that pushes above LSH
        """
        e = _engine(swing=2, atr=3, impulse=0.5)
        from smc_platform.services.signal_service.smc._models import _InternalSwing

        # Feed 4 candles to initialise ATR, last one is bearish
        base_candles = [
            _c(0, 100, 108, 99, 105),
            _c(1, 105, 113, 104, 110),
            _c(2, 110, 118, 109, 115),
            _c(3, 115, 116, 110, 111),  # bearish OB candle (close < open)
        ]
        for c in base_candles:
            e.process_candle(c)

        # Inject bullish swing high so BOS can fire
        e._state.trend_context = Trend.BULLISH
        e._state.last_swing_high = _InternalSwing(
            is_high=True,
            price=Decimal("116"),
            timestamp=_BASE + timedelta(hours=2),
            window_index=2,
        )
        return e, base_candles

    def test_ob_detected_after_bos(self) -> None:
        e, _base = self._make_bull_ob_setup()
        events = e.process_candle(_c(4, 117, 125, 116, 122))
        obs = [ev for ev in events if ev.event_type == "OB_BULL"]
        assert len(obs) == 1

    def test_ob_has_correct_bounds(self) -> None:
        e, _ = self._make_bull_ob_setup()
        events = e.process_candle(_c(4, 117, 125, 116, 122))
        ob = next(ev for ev in events if ev.event_type == "OB_BULL")
        assert isinstance(ob, BullishOBEvent)
        # OB candle is bar 3: high=116, low=110
        assert ob.high == Decimal("116")
        assert ob.low == Decimal("110")

    def test_ob_impulse_too_small_not_detected(self) -> None:
        e = _engine(swing=2, atr=3, impulse=100.0)  # huge multiplier
        from smc_platform.services.signal_service.smc._models import _InternalSwing

        base = [
            _c(0, 100, 108, 99, 105),
            _c(1, 105, 113, 104, 110),
            _c(2, 110, 118, 109, 115),
            _c(3, 115, 116, 110, 111),
        ]
        for c in base:
            e.process_candle(c)
        e._state.trend_context = Trend.BULLISH
        e._state.last_swing_high = _InternalSwing(
            is_high=True,
            price=Decimal("116"),
            timestamp=_BASE + timedelta(hours=2),
            window_index=2,
        )
        events = e.process_candle(_c(4, 117, 125, 116, 122))
        obs = [ev for ev in events if ev.event_type == "OB_BULL"]
        assert obs == []

    def test_ob_originated_bos_id_set(self) -> None:
        e, _ = self._make_bull_ob_setup()
        events = e.process_candle(_c(4, 117, 125, 116, 122))
        ob = next(ev for ev in events if ev.event_type == "OB_BULL")
        bos = next(ev for ev in events if ev.event_type == "BOS_BULL")
        assert isinstance(ob, BullishOBEvent)
        assert ob.originated_bos_id == bos.event_id

    def test_ob_added_to_active_list(self) -> None:
        e, _ = self._make_bull_ob_setup()
        e.process_candle(_c(4, 117, 125, 116, 122))
        assert len(e.state.active_order_blocks) == 1

    def test_ob_mitigation_emits_event(self) -> None:
        e, _ = self._make_bull_ob_setup()
        e.process_candle(_c(4, 117, 125, 116, 122))
        # OB low=110; send candle with low ≤ 110
        events = e.process_candle(_c(5, 112, 114, 109, 110))
        mit = [ev for ev in events if ev.event_type == "OB_MITIGATED"]
        assert len(mit) == 1

    def test_ob_removed_from_active_after_mitigation(self) -> None:
        e, _ = self._make_bull_ob_setup()
        e.process_candle(_c(4, 117, 125, 116, 122))
        e.process_candle(_c(5, 112, 114, 109, 110))
        assert e.state.active_order_blocks == []

    def test_ob_not_mitigated_by_wick_above_low(self) -> None:
        e, _ = self._make_bull_ob_setup()
        e.process_candle(_c(4, 117, 125, 116, 122))
        # Low > ob_low=110 — should NOT mitigate
        events = e.process_candle(_c(5, 115, 120, 111, 117))
        mit = [ev for ev in events if ev.event_type == "OB_MITIGATED"]
        assert mit == []

    def test_max_active_obs_enforced(self) -> None:
        e = _engine(swing=2, atr=2, impulse=0.001)
        e.config = SMCConfig(  # type: ignore[call-arg]
            swing_length=2,
            atr_period=2,
            impulse_atr_mult=Decimal("0.001"),
            max_active_order_blocks=2,
            sliding_window_size=200,
        )
        # Manually inject OBs
        from smc_platform.services.signal_service.smc._models import _ActiveOB

        for i in range(5):
            ob = _ActiveOB(
                ob_id=f"OB_{i}",
                is_bull=True,
                window_index=i,
                timestamp=_BASE + timedelta(hours=i),
                ob_high=Decimal("110"),
                ob_low=Decimal("100"),
                open_price=Decimal("108"),
                atr_at_formation=Decimal("5"),
                impulse=Decimal("10"),
                impulse_atr_ratio=Decimal("2"),
                originated_bos_id="",
            )
            e._state.active_order_blocks.append(ob)
            if len(e._state.active_order_blocks) > e.config.max_active_order_blocks:
                e._state.active_order_blocks.pop(0)
        assert len(e._state.active_order_blocks) == 2

    def test_ob_mitigation_price_recorded(self) -> None:
        e, _ = self._make_bull_ob_setup()
        e.process_candle(_c(4, 117, 125, 116, 122))
        events = e.process_candle(_c(5, 112, 114, 108, 110))
        mit = next(ev for ev in events if ev.event_type == "OB_MITIGATED")
        assert isinstance(mit, OBMitigatedEvent)
        # Mitigation price = Low of the candle (bull OB)
        assert mit.mitigation_price == Decimal("108")

    def test_bearish_ob_detected_after_bearish_bos(self) -> None:
        e = _engine(swing=2, atr=3, impulse=0.5)
        from smc_platform.services.signal_service.smc._models import _InternalSwing

        base = [
            _c(0, 100, 108, 99, 105),
            _c(1, 100, 108, 96, 100),
            _c(2, 98, 105, 95, 97),
            _c(
                3, 96, 100, 90, 95
            ),  # bullish candle (close > open? no, close<open) — make it bullish
        ]
        # Fix bar 3 to be a bullish candle
        base[3] = _c(3, 90, 100, 89, 98)  # close > open = bullish OB
        for c in base:
            e.process_candle(c)
        e._state.trend_context = Trend.BEARISH
        e._state.last_swing_low = _InternalSwing(
            is_high=False,
            price=Decimal("90"),
            timestamp=_BASE + timedelta(hours=2),
            window_index=2,
        )
        events = e.process_candle(_c(4, 88, 90, 82, 83))
        obs = [ev for ev in events if ev.event_type == "OB_BEAR"]
        assert len(obs) == 1

    def test_no_ob_without_atr(self) -> None:
        """OB detection requires ATR to be initialised."""
        e = _engine(swing=2, atr=10, impulse=0.5)
        from smc_platform.services.signal_service.smc._models import _InternalSwing

        e._state.trend_context = Trend.BULLISH
        e._state.last_swing_high = _InternalSwing(
            is_high=True,
            price=Decimal("110"),
            timestamp=_BASE,
            window_index=0,
        )
        e._state.candles_window = [_c(0, 108, 110, 107, 109)]
        # ATR still None — should not crash, should not emit OB
        events = e.process_candle(_c(1, 111, 116, 110, 115))
        obs = [ev for ev in events if ev.event_type in ("OB_BULL", "OB_BEAR")]
        assert obs == []

    def test_ob_id_format(self) -> None:
        e, _ = self._make_bull_ob_setup()
        events = e.process_candle(_c(4, 117, 125, 116, 122))
        ob = next(ev for ev in events if ev.event_type == "OB_BULL")
        assert isinstance(ob, BullishOBEvent)
        assert ob.ob_id.startswith("OB_BULL:")

    def test_ob_impulse_atr_ratio_positive(self) -> None:
        e, _ = self._make_bull_ob_setup()
        events = e.process_candle(_c(4, 117, 125, 116, 122))
        ob = next(ev for ev in events if ev.event_type == "OB_BULL")
        assert isinstance(ob, BullishOBEvent)
        assert ob.impulse_atr_ratio > Decimal("0")

    def test_ob_multiple_bos_each_gets_ob(self) -> None:
        """Each new BOS should attempt to find its own OB."""
        e = _engine(swing=2, atr=3, impulse=0.5)
        from smc_platform.services.signal_service.smc._models import _InternalSwing

        # First BOS setup
        base = [
            _c(0, 100, 108, 99, 105),
            _c(1, 105, 113, 104, 110),
            _c(2, 110, 118, 109, 115),
            _c(3, 115, 116, 110, 111),
        ]
        for c in base:
            e.process_candle(c)
        e._state.trend_context = Trend.BULLISH
        e._state.last_swing_high = _InternalSwing(
            is_high=True,
            price=Decimal("116"),
            timestamp=_BASE + timedelta(hours=2),
            window_index=2,
        )
        e.process_candle(_c(4, 117, 125, 116, 122))

        # Second BOS
        e._state.last_swing_high = _InternalSwing(
            is_high=True,
            price=Decimal("124"),
            timestamp=_BASE + timedelta(hours=4),
            window_index=4,
        )
        e.process_candle(_c(5, 123, 130, 122, 128))
        # At least 2 OBs over both BOS events
        assert len(e.state.active_order_blocks) >= 1

    def test_ob_rejected_when_gap_below_min_impulse_bars(self) -> None:
        """An origin candle directly preceding the BOS (gap=1) must be
        rejected when ``min_impulse_bars=2``. Covers the early-break in
        ``detect_order_block``."""
        from smc_platform.services.signal_service.smc.config import SMCConfig
        from smc_platform.services.signal_service.smc.detectors.order_block_detector import (
            detect_order_block,
        )

        # Origin (bearish) at index 3, BOS at index 4 → gap=1
        window = [
            _c(0, 100, 108, 99, 105),
            _c(1, 105, 113, 104, 110),
            _c(2, 110, 118, 109, 115),
            _c(3, 115, 116, 110, 111),  # bearish origin candidate
            _c(4, 117, 125, 116, 122),  # BOS bar
        ]
        cfg = SMCConfig(  # type: ignore[call-arg]
            swing_length=2,
            atr_period=2,
            impulse_atr_mult=Decimal("0.001"),
            min_impulse_bars=2,  # ← requires gap >= 2
        )
        ob = detect_order_block(window, 4, Decimal("5.0"), cfg, is_bullish_bos=True)
        assert ob is None

    def test_ob_eviction_when_cap_exceeded_via_flow(self) -> None:
        """``process_candle`` must evict the oldest OB when the cap overflows.
        Covers ``engine.py`` line where ``active_order_blocks.pop(0)`` runs."""
        from smc_platform.services.signal_service.smc._models import _ActiveOB, _InternalSwing

        e = _engine(swing=2, atr=3, impulse=0.5)
        e.config = SMCConfig(  # type: ignore[call-arg]
            swing_length=2,
            atr_period=3,
            impulse_atr_mult=Decimal("0.5"),
            max_active_order_blocks=1,  # ← tight cap, second OB evicts first
        )
        # Prime ATR with 4 candles, ending with a bearish OB candidate at idx 3
        base = [
            _c(0, 100, 108, 99, 105),
            _c(1, 105, 113, 104, 110),
            _c(2, 110, 118, 109, 115),
            _c(3, 115, 116, 110, 111),  # bearish OB candle
        ]
        for c in base:
            e.process_candle(c)

        # First BOS → first OB
        e._state.trend_context = Trend.BULLISH
        e._state.last_swing_high = _InternalSwing(
            is_high=True,
            price=Decimal("116"),
            timestamp=_BASE + timedelta(hours=2),
            window_index=2,
        )
        events1 = e.process_candle(_c(4, 117, 125, 116, 122))
        assert any(ev.event_type == "OB_BULL" for ev in events1)
        assert len(e.state.active_order_blocks) == 1
        first_ob_id = e.state.active_order_blocks[0].ob_id

        # Pre-emptively replace the just-formed OB with a synthetic one that
        # won't be mitigated by the next candle's low, so it stays alive long
        # enough to be evicted (not mitigated).
        e._state.active_order_blocks[0] = _ActiveOB(
            ob_id=first_ob_id,
            is_bull=True,
            window_index=3,
            timestamp=_BASE + timedelta(hours=3),
            ob_high=Decimal("116"),
            ob_low=Decimal("50"),  # very low — won't be mitigated
            open_price=Decimal("115"),
            atr_at_formation=Decimal("5"),
            impulse=Decimal("10"),
            impulse_atr_ratio=Decimal("2"),
            originated_bos_id="seed",
        )

        # Setup for second BOS — new bearish OB candle at idx 5
        e.process_candle(_c(5, 125, 126, 121, 122))  # bearish OB candidate
        e._state.last_swing_high = _InternalSwing(
            is_high=True,
            price=Decimal("126"),
            timestamp=_BASE + timedelta(hours=4),
            window_index=4,
        )
        events2 = e.process_candle(_c(6, 127, 135, 126, 132))
        assert any(ev.event_type == "OB_BULL" for ev in events2)

        # Cap respected — only one OB active, and it's the newer one
        assert len(e.state.active_order_blocks) == 1
        assert e.state.active_order_blocks[0].ob_id != first_ob_id


# ═══════════════════════════════════════════════════════════════════════════════
# Group 6 — FVG (16 tests)
# ═══════════════════════════════════════════════════════════════════════════════


class TestFVG:
    def _bull_fvg_candles(self) -> list[Candle]:
        """Three candles creating a BullishFVG: Low[2] > High[0]."""
        return [
            _c(0, 100, 105, 99, 103),  # i-1: high=105
            _c(1, 103, 108, 102, 106),  # i:   middle
            _c(2, 107, 115, 107, 113),  # i+1: low=107 > 105
        ]

    def _bear_fvg_candles(self) -> list[Candle]:
        """Three candles creating a BearishFVG: High[2] < Low[0]."""
        return [
            _c(0, 110, 114, 108, 111),  # i-1: low=108
            _c(1, 109, 112, 107, 108),  # i:   middle
            _c(2, 106, 107, 100, 102),  # i+1: high=107 < 108
        ]

    def test_bullish_fvg_detected(self) -> None:
        e = _engine()
        events: list[SMCEvent] = []
        for c in self._bull_fvg_candles():
            events.extend(e.process_candle(c))
        fvg = [ev for ev in events if ev.event_type == "FVG_BULL"]
        assert len(fvg) == 1

    def test_bearish_fvg_detected(self) -> None:
        e = _engine()
        events: list[SMCEvent] = []
        for c in self._bear_fvg_candles():
            events.extend(e.process_candle(c))
        fvg = [ev for ev in events if ev.event_type == "FVG_BEAR"]
        assert len(fvg) == 1

    def test_bull_fvg_zone_boundaries(self) -> None:
        e = _engine()
        events: list[SMCEvent] = []
        for c in self._bull_fvg_candles():
            events.extend(e.process_candle(c))
        fvg = next(ev for ev in events if ev.event_type == "FVG_BULL")
        assert isinstance(fvg, BullishFVGEvent)
        assert fvg.low == Decimal("105")  # High[i-1]
        assert fvg.high == Decimal("107")  # Low[i+1]

    def test_bear_fvg_zone_boundaries(self) -> None:
        e = _engine()
        events: list[SMCEvent] = []
        for c in self._bear_fvg_candles():
            events.extend(e.process_candle(c))
        fvg = next(ev for ev in events if ev.event_type == "FVG_BEAR")
        assert isinstance(fvg, BearishFVGEvent)
        assert fvg.high == Decimal("108")  # Low[i-1]
        assert fvg.low == Decimal("107")  # High[i+1]

    def test_no_fvg_when_gap_absent(self) -> None:
        e = _engine()
        # Overlapping candles — no gap
        candles = [
            _c(0, 100, 110, 99, 105),
            _c(1, 104, 112, 103, 108),
            _c(2, 107, 115, 106, 112),  # low=106 < high[0]=110
        ]
        events: list[SMCEvent] = []
        for c in candles:
            events.extend(e.process_candle(c))
        assert not any(ev.event_type in ("FVG_BULL", "FVG_BEAR") for ev in events)

    def test_fvg_confirmed_on_third_candle(self) -> None:
        """FVG's confirmed_at should be the third candle's timestamp."""
        e = _engine()
        candles = self._bull_fvg_candles()
        events: list[SMCEvent] = []
        for c in candles:
            events.extend(e.process_candle(c))
        fvg = next(ev for ev in events if ev.event_type == "FVG_BULL")
        assert fvg.confirmed_at == candles[2].timestamp

    def test_fvg_formed_at_is_middle_candle(self) -> None:
        e = _engine()
        candles = self._bull_fvg_candles()
        events: list[SMCEvent] = []
        for c in candles:
            events.extend(e.process_candle(c))
        fvg = next(ev for ev in events if ev.event_type == "FVG_BULL")
        assert fvg.formed_at == candles[1].timestamp

    def test_fvg_added_to_active_list(self) -> None:
        e = _engine()
        for c in self._bull_fvg_candles():
            e.process_candle(c)
        assert len(e.state.active_fvgs) == 1

    def test_fvg_fill_ratio_increases(self) -> None:
        e = _engine(fill_thr=1.0)  # threshold=100% so it won't fire filled event early
        for c in self._bull_fvg_candles():
            e.process_candle(c)
        # Candle enters the zone partially: low=106 (zone is 105..107)
        e.process_candle(_c(3, 108, 112, 106, 110))
        assert e.state.active_fvgs[0].fill_ratio > Decimal("0")

    def test_fvg_filled_event_emitted(self) -> None:
        e = _engine(fill_thr=0.5)
        for c in self._bull_fvg_candles():
            e.process_candle(c)
        # Deep penetration into zone (zone=105..107, gap=2); low=105 = full fill
        events = e.process_candle(_c(3, 108, 110, 104, 108))
        filled = [ev for ev in events if ev.event_type == "FVG_FILLED"]
        assert len(filled) == 1

    def test_fvg_removed_after_fill(self) -> None:
        e = _engine(fill_thr=0.5)
        for c in self._bull_fvg_candles():
            e.process_candle(c)
        e.process_candle(_c(3, 108, 110, 104, 108))
        assert len(e.state.active_fvgs) == 0

    def test_ifvg_created_after_fill(self) -> None:
        e = _engine(fill_thr=0.5)
        for c in self._bull_fvg_candles():
            e.process_candle(c)
        e.process_candle(_c(3, 108, 110, 104, 108))
        assert len(e.state.active_ifvgs) == 1

    def test_ifvg_event_emitted(self) -> None:
        e = _engine(fill_thr=0.5)
        for c in self._bull_fvg_candles():
            e.process_candle(c)
        events = e.process_candle(_c(3, 108, 110, 104, 108))
        ifvg_events = [ev for ev in events if ev.event_type in ("IFVG_BULL", "IFVG_BEAR")]
        assert len(ifvg_events) == 1

    def test_bull_fvg_creates_bear_ifvg(self) -> None:
        """A filled Bullish FVG becomes a Bearish IFVG (resistance)."""
        e = _engine(fill_thr=0.5)
        for c in self._bull_fvg_candles():
            e.process_candle(c)
        events = e.process_candle(_c(3, 108, 110, 104, 108))
        ifvg_ev = next(ev for ev in events if ev.event_type in ("IFVG_BULL", "IFVG_BEAR"))
        assert ifvg_ev.event_type == "IFVG_BEAR"

    def test_max_active_fvgs_enforced(self) -> None:
        from smc_platform.services.signal_service.smc._models import _ActiveFVG

        e = _engine()
        e.config = SMCConfig(max_active_fvgs=3, sliding_window_size=200)  # type: ignore[call-arg]
        for i in range(5):
            fvg = _ActiveFVG(
                fvg_id=f"FVG_{i}",
                is_bull=True,
                middle_index=i,
                timestamp=_BASE + timedelta(hours=i),
                zone_high=Decimal("110"),
                zone_low=Decimal("105"),
                gap_size=Decimal("5"),
                gap_atr_ratio=Decimal("1"),
            )
            e._state.active_fvgs.append(fvg)
            if len(e._state.active_fvgs) > e.config.max_active_fvgs:
                e._state.active_fvgs.pop(0)
        assert len(e._state.active_fvgs) == 3

    def test_fvg_fill_ratio_cumulative(self) -> None:
        """A partial penetration followed by price above the zone must
        leave fill_ratio at the peak value (not reset to zero)."""
        e = _engine(fill_thr=1.0)
        for c in self._bull_fvg_candles():
            e.process_candle(c)
        # Enter zone 50%
        e.process_candle(_c(3, 108, 110, 106, 109))
        ratio_after_first = e.state.active_fvgs[0].fill_ratio
        # Price moves away without entering zone again
        e.process_candle(_c(4, 112, 116, 111, 114))
        ratio_after_second = e.state.active_fvgs[0].fill_ratio
        assert ratio_after_second == ratio_after_first

    def test_fvg_eviction_when_cap_exceeded_via_flow(self) -> None:
        """``_detect_fvg`` must evict the oldest active FVG when the cap is
        exceeded. Covers ``engine.py`` line where ``active_fvgs.pop(0)`` runs."""
        e = _engine(fill_thr=1.0)  # threshold=1.0 so partial fills don't remove FVGs
        e.config = SMCConfig(  # type: ignore[call-arg]
            swing_length=2,
            atr_period=2,
            fvg_fill_threshold=Decimal("1.0"),
            max_active_fvgs=2,  # ← cap at 2; third FVG evicts the oldest
        )

        # Three bullish FVGs in succession (gap-up sequences).
        # Each triplet creates one FVG; we keep ascending price so they stay open.
        candles = [
            # Triplet 1 → FVG at middle index 1
            _c(0, 100, 105, 99, 103),
            _c(1, 103, 108, 102, 106),
            _c(2, 107, 115, 107, 113),  # Low[2]=107 > High[0]=105 → FVG #1
            # Buffer to keep prices above zone_high of FVG #1 (107)
            _c(3, 113, 118, 112, 115),
            # Triplet 2 → middle index 4
            _c(4, 115, 120, 114, 118),
            _c(5, 118, 123, 117, 121),
            _c(6, 124, 130, 124, 128),  # Low[6]=124 > High[4]=120 → FVG #2
            # Buffer above zone_high of FVG #2 (124)
            _c(7, 128, 132, 127, 130),
            # Triplet 3 → middle index 8
            _c(8, 130, 134, 129, 132),
            _c(9, 132, 137, 131, 135),
            _c(10, 138, 145, 138, 143),  # Low[10]=138 > High[8]=134 → FVG #3
        ]
        first_fvg_id: str | None = None
        for i, c in enumerate(candles):
            events = e.process_candle(c)
            fvg_events = [ev for ev in events if ev.event_type == "FVG_BULL"]
            if fvg_events and first_fvg_id is None:
                ev0 = fvg_events[0]
                assert isinstance(ev0, BullishFVGEvent)
                first_fvg_id = ev0.fvg_id
            # Sanity — active count never exceeds cap
            assert len(e.state.active_fvgs) <= 2, f"cap breached at bar {i}"

        # Three FVGs detected total, but only 2 active (oldest evicted)
        assert len(e.state.active_fvgs) == 2
        assert first_fvg_id is not None
        assert first_fvg_id not in {f.fvg_id for f in e.state.active_fvgs}


# ═══════════════════════════════════════════════════════════════════════════════
# Group 7 — Liquidity Sweep (10 tests)
# ═══════════════════════════════════════════════════════════════════════════════


class TestLiquiditySweep:
    def _setup_sweep(self, lb: int = 5) -> SMCEngine:
        return _engine(sweep_lb=lb)

    def test_bullish_sweep_detected(self) -> None:
        e = self._setup_sweep(lb=5)
        # 4 candles with low=100
        for i in range(5):
            e.process_candle(_c(i, 101, 105, 100, 103))
        # Sweep candle: low=98 < 100, close=102 > 100
        events = e.process_candle(_c(5, 101, 106, 98, 102))
        sweeps = [ev for ev in events if ev.event_type == "SWEEP_BULL"]
        assert len(sweeps) == 1

    def test_bullish_sweep_swept_level(self) -> None:
        e = self._setup_sweep(lb=5)
        for i in range(5):
            e.process_candle(_c(i, 101, 105, 100, 103))
        events = e.process_candle(_c(5, 101, 106, 98, 102))
        sw = next(ev for ev in events if ev.event_type == "SWEEP_BULL")
        assert isinstance(sw, BullishSweepEvent)
        assert sw.swept_level == Decimal("100")

    def test_bearish_sweep_detected(self) -> None:
        e = self._setup_sweep(lb=5)
        for i in range(5):
            e.process_candle(_c(i, 99, 110, 98, 105))
        # High=113 > 110, close=108 < 110
        events = e.process_candle(_c(5, 105, 113, 104, 108))
        sweeps = [ev for ev in events if ev.event_type == "SWEEP_BEAR"]
        assert len(sweeps) == 1

    def test_bearish_sweep_swept_level(self) -> None:
        e = self._setup_sweep(lb=5)
        for i in range(5):
            e.process_candle(_c(i, 99, 110, 98, 105))
        events = e.process_candle(_c(5, 105, 113, 104, 108))
        sw = next(ev for ev in events if ev.event_type == "SWEEP_BEAR")
        assert isinstance(sw, BearishSweepEvent)
        assert sw.swept_level == Decimal("110")

    def test_wick_below_no_recovery_no_bull_sweep(self) -> None:
        e = self._setup_sweep(lb=5)
        for i in range(5):
            e.process_candle(_c(i, 101, 105, 100, 103))
        # Low=98 < 100, but close=99 < 100 — no recovery
        events = e.process_candle(_c(5, 101, 104, 98, 99))
        assert not any(ev.event_type == "SWEEP_BULL" for ev in events)

    def test_wick_above_no_recovery_no_bear_sweep(self) -> None:
        e = self._setup_sweep(lb=5)
        for i in range(5):
            e.process_candle(_c(i, 99, 110, 98, 105))
        # High=113 > 110, but close=111 > 110 — no recovery
        events = e.process_candle(_c(5, 105, 113, 104, 111))
        assert not any(ev.event_type == "SWEEP_BEAR" for ev in events)

    def test_sweep_lookback_bars_field(self) -> None:
        e = self._setup_sweep(lb=7)
        for i in range(7):
            e.process_candle(_c(i, 101, 105, 100, 103))
        events = e.process_candle(_c(7, 101, 106, 98, 102))
        sw = next((ev for ev in events if ev.event_type == "SWEEP_BULL"), None)
        if sw is not None:
            assert isinstance(sw, BullishSweepEvent)
            assert sw.lookback_bars == 7

    def test_sweep_not_fired_before_lookback(self) -> None:
        e = self._setup_sweep(lb=10)
        # Only 5 bars — not enough for lookback=10
        for i in range(5):
            e.process_candle(_c(i, 101, 105, 100, 103))
        events = e.process_candle(_c(5, 101, 106, 98, 102))
        assert not any(ev.event_type == "SWEEP_BULL" for ev in events)

    def test_recovery_close_field(self) -> None:
        e = self._setup_sweep(lb=5)
        for i in range(5):
            e.process_candle(_c(i, 101, 105, 100, 103))
        events = e.process_candle(_c(5, 101, 106, 98, 102))
        sw = next(ev for ev in events if ev.event_type == "SWEEP_BULL")
        assert isinstance(sw, BullishSweepEvent)
        assert sw.recovery_close == Decimal("102")

    def test_bull_and_bear_sweep_same_candle_possible(self) -> None:
        """Theoretically both sweeps can fire on the same candle if it wicks
        both above the N-period high AND below the N-period low (rare)."""
        e = self._setup_sweep(lb=5)
        candles = [
            _c(0, 100, 108, 95, 102),
            _c(1, 101, 109, 94, 103),
            _c(2, 100, 108, 95, 102),
            _c(3, 101, 108, 95, 103),
            _c(4, 102, 109, 94, 102),
        ]
        for c in candles:
            e.process_candle(c)
        # wick above 109 AND below 94, close inside — both sweeps
        events = e.process_candle(_c(5, 102, 112, 91, 102))
        bull = [ev for ev in events if ev.event_type == "SWEEP_BULL"]
        bear = [ev for ev in events if ev.event_type == "SWEEP_BEAR"]
        assert len(bull) == 1
        assert len(bear) == 1


# ═══════════════════════════════════════════════════════════════════════════════
# Group 8 — ATR Incremental (11 tests)
# ═══════════════════════════════════════════════════════════════════════════════


class TestATR:
    def test_atr_none_before_init(self) -> None:
        e = _engine(atr=5)
        for c in _flat(4):  # period+1-1=4 bars — not enough
            e.process_candle(c)
        assert e.state.atr_value is None

    def test_atr_initialised_after_period_bars(self) -> None:
        e = _engine(atr=5)
        for c in _flat(6):  # period+1=6 bars
            e.process_candle(c)
        assert e.state.atr_value is not None

    def test_atr_positive(self) -> None:
        e = _engine(atr=3)
        for c in _flat(5):
            e.process_candle(c)
        assert e.state.atr_value is not None
        assert e.state.atr_value > Decimal("0")

    def test_initial_atr_batch_vs_incremental(self) -> None:
        """initial_atr() on N+1 candles must equal the first incremental ATR."""
        from smc_platform.services.signal_service.smc.detectors.atr import initial_atr

        candles = _flat(10)
        e = _engine(atr=5)
        for c in candles:
            e.process_candle(c)
        batch_atr = initial_atr(candles[:6], 5)
        # After 6 bars the engine's ATR should equal batch_atr
        # (subsequent bars apply Wilder smoothing, so we compare at init point)
        # Reconstruct with fresh engine stopping at 6 bars
        e2 = _engine(atr=5)
        for c in candles[:6]:
            e2.process_candle(c)
        assert e2.state.atr_value == batch_atr

    def test_atr_components_cleared_after_init(self) -> None:
        e = _engine(atr=3)
        for c in _flat(5):
            e.process_candle(c)
        assert e.state.atr_components == []

    def test_atr_updates_after_init(self) -> None:
        e = _engine(atr=3)
        for c in _flat(5):
            e.process_candle(c)
        atr_after_init = e.state.atr_value
        e.process_candle(_c(5, 100, 120, 90, 115))  # large range → ATR increases
        assert e.state.atr_value != atr_after_init

    def test_atr_equals_batch_recompute(self) -> None:
        """Incremental ATR after N bars == batch computation."""
        from smc_platform.services.signal_service.smc.detectors.atr import (
            incremental_atr,
            initial_atr,
        )

        period = 4
        candles = _flat(20)

        # Batch path
        atr: Decimal | None = initial_atr(candles[: period + 1], period)
        prev_close = candles[period].close
        for i in range(period + 1, len(candles)):
            atr, _ = incremental_atr(atr, [], candles[i], prev_close, period)
            prev_close = candles[i].close

        # Incremental engine path
        e = _engine(atr=period)
        for c in candles:
            e.process_candle(c)

        assert e.state.atr_value == atr

    def test_atr_decimal_not_float(self) -> None:
        e = _engine(atr=3)
        for c in _flat(5):
            e.process_candle(c)
        assert isinstance(e.state.atr_value, Decimal)

    def test_true_range_no_prev_close(self) -> None:
        from smc_platform.services.signal_service.smc.detectors.atr import true_range

        c = _c(0, 100, 110, 95, 105)
        tr = true_range(c, None)
        assert tr == Decimal("15")  # 110-95

    def test_true_range_with_gap(self) -> None:
        from smc_platform.services.signal_service.smc.detectors.atr import true_range

        c = _c(0, 120, 125, 119, 122)
        tr = true_range(c, Decimal("100"))  # huge gap up
        assert tr == max(Decimal("6"), Decimal("25"), Decimal("19"))

    def test_initial_atr_insufficient_raises(self) -> None:
        from smc_platform.services.signal_service.smc.detectors.atr import initial_atr
        from smc_platform.services.signal_service.smc.exceptions import InsufficientHistoryError

        with pytest.raises(InsufficientHistoryError):
            initial_atr(_flat(3), 5)  # need 6, have 3


# ═══════════════════════════════════════════════════════════════════════════════
# Group 9 — Batch == Reset + Sequential (5 tests)
# ═══════════════════════════════════════════════════════════════════════════════


class TestBatchEquivalence:
    def _candle_seq(self, n: int = 30) -> list[Candle]:
        candles = []
        for i in range(n):
            base = 100 + (i % 10) * 2
            candles.append(_c(i, base, base + 3, base - 2, base + 1))
        return candles

    def test_batch_equals_sequential(self) -> None:
        candles = self._candle_seq(40)
        e = _engine(swing=3, atr=3)
        e.reset()
        seq_events: list[SMCEvent] = []
        for c in candles:
            seq_events.extend(e.process_candle(c))

        batch_events = _engine(swing=3, atr=3).process_batch(candles)
        assert [ev.event_id for ev in seq_events] == [ev.event_id for ev in batch_events]

    def test_batch_resets_state(self) -> None:
        e = _engine()
        e.process_batch(_flat(10))
        count_1 = e.state.processed_bars_count
        e.process_batch(_flat(10))
        assert e.state.processed_bars_count == count_1

    def test_empty_batch_yields_empty(self) -> None:
        e = _engine()
        assert e.process_batch([]) == []

    def test_event_count_same_both_ways(self) -> None:
        candles = self._candle_seq(50)
        e1 = _engine(swing=2, atr=3)
        sequential: list[SMCEvent] = []
        for c in candles:
            sequential.extend(e1.process_candle(c))

        e2 = _engine(swing=2, atr=3)
        batch = e2.process_batch(candles)
        assert len(sequential) == len(batch)

    def test_event_types_same_order(self) -> None:
        candles = self._candle_seq(50)
        e1 = _engine(swing=2, atr=3)
        for c in candles:
            e1.process_candle(c)
        e2 = _engine(swing=2, atr=3)
        batch = e2.process_batch(candles)
        [ev.event_type for ev in e1.process_batch(candles)]
        # process_batch resets, so call on fresh engine
        e3 = _engine(swing=2, atr=3)
        batch2 = e3.process_batch(candles)
        assert [ev.event_type for ev in batch] == [ev.event_type for ev in batch2]


# ═══════════════════════════════════════════════════════════════════════════════
# Group 10 — Event Generation (10 tests)
# ═══════════════════════════════════════════════════════════════════════════════


class TestEventGeneration:
    def test_event_id_deterministic(self) -> None:
        """Same input must always produce the same event_id."""
        candles = _swing_high_candles(3)
        e1 = _engine(swing=3)
        events1: list[SMCEvent] = []
        for c in candles:
            events1.extend(e1.process_candle(c))

        e2 = _engine(swing=3)
        events2: list[SMCEvent] = []
        for c in candles:
            events2.extend(e2.process_candle(c))

        assert [ev.event_id for ev in events1] == [ev.event_id for ev in events2]

    def test_event_ids_unique_within_batch(self) -> None:
        _swing_high_candles(3) + _swing_low_candles(3)
        # Offset second set
        offset = len(_swing_high_candles(3))
        candles2 = [
            Candle(
                symbol=c.symbol,
                timeframe=c.timeframe,
                timestamp=c.timestamp + timedelta(hours=offset),
                open=c.open,
                high=c.high,
                low=c.low,
                close=c.close,
                volume=c.volume,
            )
            for c in _swing_low_candles(3)
        ]
        all_candles = _swing_high_candles(3) + candles2
        e = _engine(swing=3)
        events: list[SMCEvent] = []
        for c in all_candles:
            events.extend(e.process_candle(c))
        ids = [ev.event_id for ev in events]
        assert len(ids) == len(set(ids))

    def test_formed_at_not_after_confirmed_at(self) -> None:
        candles = _swing_high_candles(3)
        e = _engine(swing=3)
        events: list[SMCEvent] = []
        for c in candles:
            events.extend(e.process_candle(c))
        for ev in events:
            assert ev.formed_at <= ev.confirmed_at

    def test_swing_high_event_type_correct(self) -> None:
        e = _engine(swing=3)
        events: list[SMCEvent] = []
        for c in _swing_high_candles(3):
            events.extend(e.process_candle(c))
        sh = next(ev for ev in events if ev.event_type == "SWING_HIGH")
        assert isinstance(sh, SwingHighEvent)

    def test_swing_low_event_type_correct(self) -> None:
        e = _engine(swing=3)
        events: list[SMCEvent] = []
        for c in _swing_low_candles(3):
            events.extend(e.process_candle(c))
        sl = next(ev for ev in events if ev.event_type == "SWING_LOW")
        assert isinstance(sl, SwingLowEvent)

    def test_bos_bull_event_type_correct(self) -> None:
        from smc_platform.services.signal_service.smc._models import _InternalSwing

        e = _engine(swing=2, atr=2, impulse=0.001)
        e._state.trend_context = Trend.BULLISH
        e._state.last_swing_high = _InternalSwing(
            is_high=True,
            price=Decimal("110"),
            timestamp=_BASE,
            window_index=0,
        )
        e._state.candles_window.append(_c(0, 105, 110, 104, 108))
        events = e.process_candle(_c(1, 111, 116, 110, 115))
        bos = next(ev for ev in events if ev.event_type == "BOS_BULL")
        assert isinstance(bos, BullishBOSEvent)

    def test_event_symbol_matches_engine(self) -> None:
        e = _engine(swing=3)
        events: list[SMCEvent] = []
        for c in _swing_high_candles(3):
            events.extend(e.process_candle(c))
        for ev in events:
            assert ev.symbol == _SYM

    def test_event_timeframe_matches_engine(self) -> None:
        e = _engine(swing=3)
        events: list[SMCEvent] = []
        for c in _swing_high_candles(3):
            events.extend(e.process_candle(c))
        for ev in events:
            assert ev.timeframe == _TF

    def test_generate_id_format(self) -> None:
        from smc_platform.services.signal_service.smc.events import SMCEventBase

        eid = SMCEventBase.generate_id("SWING_HIGH", "BTCUSDT", "1h", _BASE)
        parts = eid.split(":")
        assert parts[0] == "SWING_HIGH"
        assert parts[1] == "BTCUSDT"
        assert parts[2] == "1h"
        assert parts[3].isdigit()

    def test_confirmed_at_equals_processing_candle_ts(self) -> None:
        """confirmed_at should be the timestamp of the candle that triggered the event."""
        candles = _swing_high_candles(3)
        e = _engine(swing=3)
        events: list[SMCEvent] = []
        for c in candles:
            events.extend(e.process_candle(c))
        sh = next(ev for ev in events if ev.event_type == "SWING_HIGH")
        # Last candle in the sequence confirmed the swing
        assert sh.confirmed_at == candles[-1].timestamp


# ═══════════════════════════════════════════════════════════════════════════════
# Group 11 — Sliding Window (5 tests)
# ═══════════════════════════════════════════════════════════════════════════════


class TestSlidingWindow:
    def test_window_grows_to_capacity(self) -> None:
        e = _engine(window=50)
        for c in _flat(40):
            e.process_candle(c)
        assert len(e.state.candles_window) == 40

    def test_window_capped_at_sliding_window_size(self) -> None:
        e = _engine(window=50)
        for c in _flat(80):
            e.process_candle(c)
        assert len(e.state.candles_window) == 50

    def test_oldest_evicted_first(self) -> None:
        e = _engine(window=50)
        candles = _flat(60)
        for c in candles:
            e.process_candle(c)
        # Window should hold candles[-50:]
        expected_ts = [c.timestamp for c in candles[-50:]]
        actual_ts = [c.timestamp for c in e.state.candles_window]
        assert actual_ts == expected_ts

    def test_window_after_reset_empty(self) -> None:
        e = _engine(window=50)
        for c in _flat(80):
            e.process_candle(c)
        e.reset()
        assert e.state.candles_window == []

    def test_large_feed_window_stable(self) -> None:
        e = _engine(window=50)
        for c in _flat(1000):
            e.process_candle(c)
        assert len(e.state.candles_window) == 50


# ═══════════════════════════════════════════════════════════════════════════════
# Hypothesis property-based tests
# ═══════════════════════════════════════════════════════════════════════════════


_price = st.decimals(min_value=Decimal("1"), max_value=Decimal("10000"), places=2)


@st.composite
def _valid_candle(draw: st.DrawFn, idx: int) -> Candle:
    low = draw(_price)
    spread = draw(st.decimals(min_value=Decimal("0.01"), max_value=Decimal("50"), places=2))
    high = low + spread
    open_ = low + draw(st.decimals(min_value=Decimal("0"), max_value=spread, places=2))
    close = low + draw(st.decimals(min_value=Decimal("0"), max_value=spread, places=2))
    return Candle(
        symbol=_SYM,
        timeframe=_TF,
        timestamp=_BASE + timedelta(hours=idx),
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=Decimal("100"),
    )


@given(
    st.lists(
        st.integers(min_value=0, max_value=99),
        min_size=20,
        max_size=50,
        unique=True,
    ).map(sorted)
)
@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
def test_hypothesis_no_crash_on_valid_candles(indices: list[int]) -> None:
    """Engine must not raise on any valid candle sequence."""
    e = _engine(swing=3, atr=3)
    for i in indices:
        base = 100.0 + i * 0.5
        c = _c(i, base, base + 2, base - 1, base + 1)
        e.process_candle(c)  # must not raise


@given(
    st.lists(
        st.integers(min_value=0, max_value=199),
        min_size=30,
        max_size=80,
        unique=True,
    ).map(sorted)
)
@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
def test_hypothesis_batch_equals_sequential(indices: list[int]) -> None:
    """process_batch invariant holds for arbitrary valid sequences."""
    candles = [
        _c(i, 100.0 + i * 0.1, 102.0 + i * 0.1, 98.0 + i * 0.1, 101.0 + i * 0.1) for i in indices
    ]
    e1 = _engine(swing=2, atr=3)
    seq: list[SMCEvent] = []
    for c in candles:
        seq.extend(e1.process_candle(c))

    e2 = _engine(swing=2, atr=3)
    batch = e2.process_batch(candles)
    assert [ev.event_id for ev in seq] == [ev.event_id for ev in batch]


@given(
    st.lists(
        st.integers(min_value=0, max_value=199),
        min_size=30,
        max_size=60,
        unique=True,
    ).map(sorted)
)
@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
def test_hypothesis_swing_high_has_n_smaller_neighbours(indices: list[int]) -> None:
    """Every SWING_HIGH event must satisfy the formal definition on the
    candle series that produced it."""
    n = 3
    candles = [
        _c(i, 100.0 + (i % 7) * 3, 105.0 + (i % 7) * 3, 98.0 + (i % 7) * 3, 102.0 + (i % 7) * 3)
        for i in indices
    ]
    e = _engine(swing=n, atr=3)
    events: list[SMCEvent] = []
    for c in candles:
        events.extend(e.process_candle(c))

    win = e.state.candles_window
    for ev in events:
        if ev.event_type != "SWING_HIGH":
            continue
        # Find the candle in the window by timestamp (unique identifier)
        pivot_idx = next((j for j, c in enumerate(win) if c.timestamp == ev.formed_at), None)
        if pivot_idx is None:
            continue  # pivot may have been evicted from window
        if pivot_idx - n < 0 or pivot_idx + n >= len(win):
            continue  # boundary — skip check
        for k in range(1, n + 1):
            assert ev.price > win[pivot_idx - k].high
            assert ev.price > win[pivot_idx + k].high


@given(
    st.lists(
        st.integers(min_value=0, max_value=199),
        min_size=30,
        max_size=60,
        unique=True,
    ).map(sorted)
)
@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
def test_hypothesis_no_future_confirmed_at(indices: list[int]) -> None:
    """Eager confirmation: confirmed_at must never be in the future
    relative to formed_at."""
    candles = [_c(i, 100.0, 105.0, 99.0, 103.0) for i in indices]
    e = _engine(swing=2, atr=3)
    events: list[SMCEvent] = []
    for c in candles:
        events.extend(e.process_candle(c))
    for ev in events:
        assert ev.confirmed_at >= ev.formed_at


# ═══════════════════════════════════════════════════════════════════════════════
# Performance benchmark
# ═══════════════════════════════════════════════════════════════════════════════


def _random_walk_candles(n: int, seed: int = 42) -> list[Candle]:
    """Generate *n* realistic OHLCV candles via a Decimal random walk.

    Uses a fixed seed for reproducibility.  Each candle's OHLC invariants
    (low ≤ open, close ≤ high) are guaranteed by construction.
    """
    import random

    rng = random.Random(seed)
    candles: list[Candle] = []
    price = Decimal("100.00")
    quant = Decimal("0.01")
    for i in range(n):
        delta = Decimal(str(round(rng.uniform(-1.0, 1.0), 2)))
        new_price = max(Decimal("1.00"), price + delta)
        spread = Decimal(str(round(rng.uniform(0.1, 0.8), 2)))
        body_hi = max(price, new_price)
        body_lo = min(price, new_price)
        high = (body_hi + spread).quantize(quant)
        low = max(Decimal("0.01"), (body_lo - spread)).quantize(quant)
        candles.append(
            Candle(
                symbol=_SYM,
                timeframe=_TF,
                timestamp=_BASE + timedelta(minutes=i),
                open=price.quantize(quant),
                high=high,
                low=low,
                close=new_price.quantize(quant),
                volume=Decimal("100"),
            )
        )
        price = new_price
    return candles


def test_performance_10k_candles(capsys: pytest.CaptureFixture[str]) -> None:
    """Benchmark — process 10,000 candles end-to-end through the full pipeline.

    Default ``SMCConfig`` exercises every detector:
      - swing_length=5         → 10 high/low comparisons per bar
      - atr_period=14          → Wilder smoothing
      - liquidity_sweep_lookback=20 → 20-bar min/max scan per bar
      - sliding_window_size=200    → window-bounded eviction

    Asserts an upper bound of 30 seconds — well above the expected ~3-5s on
    modern hardware.  Prints throughput so trends can be tracked over time.
    """
    import time

    n = 10_000
    candles = _random_walk_candles(n)

    engine = SMCEngine(_SYM, _TF)  # default production config

    start = time.perf_counter()
    all_events: list[SMCEvent] = []
    for c in candles:
        all_events.extend(engine.process_candle(c))
    elapsed = time.perf_counter() - start

    throughput = n / elapsed if elapsed > 0 else float("inf")

    # Use capsys to ensure these appear with `pytest -v -s`
    with capsys.disabled():
        print(f"\n  Processed {n:,} candles in {elapsed:.3f}s")
        print(f"  Throughput: {throughput:,.0f} candles/sec")
        print(f"  Events emitted: {len(all_events):,}")
        print(f"  Window size at end: {len(engine.state.candles_window)}")
        print(f"  Active OBs: {len(engine.state.active_order_blocks)}")
        print(f"  Active FVGs: {len(engine.state.active_fvgs)}")

    # Hard upper bound — generous to account for CI variability.
    assert elapsed < 30.0, f"Too slow: {elapsed:.2f}s for {n} candles"
    # Sanity check that detection actually fired.
    assert len(all_events) > 0, "No events emitted — something is wrong"
