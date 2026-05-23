"""SMC incremental state-machine engine.

Public API
----------
- ``process_candle(candle)``  — streaming: one candle in, events out
- ``process_batch(candles)``  — batch: semantically identical to reset + N x process_candle

Architectural invariant
-----------------------
``process_batch(X)  ==  reset(); [process_candle(c) for c in X]`` (flattened)
"""

import structlog

from smc_platform.shared.domain.candle import Candle
from smc_platform.shared.domain.enums import Trend

from ._models import _ActiveFVG, _ActiveOB, _InternalSwing
from .config import SMCConfig
from .detectors.atr import incremental_atr
from .detectors.fvg_detector import (
    check_fvg_filled,
    create_ifvg,
    detect_fvg,
    update_fvg_fill_ratio,
)
from .detectors.liquidity_detector import detect_bearish_sweep, detect_bullish_sweep
from .detectors.order_block_detector import check_ob_mitigation, detect_order_block
from .detectors.structure_detector import (
    detect_bos_bearish,
    detect_bos_bullish,
    detect_choch_bearish,
    detect_choch_bullish,
)
from .detectors.swing_detector import detect_swing_high, detect_swing_low
from .events import (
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
    SMCEventBase,
    SwingHighEvent,
    SwingLowEvent,
)
from .exceptions import IdempotencyError, InvalidStateError
from .state import SMCState, SMCStateSnapshot

log = structlog.get_logger(__name__)


class SMCEngine:
    """Incremental SMC pattern detector.

    Maintains a sliding window of candles and emits ``SMCEvent`` objects as
    patterns are mathematically confirmed.  All detection is *eager*: an event
    is only emitted when the full confirmation criterion is satisfied.

    Args:
        symbol: Trading pair this engine is bound to, e.g. ``BTCUSDT``.
        timeframe: Candle interval, e.g. ``1h``.
        config: Optional engine configuration; defaults are used if omitted.
    """

    def __init__(
        self,
        symbol: str,
        timeframe: str,
        config: SMCConfig | None = None,
    ) -> None:
        self.symbol = symbol
        self.timeframe = timeframe
        self.config = config or SMCConfig()  # type: ignore[call-arg]
        self._state = SMCState(symbol=symbol, timeframe=timeframe)

    # ── Public API ────────────────────────────────────────────────────────────

    def process_candle(self, candle: Candle) -> list[SMCEvent]:
        """Process one candle and return all events confirmed by this bar.

        Args:
            candle: Incoming OHLCV candle.

        Returns:
            List of ``SMCEvent`` instances (may be empty).

        Raises:
            InvalidStateError: If the candle's symbol or timeframe does not
                match the engine.
            IdempotencyError: If a candle with the same timestamp has already
                been processed.
        """
        self._validate_candle(candle)

        events: list[SMCEvent] = []
        state = self._state

        # 3. Append + evict
        state.candles_window.append(candle)
        if len(state.candles_window) > self.config.sliding_window_size:
            state.candles_window.pop(0)

        cur = len(state.candles_window) - 1  # index of just-appended candle

        # 4. Update ATR
        self._update_atr(candle, cur)

        # 5a. Check FVG fill and OB mitigation on the new candle
        events.extend(self._check_fvg_fills(candle, cur))
        events.extend(self._check_ob_mitigations(candle, cur))

        # 5b/c. Swing detection — checks bar N positions ago
        swing_check_idx = cur - self.config.swing_length
        if swing_check_idx >= 0:
            if detect_swing_high(state.candles_window, self.config.swing_length, swing_check_idx):
                sw_candle = state.candles_window[swing_check_idx]
                swing = _InternalSwing(
                    is_high=True,
                    price=sw_candle.high,
                    timestamp=sw_candle.timestamp,
                    window_index=swing_check_idx,
                )
                state.last_swing_high = swing
                ev = SwingHighEvent(
                    event_id=SMCEventBase.generate_id(
                        "SWING_HIGH", self.symbol, self.timeframe, sw_candle.timestamp
                    ),
                    event_type="SWING_HIGH",
                    symbol=self.symbol,
                    timeframe=self.timeframe,
                    formed_at=sw_candle.timestamp,
                    confirmed_at=candle.timestamp,
                    price=sw_candle.high,
                )
                events.append(ev)
                log.debug(
                    "swing_high_detected",
                    symbol=self.symbol,
                    price=str(sw_candle.high),
                )

            if detect_swing_low(state.candles_window, self.config.swing_length, swing_check_idx):
                sw_candle = state.candles_window[swing_check_idx]
                swing = _InternalSwing(
                    is_high=False,
                    price=sw_candle.low,
                    timestamp=sw_candle.timestamp,
                    window_index=swing_check_idx,
                )
                state.last_swing_low = swing
                ev_low = SwingLowEvent(
                    event_id=SMCEventBase.generate_id(
                        "SWING_LOW", self.symbol, self.timeframe, sw_candle.timestamp
                    ),
                    event_type="SWING_LOW",
                    symbol=self.symbol,
                    timeframe=self.timeframe,
                    formed_at=sw_candle.timestamp,
                    confirmed_at=candle.timestamp,
                    price=sw_candle.low,
                )
                events.append(ev_low)

        # 5d. BOS / CHoCH on current close
        events.extend(self._detect_structure(candle, cur))

        # 5f. FVG detection (middle candle = cur-1)
        fvg_event = self._detect_fvg(candle, cur)
        if fvg_event is not None:
            events.append(fvg_event)

        # 5g. Liquidity sweep
        events.extend(self._detect_sweeps(candle, cur))

        # 7. Cleanup — mitigated OBs and filled FVGs are removed in-place
        # by ``_check_ob_mitigations`` / ``_check_fvg_fills`` above.

        # Update counters
        state.processed_bars_count += 1
        state.last_processed_timestamp = candle.timestamp

        return events

    def process_batch(self, candles: list[Candle]) -> list[SMCEvent]:
        """Process an ordered list of candles from a clean state.

        This method resets the engine before processing, which guarantees::

            process_batch(X) == reset(); [process_candle(c) for c in X]  (flattened)

        Args:
            candles: Ordered list of candles (oldest first).

        Returns:
            All events emitted across all candles.
        """
        self.reset()
        all_events: list[SMCEvent] = []
        for candle in candles:
            all_events.extend(self.process_candle(candle))
        return all_events

    def reset(self) -> None:
        """Reset the engine to a clean initial state, preserving config."""
        self._state = SMCState(symbol=self.symbol, timeframe=self.timeframe)

    def get_state_snapshot(self) -> SMCStateSnapshot:
        """Return an immutable snapshot of the current engine state.

        Returns:
            ``SMCStateSnapshot`` suitable for persistence or restore.
        """
        return self._state.to_snapshot()

    def restore_state(self, snapshot: SMCStateSnapshot) -> None:
        """Replace current engine state with a previously captured snapshot.

        Args:
            snapshot: A snapshot produced by ``get_state_snapshot()``.

        Raises:
            InvalidStateError: If the snapshot's symbol or timeframe does not
                match this engine.
        """
        if snapshot.symbol != self.symbol or snapshot.timeframe != self.timeframe:
            raise InvalidStateError(
                f"Snapshot mismatch: engine={self.symbol}/{self.timeframe}, "
                f"snapshot={snapshot.symbol}/{snapshot.timeframe}"
            )
        self._state = SMCState.from_snapshot(snapshot)

    @property
    def state(self) -> SMCState:
        """Read-only view of the internal engine state."""
        return self._state

    # ── Validation ────────────────────────────────────────────────────────────

    def _validate_candle(self, candle: Candle) -> None:
        if candle.symbol != self.symbol:
            raise InvalidStateError(f"Expected symbol {self.symbol!r}, got {candle.symbol!r}")
        if candle.timeframe != self.timeframe:
            raise InvalidStateError(
                f"Expected timeframe {self.timeframe!r}, got {candle.timeframe!r}"
            )
        if (
            self._state.last_processed_timestamp is not None
            and candle.timestamp <= self._state.last_processed_timestamp
        ):
            raise IdempotencyError(
                f"Candle timestamp {candle.timestamp} is not after "
                f"last processed {self._state.last_processed_timestamp}"
            )

    # ── ATR ───────────────────────────────────────────────────────────────────

    def _update_atr(self, candle: Candle, cur: int) -> None:
        state = self._state
        if cur == 0:
            return  # first candle — no prev_close yet

        prev_close = state.candles_window[cur - 1].close
        new_atr, new_components = incremental_atr(
            prev_atr=state.atr_value,
            prev_components=state.atr_components,
            new_candle=candle,
            prev_close=prev_close,
            period=self.config.atr_period,
        )
        state.atr_value = new_atr
        state.atr_components = new_components

    # ── FVG fill checking ─────────────────────────────────────────────────────

    def _check_fvg_fills(self, candle: Candle, cur: int) -> list[SMCEvent]:
        events: list[SMCEvent] = []
        state = self._state
        still_active: list[_ActiveFVG] = []

        for fvg in state.active_fvgs:
            new_ratio = update_fvg_fill_ratio(fvg, candle)
            fvg.fill_ratio = new_ratio

            fill_price = candle.low if fvg.is_bull else candle.high

            if check_fvg_filled(fvg, self.config.fvg_fill_threshold):
                fill_ev = FVGFilledEvent(
                    event_id=SMCEventBase.generate_id(
                        "FVG_FILLED", self.symbol, self.timeframe, fvg.timestamp
                    ),
                    event_type="FVG_FILLED",
                    symbol=self.symbol,
                    timeframe=self.timeframe,
                    formed_at=fvg.timestamp,
                    confirmed_at=candle.timestamp,
                    original_fvg_id=fvg.fvg_id,
                    fill_ratio=new_ratio,
                    fill_price=fill_price,
                )
                events.append(fill_ev)

                # Create and register IFVG
                ifvg = create_ifvg(fvg, cur)
                state.active_ifvgs.append(ifvg)
                if len(state.active_ifvgs) > self.config.max_active_fvgs:
                    state.active_ifvgs.pop(0)

                kind = "IFVG_BEAR" if fvg.is_bull else "IFVG_BULL"
                ifvg_ev: SMCEvent
                if fvg.is_bull:
                    ifvg_ev = BearishIFVGEvent(
                        event_id=SMCEventBase.generate_id(
                            kind, self.symbol, self.timeframe, fvg.timestamp
                        ),
                        event_type="IFVG_BEAR",
                        symbol=self.symbol,
                        timeframe=self.timeframe,
                        formed_at=fvg.timestamp,
                        confirmed_at=candle.timestamp,
                        original_fvg_id=fvg.fvg_id,
                        high=fvg.zone_high,
                        low=fvg.zone_low,
                    )
                else:
                    ifvg_ev = BullishIFVGEvent(
                        event_id=SMCEventBase.generate_id(
                            kind, self.symbol, self.timeframe, fvg.timestamp
                        ),
                        event_type="IFVG_BULL",
                        symbol=self.symbol,
                        timeframe=self.timeframe,
                        formed_at=fvg.timestamp,
                        confirmed_at=candle.timestamp,
                        original_fvg_id=fvg.fvg_id,
                        high=fvg.zone_high,
                        low=fvg.zone_low,
                    )
                events.append(ifvg_ev)
                # FVG consumed — do NOT add to still_active
            else:
                still_active.append(fvg)

        state.active_fvgs = still_active
        return events

    # ── OB mitigation checking ────────────────────────────────────────────────

    def _check_ob_mitigations(self, candle: Candle, cur: int) -> list[SMCEvent]:
        events: list[SMCEvent] = []
        state = self._state
        still_active: list[_ActiveOB] = []

        for ob in state.active_order_blocks:
            if check_ob_mitigation(ob, candle):
                mit_price = candle.low if ob.is_bull else candle.high
                ev = OBMitigatedEvent(
                    event_id=SMCEventBase.generate_id(
                        "OB_MITIGATED", self.symbol, self.timeframe, ob.timestamp
                    ),
                    event_type="OB_MITIGATED",
                    symbol=self.symbol,
                    timeframe=self.timeframe,
                    formed_at=ob.timestamp,
                    confirmed_at=candle.timestamp,
                    original_ob_id=ob.ob_id,
                    mitigation_price=mit_price,
                )
                events.append(ev)
                # OB consumed — do NOT add to still_active
            else:
                still_active.append(ob)

        state.active_order_blocks = still_active
        return events

    # ── BOS / CHoCH ───────────────────────────────────────────────────────────

    def _detect_structure(self, candle: Candle, cur: int) -> list[SMCEvent]:
        events: list[SMCEvent] = []
        state = self._state
        close = candle.close

        if detect_bos_bullish(close, state.last_swing_high, state.trend_context):
            level = state.last_swing_high.price  # type: ignore[union-attr]
            ev = BullishBOSEvent(
                event_id=SMCEventBase.generate_id(
                    "BOS_BULL",
                    self.symbol,
                    self.timeframe,
                    state.last_swing_high.timestamp,  # type: ignore[union-attr]
                ),
                event_type="BOS_BULL",
                symbol=self.symbol,
                timeframe=self.timeframe,
                formed_at=state.last_swing_high.timestamp,  # type: ignore[union-attr]
                confirmed_at=candle.timestamp,
                broken_level=level,
                breaking_price=close,
                prior_trend=state.trend_context,
            )
            events.append(ev)
            state.last_swing_high = None  # level consumed
            self._try_add_ob(events, cur, candle, ev.event_id, is_bullish=True)

        elif detect_choch_bullish(close, state.last_swing_high, state.trend_context):
            level = state.last_swing_high.price  # type: ignore[union-attr]
            ev_choch = BullishCHoCHEvent(
                event_id=SMCEventBase.generate_id(
                    "CHOCH_BULL",
                    self.symbol,
                    self.timeframe,
                    state.last_swing_high.timestamp,  # type: ignore[union-attr]
                ),
                event_type="CHOCH_BULL",
                symbol=self.symbol,
                timeframe=self.timeframe,
                formed_at=state.last_swing_high.timestamp,  # type: ignore[union-attr]
                confirmed_at=candle.timestamp,
                broken_level=level,
                breaking_price=close,
                new_trend=Trend.BULLISH,
            )
            events.append(ev_choch)
            state.trend_context = Trend.BULLISH
            state.last_swing_high = None
            self._try_add_ob(events, cur, candle, ev_choch.event_id, is_bullish=True)

        if detect_bos_bearish(close, state.last_swing_low, state.trend_context):
            level = state.last_swing_low.price  # type: ignore[union-attr]
            ev_bear_bos = BearishBOSEvent(
                event_id=SMCEventBase.generate_id(
                    "BOS_BEAR",
                    self.symbol,
                    self.timeframe,
                    state.last_swing_low.timestamp,  # type: ignore[union-attr]
                ),
                event_type="BOS_BEAR",
                symbol=self.symbol,
                timeframe=self.timeframe,
                formed_at=state.last_swing_low.timestamp,  # type: ignore[union-attr]
                confirmed_at=candle.timestamp,
                broken_level=level,
                breaking_price=close,
                prior_trend=state.trend_context,
            )
            events.append(ev_bear_bos)
            state.last_swing_low = None
            self._try_add_ob(events, cur, candle, ev_bear_bos.event_id, is_bullish=False)

        elif detect_choch_bearish(close, state.last_swing_low, state.trend_context):
            level = state.last_swing_low.price  # type: ignore[union-attr]
            ev_bear_choch = BearishCHoCHEvent(
                event_id=SMCEventBase.generate_id(
                    "CHOCH_BEAR",
                    self.symbol,
                    self.timeframe,
                    state.last_swing_low.timestamp,  # type: ignore[union-attr]
                ),
                event_type="CHOCH_BEAR",
                symbol=self.symbol,
                timeframe=self.timeframe,
                formed_at=state.last_swing_low.timestamp,  # type: ignore[union-attr]
                confirmed_at=candle.timestamp,
                broken_level=level,
                breaking_price=close,
                new_trend=Trend.BEARISH,
            )
            events.append(ev_bear_choch)
            state.trend_context = Trend.BEARISH
            state.last_swing_low = None
            self._try_add_ob(events, cur, candle, ev_bear_choch.event_id, is_bullish=False)

        return events

    def _try_add_ob(
        self,
        events: list[SMCEvent],
        cur: int,
        bos_candle: Candle,
        bos_id: str,
        is_bullish: bool,
    ) -> None:
        """Attempt to detect an OB preceding the just-confirmed BOS/CHoCH."""
        if self._state.atr_value is None:
            return
        ob = detect_order_block(
            self._state.candles_window,
            cur,
            self._state.atr_value,
            self.config,
            is_bullish,
        )
        if ob is None:
            return

        ob.originated_bos_id = bos_id

        self._state.active_order_blocks.append(ob)
        if len(self._state.active_order_blocks) > self.config.max_active_order_blocks:
            self._state.active_order_blocks.pop(0)

        ob_ev: SMCEvent
        if is_bullish:
            ob_ev = BullishOBEvent(
                event_id=SMCEventBase.generate_id(
                    "OB_BULL", self.symbol, self.timeframe, ob.timestamp
                ),
                event_type="OB_BULL",
                symbol=self.symbol,
                timeframe=self.timeframe,
                formed_at=ob.timestamp,
                confirmed_at=bos_candle.timestamp,
                ob_id=ob.ob_id,
                high=ob.ob_high,
                low=ob.ob_low,
                impulse_atr_ratio=ob.impulse_atr_ratio,
                originated_bos_id=bos_id,
            )
        else:
            ob_ev = BearishOBEvent(
                event_id=SMCEventBase.generate_id(
                    "OB_BEAR", self.symbol, self.timeframe, ob.timestamp
                ),
                event_type="OB_BEAR",
                symbol=self.symbol,
                timeframe=self.timeframe,
                formed_at=ob.timestamp,
                confirmed_at=bos_candle.timestamp,
                ob_id=ob.ob_id,
                high=ob.ob_high,
                low=ob.ob_low,
                impulse_atr_ratio=ob.impulse_atr_ratio,
                originated_bos_id=bos_id,
            )
        events.append(ob_ev)

    # ── FVG detection ─────────────────────────────────────────────────────────

    def _detect_fvg(self, candle: Candle, cur: int) -> SMCEvent | None:
        fvg = detect_fvg(self._state.candles_window, cur, self._state.atr_value)
        if fvg is None:
            return None

        self._state.active_fvgs.append(fvg)
        if len(self._state.active_fvgs) > self.config.max_active_fvgs:
            self._state.active_fvgs.pop(0)

        if fvg.is_bull:
            return BullishFVGEvent(
                event_id=SMCEventBase.generate_id(
                    "FVG_BULL", self.symbol, self.timeframe, fvg.timestamp
                ),
                event_type="FVG_BULL",
                symbol=self.symbol,
                timeframe=self.timeframe,
                formed_at=fvg.timestamp,
                confirmed_at=candle.timestamp,
                fvg_id=fvg.fvg_id,
                high=fvg.zone_high,
                low=fvg.zone_low,
                gap_size=fvg.gap_size,
                gap_atr_ratio=fvg.gap_atr_ratio,
            )
        return BearishFVGEvent(
            event_id=SMCEventBase.generate_id(
                "FVG_BEAR", self.symbol, self.timeframe, fvg.timestamp
            ),
            event_type="FVG_BEAR",
            symbol=self.symbol,
            timeframe=self.timeframe,
            formed_at=fvg.timestamp,
            confirmed_at=candle.timestamp,
            fvg_id=fvg.fvg_id,
            high=fvg.zone_high,
            low=fvg.zone_low,
            gap_size=fvg.gap_size,
            gap_atr_ratio=fvg.gap_atr_ratio,
        )

    # ── Liquidity sweeps ──────────────────────────────────────────────────────

    def _detect_sweeps(self, candle: Candle, cur: int) -> list[SMCEvent]:
        events: list[SMCEvent] = []
        lb = self.config.liquidity_sweep_lookback

        detected_bull, level_bull = detect_bullish_sweep(self._state.candles_window, lb, cur)
        if detected_bull:
            events.append(
                BullishSweepEvent(
                    event_id=SMCEventBase.generate_id(
                        "SWEEP_BULL", self.symbol, self.timeframe, candle.timestamp
                    ),
                    event_type="SWEEP_BULL",
                    symbol=self.symbol,
                    timeframe=self.timeframe,
                    formed_at=candle.timestamp,
                    confirmed_at=candle.timestamp,
                    swept_level=level_bull,
                    recovery_close=candle.close,
                    lookback_bars=lb,
                )
            )

        detected_bear, level_bear = detect_bearish_sweep(self._state.candles_window, lb, cur)
        if detected_bear:
            events.append(
                BearishSweepEvent(
                    event_id=SMCEventBase.generate_id(
                        "SWEEP_BEAR", self.symbol, self.timeframe, candle.timestamp
                    ),
                    event_type="SWEEP_BEAR",
                    symbol=self.symbol,
                    timeframe=self.timeframe,
                    formed_at=candle.timestamp,
                    confirmed_at=candle.timestamp,
                    swept_level=level_bear,
                    recovery_close=candle.close,
                    lookback_bars=lb,
                )
            )

        return events
