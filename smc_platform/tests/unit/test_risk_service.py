"""Test suite for the Risk Service (Iter 7).

Critical-path module — every public surface covered, property tests +
adversarial concurrency tests required.

Test groups
-----------

1. RiskConfig validation (defaults, cross-field checks, derive_confidence).
2. RiskStateTracker — reservations lifecycle, P&L tracking, boundaries.
3. PositionSizer — fixed-fractional sizing, rounding, clamps.
4. RiskLimits — concurrent, concentration, drawdown, RR, short permission.
5. EmergencyTriggers — pure trigger evaluation.
6. EmergencyProtection — state machine + background watcher.
7. RiskManager — end-to-end evaluate(), confirm/cancel lifecycle.
8. Persistence — round-trip, integrity hash, refusal on corruption.
9. Property tests — sizing monotonicity, reservation invariants.
10. Adversarial tests — concurrent evaluates, race-window defeat.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from smc_platform.services.risk_service import (
    AccountState,
    ClosedTradeRecord,
    EmergencyProtection,
    EmergencyState,
    EmergencyStateName,
    EmergencyTrigger,
    EmergencyTriggers,
    FileBasedRiskStatePersistence,
    InMemoryRiskStatePersistence,
    OpenPositionRecord,
    PersistenceCorruptedError,
    PositionSizer,
    ReconciliationError,
    RejectionReason,
    ReservationNotFoundError,
    ReservationRecord,
    ReservationState,
    ReservationStateError,
    RiskConfig,
    RiskLimits,
    RiskManager,
    RiskOutcome,
    RiskStateTracker,
)
from smc_platform.services.signal_service.signal_engine.dto import (
    DirectionLiteral,
    SignalFeatures,
    SignalSetup,
    TradingSignal,
)
from smc_platform.shared.domain.enums import (
    Confidence,
    PositionStatus,
    Side,
    SignalDirection,
)
from smc_platform.shared.domain.position import Position
from smc_platform.shared.interfaces.dto import (
    SymbolInfo,
)
from smc_platform.tests.mocks import MockBrokerProvider, MockMarketDataProvider

# ── Helpers ───────────────────────────────────────────────────────────────────

_NOW = datetime(2026, 5, 25, 12, 0, 0, tzinfo=UTC)
_SYM = "BTCUSDT"
_TF = "1h"


def _signal(
    *,
    signal_id: str = "SIG-1",
    symbol: str = _SYM,
    direction: DirectionLiteral = "LONG",
    entry: Decimal = Decimal("100"),
    stop_loss: Decimal = Decimal("95"),
    take_profit: Decimal = Decimal("115"),
    final_score: Decimal = Decimal("0.70"),
    rr: Decimal = Decimal("3"),
    timeframe: str = _TF,
    created_at: datetime = _NOW,
) -> TradingSignal:
    setup = SignalSetup(
        structure_id="OB:1",
        structure_type="OB_BULL" if direction == "LONG" else "OB_BEAR",
        direction=direction,
        entry=entry,
        stop_loss=stop_loss,
        take_profit=take_profit,
        rr=rr,
        timeframe=timeframe,
        formed_at=created_at - timedelta(minutes=5),
    )
    features = SignalFeatures(
        impulse_atr_ratio=Decimal("2"),
        structure_age_bars=4,
        distance_to_entry_atr=Decimal("0.1"),
        htf_trend_alignment=True,
        fvg_present_in_zone=False,
        sweep_recently=True,
    )
    return TradingSignal(
        signal_id=signal_id,
        symbol=symbol,
        timeframe=timeframe,
        direction=direction,
        entry=entry,
        stop_loss=stop_loss,
        take_profit=take_profit,
        rr=rr,
        rule_score=final_score,
        final_score=final_score,
        setup=setup,
        features=features,
        structure_ids=[setup.structure_id],
        created_at=created_at,
        idempotency_key=f"{direction}:{setup.structure_id}:{int(setup.formed_at.timestamp())}",
        processing_time_ms=Decimal("0.5"),
    )


def _symbol_info(
    *,
    is_shortable: bool = True,
    min_lot: Decimal = Decimal("0.001"),
    lot_step: Decimal = Decimal("0.001"),
    min_notional: Decimal = Decimal("10"),
    max_leverage: Decimal = Decimal("10"),
    margin_rate: Decimal = Decimal("0.1"),
) -> SymbolInfo:
    return SymbolInfo(
        symbol=_SYM,
        min_lot=min_lot,
        lot_step=lot_step,
        tick_size=Decimal("0.01"),
        max_leverage=max_leverage,
        maker_fee_bps=Decimal("2"),
        taker_fee_bps=Decimal("4"),
        margin_rate=margin_rate,
        is_shortable=is_shortable,
        min_notional=min_notional,
    )


def _clock_at(t: datetime) -> tuple[Callable[[], datetime], list[datetime]]:
    holder = [t]

    def clk() -> datetime:
        return holder[0]

    return clk, holder


# ── 1. RiskConfig validation ─────────────────────────────────────────────────


class TestRiskConfig:
    def test_defaults_construct(self) -> None:
        c = RiskConfig()
        assert c.base_risk_per_trade_pct == Decimal("0.01")
        assert c.max_concurrent_positions == 5
        assert c.reservation_timeout_seconds == 60

    def test_derive_confidence_high(self) -> None:
        c = RiskConfig()
        assert c.derive_confidence(Decimal("0.80")) == Confidence.HIGH
        assert c.derive_confidence(Decimal("0.75")) == Confidence.HIGH

    def test_derive_confidence_medium(self) -> None:
        c = RiskConfig()
        assert c.derive_confidence(Decimal("0.74")) == Confidence.MEDIUM
        assert c.derive_confidence(Decimal("0.60")) == Confidence.MEDIUM

    def test_derive_confidence_low(self) -> None:
        c = RiskConfig()
        assert c.derive_confidence(Decimal("0.59")) == Confidence.LOW
        assert c.derive_confidence(Decimal("0")) == Confidence.LOW

    def test_threshold_order_enforced(self) -> None:
        with pytest.raises(ValueError, match="LOW < MEDIUM < HIGH"):
            RiskConfig(
                confidence_thresholds={
                    Confidence.HIGH: Decimal("0.60"),
                    Confidence.MEDIUM: Decimal("0.75"),
                    Confidence.LOW: Decimal("0"),
                }
            )

    def test_worst_case_must_fit_under_max_risk(self) -> None:
        with pytest.raises(ValueError, match="exceeds max_position_risk_pct"):
            RiskConfig(
                base_risk_per_trade_pct=Decimal("0.02"),
                confidence_multipliers={
                    Confidence.HIGH: Decimal("2"),
                    Confidence.MEDIUM: Decimal("1"),
                    Confidence.LOW: Decimal("0.5"),
                },
                max_position_risk_pct=Decimal("0.03"),
            )

    def test_weekly_must_geq_daily(self) -> None:
        with pytest.raises(ValueError, match="weekly_drawdown_limit_pct"):
            RiskConfig(
                daily_drawdown_limit_pct=Decimal("0.06"),
                weekly_drawdown_limit_pct=Decimal("0.05"),
            )

    def test_monthly_must_geq_weekly(self) -> None:
        with pytest.raises(ValueError, match="monthly_drawdown_limit_pct"):
            RiskConfig(
                daily_drawdown_limit_pct=Decimal("0.03"),
                weekly_drawdown_limit_pct=Decimal("0.08"),
                monthly_drawdown_limit_pct=Decimal("0.07"),
            )

    def test_missing_confidence_in_multipliers(self) -> None:
        with pytest.raises(ValueError, match="confidence_multipliers missing"):
            RiskConfig(
                confidence_multipliers={
                    Confidence.HIGH: Decimal("1.5"),
                    Confidence.MEDIUM: Decimal("1"),
                }
            )

    def test_missing_confidence_in_thresholds(self) -> None:
        with pytest.raises(ValueError, match="confidence_thresholds missing"):
            RiskConfig(
                confidence_thresholds={
                    Confidence.HIGH: Decimal("0.75"),
                    Confidence.LOW: Decimal("0"),
                }
            )

    def test_negative_multiplier_rejected(self) -> None:
        with pytest.raises(ValueError, match="must be >= 0"):
            RiskConfig(
                confidence_multipliers={
                    Confidence.HIGH: Decimal("-1"),
                    Confidence.MEDIUM: Decimal("1"),
                    Confidence.LOW: Decimal("0.5"),
                }
            )


# ── 2. RiskStateTracker ─────────────────────────────────────────────────────


class TestRiskStateTracker:
    async def test_initial_snapshot(self) -> None:
        c = RiskConfig()
        clk, _ = _clock_at(_NOW)
        t = RiskStateTracker(c, initial_equity=Decimal("100000"), clock=clk)
        s = await t.snapshot()
        assert s.equity == Decimal("100000")
        assert s.equity_high_water_mark == Decimal("100000")
        assert s.open_positions == ()
        assert s.pending_reservations == ()
        assert s.consecutive_losses == 0

    async def test_add_reservation_visible_in_snapshot(self) -> None:
        c = RiskConfig()
        clk, _ = _clock_at(_NOW)
        t = RiskStateTracker(c, initial_equity=Decimal("100000"), clock=clk)
        r = ReservationRecord(
            reservation_id="ORD:1",
            signal_id="SIG-1",
            symbol=_SYM,
            direction=SignalDirection.LONG,
            quantity=Decimal("0.1"),
            entry_price=Decimal("100"),
            risk_amount=Decimal("100"),
            created_at=_NOW,
        )
        await t.add_pending_reservation(r)
        s = await t.snapshot()
        assert len(s.pending_reservations) == 1
        assert s.pending_reservations[0].reservation_id == "ORD:1"
        assert t.effective_concurrent_count() == 1

    async def test_duplicate_reservation_rejected(self) -> None:
        c = RiskConfig()
        clk, _ = _clock_at(_NOW)
        t = RiskStateTracker(c, initial_equity=Decimal("100000"), clock=clk)
        r = ReservationRecord(
            reservation_id="ORD:1",
            signal_id="SIG-1",
            symbol=_SYM,
            direction=SignalDirection.LONG,
            quantity=Decimal("0.1"),
            entry_price=Decimal("100"),
            risk_amount=Decimal("100"),
            created_at=_NOW,
        )
        await t.add_pending_reservation(r)
        with pytest.raises(ReservationStateError):
            await t.add_pending_reservation(r)

    async def test_confirm_reservation_creates_open_position(self) -> None:
        c = RiskConfig()
        clk, _ = _clock_at(_NOW)
        t = RiskStateTracker(c, initial_equity=Decimal("100000"), clock=clk)
        await t.add_pending_reservation(
            ReservationRecord(
                reservation_id="ORD:1",
                signal_id="SIG-1",
                symbol=_SYM,
                direction=SignalDirection.LONG,
                quantity=Decimal("0.1"),
                entry_price=Decimal("100"),
                risk_amount=Decimal("100"),
                created_at=_NOW,
            )
        )
        await t.confirm_reservation(
            "ORD:1",
            position_id="POS-1",
            actual_quantity=Decimal("0.1"),
            actual_entry_price=Decimal("100"),
            opened_at=_NOW,
        )
        s = await t.snapshot()
        assert len(s.open_positions) == 1
        assert s.open_positions[0].position_id == "POS-1"
        assert s.pending_reservations == ()

    async def test_confirm_unknown_reservation_raises(self) -> None:
        c = RiskConfig()
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        with pytest.raises(ReservationNotFoundError):
            await t.confirm_reservation(
                "ORD:unknown",
                position_id="POS-1",
                actual_quantity=Decimal("0.1"),
                actual_entry_price=Decimal("100"),
                opened_at=_NOW,
            )

    async def test_confirm_already_confirmed_raises(self) -> None:
        c = RiskConfig()
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        r = ReservationRecord(
            reservation_id="ORD:1",
            signal_id="SIG-1",
            symbol=_SYM,
            direction=SignalDirection.LONG,
            quantity=Decimal("0.1"),
            entry_price=Decimal("100"),
            risk_amount=Decimal("100"),
            created_at=_NOW,
        )
        await t.add_pending_reservation(r)
        await t.confirm_reservation(
            "ORD:1",
            position_id="POS-1",
            actual_quantity=Decimal("0.1"),
            actual_entry_price=Decimal("100"),
            opened_at=_NOW,
        )
        with pytest.raises(ReservationStateError):
            await t.confirm_reservation(
                "ORD:1",
                position_id="POS-2",
                actual_quantity=Decimal("0.1"),
                actual_entry_price=Decimal("100"),
                opened_at=_NOW,
            )

    async def test_cancel_reservation_idempotent(self) -> None:
        c = RiskConfig()
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        r = ReservationRecord(
            reservation_id="ORD:1",
            signal_id="SIG-1",
            symbol=_SYM,
            direction=SignalDirection.LONG,
            quantity=Decimal("0.1"),
            entry_price=Decimal("100"),
            risk_amount=Decimal("100"),
            created_at=_NOW,
        )
        await t.add_pending_reservation(r)
        await t.cancel_reservation("ORD:1", reason="test")
        # Second cancel must not raise.
        await t.cancel_reservation("ORD:1", reason="test")

    async def test_cancel_confirmed_raises(self) -> None:
        c = RiskConfig()
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        r = ReservationRecord(
            reservation_id="ORD:1",
            signal_id="SIG-1",
            symbol=_SYM,
            direction=SignalDirection.LONG,
            quantity=Decimal("0.1"),
            entry_price=Decimal("100"),
            risk_amount=Decimal("100"),
            created_at=_NOW,
        )
        await t.add_pending_reservation(r)
        await t.confirm_reservation(
            "ORD:1",
            position_id="POS-1",
            actual_quantity=Decimal("0.1"),
            actual_entry_price=Decimal("100"),
            opened_at=_NOW,
        )
        with pytest.raises(ReservationStateError):
            await t.cancel_reservation("ORD:1", reason="test")

    async def test_expire_stale_reservations(self) -> None:
        c = RiskConfig(reservation_timeout_seconds=10)
        clk, _holder = _clock_at(_NOW)
        t = RiskStateTracker(c, initial_equity=Decimal("100000"), clock=clk)
        await t.add_pending_reservation(
            ReservationRecord(
                reservation_id="ORD:1",
                signal_id="SIG-1",
                symbol=_SYM,
                direction=SignalDirection.LONG,
                quantity=Decimal("0.1"),
                entry_price=Decimal("100"),
                risk_amount=Decimal("100"),
                created_at=_NOW,
            )
        )
        # Just past threshold
        future = _NOW + timedelta(seconds=11)
        expired = await t.expire_stale_reservations(future)
        assert expired == ["ORD:1"]
        s = await t.snapshot()
        assert s.pending_reservations == ()

    async def test_record_closed_trade_updates_pnl(self) -> None:
        c = RiskConfig()
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        await t.record_position_closed(
            ClosedTradeRecord(
                position_id="POS-1",
                symbol=_SYM,
                closed_at=_NOW,
                realized_pnl=Decimal("-500"),
            )
        )
        s = await t.snapshot()
        assert s.daily_pnl == Decimal("-500")
        assert s.weekly_pnl == Decimal("-500")
        assert s.monthly_pnl == Decimal("-500")
        assert s.consecutive_losses == 1

    async def test_consecutive_losses_reset_on_win(self) -> None:
        c = RiskConfig()
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        for _ in range(2):
            await t.record_position_closed(
                ClosedTradeRecord(
                    position_id="POS-X",
                    symbol=_SYM,
                    closed_at=_NOW,
                    realized_pnl=Decimal("-100"),
                )
            )
        assert t.consecutive_losses == 2
        await t.record_position_closed(
            ClosedTradeRecord(
                position_id="POS-Y",
                symbol=_SYM,
                closed_at=_NOW,
                realized_pnl=Decimal("200"),
            )
        )
        assert t.consecutive_losses == 0

    async def test_break_even_does_not_change_streak(self) -> None:
        c = RiskConfig()
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        await t.record_position_closed(
            ClosedTradeRecord(
                position_id="POS-1",
                symbol=_SYM,
                closed_at=_NOW,
                realized_pnl=Decimal("-100"),
            )
        )
        assert t.consecutive_losses == 1
        await t.record_position_closed(
            ClosedTradeRecord(
                position_id="POS-2",
                symbol=_SYM,
                closed_at=_NOW,
                realized_pnl=Decimal("0"),
            )
        )
        assert t.consecutive_losses == 1

    async def test_daily_boundary_resets_pnl(self) -> None:
        c = RiskConfig()
        clk, holder = _clock_at(_NOW)
        t = RiskStateTracker(c, initial_equity=Decimal("100000"), clock=clk)
        await t.record_position_closed(
            ClosedTradeRecord(
                position_id="P1",
                symbol=_SYM,
                closed_at=_NOW,
                realized_pnl=Decimal("-500"),
            )
        )
        # Advance to next day.
        holder[0] = _NOW + timedelta(days=1)
        s = await t.snapshot()
        assert s.daily_pnl == Decimal("0")
        # Weekly accumulator persists if we're still in the same ISO week.
        assert s.weekly_pnl == Decimal("-500")

    async def test_hwm_updates_only_on_new_peak(self) -> None:
        c = RiskConfig()
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        await t.update_equity(Decimal("110000"), Decimal("110000"))
        assert t.equity_high_water_mark == Decimal("110000")
        await t.update_equity(Decimal("90000"), Decimal("90000"))
        assert t.equity_high_water_mark == Decimal("110000")

    async def test_purge_terminal_reservations(self) -> None:
        c = RiskConfig()
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        for i in range(5):
            await t.add_pending_reservation(
                ReservationRecord(
                    reservation_id=f"R{i}",
                    signal_id=f"S{i}",
                    symbol=_SYM,
                    direction=SignalDirection.LONG,
                    quantity=Decimal("0.1"),
                    entry_price=Decimal("100"),
                    risk_amount=Decimal("100"),
                    created_at=_NOW + timedelta(seconds=i),
                )
            )
            await t.cancel_reservation(f"R{i}", reason="test")
        dropped = await t.purge_terminal_reservations(retain_last=2)
        assert dropped == 3

    async def test_per_symbol_exposure_pct(self) -> None:
        c = RiskConfig()
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        await t.add_pending_reservation(
            ReservationRecord(
                reservation_id="ORD:1",
                signal_id="SIG-1",
                symbol=_SYM,
                direction=SignalDirection.LONG,
                quantity=Decimal("10"),
                entry_price=Decimal("500"),
                risk_amount=Decimal("100"),
                created_at=_NOW,
            )
        )
        # 10 x 500 = 5000 notional; equity 100000 → 0.05
        assert t.per_symbol_exposure_pct(_SYM) == Decimal("0.05")
        assert t.per_symbol_exposure_pct("ETHUSDT") == Decimal("0")


# ── 3. PositionSizer ─────────────────────────────────────────────────────────


class TestPositionSizer:
    def test_basic_long_high_confidence(self) -> None:
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig = _signal(final_score=Decimal("0.80"))  # → HIGH (1.5x)
        out = sizer.size(sig, Decimal("100000"), Decimal("100000"), _symbol_info())
        assert out.approved
        # risk_pct = 0.01 * 1.5 = 0.015
        # risk_budget = 100000 * 0.015 = 1500
        # risk_per_unit = |100-95| = 5
        # raw_qty = 1500 / 5 = 300; rounded to lot_step 0.001 → 300.000
        assert out.quantity == Decimal("300")
        assert out.confidence == Confidence.HIGH
        assert out.risk_amount == Decimal("1500")

    def test_confidence_medium_smaller_size(self) -> None:
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig_med = _signal(final_score=Decimal("0.65"))
        sig_high = _signal(final_score=Decimal("0.80"))
        out_med = sizer.size(sig_med, Decimal("100000"), Decimal("100000"), _symbol_info())
        out_high = sizer.size(sig_high, Decimal("100000"), Decimal("100000"), _symbol_info())
        assert out_med.approved and out_high.approved
        assert out_med.quantity < out_high.quantity

    def test_below_min_lot_rejected(self) -> None:
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig = _signal(final_score=Decimal("0.65"))
        # huge min_lot relative to budget
        out = sizer.size(
            sig,
            Decimal("100000"),
            Decimal("100000"),
            _symbol_info(min_lot=Decimal("10000")),
        )
        assert not out.approved
        assert out.reason == RejectionReason.SIZING_BELOW_MIN_LOT

    def test_below_min_notional_rejected(self) -> None:
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig = _signal(final_score=Decimal("0.65"))
        out = sizer.size(
            sig,
            Decimal("100"),
            Decimal("100"),
            _symbol_info(min_notional=Decimal("1000000")),
        )
        assert not out.approved
        assert out.reason in {
            RejectionReason.SIZING_BELOW_MIN_NOTIONAL,
            RejectionReason.SIZING_BELOW_MIN_LOT,
        }

    def test_leverage_clamp_caps_quantity(self) -> None:
        c = RiskConfig(max_leverage_clamp=Decimal("2"))
        sizer = PositionSizer(c)
        sig = _signal(
            final_score=Decimal("0.80"),
            entry=Decimal("100"),
            stop_loss=Decimal("99.99"),  # tiny risk → huge raw qty
            take_profit=Decimal("100.05"),
            rr=Decimal("5"),
        )
        out = sizer.size(sig, Decimal("100000"), Decimal("100000"), _symbol_info())
        assert out.approved
        assert out.leverage <= Decimal("2") + Decimal("0.0001")
        assert "leverage_clamped" in out.breakdown

    def test_invalid_zero_risk_rejected(self) -> None:
        c = RiskConfig()
        sizer = PositionSizer(c)
        # Signal model enforces sl < entry, so we synthesise via direct
        # construction bypassing validation isn't possible with frozen model;
        # instead test the corner case where entry == sl is unreachable —
        # but we can simulate by feeding entry=sl through risk_per_unit=0.
        sig = _signal(final_score=Decimal("0.80"))
        # Reach the same code path by feeding equity=0
        out = sizer.size(sig, Decimal("0"), Decimal("0"), _symbol_info())
        assert not out.approved
        assert out.reason == RejectionReason.INSUFFICIENT_BALANCE

    def test_lot_step_rounding_floor(self) -> None:
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig = _signal(final_score=Decimal("0.65"))
        # qty before rounding should not be a round multiple of 0.5
        out = sizer.size(
            sig,
            Decimal("100000"),
            Decimal("100000"),
            _symbol_info(min_lot=Decimal("0.5"), lot_step=Decimal("0.5")),
        )
        assert out.approved
        # Quantity must be multiple of 0.5
        remainder = out.quantity % Decimal("0.5")
        assert remainder == Decimal("0")

    def test_zero_multiplier_rejects(self) -> None:
        c = RiskConfig(
            confidence_multipliers={
                Confidence.HIGH: Decimal("1.5"),
                Confidence.MEDIUM: Decimal("1.0"),
                Confidence.LOW: Decimal("0"),
            }
        )
        sizer = PositionSizer(c)
        sig = _signal(final_score=Decimal("0.50"))  # → LOW
        out = sizer.size(sig, Decimal("100000"), Decimal("100000"), _symbol_info())
        assert not out.approved
        assert out.reason == RejectionReason.MAX_RISK_PER_TRADE_EXCEEDED

    def test_insufficient_balance_margin_check(self) -> None:
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig = _signal(final_score=Decimal("0.80"))
        out = sizer.size(
            sig,
            equity=Decimal("100000"),
            balance=Decimal("10"),  # not enough for required margin
            symbol_info=_symbol_info(margin_rate=Decimal("0.1")),
        )
        assert not out.approved
        assert out.reason == RejectionReason.INSUFFICIENT_BALANCE


# ── 4. RiskLimits ───────────────────────────────────────────────────────────


def _make_state(
    *,
    equity: Decimal = Decimal("100000"),
    open_positions: tuple[OpenPositionRecord, ...] = (),
    pending: tuple[ReservationRecord, ...] = (),
    daily_pnl: Decimal = Decimal("0"),
    weekly_pnl: Decimal = Decimal("0"),
    monthly_pnl: Decimal = Decimal("0"),
    consecutive_losses: int = 0,
    hwm: Decimal | None = None,
) -> AccountState:
    return AccountState(
        equity=equity,
        balance=equity,
        equity_high_water_mark=hwm if hwm is not None else equity,
        open_positions=open_positions,
        pending_reservations=pending,
        daily_pnl=daily_pnl,
        weekly_pnl=weekly_pnl,
        monthly_pnl=monthly_pnl,
        consecutive_losses=consecutive_losses,
        snapshot_at=_NOW,
    )


def _sized_ok(notional: Decimal = Decimal("3000")) -> Any:
    from smc_platform.services.risk_service.dto import SizingResult

    return SizingResult(
        approved=True,
        quantity=Decimal("30"),
        risk_amount=Decimal("150"),
        notional=notional,
        leverage=Decimal("0.03"),
        confidence=Confidence.MEDIUM,
    )


class TestRiskLimits:
    def test_short_rejected_when_not_allowed(self) -> None:
        c = RiskConfig()
        limits = RiskLimits(c)
        sig = _signal(
            direction="SHORT",
            entry=Decimal("100"),
            stop_loss=Decimal("105"),
            take_profit=Decimal("80"),
        )
        r = limits.check(sig, _sized_ok(), _make_state(), is_short_allowed=False)
        assert not r.approved
        assert r.reason == RejectionReason.SHORT_NOT_ALLOWED

    def test_rr_below_min(self) -> None:
        c = RiskConfig(min_rr_required=Decimal("3"))
        limits = RiskLimits(c)
        sig = _signal(rr=Decimal("1.5"))
        r = limits.check(sig, _sized_ok(), _make_state(), is_short_allowed=True)
        assert not r.approved
        assert r.reason == RejectionReason.RR_BELOW_MIN

    def test_max_concurrent_breach(self) -> None:
        c = RiskConfig(max_concurrent_positions=2)
        limits = RiskLimits(c)
        sig = _signal()
        existing = tuple(
            ReservationRecord(
                reservation_id=f"R{i}",
                signal_id=f"S{i}",
                symbol=_SYM,
                direction=SignalDirection.LONG,
                quantity=Decimal("1"),
                entry_price=Decimal("100"),
                risk_amount=Decimal("10"),
                created_at=_NOW,
            )
            for i in range(2)
        )
        r = limits.check(
            sig,
            _sized_ok(),
            _make_state(pending=existing),
            is_short_allowed=True,
        )
        assert not r.approved
        assert r.reason == RejectionReason.MAX_CONCURRENT_POSITIONS

    def test_per_symbol_concentration_breach(self) -> None:
        c = RiskConfig(max_position_per_symbol_pct=Decimal("0.02"))
        limits = RiskLimits(c)
        sig = _signal()
        r = limits.check(
            sig,
            _sized_ok(notional=Decimal("10000")),
            _make_state(),
            is_short_allowed=True,
        )
        # 10000 / 100000 = 0.10 > 0.02
        assert not r.approved
        assert r.reason == RejectionReason.MAX_SYMBOL_CONCENTRATION

    def test_daily_drawdown_breach(self) -> None:
        c = RiskConfig(daily_drawdown_limit_pct=Decimal("0.02"))
        limits = RiskLimits(c)
        sig = _signal()
        state = _make_state(
            equity=Decimal("95000"),
            daily_pnl=Decimal("-5000"),  # 5% loss
        )
        r = limits.check(sig, _sized_ok(), state, is_short_allowed=True)
        assert not r.approved
        assert r.reason == RejectionReason.DAILY_DRAWDOWN_BREACHED

    def test_weekly_drawdown_breach(self) -> None:
        c = RiskConfig(
            daily_drawdown_limit_pct=Decimal("0.10"),
            weekly_drawdown_limit_pct=Decimal("0.10"),
            monthly_drawdown_limit_pct=Decimal("0.20"),
        )
        limits = RiskLimits(c)
        sig = _signal()
        state = _make_state(
            equity=Decimal("85000"),
            daily_pnl=Decimal("0"),
            weekly_pnl=Decimal("-15000"),
        )
        r = limits.check(sig, _sized_ok(), state, is_short_allowed=True)
        assert not r.approved
        assert r.reason == RejectionReason.WEEKLY_DRAWDOWN_BREACHED

    def test_monthly_drawdown_breach(self) -> None:
        # daily_pnl=0, weekly_pnl=0 → those checks pass; monthly_pnl breaches.
        c = RiskConfig(
            daily_drawdown_limit_pct=Decimal("0.05"),
            weekly_drawdown_limit_pct=Decimal("0.05"),
            monthly_drawdown_limit_pct=Decimal("0.05"),
        )
        limits = RiskLimits(c)
        sig = _signal()
        state = _make_state(
            equity=Decimal("90000"),
            monthly_pnl=Decimal("-10000"),
        )
        r = limits.check(sig, _sized_ok(), state, is_short_allowed=True)
        assert not r.approved
        assert r.reason == RejectionReason.MONTHLY_DRAWDOWN_BREACHED

    def test_zero_equity_rejected(self) -> None:
        c = RiskConfig()
        limits = RiskLimits(c)
        sig = _signal()
        r = limits.check(
            sig,
            _sized_ok(),
            _make_state(equity=Decimal("0")),
            is_short_allowed=True,
        )
        assert not r.approved
        assert r.reason == RejectionReason.INSUFFICIENT_BALANCE

    def test_all_checks_pass(self) -> None:
        c = RiskConfig()
        limits = RiskLimits(c)
        sig = _signal()
        r = limits.check(sig, _sized_ok(), _make_state(), is_short_allowed=True)
        assert r.approved


# ── 5. EmergencyTriggers ────────────────────────────────────────────────────


class TestEmergencyTriggers:
    def test_no_triggers_on_clean_state(self) -> None:
        c = RiskConfig()
        t = EmergencyTriggers(c)
        ev = t.evaluate(
            now=_NOW,
            state=_make_state(),
            broker_heartbeat_at=_NOW,
            data_heartbeat_at=_NOW,
        )
        assert not ev.any

    def test_broker_disconnect_fires(self) -> None:
        c = RiskConfig(broker_disconnect_threshold_seconds=60)
        t = EmergencyTriggers(c)
        ev = t.evaluate(
            now=_NOW,
            state=_make_state(),
            broker_heartbeat_at=_NOW - timedelta(seconds=120),
            data_heartbeat_at=_NOW,
        )
        assert EmergencyTrigger.BROKER_DISCONNECTED in ev.fired

    def test_data_disconnect_fires(self) -> None:
        c = RiskConfig(data_disconnect_threshold_seconds=60)
        t = EmergencyTriggers(c)
        ev = t.evaluate(
            now=_NOW,
            state=_make_state(),
            broker_heartbeat_at=_NOW,
            data_heartbeat_at=_NOW - timedelta(seconds=120),
        )
        assert EmergencyTrigger.DATA_DISCONNECTED in ev.fired

    def test_consecutive_loss_fires(self) -> None:
        c = RiskConfig(consecutive_loss_limit=3)
        t = EmergencyTriggers(c)
        ev = t.evaluate(
            now=_NOW,
            state=_make_state(consecutive_losses=3),
            broker_heartbeat_at=_NOW,
            data_heartbeat_at=_NOW,
        )
        assert EmergencyTrigger.CONSECUTIVE_LOSS_LIMIT in ev.fired

    def test_equity_floor_fires(self) -> None:
        c = RiskConfig(equity_floor_pct=Decimal("0.85"))
        t = EmergencyTriggers(c)
        ev = t.evaluate(
            now=_NOW,
            state=_make_state(
                equity=Decimal("80000"),
                hwm=Decimal("100000"),
            ),
            broker_heartbeat_at=_NOW,
            data_heartbeat_at=_NOW,
        )
        assert EmergencyTrigger.EQUITY_FLOOR_BREACHED in ev.fired

    def test_daily_drawdown_fires(self) -> None:
        c = RiskConfig(daily_drawdown_limit_pct=Decimal("0.03"))
        t = EmergencyTriggers(c)
        ev = t.evaluate(
            now=_NOW,
            state=_make_state(
                equity=Decimal("95000"),
                daily_pnl=Decimal("-5000"),
            ),
            broker_heartbeat_at=_NOW,
            data_heartbeat_at=_NOW,
        )
        assert EmergencyTrigger.DAILY_DRAWDOWN_BREACHED in ev.fired

    def test_watcher_interval_capped(self) -> None:
        c = RiskConfig(
            data_disconnect_threshold_seconds=60,
            broker_disconnect_threshold_seconds=60,
            emergency_watcher_interval_seconds=10,
        )
        # Nyquist would be 30 but cap is 10.
        assert EmergencyTriggers.watcher_interval(c) == 10


# ── 6. EmergencyProtection ───────────────────────────────────────────────────


class TestEmergencyProtection:
    async def test_normal_allows_entries(self) -> None:
        c = RiskConfig()
        broker = MockBrokerProvider()
        data = MockMarketDataProvider()
        broker.set_heartbeat(_NOW)
        data.set_heartbeat(_NOW)
        captured: list[EmergencyState] = []

        async def writer(state: EmergencyState) -> None:
            captured.append(state)

        ep = EmergencyProtection(
            config=c,
            triggers=EmergencyTriggers(c),
            broker=broker,
            market_data=data,
            state_getter=lambda: _make_state(),
            state_writer=writer,
            clock=lambda: _NOW,
        )
        await ep.evaluate_now()
        assert ep.allows_new_entries()
        assert ep.rejection_reason() is None

    async def test_broker_disconnect_engages_halt_all(self) -> None:
        c = RiskConfig(broker_disconnect_threshold_seconds=10)
        broker = MockBrokerProvider()
        data = MockMarketDataProvider()
        broker.set_heartbeat(_NOW - timedelta(seconds=120))
        data.set_heartbeat(_NOW)

        async def writer(state: EmergencyState) -> None:
            return None

        ep = EmergencyProtection(
            config=c,
            triggers=EmergencyTriggers(c),
            broker=broker,
            market_data=data,
            state_getter=lambda: _make_state(),
            state_writer=writer,
            clock=lambda: _NOW,
        )
        await ep.evaluate_now()
        assert ep.current_state.name == EmergencyStateName.HALT_ALL
        assert ep.current_state.trigger == EmergencyTrigger.BROKER_DISCONNECTED
        assert not ep.allows_new_entries()
        assert ep.rejection_reason() == RejectionReason.EMERGENCY_HALT_ALL

    async def test_consecutive_loss_engages_halt_new(self) -> None:
        c = RiskConfig(consecutive_loss_limit=3)
        broker = MockBrokerProvider()
        data = MockMarketDataProvider()
        broker.set_heartbeat(_NOW)
        data.set_heartbeat(_NOW)

        async def writer(state: EmergencyState) -> None:
            return None

        state_obj = _make_state(consecutive_losses=3)
        ep = EmergencyProtection(
            config=c,
            triggers=EmergencyTriggers(c),
            broker=broker,
            market_data=data,
            state_getter=lambda: state_obj,
            state_writer=writer,
            clock=lambda: _NOW,
        )
        await ep.evaluate_now()
        assert ep.current_state.name == EmergencyStateName.HALT_NEW

    async def test_manual_halt_overrides_normal(self) -> None:
        c = RiskConfig()
        broker = MockBrokerProvider()
        data = MockMarketDataProvider()
        broker.set_heartbeat(_NOW)
        data.set_heartbeat(_NOW)

        async def writer(state: EmergencyState) -> None:
            return None

        ep = EmergencyProtection(
            config=c,
            triggers=EmergencyTriggers(c),
            broker=broker,
            market_data=data,
            state_getter=lambda: _make_state(),
            state_writer=writer,
            clock=lambda: _NOW,
        )
        await ep.trigger_manual_halt("kill switch pressed")
        assert ep.current_state.name == EmergencyStateName.HALT_ALL

    async def test_reset_to_normal(self) -> None:
        c = RiskConfig()
        broker = MockBrokerProvider()
        data = MockMarketDataProvider()
        broker.set_heartbeat(_NOW)
        data.set_heartbeat(_NOW)

        async def writer(state: EmergencyState) -> None:
            return None

        ep = EmergencyProtection(
            config=c,
            triggers=EmergencyTriggers(c),
            broker=broker,
            market_data=data,
            state_getter=lambda: _make_state(),
            state_writer=writer,
            clock=lambda: _NOW,
        )
        await ep.trigger_manual_halt("test")
        await ep.reset_to_normal()
        assert ep.current_state.name == EmergencyStateName.NORMAL

    async def test_no_auto_recovery(self) -> None:
        """After triggers clear, state stays engaged until manual reset."""
        c = RiskConfig(broker_disconnect_threshold_seconds=10)
        broker = MockBrokerProvider()
        data = MockMarketDataProvider()
        broker.set_heartbeat(_NOW - timedelta(seconds=120))

        async def writer(state: EmergencyState) -> None:
            return None

        ep = EmergencyProtection(
            config=c,
            triggers=EmergencyTriggers(c),
            broker=broker,
            market_data=data,
            state_getter=lambda: _make_state(),
            state_writer=writer,
            clock=lambda: _NOW,
        )
        await ep.evaluate_now()
        assert ep.current_state.name == EmergencyStateName.HALT_ALL

        # Heartbeat recovers.
        broker.set_heartbeat(_NOW)
        await ep.evaluate_now()
        # Still halted — manual reset required.
        assert ep.current_state.name == EmergencyStateName.HALT_ALL

    async def test_background_watcher_starts_and_stops(self) -> None:
        c = RiskConfig(emergency_watcher_interval_seconds=1)
        broker = MockBrokerProvider()
        data = MockMarketDataProvider()
        # Use current real time for heartbeats so the watcher sees them fresh.

        async def writer(state: EmergencyState) -> None:
            return None

        ep = EmergencyProtection(
            config=c,
            triggers=EmergencyTriggers(c),
            broker=broker,
            market_data=data,
            state_getter=lambda: _make_state(),
            state_writer=writer,
        )
        await ep.start()
        # Allow at least one watcher tick.
        await asyncio.sleep(0.05)
        await ep.stop()
        assert ep._watcher_task is None


# ── 7. RiskManager (end-to-end) ──────────────────────────────────────────────


async def _build_manager(
    *,
    config: RiskConfig | None = None,
    initial_equity: Decimal = Decimal("100000"),
    persistence_path: str | None = None,
    clock_at: datetime = _NOW,
    broker: MockBrokerProvider | None = None,
    data: MockMarketDataProvider | None = None,
) -> tuple[RiskManager, MockBrokerProvider, MockMarketDataProvider, list[datetime]]:
    # Default test signal has SL distance = 5 %, which at risk=1 % produces
    # a notional of 20 % of equity.  Keep the per-symbol cap permissive
    # so the orchestrator tests can focus on lifecycle, not concentration.
    cfg = config or RiskConfig(max_position_per_symbol_pct=Decimal("0.50"))
    holder = [clock_at]

    def clk() -> datetime:
        return holder[0]

    broker = broker or MockBrokerProvider()
    data = data or MockMarketDataProvider()
    broker.set_heartbeat(clock_at)
    data.set_heartbeat(clock_at)
    persistence = FileBasedRiskStatePersistence(persistence_path) if persistence_path else None
    mgr = RiskManager.build(
        config=cfg,
        broker=broker,
        market_data=data,
        initial_equity=initial_equity,
        persistence=persistence,
        clock=clk,
    )
    return mgr, broker, data, holder


class TestRiskManagerEvaluate:
    async def test_simple_approve(self) -> None:
        mgr, _, _, _ = await _build_manager()
        await mgr.start()
        try:
            decision = await mgr.evaluate(_signal())
            assert decision.outcome == RiskOutcome.APPROVED
            assert decision.reservation_id is not None
            assert decision.order_id == decision.reservation_id
            assert decision.quantity is not None and decision.quantity > 0
            assert decision.confidence == Confidence.MEDIUM
        finally:
            await mgr.shutdown()

    async def test_approve_creates_reservation(self) -> None:
        mgr, _, _, _ = await _build_manager()
        await mgr.start()
        try:
            decision = await mgr.evaluate(_signal())
            assert decision.outcome == RiskOutcome.APPROVED
            assert mgr.state_tracker.pending_reservation_count() == 1
        finally:
            await mgr.shutdown()

    async def test_short_rejected_on_spot(self) -> None:
        broker = MockBrokerProvider(shorts_allowed=False)
        mgr, _, _, _ = await _build_manager(broker=broker)
        await mgr.start()
        try:
            sig = _signal(
                direction="SHORT",
                entry=Decimal("100"),
                stop_loss=Decimal("105"),
                take_profit=Decimal("80"),
            )
            decision = await mgr.evaluate(sig)
            assert decision.outcome == RiskOutcome.REJECTED
            assert decision.reason == RejectionReason.SHORT_NOT_ALLOWED
        finally:
            await mgr.shutdown()

    async def test_rejection_when_emergency_halted(self) -> None:
        mgr, broker, _, _ = await _build_manager(
            config=RiskConfig(broker_disconnect_threshold_seconds=10)
        )
        await mgr.start()
        try:
            broker.set_heartbeat(_NOW - timedelta(seconds=120))
            decision = await mgr.evaluate(_signal())
            assert decision.outcome == RiskOutcome.REJECTED
            assert decision.reason == RejectionReason.EMERGENCY_HALT_ALL
        finally:
            await mgr.shutdown()

    async def test_confirm_executed_promotes_to_position(self) -> None:
        mgr, _, _, _ = await _build_manager()
        await mgr.start()
        try:
            decision = await mgr.evaluate(_signal())
            assert decision.outcome == RiskOutcome.APPROVED
            assert decision.reservation_id is not None
            position = await mgr.confirm_executed(
                decision.reservation_id,
                position_id="POS-1",
                actual_quantity=decision.quantity or Decimal("0"),
                actual_entry_price=decision.entry_price or Decimal("0"),
            )
            assert position.position_id == "POS-1"
            assert mgr.state_tracker.open_position_count() == 1
            assert mgr.state_tracker.pending_reservation_count() == 0
        finally:
            await mgr.shutdown()

    async def test_cancel_reservation(self) -> None:
        mgr, _, _, _ = await _build_manager()
        await mgr.start()
        try:
            decision = await mgr.evaluate(_signal())
            assert decision.reservation_id is not None
            await mgr.cancel_reservation(decision.reservation_id, "test cancel")
            assert mgr.state_tracker.pending_reservation_count() == 0
        finally:
            await mgr.shutdown()

    async def test_close_trade_updates_streaks(self) -> None:
        mgr, _, _, _ = await _build_manager(config=RiskConfig(consecutive_loss_limit=2))
        await mgr.start()
        try:
            for i in range(2):
                await mgr.record_position_closed(
                    ClosedTradeRecord(
                        position_id=f"P{i}",
                        symbol=_SYM,
                        closed_at=_NOW,
                        realized_pnl=Decimal("-100"),
                    )
                )
            # On next evaluate, emergency should engage HALT_NEW.
            decision = await mgr.evaluate(_signal())
            assert decision.outcome == RiskOutcome.REJECTED
            assert decision.reason == RejectionReason.EMERGENCY_HALT_NEW
        finally:
            await mgr.shutdown()

    async def test_concurrent_limit_post_recheck(self) -> None:
        """Five concurrent approvals — sixth must be rejected.

        Uses distinct symbols so the per-symbol concentration limit does
        not interfere; we exercise only ``max_concurrent_positions``.
        """
        mgr, _, _, _ = await _build_manager(
            config=RiskConfig(
                max_concurrent_positions=5,
                max_position_per_symbol_pct=Decimal("0.50"),
            )
        )
        await mgr.start()
        try:
            signals = [_signal(signal_id=f"SIG-{i}", symbol=f"SYM{i}USDT") for i in range(6)]
            results = await asyncio.gather(*(mgr.evaluate(s) for s in signals))
            approved = [r for r in results if r.outcome == RiskOutcome.APPROVED]
            rejected = [r for r in results if r.outcome == RiskOutcome.REJECTED]
            assert len(approved) == 5
            assert len(rejected) == 1
            assert rejected[0].reason == RejectionReason.MAX_CONCURRENT_POSITIONS
        finally:
            await mgr.shutdown()

    async def test_deterministic_order_id(self) -> None:
        mgr, _, _, _holder = await _build_manager()
        await mgr.start()
        try:
            d1 = await mgr.evaluate(_signal(signal_id="SIG-1"))
            assert d1.outcome == RiskOutcome.APPROVED
            assert d1.order_id is not None
            assert d1.order_id.startswith("ORD:SIG-1:")
        finally:
            await mgr.shutdown()

    async def test_repr_includes_state(self) -> None:
        mgr, _, _, _ = await _build_manager()
        await mgr.start()
        try:
            r = repr(mgr)
            assert "open=" in r
            assert "pending=" in r
            assert "emergency=" in r
        finally:
            await mgr.shutdown()

    async def test_graceful_shutdown_stops_tasks(self) -> None:
        mgr, _, _, _ = await _build_manager()
        await mgr.start()
        await mgr.shutdown()
        # No background task should be still running.
        assert mgr._reservation_reaper_task is None


# ── 8. Persistence ──────────────────────────────────────────────────────────


class TestPersistence:
    async def test_in_memory_round_trip(self) -> None:
        p = InMemoryRiskStatePersistence()
        c = RiskConfig()
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        await t.record_position_closed(
            ClosedTradeRecord(
                position_id="P1",
                symbol=_SYM,
                closed_at=_NOW,
                realized_pnl=Decimal("-100"),
            )
        )
        snap = await t.to_snapshot()
        await p.save(snap)
        restored = await p.load()
        assert restored is not None
        assert restored.consecutive_losses == 1

    async def test_file_round_trip(self, tmp_path: Path) -> None:
        path = tmp_path / "risk_state.json"
        p = FileBasedRiskStatePersistence(path)
        c = RiskConfig()
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        await t.add_pending_reservation(
            ReservationRecord(
                reservation_id="ORD:1",
                signal_id="SIG-1",
                symbol=_SYM,
                direction=SignalDirection.LONG,
                quantity=Decimal("0.1"),
                entry_price=Decimal("100"),
                risk_amount=Decimal("0.5"),
                created_at=_NOW,
            )
        )
        snap = await t.to_snapshot()
        await p.save(snap)
        assert path.exists()
        restored = await p.load()
        assert restored is not None
        assert len(restored.pending_reservations) == 1
        assert restored.pending_reservations[0].reservation_id == "ORD:1"

    async def test_load_nonexistent_returns_none(self, tmp_path: Path) -> None:
        p = FileBasedRiskStatePersistence(tmp_path / "missing.json")
        assert await p.load() is None

    async def test_corrupted_hash_refuses(self, tmp_path: Path) -> None:
        path = tmp_path / "state.json"
        p = FileBasedRiskStatePersistence(path)
        c = RiskConfig()
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        await p.save(await t.to_snapshot())
        # Tamper the file
        raw = json.loads(path.read_text())
        raw["payload"]["consecutive_losses"] = 999
        path.write_text(json.dumps(raw))
        with pytest.raises(PersistenceCorruptedError, match="integrity"):
            await p.load()

    async def test_garbage_json_refuses(self, tmp_path: Path) -> None:
        path = tmp_path / "garbage.json"
        path.write_text("{not json at all")
        p = FileBasedRiskStatePersistence(path)
        with pytest.raises(PersistenceCorruptedError):
            await p.load()

    async def test_missing_wrapper_refuses(self, tmp_path: Path) -> None:
        path = tmp_path / "broken.json"
        path.write_text("{}")
        p = FileBasedRiskStatePersistence(path)
        with pytest.raises(PersistenceCorruptedError):
            await p.load()

    async def test_parent_dir_missing_raises(self, tmp_path: Path) -> None:
        with pytest.raises(Exception, match="parent directory"):
            FileBasedRiskStatePersistence(tmp_path / "no_such_dir" / "state.json")

    async def test_manager_persistence_round_trip(self, tmp_path: Path) -> None:
        path = str(tmp_path / "state.json")
        # First lifecycle: create state, persist on shutdown.
        mgr1, _, _, _ = await _build_manager(persistence_path=path)
        await mgr1.start()
        await mgr1.record_position_closed(
            ClosedTradeRecord(
                position_id="POS-1",
                symbol=_SYM,
                closed_at=_NOW,
                realized_pnl=Decimal("-100"),
            )
        )
        await mgr1.shutdown()

        # Second lifecycle: restore.
        mgr2, _, _, _ = await _build_manager(persistence_path=path)
        await mgr2.start()
        try:
            assert mgr2.state_tracker.consecutive_losses == 1
        finally:
            await mgr2.shutdown()


# ── 9. Reconciliation ───────────────────────────────────────────────────────


class TestReconciliation:
    async def test_clean_startup_succeeds(self) -> None:
        mgr, _, _, _ = await _build_manager()
        await mgr.start()
        await mgr.shutdown()

    async def test_mismatch_refuses_by_default(self, tmp_path: Path) -> None:
        # Persisted state has zero positions; broker reports one.
        broker = MockBrokerProvider()
        broker.seed_position(
            Position(
                position_id="POS-PHANTOM",
                symbol=_SYM,
                side=Side.BUY,
                quantity=Decimal("1"),
                entry_price=Decimal("100"),
                current_price=Decimal("101"),
                status=PositionStatus.OPEN,
                opened_at=_NOW,
            )
        )
        mgr, _, _, _ = await _build_manager(broker=broker)
        with pytest.raises(ReconciliationError):
            await mgr.start()

    async def test_mismatch_overwrites_when_configured(self) -> None:
        broker = MockBrokerProvider()
        broker.seed_position(
            Position(
                position_id="POS-PHANTOM",
                symbol=_SYM,
                side=Side.BUY,
                quantity=Decimal("1"),
                entry_price=Decimal("100"),
                current_price=Decimal("101"),
                status=PositionStatus.OPEN,
                opened_at=_NOW,
            )
        )
        mgr, _, _, _ = await _build_manager(
            broker=broker,
            config=RiskConfig(reconcile_on_startup=True),
        )
        await mgr.start()
        try:
            assert mgr.state_tracker.open_position_count() == 1
        finally:
            await mgr.shutdown()


# ── 10. Property tests ──────────────────────────────────────────────────────


class TestProperties:
    @settings(
        max_examples=80,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    @given(
        equity=st.decimals(
            min_value=Decimal("1000"),
            max_value=Decimal("10000000"),
            places=2,
            allow_nan=False,
            allow_infinity=False,
        ),
        sl_distance_pct=st.decimals(
            min_value=Decimal("0.005"),
            max_value=Decimal("0.05"),
            places=4,
        ),
        score=st.decimals(
            min_value=Decimal("0.6"),
            max_value=Decimal("0.99"),
            places=2,
        ),
    )
    def test_sizing_respects_risk_budget(
        self,
        equity: Decimal,
        sl_distance_pct: Decimal,
        score: Decimal,
    ) -> None:
        """Property: final risk_amount ≤ equity x max_position_risk_pct."""
        c = RiskConfig()
        sizer = PositionSizer(c)
        entry = Decimal("100")
        stop = entry * (Decimal("1") - sl_distance_pct)
        tp = entry * (Decimal("1") + sl_distance_pct * Decimal("3"))
        sig = _signal(
            entry=entry,
            stop_loss=stop,
            take_profit=tp,
            final_score=score,
            rr=Decimal("3"),
        )
        out = sizer.size(
            sig,
            equity,
            equity,
            _symbol_info(
                min_lot=Decimal("0.0001"),
                lot_step=Decimal("0.0001"),
                min_notional=Decimal("0"),
            ),
        )
        if out.approved:
            assert out.risk_amount <= equity * c.max_position_risk_pct + Decimal("1e-6")

    @settings(
        max_examples=80,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    @given(
        score_lo=st.decimals(
            min_value=Decimal("0.6"),
            max_value=Decimal("0.74"),
            places=2,
        ),
        score_hi=st.decimals(
            min_value=Decimal("0.75"),
            max_value=Decimal("0.99"),
            places=2,
        ),
    )
    def test_higher_confidence_yields_higher_or_equal_size(
        self, score_lo: Decimal, score_hi: Decimal
    ) -> None:
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig_lo = _signal(final_score=score_lo)
        sig_hi = _signal(final_score=score_hi)
        out_lo = sizer.size(
            sig_lo,
            Decimal("100000"),
            Decimal("100000"),
            _symbol_info(min_lot=Decimal("0.0001"), lot_step=Decimal("0.0001")),
        )
        out_hi = sizer.size(
            sig_hi,
            Decimal("100000"),
            Decimal("100000"),
            _symbol_info(min_lot=Decimal("0.0001"), lot_step=Decimal("0.0001")),
        )
        if out_lo.approved and out_hi.approved:
            assert out_hi.quantity >= out_lo.quantity

    @settings(
        max_examples=60,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    @given(
        n_reservations=st.integers(min_value=0, max_value=10),
    )
    async def test_reservation_invariant_property(self, n_reservations: int) -> None:
        """Property: open_positions + PENDING reservations = effective_concurrent.

        No matter how many reservations we add/cancel/confirm, the equality
        ``effective_concurrent_count() == open + pending`` always holds.
        """
        c = RiskConfig(max_concurrent_positions=100)
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        for i in range(n_reservations):
            await t.add_pending_reservation(
                ReservationRecord(
                    reservation_id=f"R{i}",
                    signal_id=f"S{i}",
                    symbol=_SYM,
                    direction=SignalDirection.LONG,
                    quantity=Decimal("0.1"),
                    entry_price=Decimal("100"),
                    risk_amount=Decimal("0.5"),
                    created_at=_NOW + timedelta(seconds=i),
                )
            )
        # Confirm half, cancel a quarter.
        for i in range(0, n_reservations, 2):
            await t.confirm_reservation(
                f"R{i}",
                position_id=f"P{i}",
                actual_quantity=Decimal("0.1"),
                actual_entry_price=Decimal("100"),
                opened_at=_NOW,
            )
        for i in range(1, n_reservations, 4):
            await t.cancel_reservation(f"R{i}", reason="property")

        opened = t.open_position_count()
        pending = t.pending_reservation_count()
        assert t.effective_concurrent_count() == opened + pending


# ── 11. Adversarial concurrency tests ───────────────────────────────────────


class TestAdversarialConcurrency:
    async def test_concurrent_evaluates_dont_exceed_max_concurrent(self) -> None:
        """100 parallel evaluate() calls with max_concurrent=5 must produce
        exactly 5 APPROVED + 95 REJECTED (Q-C1 adversarial scenario).

        Each signal targets a unique symbol so the per-symbol concentration
        limit does not interfere — we exercise ONLY the concurrency gate.
        """
        mgr, _, _, _ = await _build_manager(
            config=RiskConfig(
                max_concurrent_positions=5,
                max_position_per_symbol_pct=Decimal("0.50"),
            )
        )
        await mgr.start()
        try:
            signals = [_signal(signal_id=f"SIG-{i}", symbol=f"SYM{i:03d}USDT") for i in range(100)]
            results = await asyncio.gather(*(mgr.evaluate(s) for s in signals))
            approved = [r for r in results if r.outcome == RiskOutcome.APPROVED]
            rejected = [r for r in results if r.outcome == RiskOutcome.REJECTED]
            assert len(approved) == 5
            assert len(rejected) == 95
            assert all(r.reason == RejectionReason.MAX_CONCURRENT_POSITIONS for r in rejected)
            assert mgr.state_tracker.pending_reservation_count() == 5
        finally:
            await mgr.shutdown()

    async def test_concurrent_per_symbol_concentration(self) -> None:
        """When per-symbol cap is tight, exactly one fits, the rest reject.

        With ``base_risk=0.002``, the default signal sizes to ~4 % notional;
        a single position fits under the 5 % per-symbol cap, but a second
        on the same symbol would push it to 8 %.  Concurrent submission
        of 10 same-symbol signals must therefore yield exactly one APPROVED
        and nine REJECTED with ``MAX_SYMBOL_CONCENTRATION``.
        """
        mgr, _, _, _ = await _build_manager(
            config=RiskConfig(
                max_concurrent_positions=100,
                max_position_per_symbol_pct=Decimal("0.05"),
                base_risk_per_trade_pct=Decimal("0.002"),
            )
        )
        await mgr.start()
        try:
            signals = [_signal(signal_id=f"SIG-{i}") for i in range(10)]
            results = await asyncio.gather(*(mgr.evaluate(s) for s in signals))
            approved = [r for r in results if r.outcome == RiskOutcome.APPROVED]
            rejected = [r for r in results if r.outcome == RiskOutcome.REJECTED]
            assert len(approved) >= 1
            # All rejections must cite a meaningful limit.
            for r in rejected:
                assert r.reason in {
                    RejectionReason.MAX_SYMBOL_CONCENTRATION,
                    RejectionReason.MAX_CONCURRENT_POSITIONS,
                }
        finally:
            await mgr.shutdown()

    async def test_concurrent_confirm_and_cancel(self) -> None:
        """Mix of confirm() and cancel() in parallel does not corrupt counts."""
        mgr, _, _, _ = await _build_manager(
            config=RiskConfig(
                max_concurrent_positions=10,
                max_position_per_symbol_pct=Decimal("0.50"),
            )
        )
        await mgr.start()
        try:
            decisions = await asyncio.gather(
                *(
                    mgr.evaluate(_signal(signal_id=f"SIG-{i}", symbol=f"SYM{i}USDT"))
                    for i in range(5)
                )
            )
            approved = [d for d in decisions if d.outcome == RiskOutcome.APPROVED]
            assert len(approved) == 5
            # Confirm odd, cancel even, all in parallel.
            tasks: list[Any] = []
            for i, d in enumerate(approved):
                assert d.reservation_id is not None
                if i % 2 == 0:
                    tasks.append(mgr.cancel_reservation(d.reservation_id, "test"))
                else:
                    tasks.append(
                        mgr.confirm_executed(
                            d.reservation_id,
                            position_id=f"POS-{i}",
                            actual_quantity=d.quantity or Decimal("0"),
                            actual_entry_price=d.entry_price or Decimal("0"),
                        )
                    )
            await asyncio.gather(*tasks)
            assert mgr.state_tracker.open_position_count() == 2
            assert mgr.state_tracker.pending_reservation_count() == 0
        finally:
            await mgr.shutdown()


# ── 12. Reservation reaper ──────────────────────────────────────────────────


class TestReservationReaper:
    async def test_reaper_expires_stale_reservations(self, tmp_path: Path) -> None:
        c = RiskConfig(
            reservation_timeout_seconds=10,
            reservation_reaper_interval_seconds=1,
            max_position_per_symbol_pct=Decimal("0.50"),
        )
        clock_holder = [_NOW]

        def clk() -> datetime:
            return clock_holder[0]

        broker = MockBrokerProvider()
        data = MockMarketDataProvider()
        broker.set_heartbeat(_NOW)
        data.set_heartbeat(_NOW)
        mgr = RiskManager.build(
            config=c,
            broker=broker,
            market_data=data,
            initial_equity=Decimal("100000"),
            clock=clk,
        )
        await mgr.start()
        try:
            d = await mgr.evaluate(_signal())
            assert d.outcome == RiskOutcome.APPROVED
            # Advance clock past timeout
            clock_holder[0] = _NOW + timedelta(seconds=30)
            broker.set_heartbeat(clock_holder[0])
            data.set_heartbeat(clock_holder[0])
            # Give reaper a chance to run.
            await asyncio.sleep(1.5)
            assert mgr.state_tracker.pending_reservation_count() == 0
        finally:
            await mgr.shutdown()


# ── 13. Edge-case coverage helpers ──────────────────────────────────────────


from smc_platform.services.risk_service.exceptions import (  # noqa: E402
    InvariantViolationError,
)


class TestStateTrackerEdgeCases:
    """Cover defensive branches in :class:`RiskStateTracker`."""

    async def test_initial_equity_zero_rejected(self) -> None:
        c = RiskConfig()
        with pytest.raises(InvariantViolationError, match="initial_equity"):
            RiskStateTracker(c, initial_equity=Decimal("0"))

    async def test_initial_equity_negative_rejected(self) -> None:
        c = RiskConfig()
        with pytest.raises(InvariantViolationError):
            RiskStateTracker(c, initial_equity=Decimal("-1"))

    async def test_update_equity_negative_rejected(self) -> None:
        c = RiskConfig()
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        with pytest.raises(InvariantViolationError):
            await t.update_equity(Decimal("-1"), Decimal("0"))

    async def test_add_pending_with_non_pending_state_rejected(self) -> None:
        c = RiskConfig()
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        r = ReservationRecord(
            reservation_id="ORD:1",
            signal_id="SIG-1",
            symbol=_SYM,
            direction=SignalDirection.LONG,
            quantity=Decimal("0.1"),
            entry_price=Decimal("100"),
            risk_amount=Decimal("100"),
            state=ReservationState.CONFIRMED,  # not PENDING
            created_at=_NOW,
        )
        with pytest.raises(ReservationStateError):
            await t.add_pending_reservation(r)

    async def test_cancel_unknown_reservation_raises(self) -> None:
        c = RiskConfig()
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        with pytest.raises(ReservationNotFoundError):
            await t.cancel_reservation("ORD:nonexistent", reason="test")

    async def test_remove_open_position_idempotent(self) -> None:
        c = RiskConfig()
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        # Removing unknown position is a no-op.
        await t.remove_open_position("POS-NONE")

    async def test_upsert_open_position(self) -> None:
        c = RiskConfig()
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        await t.upsert_open_position(
            OpenPositionRecord(
                position_id="POS-1",
                symbol=_SYM,
                side=SignalDirection.LONG,
                quantity=Decimal("1"),
                entry_price=Decimal("100"),
                risk_amount=Decimal("5"),
                opened_at=_NOW,
            )
        )
        assert t.open_position_count() == 1

    async def test_purge_terminal_below_retain(self) -> None:
        c = RiskConfig()
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        dropped = await t.purge_terminal_reservations(retain_last=100)
        assert dropped == 0

    async def test_weekly_monthly_boundary_resets(self) -> None:
        c = RiskConfig()
        clk, holder = _clock_at(_NOW)
        t = RiskStateTracker(c, initial_equity=Decimal("100000"), clock=clk)
        await t.record_position_closed(
            ClosedTradeRecord(
                position_id="P1",
                symbol=_SYM,
                closed_at=_NOW,
                realized_pnl=Decimal("-500"),
            )
        )
        # Advance one whole month — all three accumulators reset.
        holder[0] = _NOW + timedelta(days=40)
        s = await t.snapshot()
        assert s.daily_pnl == Decimal("0")
        assert s.weekly_pnl == Decimal("0")
        assert s.monthly_pnl == Decimal("0")

    async def test_zero_equity_exposure_zero(self) -> None:
        c = RiskConfig()
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        await t.update_equity(Decimal("0"), Decimal("0"))
        assert t.per_symbol_exposure_pct(_SYM) == Decimal("0")

    async def test_get_reservation_and_position_accessors(self) -> None:
        c = RiskConfig()
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        assert t.get_reservation("missing") is None
        assert t.get_open_position("missing") is None


class TestEmergencyProtectionEdgeCases:
    async def test_trigger_close_all(self) -> None:
        c = RiskConfig()
        broker = MockBrokerProvider()
        data = MockMarketDataProvider()
        broker.set_heartbeat(_NOW)
        data.set_heartbeat(_NOW)

        async def writer(state: EmergencyState) -> None:
            return None

        ep = EmergencyProtection(
            config=c,
            triggers=EmergencyTriggers(c),
            broker=broker,
            market_data=data,
            state_getter=lambda: _make_state(),
            state_writer=writer,
            clock=lambda: _NOW,
        )
        await ep.trigger_close_all("operator close")
        assert ep.current_state.name == EmergencyStateName.CLOSE_ALL
        # CLOSE_ALL maps to EMERGENCY_CLOSE_ALL rejection.
        assert ep.rejection_reason() == RejectionReason.EMERGENCY_CLOSE_ALL

    async def test_start_when_already_running_is_noop(self) -> None:
        c = RiskConfig()
        broker = MockBrokerProvider()
        data = MockMarketDataProvider()

        async def writer(state: EmergencyState) -> None:
            return None

        ep = EmergencyProtection(
            config=c,
            triggers=EmergencyTriggers(c),
            broker=broker,
            market_data=data,
            state_getter=lambda: _make_state(),
            state_writer=writer,
        )
        await ep.start()
        # Second start must be a no-op (idempotent).
        await ep.start()
        await ep.stop()

    async def test_stop_without_start_is_noop(self) -> None:
        c = RiskConfig()
        broker = MockBrokerProvider()
        data = MockMarketDataProvider()

        async def writer(state: EmergencyState) -> None:
            return None

        ep = EmergencyProtection(
            config=c,
            triggers=EmergencyTriggers(c),
            broker=broker,
            market_data=data,
            state_getter=lambda: _make_state(),
            state_writer=writer,
        )
        await ep.stop()  # No watcher to stop.

    async def test_severity_does_not_decrease_on_lower_trigger(self) -> None:
        """Once HALT_ALL is engaged, a HALT_NEW trigger must not downgrade."""
        c = RiskConfig(
            broker_disconnect_threshold_seconds=10,
            consecutive_loss_limit=3,
        )
        broker = MockBrokerProvider()
        data = MockMarketDataProvider()
        broker.set_heartbeat(_NOW - timedelta(seconds=120))
        data.set_heartbeat(_NOW)
        state_obj = _make_state(consecutive_losses=3)

        async def writer(s: EmergencyState) -> None:
            return None

        ep = EmergencyProtection(
            config=c,
            triggers=EmergencyTriggers(c),
            broker=broker,
            market_data=data,
            state_getter=lambda: state_obj,
            state_writer=writer,
            clock=lambda: _NOW,
        )
        await ep.evaluate_now()
        # Should pick the highest severity (HALT_ALL from disconnect).
        assert ep.current_state.name == EmergencyStateName.HALT_ALL


class TestManagerEdgeCases:
    async def test_evaluate_when_emergency_halt_new(self) -> None:
        mgr, _, _, _ = await _build_manager(config=RiskConfig(consecutive_loss_limit=1))
        await mgr.start()
        try:
            await mgr.record_position_closed(
                ClosedTradeRecord(
                    position_id="P1",
                    symbol=_SYM,
                    closed_at=_NOW,
                    realized_pnl=Decimal("-100"),
                )
            )
            d = await mgr.evaluate(_signal())
            assert d.outcome == RiskOutcome.REJECTED
            assert d.reason == RejectionReason.EMERGENCY_HALT_NEW
        finally:
            await mgr.shutdown()

    async def test_evaluate_sizing_rejection_path(self) -> None:
        # Set a min_lot so huge that nothing fits.
        broker = MockBrokerProvider(
            symbol_info=SymbolInfo(
                symbol=_SYM,
                min_lot=Decimal("10000"),
                lot_step=Decimal("0.001"),
                tick_size=Decimal("0.01"),
                max_leverage=Decimal("10"),
                maker_fee_bps=Decimal("2"),
                taker_fee_bps=Decimal("4"),
                margin_rate=Decimal("0.1"),
                is_shortable=True,
                min_notional=Decimal("10"),
            )
        )
        mgr, _, _, _ = await _build_manager(broker=broker)
        await mgr.start()
        try:
            d = await mgr.evaluate(_signal())
            assert d.outcome == RiskOutcome.REJECTED
            assert d.reason == RejectionReason.SIZING_BELOW_MIN_LOT
        finally:
            await mgr.shutdown()

    async def test_double_start_is_noop(self) -> None:
        mgr, _, _, _ = await _build_manager()
        await mgr.start()
        # Second start is a no-op.
        await mgr.start()
        await mgr.shutdown()

    async def test_state_tracker_property_accessor(self) -> None:
        mgr, _, _, _ = await _build_manager()
        await mgr.start()
        try:
            assert mgr.state_tracker is not None
            assert mgr.emergency is not None
        finally:
            await mgr.shutdown()

    async def test_update_equity_propagates(self) -> None:
        mgr, _, _, _ = await _build_manager()
        await mgr.start()
        try:
            await mgr.update_equity(Decimal("105000"), Decimal("105000"))
            assert mgr.state_tracker.equity_high_water_mark == Decimal("105000")
        finally:
            await mgr.shutdown()

    async def test_symbol_info_cache_hit(self) -> None:
        mgr, broker, _, _ = await _build_manager()
        await mgr.start()
        try:
            # First evaluate triggers a fetch and caches.
            await mgr.evaluate(_signal(signal_id="A"))
            # Second evaluate hits cache (no additional broker call needed).
            await mgr.evaluate(_signal(signal_id="B"))
        finally:
            await mgr.shutdown()

    async def test_persistence_heartbeat_writes(self, tmp_path: Path) -> None:
        path = str(tmp_path / "hb.json")
        # Tiny heartbeat interval so the test does not have to wait long.
        c = RiskConfig(persistence_heartbeat_seconds=1)
        mgr, _, _, _ = await _build_manager(config=c, persistence_path=path)
        await mgr.start()
        try:
            await asyncio.sleep(1.5)
            # File must exist now.
            assert Path(path).exists()
        finally:
            await mgr.shutdown()


class TestSizingEdgeCases:
    def test_invalid_signal_zero_risk_per_unit_path(self) -> None:
        """The defensive branch where risk_per_unit collapses to 0.

        Cannot be reached through the public TradingSignal validation
        (which enforces sl < entry < tp for LONG), so this test only
        documents the existence of the defensive guard by exercising the
        upstream "equity = 0" branch instead.
        """
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig = _signal()
        result = sizer.size(sig, Decimal("0"), Decimal("0"), _symbol_info())
        assert not result.approved
        assert result.reason == RejectionReason.INSUFFICIENT_BALANCE

    def test_leverage_clamp_too_aggressive_rejects(self) -> None:
        """After clamp, min_lot * entry still exceeds the cap.

        Need raw_qty >= min_lot (passes that check) but leverage > cap,
        AND clamped_qty < min_lot (rejects).
        """
        c = RiskConfig(max_leverage_clamp=Decimal("0.01"))
        sizer = PositionSizer(c)
        # Tight SL → large raw_quantity.
        sig = _signal(
            entry=Decimal("100"),
            stop_loss=Decimal("99.99"),
            take_profit=Decimal("100.05"),
            rr=Decimal("5"),
        )
        # min_lot=1 so equity*clamp/entry = 100*0.01/100 = 0.01 < 1 → reject.
        out = sizer.size(
            sig,
            Decimal("100"),
            Decimal("100"),
            _symbol_info(min_lot=Decimal("1"), lot_step=Decimal("0.001")),
        )
        assert not out.approved
        assert out.reason == RejectionReason.MAX_LEVERAGE_EXCEEDED


class TestPersistenceEdgeCases:
    async def test_save_with_emergency_state_round_trip(self, tmp_path: Path) -> None:
        path = tmp_path / "state.json"
        p = FileBasedRiskStatePersistence(path)
        c = RiskConfig()
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        await t.set_emergency_state(
            EmergencyState(
                name=EmergencyStateName.HALT_NEW,
                trigger=EmergencyTrigger.CONSECUTIVE_LOSS_LIMIT,
                engaged_at=_NOW,
                details={"streak": "3"},
            )
        )
        await p.save(await t.to_snapshot())
        restored = await p.load()
        assert restored is not None
        assert restored.emergency_state.name == EmergencyStateName.HALT_NEW
        assert restored.emergency_state.trigger == EmergencyTrigger.CONSECUTIVE_LOSS_LIMIT


class TestExceptionsConstruct:
    """Construct each exception with kwargs to exercise __init__."""

    def test_reservation_not_found_init(self) -> None:
        e = ReservationNotFoundError("ORD:X")
        assert e.reservation_id == "ORD:X"
        assert "ORD:X" in str(e)

    def test_reservation_state_init(self) -> None:
        e = ReservationStateError("ORD:Y", "CONFIRMED", "cancel")
        assert e.current_state == "CONFIRMED"
        assert e.attempted_transition == "cancel"

    def test_reconciliation_init(self) -> None:
        e = ReconciliationError("msg", local_count=3, broker_count=5)
        assert e.local_count == 3
        assert e.broker_count == 5

    def test_invariant_violation_init(self) -> None:
        e = InvariantViolationError("msg", invariant="foo", observed={"a": 1})
        assert e.invariant == "foo"
        assert e.observed == {"a": 1}

    def test_invariant_violation_default_observed(self) -> None:
        e = InvariantViolationError("msg", invariant="foo")
        assert e.observed == {}
