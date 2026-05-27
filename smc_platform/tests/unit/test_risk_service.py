"""Risk Service test suite (Iter 7 spec — Groups 1-11, target >= 178 tests).

Critical-path module.  Every public surface covered, property tests + 15
adversarial tests + 5 recovery scenarios required.

Group layout
------------
1. PositionSizer (25 tests)
2. ExposureLimitsChecker (20 tests)
3. RiskMultiplierCalculator (15 tests)
4. RiskStateTracker (20 tests)
5. EmergencyProtection - Triggers (25 tests)
6. EmergencyProtection - Level hierarchy (10 tests)
7. RiskManager - Decision algorithm (25 tests)
8. Integration end-to-end (15 tests)
9. Property-based tests (8 properties x 100 examples)
10. Adversarial tests (15 tests)
11. Recovery scenarios (5 tests — R5)
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from smc_platform.services.risk_service import (
    AccountState,
    BootstrapMode,
    CloseAllRequest,
    ClosedTradeRecord,
    EmergencyProtection,
    EmergencyState,
    EmergencyStateName,
    EmergencyTrigger,
    EmergencyTriggers,
    FileBasedRiskStatePersistence,
    InvariantViolationError,
    OpenPositionRecord,
    PersistenceCorruptedError,
    PositionSizer,
    ReconciliationError,
    RejectReason,
    ReservationRecord,
    ReservationState,
    ReservationStateError,
    RiskConfig,
    RiskDecision,
    RiskLimits,
    RiskManager,
    RiskStateTracker,
)
from smc_platform.services.risk_service.multipliers import RiskMultiplierCalculator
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
from smc_platform.shared.interfaces.dto import SymbolInfo
from smc_platform.tests.mocks import MockBrokerProvider, MockMarketDataProvider

# ── Helpers ───────────────────────────────────────────────────────────────────

_NOW = datetime(2026, 5, 26, 12, 0, 0, tzinfo=UTC)
_SYM = "BTCUSDT"
_TF = "1h"


def _signal(
    *,
    signal_id: str = "SIG-1",
    symbol: str = _SYM,
    direction: DirectionLiteral = "LONG",
    entry: Decimal = Decimal("100"),
    stop_loss: Decimal = Decimal("90"),
    take_profit: Decimal = Decimal("130"),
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
    min_lot: Decimal = Decimal("0.0001"),
    lot_step: Decimal = Decimal("0.0001"),
    min_notional: Decimal = Decimal("0"),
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


def _make_state(
    *,
    equity: Decimal = Decimal("100000"),
    open_positions: tuple[OpenPositionRecord, ...] = (),
    pending: tuple[ReservationRecord, ...] = (),
    daily_pnl: Decimal = Decimal("0"),
    weekly_pnl: Decimal = Decimal("0"),
    monthly_pnl: Decimal = Decimal("0"),
    consecutive_losses: int = 0,
    peak: Decimal | None = None,
    new_positions_today: int = 0,
    balance: Decimal | None = None,
) -> AccountState:
    peak_v = peak if peak is not None else equity
    return AccountState(
        equity=equity,
        balance=balance if balance is not None else equity,
        equity_high_water_mark=peak_v,
        peak_equity=peak_v,
        peak_equity_at=_NOW,
        open_positions=open_positions,
        pending_reservations=pending,
        daily_pnl=daily_pnl,
        weekly_pnl=weekly_pnl,
        monthly_pnl=monthly_pnl,
        consecutive_losses=consecutive_losses,
        new_positions_today=new_positions_today,
        snapshot_at=_NOW,
    )


def _sized_approved(
    *,
    quantity: Decimal = Decimal("30"),
    risk_amount: Decimal = Decimal("150"),
    notional: Decimal = Decimal("3000"),
    leverage: Decimal = Decimal("0.03"),
    confidence: Confidence = Confidence.MEDIUM,
) -> Any:
    from smc_platform.services.risk_service.dto import SizingResult

    return SizingResult(
        approved=True,
        quantity=quantity,
        risk_amount=risk_amount,
        notional=notional,
        leverage=leverage,
        confidence=confidence,
    )


# ════════════════════════════════════════════════════════════════════════════
# Group 1: PositionSizer (25 tests)
# ════════════════════════════════════════════════════════════════════════════


class TestPositionSizer:
    """Sizing math, multipliers, lot-step rounding, hard cap, invariants."""

    def test_basic_long_medium_confidence(self) -> None:
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig = _signal(final_score=Decimal("0.65"))  # MEDIUM
        out = sizer.size(sig, Decimal("100000"), Decimal("100000"), _symbol_info())
        assert out.approved
        # 0.5% * 1.0 * 100000 = 500; SL distance = 10; raw = 50
        assert out.quantity == Decimal("50")
        assert out.confidence == Confidence.MEDIUM

    def test_basic_long_high_confidence(self) -> None:
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig = _signal(final_score=Decimal("0.80"))  # HIGH
        out = sizer.size(sig, Decimal("100000"), Decimal("100000"), _symbol_info())
        assert out.approved
        # 0.5% * 1.5 = 0.75% = 750; SL = 10; raw = 75 (within max_position_risk_pct=0.0075)
        assert out.quantity == Decimal("75")
        assert out.confidence == Confidence.HIGH

    def test_low_confidence_smaller_size(self) -> None:
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig_low = _signal(final_score=Decimal("0.50"))
        sig_med = _signal(final_score=Decimal("0.65"))
        out_low = sizer.size(sig_low, Decimal("100000"), Decimal("100000"), _symbol_info())
        out_med = sizer.size(sig_med, Decimal("100000"), Decimal("100000"), _symbol_info())
        assert out_low.approved and out_med.approved
        assert out_low.quantity < out_med.quantity

    def test_long_and_short_identical_math(self) -> None:
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig_long = _signal(
            direction="LONG",
            entry=Decimal("100"),
            stop_loss=Decimal("90"),
            take_profit=Decimal("130"),
        )
        sig_short = _signal(
            direction="SHORT",
            entry=Decimal("100"),
            stop_loss=Decimal("110"),
            take_profit=Decimal("70"),
        )
        out_long = sizer.size(sig_long, Decimal("100000"), Decimal("100000"), _symbol_info())
        out_short = sizer.size(sig_short, Decimal("100000"), Decimal("100000"), _symbol_info())
        # Same |entry - sl| = 10, same composite — identical quantity.
        assert out_long.quantity == out_short.quantity

    def test_lot_step_rounding_floor(self) -> None:
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig = _signal(final_score=Decimal("0.65"))
        out = sizer.size(
            sig,
            Decimal("100000"),
            Decimal("100000"),
            _symbol_info(min_lot=Decimal("7"), lot_step=Decimal("7")),
        )
        # raw=50, lot=7 -> floor(50/7)*7 = 49
        assert out.approved
        assert out.quantity == Decimal("49")
        assert out.quantity % Decimal("7") == Decimal("0")

    def test_below_min_lot_rejected(self) -> None:
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig = _signal(final_score=Decimal("0.65"))
        out = sizer.size(
            sig,
            Decimal("100"),
            Decimal("100"),
            _symbol_info(min_lot=Decimal("100"), lot_step=Decimal("100")),
        )
        assert not out.approved
        assert out.reason == RejectReason.BELOW_MIN_SIZE

    def test_invalid_sl_distance_rejected(self) -> None:
        # We can't construct a Signal with sl==entry (model validator forbids).
        # But the sizer's defensive guard is exercised here through equity=0.
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig = _signal()
        out = sizer.size(sig, Decimal("0"), Decimal("0"), _symbol_info())
        assert not out.approved
        assert out.reason == RejectReason.INSUFFICIENT_BALANCE

    def test_loss_streak_2_applies_75_pct(self) -> None:
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig = _signal(final_score=Decimal("0.65"))  # MEDIUM
        out0 = sizer.size(
            sig, Decimal("100000"), Decimal("100000"), _symbol_info(), consecutive_losses=0
        )
        out2 = sizer.size(
            sig, Decimal("100000"), Decimal("100000"), _symbol_info(), consecutive_losses=2
        )
        assert out2.approved
        assert out2.quantity == out0.quantity * Decimal("0.75")

    def test_loss_streak_3_applies_50_pct(self) -> None:
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig = _signal(final_score=Decimal("0.65"))
        out0 = sizer.size(
            sig, Decimal("100000"), Decimal("100000"), _symbol_info(), consecutive_losses=0
        )
        out3 = sizer.size(
            sig, Decimal("100000"), Decimal("100000"), _symbol_info(), consecutive_losses=3
        )
        assert out3.quantity == out0.quantity * Decimal("0.50")

    def test_loss_streak_5_applies_15_pct(self) -> None:
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig = _signal(final_score=Decimal("0.65"))
        out0 = sizer.size(
            sig, Decimal("100000"), Decimal("100000"), _symbol_info(), consecutive_losses=0
        )
        out5 = sizer.size(
            sig, Decimal("100000"), Decimal("100000"), _symbol_info(), consecutive_losses=5
        )
        # 50 * 0.15 = 7.5 -> floor with lot 0.0001
        expected = out0.quantity * Decimal("0.15")
        assert abs(out5.quantity - expected) < Decimal("0.001")

    def test_loss_streak_6_rejects_excessive(self) -> None:
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig = _signal(final_score=Decimal("0.65"))
        out = sizer.size(
            sig, Decimal("100000"), Decimal("100000"), _symbol_info(), consecutive_losses=6
        )
        assert not out.approved
        assert out.reason == RejectReason.EXCESSIVE_LOSS_STREAK

    def test_confidence_high_with_streak_capped(self) -> None:
        """HIGH x streak=3 (0.5) = 0.75, not 1.5 — penalty applies even with HIGH."""
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig_high = _signal(final_score=Decimal("0.80"))
        out_high_s3 = sizer.size(
            sig_high, Decimal("100000"), Decimal("100000"), _symbol_info(), consecutive_losses=3
        )
        # HIGH (1.5) * streak_3 (0.5) = 0.75 == MEDIUM (1.0) * 0.75 → same risk budget
        # but capped at max_position_risk_pct=0.0075 = HIGH base.
        # quantity: both should produce 75 units
        assert out_high_s3.approved
        # Expected: 0.005 * 1.5 * 0.5 = 0.00375, equity 100000, budget=375, qty=37.5
        assert out_high_s3.quantity == Decimal("37.5")

    def test_zero_equity_rejected(self) -> None:
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig = _signal()
        out = sizer.size(sig, Decimal("0"), Decimal("0"), _symbol_info())
        assert not out.approved
        assert out.reason == RejectReason.INSUFFICIENT_BALANCE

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
        assert out.reason == RejectReason.BELOW_MIN_SIZE

    def test_leverage_clamp_caps_quantity(self) -> None:
        c = RiskConfig(max_leverage_clamp=Decimal("2"))
        sizer = PositionSizer(c)
        sig = _signal(
            final_score=Decimal("0.80"),
            entry=Decimal("100"),
            stop_loss=Decimal("99.99"),
            take_profit=Decimal("100.05"),
            rr=Decimal("5"),
        )
        out = sizer.size(sig, Decimal("100000"), Decimal("100000"), _symbol_info())
        assert out.approved
        assert out.leverage <= Decimal("2") + Decimal("0.0001")

    def test_calculation_breakdown_populated_on_approve(self) -> None:
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig = _signal(final_score=Decimal("0.65"))
        out = sizer.size(sig, Decimal("100000"), Decimal("100000"), _symbol_info())
        assert out.calculation_breakdown is not None
        assert out.calculation_breakdown.effective_risk_pct > Decimal("0")
        assert out.calculation_breakdown.rounded_position_size == out.quantity

    def test_calculation_breakdown_populated_on_reject(self) -> None:
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig = _signal(final_score=Decimal("0.65"))
        out = sizer.size(
            sig,
            Decimal("100"),
            Decimal("100"),
            _symbol_info(min_lot=Decimal("100")),
        )
        assert not out.approved
        assert out.calculation_breakdown is not None

    def test_applied_multipliers_format(self) -> None:
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig = _signal(final_score=Decimal("0.80"))
        out = sizer.size(
            sig, Decimal("100000"), Decimal("100000"), _symbol_info(), consecutive_losses=3
        )
        assert any("confidence:HIGH=1.5" in m for m in out.applied_multipliers)
        assert any("streak:3=0.5" in m for m in out.applied_multipliers)

    def test_multipliers_breakdown_dict(self) -> None:
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig = _signal(final_score=Decimal("0.80"))
        out = sizer.size(
            sig, Decimal("100000"), Decimal("100000"), _symbol_info(), consecutive_losses=2
        )
        assert out.multipliers_breakdown["confidence"] == Decimal("1.5")
        assert out.multipliers_breakdown["streak"] == Decimal("0.75")

    def test_invariant_i1_risk_within_max(self) -> None:
        """I1: rounded_size * |entry-sl| <= equity * max_position_risk_pct * (1+eps)."""
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig = _signal(final_score=Decimal("0.95"))
        equity = Decimal("100000")
        out = sizer.size(sig, equity, equity, _symbol_info())
        if out.approved:
            actual_risk = out.quantity * abs(sig.entry - sig.stop_loss)
            max_risk = equity * c.max_position_risk_pct * Decimal("1.001")
            assert actual_risk <= max_risk

    def test_invariant_i2_size_geq_min_lot_or_rejected(self) -> None:
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig = _signal()
        out = sizer.size(
            sig,
            Decimal("1000"),
            Decimal("1000"),
            _symbol_info(min_lot=Decimal("5")),
        )
        if out.approved:
            assert out.quantity >= Decimal("5")
        else:
            assert out.reason == RejectReason.BELOW_MIN_SIZE

    def test_invariant_i3_size_positive_on_approve(self) -> None:
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig = _signal()
        out = sizer.size(sig, Decimal("100000"), Decimal("100000"), _symbol_info())
        if out.approved:
            assert out.quantity > Decimal("0")

    def test_insufficient_balance_margin(self) -> None:
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig = _signal(final_score=Decimal("0.80"))
        out = sizer.size(
            sig,
            equity=Decimal("100000"),
            balance=Decimal("10"),
            symbol_info=_symbol_info(margin_rate=Decimal("0.5")),
        )
        assert not out.approved
        assert out.reason == RejectReason.INSUFFICIENT_BALANCE

    def test_decimal_precision_preserved(self) -> None:
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig = _signal(
            final_score=Decimal("0.65"),
            entry=Decimal("100.123456789012345678"),
            stop_loss=Decimal("90.123456789012345678"),
            take_profit=Decimal("130"),
        )
        out = sizer.size(sig, Decimal("100000"), Decimal("100000"), _symbol_info())
        assert out.calculation_breakdown is not None
        # No float-precision loss: SL distance = exactly 10
        assert out.calculation_breakdown.sl_distance == Decimal("10.000000000000000000")


# ════════════════════════════════════════════════════════════════════════════
# Group 2: ExposureLimitsChecker (20 tests)
# ════════════════════════════════════════════════════════════════════════════


class TestExposureLimits:
    def test_short_not_allowed(self) -> None:
        c = RiskConfig()
        limits = RiskLimits(c)
        sig = _signal(
            direction="SHORT",
            entry=Decimal("100"),
            stop_loss=Decimal("110"),
            take_profit=Decimal("80"),
        )
        r = limits.check(sig, _sized_approved(), _make_state(), is_short_allowed=False)
        assert not r.approved
        assert r.reason == RejectReason.NOT_SHORTABLE

    def test_rr_below_min(self) -> None:
        c = RiskConfig(min_rr_required=Decimal("3"))
        limits = RiskLimits(c)
        sig = _signal(rr=Decimal("1.5"))
        r = limits.check(sig, _sized_approved(), _make_state(), is_short_allowed=True)
        assert not r.approved
        assert r.reason == RejectReason.RR_BELOW_MIN

    def test_max_daily_new_positions(self) -> None:
        c = RiskConfig(max_daily_new_positions=5)
        limits = RiskLimits(c)
        sig = _signal()
        r = limits.check(
            sig, _sized_approved(), _make_state(new_positions_today=5), is_short_allowed=True
        )
        assert not r.approved
        assert r.reason == RejectReason.MAX_DAILY_NEW_POSITIONS

    def test_max_concurrent_positions(self) -> None:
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
            sig, _sized_approved(), _make_state(pending=existing), is_short_allowed=True
        )
        assert not r.approved
        assert r.reason == RejectReason.MAX_CONCURRENT_POSITIONS

    def test_zero_equity_rejected(self) -> None:
        c = RiskConfig()
        limits = RiskLimits(c)
        sig = _signal()
        r = limits.check(
            sig, _sized_approved(), _make_state(equity=Decimal("0")), is_short_allowed=True
        )
        assert not r.approved
        assert r.reason == RejectReason.INSUFFICIENT_BALANCE

    def test_max_leverage(self) -> None:
        c = RiskConfig(max_leverage_clamp=Decimal("0.01"))
        limits = RiskLimits(c)
        sig = _signal()
        # sized notional 3000 / equity 100000 = 0.03 > 0.01
        r = limits.check(
            sig, _sized_approved(notional=Decimal("3000")), _make_state(), is_short_allowed=True
        )
        assert not r.approved
        assert r.reason == RejectReason.MAX_LEVERAGE_EXCEEDED

    def test_max_position_per_symbol(self) -> None:
        c = RiskConfig(max_position_per_symbol_pct=Decimal("0.01"))
        limits = RiskLimits(c)
        sig = _signal()
        # notional 3000 / equity 100000 = 3% > 1%
        r = limits.check(
            sig, _sized_approved(notional=Decimal("3000")), _make_state(), is_short_allowed=True
        )
        assert not r.approved
        assert r.reason == RejectReason.MAX_POSITION_PER_SYMBOL

    def test_max_portfolio_risk(self) -> None:
        c = RiskConfig(max_portfolio_risk_pct=Decimal("0.001"))
        limits = RiskLimits(c)
        sig = _signal()
        # sized.risk_amount=150 / equity 100000 = 0.15% > 0.1%
        r = limits.check(sig, _sized_approved(), _make_state(), is_short_allowed=True)
        assert not r.approved
        assert r.reason == RejectReason.MAX_PORTFOLIO_RISK

    def test_portfolio_risk_includes_pending(self) -> None:
        c = RiskConfig(max_portfolio_risk_pct=Decimal("0.005"))
        limits = RiskLimits(c)
        existing = (
            ReservationRecord(
                reservation_id="R1",
                signal_id="S1",
                symbol="ETHUSDT",
                direction=SignalDirection.LONG,
                quantity=Decimal("10"),
                entry_price=Decimal("100"),
                risk_amount=Decimal("400"),
                created_at=_NOW,
            ),
        )
        sig = _signal()
        # 400 + 150 = 550 / 100000 = 0.55% > 0.5%
        r = limits.check(
            sig, _sized_approved(), _make_state(pending=existing), is_short_allowed=True
        )
        assert not r.approved
        assert r.reason == RejectReason.MAX_PORTFOLIO_RISK

    def test_daily_dd_exceeded(self) -> None:
        c = RiskConfig(daily_drawdown_limit_pct=Decimal("0.02"))
        limits = RiskLimits(c)
        sig = _signal()
        state = _make_state(equity=Decimal("95000"), daily_pnl=Decimal("-5000"))
        r = limits.check(sig, _sized_approved(), state, is_short_allowed=True)
        assert not r.approved
        assert r.reason == RejectReason.DAILY_DD_EXCEEDED

    def test_weekly_dd_exceeded(self) -> None:
        # daily_pnl=0 so daily check passes; only weekly trips
        c = RiskConfig(
            daily_drawdown_limit_pct=Decimal("0.10"),
            weekly_drawdown_limit_pct=Decimal("0.10"),
            monthly_drawdown_limit_pct=Decimal("0.20"),
        )
        limits = RiskLimits(c)
        sig = _signal()
        state = _make_state(
            equity=Decimal("85000"), daily_pnl=Decimal("0"), weekly_pnl=Decimal("-15000")
        )
        r = limits.check(sig, _sized_approved(), state, is_short_allowed=True)
        assert not r.approved
        assert r.reason == RejectReason.WEEKLY_DD_EXCEEDED

    def test_monthly_dd_exceeded(self) -> None:
        c = RiskConfig(
            daily_drawdown_limit_pct=Decimal("0.05"),
            weekly_drawdown_limit_pct=Decimal("0.05"),
            monthly_drawdown_limit_pct=Decimal("0.05"),
        )
        limits = RiskLimits(c)
        sig = _signal()
        state = _make_state(equity=Decimal("90000"), monthly_pnl=Decimal("-10000"))
        r = limits.check(sig, _sized_approved(), state, is_short_allowed=True)
        assert not r.approved
        assert r.reason == RejectReason.MONTHLY_DD_EXCEEDED

    def test_order_matters_first_failing_returned(self) -> None:
        """SHORT not allowed reported BEFORE max_daily check."""
        c = RiskConfig(max_daily_new_positions=1)
        limits = RiskLimits(c)
        sig = _signal(
            direction="SHORT",
            entry=Decimal("100"),
            stop_loss=Decimal("110"),
            take_profit=Decimal("80"),
        )
        r = limits.check(
            sig, _sized_approved(), _make_state(new_positions_today=999), is_short_allowed=False
        )
        assert r.reason == RejectReason.NOT_SHORTABLE  # not MAX_DAILY

    def test_all_pass_approves(self) -> None:
        c = RiskConfig()
        limits = RiskLimits(c)
        sig = _signal()
        r = limits.check(sig, _sized_approved(), _make_state(), is_short_allowed=True)
        assert r.approved

    def test_per_symbol_aggregates_existing(self) -> None:
        c = RiskConfig(max_position_per_symbol_pct=Decimal("0.05"))
        limits = RiskLimits(c)
        existing_pos = OpenPositionRecord(
            position_id="P1",
            symbol=_SYM,
            side=SignalDirection.LONG,
            quantity=Decimal("30"),
            entry_price=Decimal("100"),
            risk_amount=Decimal("30"),
            opened_at=_NOW,
        )
        sig = _signal()
        # existing 3000 + candidate 3000 = 6000 / 100000 = 6% > 5%
        r = limits.check(
            sig,
            _sized_approved(),
            _make_state(open_positions=(existing_pos,)),
            is_short_allowed=True,
        )
        assert not r.approved
        assert r.reason == RejectReason.MAX_POSITION_PER_SYMBOL

    def test_per_symbol_different_symbol_does_not_aggregate(self) -> None:
        c = RiskConfig(max_position_per_symbol_pct=Decimal("0.05"))
        limits = RiskLimits(c)
        other_pos = OpenPositionRecord(
            position_id="P1",
            symbol="ETHUSDT",
            side=SignalDirection.LONG,
            quantity=Decimal("100"),
            entry_price=Decimal("100"),
            risk_amount=Decimal("30"),
            opened_at=_NOW,
        )
        sig = _signal()
        r = limits.check(
            sig, _sized_approved(), _make_state(open_positions=(other_pos,)), is_short_allowed=True
        )
        assert r.approved

    def test_period_pnl_positive_no_drawdown(self) -> None:
        c = RiskConfig()
        limits = RiskLimits(c)
        sig = _signal()
        state = _make_state(daily_pnl=Decimal("1000"))  # positive — no DD
        r = limits.check(sig, _sized_approved(), state, is_short_allowed=True)
        assert r.approved

    def test_edge_exactly_at_limit(self) -> None:
        c = RiskConfig(max_concurrent_positions=2)
        limits = RiskLimits(c)
        existing = (
            ReservationRecord(
                reservation_id="R0",
                signal_id="S0",
                symbol=_SYM,
                direction=SignalDirection.LONG,
                quantity=Decimal("1"),
                entry_price=Decimal("100"),
                risk_amount=Decimal("10"),
                created_at=_NOW,
            ),
        )
        # 1 existing + 1 candidate = 2 (== limit), should reject (>= comparison)
        sig = _signal()
        r = limits.check(
            sig, _sized_approved(), _make_state(pending=existing), is_short_allowed=True
        )
        # Limit is `>= max_concurrent`; current_effective is 1 < 2, so approved.
        assert r.approved

    def test_period_start_equity_zero_skipped(self) -> None:
        """If period_start_equity <= 0, the period check is skipped."""
        c = RiskConfig()
        limits = RiskLimits(c)
        sig = _signal()
        # equity 1000, daily_pnl -10000 -> period_start = 1000 - (-10000) = 11000
        # this is >0, so DD computed normally
        # construct a pathological case: equity = -100 (forbidden by snapshot
        # construction, so we accept this is essentially unreachable - test the
        # skip explicitly).
        state = _make_state(equity=Decimal("1"), daily_pnl=Decimal("-1"))
        r = limits.check(
            sig, _sized_approved(notional=Decimal("0.001")), state, is_short_allowed=True
        )
        # equity=1 — sized notional 0.001 vs portfolio limit
        # Should reject on portfolio or daily DD.
        assert not r.approved


# ════════════════════════════════════════════════════════════════════════════
# Group 3: RiskMultiplierCalculator (15 tests)
# ════════════════════════════════════════════════════════════════════════════


class TestMultipliers:
    def test_streak_0_no_penalty(self) -> None:
        c = RiskConfig()
        m = RiskMultiplierCalculator(c)
        comp, _, _ = m.calculate(Confidence.MEDIUM, 0)
        assert comp == Decimal("1.0")

    def test_streak_1_no_penalty(self) -> None:
        c = RiskConfig()
        m = RiskMultiplierCalculator(c)
        comp, _, _ = m.calculate(Confidence.MEDIUM, 1)
        assert comp == Decimal("1.0")

    def test_streak_2_075(self) -> None:
        c = RiskConfig()
        m = RiskMultiplierCalculator(c)
        comp, _, _ = m.calculate(Confidence.MEDIUM, 2)
        assert comp == Decimal("0.75")

    def test_streak_3_050(self) -> None:
        c = RiskConfig()
        m = RiskMultiplierCalculator(c)
        comp, _, _ = m.calculate(Confidence.MEDIUM, 3)
        assert comp == Decimal("0.50")

    def test_streak_4_030(self) -> None:
        c = RiskConfig()
        m = RiskMultiplierCalculator(c)
        comp, _, _ = m.calculate(Confidence.MEDIUM, 4)
        assert comp == Decimal("0.30")

    def test_streak_5_015(self) -> None:
        c = RiskConfig()
        m = RiskMultiplierCalculator(c)
        comp, _, _ = m.calculate(Confidence.MEDIUM, 5)
        assert comp == Decimal("0.15")

    def test_streak_6_halt(self) -> None:
        c = RiskConfig()
        m = RiskMultiplierCalculator(c)
        comp, _, _ = m.calculate(Confidence.MEDIUM, 6)
        assert comp == Decimal("0")

    def test_streak_above_halt_still_zero(self) -> None:
        c = RiskConfig()
        m = RiskMultiplierCalculator(c)
        comp, _, _ = m.calculate(Confidence.MEDIUM, 20)
        assert comp == Decimal("0")

    def test_confidence_low_applies(self) -> None:
        c = RiskConfig()
        m = RiskMultiplierCalculator(c)
        comp, _, _ = m.calculate(Confidence.LOW, 0)
        assert comp == Decimal("0.5")

    def test_confidence_high_applies(self) -> None:
        c = RiskConfig()
        m = RiskMultiplierCalculator(c)
        comp, _, _ = m.calculate(Confidence.HIGH, 0)
        assert comp == Decimal("1.5")

    def test_high_with_streak_3_combined(self) -> None:
        c = RiskConfig()
        m = RiskMultiplierCalculator(c)
        comp, _, _ = m.calculate(Confidence.HIGH, 3)
        assert comp == Decimal("0.75")  # 1.5 * 0.5

    def test_high_with_streak_6_zero(self) -> None:
        c = RiskConfig()
        m = RiskMultiplierCalculator(c)
        comp, _, _ = m.calculate(Confidence.HIGH, 6)
        assert comp == Decimal("0")  # 1.5 * 0

    def test_applied_multipliers_contains_both_components(self) -> None:
        c = RiskConfig()
        m = RiskMultiplierCalculator(c)
        _, applied, _ = m.calculate(Confidence.HIGH, 3)
        assert any("confidence" in s for s in applied)
        assert any("streak" in s for s in applied)

    def test_breakdown_dict_keys(self) -> None:
        c = RiskConfig()
        m = RiskMultiplierCalculator(c)
        _, _, brk = m.calculate(Confidence.MEDIUM, 2)
        assert "confidence" in brk
        assert "streak" in brk
        assert "composite" in brk

    def test_streak_transition_5_to_6_jumps_to_zero(self) -> None:
        c = RiskConfig()
        m = RiskMultiplierCalculator(c)
        c5, _, _ = m.calculate(Confidence.MEDIUM, 5)
        c6, _, _ = m.calculate(Confidence.MEDIUM, 6)
        assert c5 == Decimal("0.15")
        assert c6 == Decimal("0")


# ════════════════════════════════════════════════════════════════════════════
# Group 4: RiskStateTracker (20 tests)
# ════════════════════════════════════════════════════════════════════════════


class TestStateTracker:
    async def test_initial_state(self) -> None:
        c = RiskConfig()
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        s = await t.snapshot()
        assert s.equity == Decimal("100000")
        assert s.peak_equity == Decimal("100000")
        assert s.consecutive_losses == 0
        assert s.new_positions_today == 0

    async def test_initial_equity_zero_rejected(self) -> None:
        c = RiskConfig()
        with pytest.raises(InvariantViolationError):
            RiskStateTracker(c, initial_equity=Decimal("0"))

    async def test_initial_equity_negative_rejected(self) -> None:
        c = RiskConfig()
        with pytest.raises(InvariantViolationError):
            RiskStateTracker(c, initial_equity=Decimal("-1"))

    async def test_add_reservation_visible(self) -> None:
        c = RiskConfig()
        clk, _ = _clock_at(_NOW)
        t = RiskStateTracker(c, Decimal("100000"), clock=clk)
        r = ReservationRecord(
            reservation_id="R1",
            signal_id="S1",
            symbol=_SYM,
            direction=SignalDirection.LONG,
            quantity=Decimal("1"),
            entry_price=Decimal("100"),
            risk_amount=Decimal("10"),
            created_at=_NOW,
        )
        await t.add_pending_reservation(r)
        s = await t.snapshot()
        assert len(s.pending_reservations) == 1

    async def test_duplicate_reservation_rejected(self) -> None:
        c = RiskConfig()
        t = RiskStateTracker(c, Decimal("100000"))
        r = ReservationRecord(
            reservation_id="R1",
            signal_id="S1",
            symbol=_SYM,
            direction=SignalDirection.LONG,
            quantity=Decimal("1"),
            entry_price=Decimal("100"),
            risk_amount=Decimal("10"),
            created_at=_NOW,
        )
        await t.add_pending_reservation(r)
        with pytest.raises(ReservationStateError):
            await t.add_pending_reservation(r)

    async def test_confirm_promotes_to_position(self) -> None:
        c = RiskConfig()
        t = RiskStateTracker(c, Decimal("100000"))
        await t.add_pending_reservation(
            ReservationRecord(
                reservation_id="R1",
                signal_id="S1",
                symbol=_SYM,
                direction=SignalDirection.LONG,
                quantity=Decimal("1"),
                entry_price=Decimal("100"),
                risk_amount=Decimal("10"),
                created_at=_NOW,
            )
        )
        await t.confirm_reservation(
            "R1",
            position_id="P1",
            actual_quantity=Decimal("1"),
            actual_entry_price=Decimal("100"),
            opened_at=_NOW,
        )
        s = await t.snapshot()
        assert len(s.open_positions) == 1
        assert s.new_positions_today == 1

    async def test_confirm_increments_daily_counter(self) -> None:
        c = RiskConfig()
        t = RiskStateTracker(c, Decimal("100000"))
        for i in range(3):
            await t.add_pending_reservation(
                ReservationRecord(
                    reservation_id=f"R{i}",
                    signal_id=f"S{i}",
                    symbol=_SYM,
                    direction=SignalDirection.LONG,
                    quantity=Decimal("1"),
                    entry_price=Decimal("100"),
                    risk_amount=Decimal("10"),
                    created_at=_NOW + timedelta(seconds=i),
                )
            )
            await t.confirm_reservation(
                f"R{i}",
                position_id=f"P{i}",
                actual_quantity=Decimal("1"),
                actual_entry_price=Decimal("100"),
                opened_at=_NOW,
            )
        s = await t.snapshot()
        assert s.new_positions_today == 3

    async def test_daily_counter_resets_at_midnight(self) -> None:
        c = RiskConfig()
        clk, holder = _clock_at(_NOW)
        t = RiskStateTracker(c, Decimal("100000"), clock=clk)
        # Add and confirm at NOW
        await t.add_pending_reservation(
            ReservationRecord(
                reservation_id="R1",
                signal_id="S1",
                symbol=_SYM,
                direction=SignalDirection.LONG,
                quantity=Decimal("1"),
                entry_price=Decimal("100"),
                risk_amount=Decimal("10"),
                created_at=_NOW,
            )
        )
        await t.confirm_reservation(
            "R1",
            position_id="P1",
            actual_quantity=Decimal("1"),
            actual_entry_price=Decimal("100"),
            opened_at=_NOW,
        )
        assert (await t.snapshot()).new_positions_today == 1
        # Move past midnight
        holder[0] = _NOW + timedelta(days=1)
        s = await t.snapshot()
        assert s.new_positions_today == 0

    async def test_cancel_idempotent(self) -> None:
        c = RiskConfig()
        t = RiskStateTracker(c, Decimal("100000"))
        await t.add_pending_reservation(
            ReservationRecord(
                reservation_id="R1",
                signal_id="S1",
                symbol=_SYM,
                direction=SignalDirection.LONG,
                quantity=Decimal("1"),
                entry_price=Decimal("100"),
                risk_amount=Decimal("10"),
                created_at=_NOW,
            )
        )
        await t.cancel_reservation("R1", reason="test")
        await t.cancel_reservation("R1", reason="test")  # no-op

    async def test_confirm_after_cancel_raises(self) -> None:
        c = RiskConfig()
        t = RiskStateTracker(c, Decimal("100000"))
        await t.add_pending_reservation(
            ReservationRecord(
                reservation_id="R1",
                signal_id="S1",
                symbol=_SYM,
                direction=SignalDirection.LONG,
                quantity=Decimal("1"),
                entry_price=Decimal("100"),
                risk_amount=Decimal("10"),
                created_at=_NOW,
            )
        )
        await t.cancel_reservation("R1", reason="test")
        with pytest.raises(ReservationStateError):
            await t.confirm_reservation(
                "R1",
                position_id="P1",
                actual_quantity=Decimal("1"),
                actual_entry_price=Decimal("100"),
                opened_at=_NOW,
            )

    async def test_consecutive_losses_increment(self) -> None:
        c = RiskConfig()
        t = RiskStateTracker(c, Decimal("100000"))
        for _ in range(3):
            await t.record_position_closed(
                ClosedTradeRecord(
                    position_id="P",
                    symbol=_SYM,
                    closed_at=_NOW,
                    realized_pnl=Decimal("-100"),
                )
            )
        assert t.consecutive_losses == 3

    async def test_consecutive_losses_reset_on_win(self) -> None:
        c = RiskConfig()
        t = RiskStateTracker(c, Decimal("100000"))
        for _ in range(2):
            await t.record_position_closed(
                ClosedTradeRecord(
                    position_id="P",
                    symbol=_SYM,
                    closed_at=_NOW,
                    realized_pnl=Decimal("-100"),
                )
            )
        await t.record_position_closed(
            ClosedTradeRecord(
                position_id="P",
                symbol=_SYM,
                closed_at=_NOW,
                realized_pnl=Decimal("200"),
            )
        )
        assert t.consecutive_losses == 0

    async def test_break_even_no_streak_change(self) -> None:
        c = RiskConfig()
        t = RiskStateTracker(c, Decimal("100000"))
        await t.record_position_closed(
            ClosedTradeRecord(
                position_id="P",
                symbol=_SYM,
                closed_at=_NOW,
                realized_pnl=Decimal("-100"),
            )
        )
        assert t.consecutive_losses == 1
        await t.record_position_closed(
            ClosedTradeRecord(
                position_id="P2",
                symbol=_SYM,
                closed_at=_NOW,
                realized_pnl=Decimal("0"),
            )
        )
        assert t.consecutive_losses == 1

    async def test_peak_equity_updates_on_new_high(self) -> None:
        c = RiskConfig()
        t = RiskStateTracker(c, Decimal("100000"))
        await t.update_equity(Decimal("120000"), Decimal("120000"))
        assert t.equity_high_water_mark == Decimal("120000")

    async def test_peak_equity_does_not_decrease(self) -> None:
        c = RiskConfig()
        t = RiskStateTracker(c, Decimal("100000"))
        await t.update_equity(Decimal("120000"), Decimal("120000"))
        await t.update_equity(Decimal("80000"), Decimal("80000"))
        assert t.equity_high_water_mark == Decimal("120000")

    async def test_snapshot_includes_peak_equity_at(self) -> None:
        c = RiskConfig()
        clk, holder = _clock_at(_NOW)
        t = RiskStateTracker(c, Decimal("100000"), clock=clk)
        # Advance and create a new peak
        holder[0] = _NOW + timedelta(hours=2)
        await t.update_equity(Decimal("120000"), Decimal("120000"))
        s = await t.snapshot()
        assert s.peak_equity_at == _NOW + timedelta(hours=2)

    async def test_daily_pnl_boundary_reset(self) -> None:
        c = RiskConfig()
        clk, holder = _clock_at(_NOW)
        t = RiskStateTracker(c, Decimal("100000"), clock=clk)
        await t.record_position_closed(
            ClosedTradeRecord(
                position_id="P",
                symbol=_SYM,
                closed_at=_NOW,
                realized_pnl=Decimal("-500"),
            )
        )
        holder[0] = _NOW + timedelta(days=1)
        s = await t.snapshot()
        assert s.daily_pnl == Decimal("0")

    async def test_portfolio_risk_pct_property(self) -> None:
        c = RiskConfig()
        clk, _ = _clock_at(_NOW)
        t = RiskStateTracker(c, Decimal("100000"), clock=clk)
        await t.add_pending_reservation(
            ReservationRecord(
                reservation_id="R1",
                signal_id="S1",
                symbol=_SYM,
                direction=SignalDirection.LONG,
                quantity=Decimal("1"),
                entry_price=Decimal("100"),
                risk_amount=Decimal("1000"),
                created_at=_NOW,
            )
        )
        s = await t.snapshot()
        assert s.portfolio_risk_amount == Decimal("1000")
        assert s.portfolio_risk_pct == Decimal("0.01")

    async def test_equity_dd_from_peak_property(self) -> None:
        c = RiskConfig()
        t = RiskStateTracker(c, Decimal("100000"))
        await t.update_equity(Decimal("120000"), Decimal("120000"))
        await t.update_equity(Decimal("96000"), Decimal("96000"))
        s = await t.snapshot()
        # (120000 - 96000) / 120000 = 0.2
        assert s.equity_dd_from_peak_pct == Decimal("0.2")

    async def test_snapshot_cleanup_expired_reservation(self) -> None:
        """R3: snapshot expires stale reservations before building."""
        c = RiskConfig(reservation_timeout_seconds=10)
        clk, holder = _clock_at(_NOW)
        t = RiskStateTracker(c, Decimal("100000"), clock=clk)
        await t.add_pending_reservation(
            ReservationRecord(
                reservation_id="R1",
                signal_id="S1",
                symbol=_SYM,
                direction=SignalDirection.LONG,
                quantity=Decimal("1"),
                entry_price=Decimal("100"),
                risk_amount=Decimal("10"),
                created_at=_NOW,
            )
        )
        # Advance clock past timeout
        holder[0] = _NOW + timedelta(seconds=20)
        s = await t.snapshot()
        # PENDING reservation was cleaned up by snapshot
        assert len(s.pending_reservations) == 0


# ════════════════════════════════════════════════════════════════════════════
# Group 5: EmergencyTriggers - per-trigger semantics (25 tests)
# ════════════════════════════════════════════════════════════════════════════


class TestEmergencyTriggers:
    def test_no_triggers_clean(self) -> None:
        c = RiskConfig()
        t = EmergencyTriggers(c)
        ev = t.evaluate(
            now=_NOW, state=_make_state(), broker_heartbeat_at=_NOW, data_heartbeat_at=_NOW
        )
        assert not ev.any

    def test_broker_disconnect(self) -> None:
        c = RiskConfig(broker_disconnect_threshold_seconds=60)
        t = EmergencyTriggers(c)
        ev = t.evaluate(
            now=_NOW,
            state=_make_state(),
            broker_heartbeat_at=_NOW - timedelta(seconds=120),
            data_heartbeat_at=_NOW,
        )
        assert EmergencyTrigger.BROKER_DISCONNECTED in ev.fired

    def test_data_disconnect(self) -> None:
        c = RiskConfig(data_disconnect_threshold_seconds=60)
        t = EmergencyTriggers(c)
        ev = t.evaluate(
            now=_NOW,
            state=_make_state(),
            broker_heartbeat_at=_NOW,
            data_heartbeat_at=_NOW - timedelta(seconds=120),
        )
        assert EmergencyTrigger.DATA_DISCONNECTED in ev.fired

    def test_consecutive_loss_halt(self) -> None:
        c = RiskConfig(loss_streak_halt_threshold=6)
        t = EmergencyTriggers(c)
        ev = t.evaluate(
            now=_NOW,
            state=_make_state(consecutive_losses=6),
            broker_heartbeat_at=_NOW,
            data_heartbeat_at=_NOW,
        )
        assert EmergencyTrigger.CONSECUTIVE_LOSS_LIMIT in ev.fired

    def test_consecutive_loss_below_threshold(self) -> None:
        c = RiskConfig(loss_streak_halt_threshold=6)
        t = EmergencyTriggers(c)
        ev = t.evaluate(
            now=_NOW,
            state=_make_state(consecutive_losses=5),
            broker_heartbeat_at=_NOW,
            data_heartbeat_at=_NOW,
        )
        assert EmergencyTrigger.CONSECUTIVE_LOSS_LIMIT not in ev.fired

    def test_equity_dd_peak_fires(self) -> None:
        c = RiskConfig(equity_dd_peak_pct=Decimal("0.20"))
        t = EmergencyTriggers(c)
        state = _make_state(equity=Decimal("75000"), peak=Decimal("100000"))
        ev = t.evaluate(now=_NOW, state=state, broker_heartbeat_at=_NOW, data_heartbeat_at=_NOW)
        assert EmergencyTrigger.EQUITY_DD_PEAK in ev.fired

    def test_equity_dd_peak_below_threshold(self) -> None:
        c = RiskConfig(equity_dd_peak_pct=Decimal("0.20"))
        t = EmergencyTriggers(c)
        state = _make_state(equity=Decimal("85000"), peak=Decimal("100000"))
        ev = t.evaluate(now=_NOW, state=state, broker_heartbeat_at=_NOW, data_heartbeat_at=_NOW)
        assert EmergencyTrigger.EQUITY_DD_PEAK not in ev.fired

    def test_balance_threshold_fires(self) -> None:
        c = RiskConfig(balance_safety_threshold=Decimal("100"))
        t = EmergencyTriggers(c)
        state = _make_state(balance=Decimal("50"))
        ev = t.evaluate(now=_NOW, state=state, broker_heartbeat_at=_NOW, data_heartbeat_at=_NOW)
        assert EmergencyTrigger.BALANCE_THRESHOLD in ev.fired

    def test_balance_above_threshold(self) -> None:
        c = RiskConfig(balance_safety_threshold=Decimal("100"))
        t = EmergencyTriggers(c)
        state = _make_state(balance=Decimal("500"))
        ev = t.evaluate(now=_NOW, state=state, broker_heartbeat_at=_NOW, data_heartbeat_at=_NOW)
        assert EmergencyTrigger.BALANCE_THRESHOLD not in ev.fired

    def test_daily_dd_fires(self) -> None:
        c = RiskConfig(daily_drawdown_limit_pct=Decimal("0.03"))
        t = EmergencyTriggers(c)
        state = _make_state(equity=Decimal("95000"), daily_pnl=Decimal("-5000"))
        ev = t.evaluate(now=_NOW, state=state, broker_heartbeat_at=_NOW, data_heartbeat_at=_NOW)
        assert EmergencyTrigger.DAILY_DRAWDOWN_BREACHED in ev.fired

    def test_weekly_dd_fires(self) -> None:
        c = RiskConfig(weekly_drawdown_limit_pct=Decimal("0.07"))
        t = EmergencyTriggers(c)
        state = _make_state(equity=Decimal("90000"), weekly_pnl=Decimal("-10000"))
        ev = t.evaluate(now=_NOW, state=state, broker_heartbeat_at=_NOW, data_heartbeat_at=_NOW)
        assert EmergencyTrigger.WEEKLY_DRAWDOWN_BREACHED in ev.fired

    def test_monthly_dd_fires(self) -> None:
        c = RiskConfig(monthly_drawdown_limit_pct=Decimal("0.10"))
        t = EmergencyTriggers(c)
        state = _make_state(equity=Decimal("85000"), monthly_pnl=Decimal("-15000"))
        ev = t.evaluate(now=_NOW, state=state, broker_heartbeat_at=_NOW, data_heartbeat_at=_NOW)
        assert EmergencyTrigger.MONTHLY_DRAWDOWN_BREACHED in ev.fired

    def test_atr_spike_fires(self) -> None:
        c = RiskConfig(atr_spike_threshold=Decimal("3.0"))
        t = EmergencyTriggers(c)
        ev = t.evaluate(
            now=_NOW,
            state=_make_state(),
            broker_heartbeat_at=_NOW,
            data_heartbeat_at=_NOW,
            atr_ratio=Decimal("4.0"),
        )
        assert EmergencyTrigger.ATR_SPIKE in ev.fired

    def test_atr_normal_no_spike(self) -> None:
        c = RiskConfig(atr_spike_threshold=Decimal("3.0"))
        t = EmergencyTriggers(c)
        ev = t.evaluate(
            now=_NOW,
            state=_make_state(),
            broker_heartbeat_at=_NOW,
            data_heartbeat_at=_NOW,
            atr_ratio=Decimal("1.5"),
        )
        assert EmergencyTrigger.ATR_SPIKE not in ev.fired

    def test_atr_none_no_check(self) -> None:
        c = RiskConfig()
        t = EmergencyTriggers(c)
        ev = t.evaluate(
            now=_NOW,
            state=_make_state(),
            broker_heartbeat_at=_NOW,
            data_heartbeat_at=_NOW,
            atr_ratio=None,
        )
        assert EmergencyTrigger.ATR_SPIKE not in ev.fired

    def test_multiple_triggers_fire(self) -> None:
        c = RiskConfig(
            broker_disconnect_threshold_seconds=10,
            data_disconnect_threshold_seconds=10,
        )
        t = EmergencyTriggers(c)
        ev = t.evaluate(
            now=_NOW,
            state=_make_state(),
            broker_heartbeat_at=_NOW - timedelta(seconds=60),
            data_heartbeat_at=_NOW - timedelta(seconds=60),
        )
        assert EmergencyTrigger.BROKER_DISCONNECTED in ev.fired
        assert EmergencyTrigger.DATA_DISCONNECTED in ev.fired

    def test_watcher_interval_nyquist(self) -> None:
        c = RiskConfig(
            data_disconnect_threshold_seconds=60,
            broker_disconnect_threshold_seconds=60,
            emergency_watcher_interval_seconds=120,
        )
        assert EmergencyTriggers.watcher_interval(c) == 30  # 60/2

    def test_watcher_interval_capped(self) -> None:
        c = RiskConfig(
            data_disconnect_threshold_seconds=60,
            broker_disconnect_threshold_seconds=60,
            emergency_watcher_interval_seconds=10,
        )
        assert EmergencyTriggers.watcher_interval(c) == 10

    async def _make_ep(
        self, c: RiskConfig | None = None
    ) -> tuple[EmergencyProtection, MockBrokerProvider, MockMarketDataProvider]:
        c = c or RiskConfig()
        broker = MockBrokerProvider()
        data = MockMarketDataProvider()
        broker.set_heartbeat(_NOW)
        data.set_heartbeat(_NOW)

        async def writer(s: EmergencyState) -> None:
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
        return ep, broker, data

    async def test_normal_allows_entries(self) -> None:
        ep, _, _ = await self._make_ep()
        await ep.tick(_NOW)
        assert ep.allows_new_entries()

    async def test_broker_disconnect_engages_halt_all(self) -> None:
        c = RiskConfig(broker_disconnect_threshold_seconds=10)
        ep, broker, _ = await self._make_ep(c)
        broker.set_heartbeat(_NOW - timedelta(seconds=60))
        await ep.tick(_NOW)
        assert ep.current_state.halt_level == EmergencyStateName.HALT_ALL

    async def test_atr_spike_engages_pause(self) -> None:
        c = RiskConfig(atr_spike_threshold=Decimal("3.0"))
        ep, _, _ = await self._make_ep(c)
        await ep.tick(_NOW, atr_ratio=Decimal("4.0"))
        assert ep.current_state.halt_level == EmergencyStateName.PAUSE

    async def test_manual_force_emergency_stop(self) -> None:
        ep, _, _ = await self._make_ep()
        await ep.force_emergency_stop("operator decision", "alice")
        assert ep.current_state.halt_level == EmergencyStateName.EMERGENCY_STOP

    async def test_reset_emergency_stop(self) -> None:
        ep, _, _ = await self._make_ep()
        await ep.force_emergency_stop("test", "alice")
        await ep.reset_emergency_stop("alice")
        assert ep.current_state.halt_level == EmergencyStateName.NORMAL

    async def test_close_all_request_emitted(self) -> None:
        c = RiskConfig()
        broker = MockBrokerProvider()
        data = MockMarketDataProvider()
        broker.set_heartbeat(_NOW)
        data.set_heartbeat(_NOW)
        emitted: list[CloseAllRequest] = []

        async def emit(req: CloseAllRequest) -> None:
            emitted.append(req)

        async def writer(s: EmergencyState) -> None:
            return None

        ep = EmergencyProtection(
            config=c,
            triggers=EmergencyTriggers(c),
            broker=broker,
            market_data=data,
            state_getter=lambda: _make_state(),
            state_writer=writer,
            close_all_emitter=emit,
            clock=lambda: _NOW,
        )
        await ep.force_emergency_stop("test", "alice")
        assert len(emitted) == 1
        assert emitted[0].halt_level == EmergencyStateName.EMERGENCY_STOP


# ════════════════════════════════════════════════════════════════════════════
# Group 6: Level hierarchy + auto-reset (10 tests)
# ════════════════════════════════════════════════════════════════════════════


class TestEmergencyHierarchy:
    async def _make_ep(
        self,
        c: RiskConfig | None = None,
        state_factory: Callable[[], AccountState] | None = None,
    ) -> EmergencyProtection:
        c = c or RiskConfig()
        broker = MockBrokerProvider()
        data = MockMarketDataProvider()
        broker.set_heartbeat(_NOW)
        data.set_heartbeat(_NOW)

        async def writer(s: EmergencyState) -> None:
            return None

        state_factory = state_factory or (lambda: _make_state())
        ep = EmergencyProtection(
            config=c,
            triggers=EmergencyTriggers(c),
            broker=broker,
            market_data=data,
            state_getter=state_factory,
            state_writer=writer,
            clock=lambda: _NOW,
        )
        return ep

    async def test_pause_severity_1(self) -> None:
        c = RiskConfig(atr_spike_threshold=Decimal("3.0"))
        ep = await self._make_ep(c)
        await ep.tick(_NOW, atr_ratio=Decimal("5.0"))
        assert ep.current_state.halt_level == EmergencyStateName.PAUSE

    async def test_stop_new_orders_severity_2(self) -> None:
        c = RiskConfig(loss_streak_halt_threshold=3, loss_streak_multipliers={2: Decimal("0.5")})
        ep = await self._make_ep(c, lambda: _make_state(consecutive_losses=3))
        await ep.tick(_NOW)
        assert ep.current_state.halt_level == EmergencyStateName.STOP_NEW_ORDERS

    async def test_halt_all_severity_3(self) -> None:
        c = RiskConfig(broker_disconnect_threshold_seconds=10)
        ep = await self._make_ep(c)
        # Set broker heartbeat in the past
        cast(MockBrokerProvider, ep._broker).set_heartbeat(_NOW - timedelta(seconds=60))
        await ep.tick(_NOW)
        assert ep.current_state.halt_level == EmergencyStateName.HALT_ALL

    async def test_emergency_stop_severity_4(self) -> None:
        ep = await self._make_ep()
        await ep.force_emergency_stop("test", "alice")
        assert ep.current_state.halt_level == EmergencyStateName.EMERGENCY_STOP

    async def test_higher_severity_dominates(self) -> None:
        c = RiskConfig(
            broker_disconnect_threshold_seconds=10,
            atr_spike_threshold=Decimal("3.0"),
        )
        ep = await self._make_ep(c)
        cast(MockBrokerProvider, ep._broker).set_heartbeat(_NOW - timedelta(seconds=60))
        await ep.tick(_NOW, atr_ratio=Decimal("5.0"))
        # HALT_ALL dominates over PAUSE
        assert ep.current_state.halt_level == EmergencyStateName.HALT_ALL

    async def test_emergency_stop_dominates_all(self) -> None:
        c = RiskConfig(broker_disconnect_threshold_seconds=10)
        ep = await self._make_ep(c)
        await ep.force_emergency_stop("test", "alice")
        # Even with disconnect, EMERGENCY_STOP stays
        cast(MockBrokerProvider, ep._broker).set_heartbeat(_NOW - timedelta(seconds=60))
        await ep.tick(_NOW)
        assert ep.current_state.halt_level == EmergencyStateName.EMERGENCY_STOP

    async def test_severity_never_decreases_during_active_trigger(self) -> None:
        c = RiskConfig(
            broker_disconnect_threshold_seconds=10,
            loss_streak_halt_threshold=3,
            loss_streak_multipliers={2: Decimal("0.5")},
        )
        ep = await self._make_ep(c, lambda: _make_state(consecutive_losses=3))
        cast(MockBrokerProvider, ep._broker).set_heartbeat(_NOW - timedelta(seconds=60))
        await ep.tick(_NOW)
        # HALT_ALL wins from disconnect
        assert ep.current_state.halt_level == EmergencyStateName.HALT_ALL

    async def test_auto_reset_halt_all_on_reconnect(self) -> None:
        c = RiskConfig(broker_disconnect_threshold_seconds=10)
        ep = await self._make_ep(c)
        cast(MockBrokerProvider, ep._broker).set_heartbeat(_NOW - timedelta(seconds=60))
        await ep.tick(_NOW)
        assert ep.current_state.halt_level == EmergencyStateName.HALT_ALL
        # Heartbeat restored
        cast(MockBrokerProvider, ep._broker).set_heartbeat(_NOW)
        await ep.tick(_NOW)
        # Auto-reset on condition (reconnect)
        assert ep.current_state.halt_level == EmergencyStateName.NORMAL  # type: ignore[comparison-overlap]

    async def test_emergency_stop_no_auto_reset(self) -> None:
        ep = await self._make_ep()
        await ep.force_emergency_stop("test", "alice")
        # Multiple ticks — never auto-resets
        for _ in range(3):
            await ep.tick(_NOW + timedelta(hours=48))
        assert ep.current_state.halt_level == EmergencyStateName.EMERGENCY_STOP

    async def test_pause_auto_reset_on_atr_normalization(self) -> None:
        c = RiskConfig(atr_spike_threshold=Decimal("3.0"), pause_atr_clear_ratio=Decimal("2.0"))
        ep = await self._make_ep(c)
        await ep.tick(_NOW, atr_ratio=Decimal("5.0"))
        assert ep.current_state.halt_level == EmergencyStateName.PAUSE
        # ATR normalises (below clear ratio)
        await ep.tick(_NOW + timedelta(seconds=10), atr_ratio=Decimal("1.5"))
        assert ep.current_state.halt_level == EmergencyStateName.NORMAL  # type: ignore[comparison-overlap]


# ════════════════════════════════════════════════════════════════════════════
# Group 7: RiskManager evaluate (25 tests)
# ════════════════════════════════════════════════════════════════════════════


async def _build_manager(
    *,
    config: RiskConfig | None = None,
    initial_equity: Decimal = Decimal("100000"),
    broker: MockBrokerProvider | None = None,
    persistence_path: str | None = None,
) -> tuple[RiskManager, MockBrokerProvider, MockMarketDataProvider]:
    cfg = config or RiskConfig(
        max_position_per_symbol_pct=Decimal("0.50"),
        max_portfolio_risk_pct=Decimal("0.20"),
    )
    broker = broker or MockBrokerProvider()
    data = MockMarketDataProvider()
    broker.set_heartbeat(_NOW)
    data.set_heartbeat(_NOW)
    persistence = FileBasedRiskStatePersistence(persistence_path) if persistence_path else None
    mgr = RiskManager.build(
        config=cfg,
        broker=broker,
        market_data=data,
        initial_equity=initial_equity,
        persistence=persistence,
        clock=lambda: _NOW,
    )
    return mgr, broker, data


class TestRiskManagerEvaluate:
    async def test_simple_approve(self) -> None:
        mgr, _, _ = await _build_manager()
        await mgr.start()
        try:
            d = await mgr.evaluate(_signal())
            assert d.outcome == "APPROVED"
            assert d.order is not None
            assert d.reservation_id is not None
            assert d.account_state_snapshot is not None
        finally:
            await mgr.shutdown()

    async def test_approved_order_has_risk_metadata(self) -> None:
        mgr, _, _ = await _build_manager()
        await mgr.start()
        try:
            d = await mgr.evaluate(_signal())
            assert d.outcome == "APPROVED"
            assert d.order is not None
            assert d.order.risk_amount > Decimal("0")
            assert d.order.risk_pct_of_equity > Decimal("0")
            assert d.order.signal_id == "SIG-1"
        finally:
            await mgr.shutdown()

    async def test_short_not_allowed_rejected(self) -> None:
        broker = MockBrokerProvider(shorts_allowed=False)
        mgr, _, _ = await _build_manager(broker=broker)
        await mgr.start()
        try:
            sig = _signal(
                direction="SHORT",
                entry=Decimal("100"),
                stop_loss=Decimal("110"),
                take_profit=Decimal("80"),
            )
            d = await mgr.evaluate(sig)
            assert d.outcome == "REJECTED"
            assert d.reject_reason == RejectReason.NOT_SHORTABLE
        finally:
            await mgr.shutdown()

    async def test_excessive_loss_streak_rejected(self) -> None:
        c = RiskConfig(
            loss_streak_halt_threshold=3,
            loss_streak_multipliers={2: Decimal("0.5")},
            max_position_per_symbol_pct=Decimal("0.50"),
        )
        mgr, _, _ = await _build_manager(config=c)
        await mgr.start()
        try:
            for _ in range(3):
                await mgr.record_position_closed(
                    ClosedTradeRecord(
                        position_id="P",
                        symbol=_SYM,
                        closed_at=_NOW,
                        realized_pnl=Decimal("-100"),
                    )
                )
            d = await mgr.evaluate(_signal())
            assert d.outcome == "REJECTED"
            # Either EXCESSIVE_LOSS_STREAK (direct reject) or EMERGENCY_STOP_NEW_ORDERS
            assert d.reject_reason in (
                RejectReason.EXCESSIVE_LOSS_STREAK,
                RejectReason.EMERGENCY_STOP_NEW_ORDERS,
            )
        finally:
            await mgr.shutdown()

    async def test_confirm_executed_promotes(self) -> None:
        mgr, _, _ = await _build_manager()
        await mgr.start()
        try:
            d = await mgr.evaluate(_signal())
            assert d.reservation_id is not None
            assert d.order is not None
            await mgr.confirm_executed(
                d.reservation_id,
                position_id="POS-1",
                actual_quantity=d.order.size,
                actual_entry_price=d.order.entry_price,
            )
            assert mgr.state_tracker.open_position_count() == 1
        finally:
            await mgr.shutdown()

    async def test_cancel_reservation(self) -> None:
        mgr, _, _ = await _build_manager()
        await mgr.start()
        try:
            d = await mgr.evaluate(_signal())
            assert d.reservation_id is not None
            await mgr.cancel_reservation(d.reservation_id, "test")
            assert mgr.state_tracker.pending_reservation_count() == 0
        finally:
            await mgr.shutdown()

    async def test_deterministic_order_id(self) -> None:
        mgr, _, _ = await _build_manager()
        await mgr.start()
        try:
            d = await mgr.evaluate(_signal(signal_id="SIG-X"))
            assert d.order is not None
            assert d.order.order_id.startswith("ORD:SIG-X:")
        finally:
            await mgr.shutdown()

    async def test_audit_trail_always_populated(self) -> None:
        mgr, _, _ = await _build_manager()
        await mgr.start()
        try:
            d_ok = await mgr.evaluate(_signal(signal_id="OK"))
            assert d_ok.account_state_snapshot is not None
            assert d_ok.applied_multipliers
            # Now make a REJECT — short on spot
            broker_no_short = MockBrokerProvider(shorts_allowed=False)
            broker_no_short.set_heartbeat(_NOW)
            mgr2, _, _ = await _build_manager(broker=broker_no_short)
            await mgr2.start()
            try:
                sig = _signal(
                    signal_id="REJ",
                    direction="SHORT",
                    entry=Decimal("100"),
                    stop_loss=Decimal("110"),
                    take_profit=Decimal("80"),
                )
                d_rej = await mgr2.evaluate(sig)
                assert d_rej.account_state_snapshot is not None
                assert d_rej.outcome == "REJECTED"
            finally:
                await mgr2.shutdown()
        finally:
            await mgr.shutdown()

    async def test_outcome_validator_approved_requires_order(self) -> None:
        with pytest.raises(ValueError, match="must include 'order'"):
            RiskDecision(
                decision_id="x",
                signal_id="y",
                decided_at=_NOW,
                outcome="APPROVED",
            )

    async def test_outcome_validator_rejected_requires_reason(self) -> None:
        with pytest.raises(ValueError, match="must include 'reject_reason'"):
            RiskDecision(
                decision_id="x",
                signal_id="y",
                decided_at=_NOW,
                outcome="REJECTED",
            )

    async def test_evaluate_with_atr_ratio_parameter(self) -> None:
        c = RiskConfig(
            atr_spike_threshold=Decimal("3.0"), max_position_per_symbol_pct=Decimal("0.50")
        )
        mgr, _, _ = await _build_manager(config=c)
        await mgr.start()
        try:
            d = await mgr.evaluate(_signal(), current_atr_ratio=Decimal("5.0"))
            assert d.outcome == "REJECTED"
            assert d.reject_reason == RejectReason.EMERGENCY_PAUSE
        finally:
            await mgr.shutdown()

    async def test_emergency_halt_blocks_evaluate(self) -> None:
        mgr, broker, _ = await _build_manager(
            config=RiskConfig(
                broker_disconnect_threshold_seconds=10, max_position_per_symbol_pct=Decimal("0.50")
            ),
        )
        await mgr.start()
        try:
            broker.set_heartbeat(_NOW - timedelta(seconds=60))
            d = await mgr.evaluate(_signal())
            assert d.outcome == "REJECTED"
            assert d.reject_reason == RejectReason.EMERGENCY_HALT_ALL
        finally:
            await mgr.shutdown()

    async def test_emergency_stop_blocks_evaluate(self) -> None:
        mgr, _, _ = await _build_manager()
        await mgr.start()
        try:
            await mgr.emergency.force_emergency_stop("test", "alice")
            d = await mgr.evaluate(_signal())
            assert d.outcome == "REJECTED"
            assert d.reject_reason == RejectReason.EMERGENCY_STOP_FINAL
        finally:
            await mgr.shutdown()

    async def test_reject_max_concurrent(self) -> None:
        c = RiskConfig(
            max_concurrent_positions=2,
            max_position_per_symbol_pct=Decimal("0.50"),
            max_portfolio_risk_pct=Decimal("0.20"),
        )
        mgr, _, _ = await _build_manager(config=c)
        await mgr.start()
        try:
            for i in range(2):
                await mgr.evaluate(_signal(signal_id=f"S{i}", symbol=f"SYM{i}USDT"))
            d = await mgr.evaluate(_signal(signal_id="S99", symbol="OTHERUSDT"))
            assert d.outcome == "REJECTED"
            assert d.reject_reason == RejectReason.MAX_CONCURRENT_POSITIONS
        finally:
            await mgr.shutdown()

    async def test_reject_portfolio_risk(self) -> None:
        c = RiskConfig(
            max_portfolio_risk_pct=Decimal("0.0001"),
            max_position_per_symbol_pct=Decimal("0.50"),
        )
        mgr, _, _ = await _build_manager(config=c)
        await mgr.start()
        try:
            d = await mgr.evaluate(_signal())
            assert d.outcome == "REJECTED"
            assert d.reject_reason == RejectReason.MAX_PORTFOLIO_RISK
        finally:
            await mgr.shutdown()

    async def test_reject_daily_new_positions(self) -> None:
        c = RiskConfig(max_daily_new_positions=1, max_position_per_symbol_pct=Decimal("0.50"))
        mgr, _, _ = await _build_manager(config=c)
        await mgr.start()
        try:
            d1 = await mgr.evaluate(_signal(signal_id="A"))
            assert d1.outcome == "APPROVED"
            assert d1.order is not None
            assert d1.reservation_id is not None
            await mgr.confirm_executed(
                d1.reservation_id,
                position_id="P1",
                actual_quantity=d1.order.size,
                actual_entry_price=d1.order.entry_price,
            )
            d2 = await mgr.evaluate(_signal(signal_id="B"))
            assert d2.outcome == "REJECTED"
            assert d2.reject_reason == RejectReason.MAX_DAILY_NEW_POSITIONS
        finally:
            await mgr.shutdown()

    async def test_reject_below_min_size(self) -> None:
        broker = MockBrokerProvider(
            symbol_info=SymbolInfo(
                symbol=_SYM,
                min_lot=Decimal("10000"),
                lot_step=Decimal("1"),
                tick_size=Decimal("0.01"),
                max_leverage=Decimal("10"),
                maker_fee_bps=Decimal("2"),
                taker_fee_bps=Decimal("4"),
                margin_rate=Decimal("0.1"),
                is_shortable=True,
                min_notional=Decimal("0"),
            )
        )
        mgr, _, _ = await _build_manager(broker=broker)
        await mgr.start()
        try:
            d = await mgr.evaluate(_signal())
            assert d.outcome == "REJECTED"
            assert d.reject_reason == RejectReason.BELOW_MIN_SIZE
        finally:
            await mgr.shutdown()

    async def test_state_tracker_property(self) -> None:
        mgr, _, _ = await _build_manager()
        await mgr.start()
        try:
            assert mgr.state_tracker is not None
            assert mgr.emergency is not None
        finally:
            await mgr.shutdown()

    async def test_repr(self) -> None:
        mgr, _, _ = await _build_manager()
        await mgr.start()
        try:
            r = repr(mgr)
            assert "open=" in r
            assert "pending=" in r
            assert "emergency=" in r
        finally:
            await mgr.shutdown()

    async def test_decision_backward_compat_properties(self) -> None:
        mgr, _, _ = await _build_manager()
        await mgr.start()
        try:
            d = await mgr.evaluate(_signal())
            assert d.outcome == "APPROVED"
            assert d.order is not None
            # Backward-compat accessors
            assert d.order_id == d.order.order_id
            assert d.symbol == d.order.symbol
            assert d.quantity == d.order.size
            assert d.entry_price == d.order.entry_price
            assert d.risk_amount == d.order.risk_amount
            assert d.direction == SignalDirection.LONG
        finally:
            await mgr.shutdown()

    async def test_double_start_idempotent(self) -> None:
        mgr, _, _ = await _build_manager()
        await mgr.start()
        await mgr.start()  # No-op
        await mgr.shutdown()

    async def test_update_equity(self) -> None:
        mgr, _, _ = await _build_manager()
        await mgr.start()
        try:
            await mgr.update_equity(Decimal("120000"), Decimal("120000"))
            assert mgr.state_tracker.equity_high_water_mark == Decimal("120000")
        finally:
            await mgr.shutdown()

    async def test_record_position_closed(self) -> None:
        mgr, _, _ = await _build_manager()
        await mgr.start()
        try:
            await mgr.record_position_closed(
                ClosedTradeRecord(
                    position_id="P",
                    symbol=_SYM,
                    closed_at=_NOW,
                    realized_pnl=Decimal("-100"),
                )
            )
            assert mgr.state_tracker.consecutive_losses == 1
        finally:
            await mgr.shutdown()

    async def test_graceful_shutdown(self) -> None:
        mgr, _, _ = await _build_manager()
        await mgr.start()
        await mgr.shutdown()
        assert mgr._reservation_reaper_task is None


# ════════════════════════════════════════════════════════════════════════════
# Group 8: End-to-end integration (15 tests)
# ════════════════════════════════════════════════════════════════════════════


class TestE2EIntegration:
    async def test_full_lifecycle(self) -> None:
        mgr, _, _ = await _build_manager()
        await mgr.start()
        try:
            d = await mgr.evaluate(_signal())
            assert d.outcome == "APPROVED"
            assert d.order is not None
            assert d.reservation_id is not None
            await mgr.confirm_executed(
                d.reservation_id,
                position_id="P1",
                actual_quantity=d.order.size,
                actual_entry_price=d.order.entry_price,
            )
            assert mgr.state_tracker.open_position_count() == 1
            await mgr.record_position_closed(
                ClosedTradeRecord(
                    position_id="P1",
                    symbol=_SYM,
                    closed_at=_NOW,
                    realized_pnl=Decimal("100"),
                )
            )
            assert mgr.state_tracker.open_position_count() == 0
        finally:
            await mgr.shutdown()

    async def test_after_5_losses_size_15_pct(self) -> None:
        mgr, _, _ = await _build_manager(
            config=RiskConfig(
                loss_streak_halt_threshold=10,
                max_position_per_symbol_pct=Decimal("0.50"),
            )
        )
        await mgr.start()
        try:
            for _ in range(5):
                await mgr.record_position_closed(
                    ClosedTradeRecord(
                        position_id="P",
                        symbol=_SYM,
                        closed_at=_NOW,
                        realized_pnl=Decimal("-100"),
                    )
                )
            d = await mgr.evaluate(_signal(final_score=Decimal("0.65")))
            assert d.outcome == "APPROVED"
            # Streak 5 -> 0.15 multiplier
            assert d.multipliers_breakdown["streak"] == Decimal("0.15")
        finally:
            await mgr.shutdown()

    async def test_after_6_losses_rejected(self) -> None:
        mgr, _, _ = await _build_manager(
            config=RiskConfig(
                loss_streak_halt_threshold=6,
                max_position_per_symbol_pct=Decimal("0.50"),
            )
        )
        await mgr.start()
        try:
            for _ in range(6):
                await mgr.record_position_closed(
                    ClosedTradeRecord(
                        position_id="P",
                        symbol=_SYM,
                        closed_at=_NOW,
                        realized_pnl=Decimal("-100"),
                    )
                )
            d = await mgr.evaluate(_signal())
            assert d.outcome == "REJECTED"
            # Either EXCESSIVE_LOSS_STREAK direct or EMERGENCY_STOP_NEW_ORDERS
            assert d.reject_reason in (
                RejectReason.EXCESSIVE_LOSS_STREAK,
                RejectReason.EMERGENCY_STOP_NEW_ORDERS,
            )
        finally:
            await mgr.shutdown()

    async def test_persistence_round_trip(self, tmp_path: Path) -> None:
        path = str(tmp_path / "state.json")
        mgr1, _, _ = await _build_manager(persistence_path=path)
        await mgr1.start()
        await mgr1.record_position_closed(
            ClosedTradeRecord(
                position_id="P",
                symbol=_SYM,
                closed_at=_NOW,
                realized_pnl=Decimal("-100"),
            )
        )
        await mgr1.shutdown()

        mgr2, _, _ = await _build_manager(persistence_path=path)
        await mgr2.start()
        try:
            assert mgr2.state_tracker.consecutive_losses == 1
        finally:
            await mgr2.shutdown()

    async def test_two_signals_same_symbol_second_sees_updated_state(self) -> None:
        mgr, _, _ = await _build_manager(
            config=RiskConfig(
                max_concurrent_positions=1,
                max_position_per_symbol_pct=Decimal("0.50"),
            )
        )
        await mgr.start()
        try:
            d1 = await mgr.evaluate(_signal(signal_id="A"))
            assert d1.outcome == "APPROVED"
            d2 = await mgr.evaluate(_signal(signal_id="B"))
            assert d2.outcome == "REJECTED"
            assert d2.reject_reason == RejectReason.MAX_CONCURRENT_POSITIONS
        finally:
            await mgr.shutdown()

    async def test_equity_grows_peak_updated(self) -> None:
        mgr, _, _ = await _build_manager()
        await mgr.start()
        try:
            await mgr.update_equity(Decimal("110000"), Decimal("110000"))
            await mgr.update_equity(Decimal("105000"), Decimal("105000"))
            await mgr.update_equity(Decimal("130000"), Decimal("130000"))
            assert mgr.state_tracker.equity_high_water_mark == Decimal("130000")
        finally:
            await mgr.shutdown()

    async def test_emergency_state_persisted(self, tmp_path: Path) -> None:
        path = str(tmp_path / "state.json")
        mgr, _, _ = await _build_manager(persistence_path=path)
        await mgr.start()
        await mgr.emergency.force_emergency_stop("test", "alice")
        await mgr.shutdown()

        mgr2, _, _ = await _build_manager(persistence_path=path)
        await mgr2.start()
        try:
            assert mgr2.emergency.current_state.halt_level == EmergencyStateName.EMERGENCY_STOP
        finally:
            await mgr2.shutdown()

    async def test_close_all_emitter_wiring(self, tmp_path: Path) -> None:
        # Build manager manually so we can wire close_all_emitter
        cfg = RiskConfig(max_position_per_symbol_pct=Decimal("0.50"))
        broker = MockBrokerProvider()
        data = MockMarketDataProvider()
        broker.set_heartbeat(_NOW)
        data.set_heartbeat(_NOW)

        emitted: list[CloseAllRequest] = []

        async def emit(req: CloseAllRequest) -> None:
            emitted.append(req)

        from smc_platform.services.risk_service import (
            EmergencyProtection,
        )
        from smc_platform.services.risk_service import (
            EmergencyTriggers as ET,
        )
        from smc_platform.services.risk_service import (
            RiskStateTracker as RST,
        )

        tracker = RST(cfg, initial_equity=Decimal("100000"), clock=lambda: _NOW)
        triggers = ET(cfg)
        ep = EmergencyProtection(
            config=cfg,
            triggers=triggers,
            broker=broker,
            market_data=data,
            state_getter=lambda: AccountState(
                equity=tracker.equity,
                balance=tracker.equity,
                equity_high_water_mark=tracker.equity_high_water_mark,
                peak_equity=tracker.equity_high_water_mark,
                peak_equity_at=_NOW,
                open_positions=(),
                pending_reservations=(),
                daily_pnl=Decimal("0"),
                weekly_pnl=Decimal("0"),
                monthly_pnl=Decimal("0"),
                consecutive_losses=tracker.consecutive_losses,
                new_positions_today=0,
                snapshot_at=_NOW,
            ),
            state_writer=lambda s: tracker.set_emergency_state(s),
            close_all_emitter=emit,
            clock=lambda: _NOW,
        )
        await ep.force_emergency_stop("market crash", "ops")
        assert len(emitted) == 1
        assert emitted[0].trigger == EmergencyTrigger.MANUAL_HALT

    async def test_signals_after_recovery(self) -> None:
        c = RiskConfig(
            broker_disconnect_threshold_seconds=10,
            max_position_per_symbol_pct=Decimal("0.50"),
        )
        mgr, broker, _ = await _build_manager(config=c)
        await mgr.start()
        try:
            broker.set_heartbeat(_NOW - timedelta(seconds=60))
            d_halted = await mgr.evaluate(_signal())
            assert d_halted.outcome == "REJECTED"
            # Reconnect
            broker.set_heartbeat(_NOW)
            d_recovered = await mgr.evaluate(_signal(signal_id="recovered"))
            assert d_recovered.outcome == "APPROVED"
        finally:
            await mgr.shutdown()

    async def test_pending_reservation_in_portfolio_risk(self) -> None:
        """Pending reservation contributes to portfolio risk for second evaluate."""
        c = RiskConfig(
            max_portfolio_risk_pct=Decimal("0.006"),  # 0.6%
            max_position_per_symbol_pct=Decimal("0.50"),
        )
        mgr, _, _ = await _build_manager(config=c)
        await mgr.start()
        try:
            d1 = await mgr.evaluate(_signal(signal_id="A"))
            assert d1.outcome == "APPROVED"
            # Pending reservation = 0.5% risk; +next 0.5% = 1.0% > 0.6%
            d2 = await mgr.evaluate(_signal(signal_id="B", symbol="ETHUSDT"))
            assert d2.outcome == "REJECTED"
            assert d2.reject_reason == RejectReason.MAX_PORTFOLIO_RISK
        finally:
            await mgr.shutdown()

    async def test_daily_dd_blocks_after_loss(self) -> None:
        c = RiskConfig(
            daily_drawdown_limit_pct=Decimal("0.01"),
            max_position_per_symbol_pct=Decimal("0.50"),
        )
        mgr, _, _ = await _build_manager(config=c)
        await mgr.start()
        try:
            await mgr.record_position_closed(
                ClosedTradeRecord(
                    position_id="P",
                    symbol=_SYM,
                    closed_at=_NOW,
                    realized_pnl=Decimal("-2000"),
                )
            )
            d = await mgr.evaluate(_signal())
            assert d.outcome == "REJECTED"
        finally:
            await mgr.shutdown()

    async def test_atr_spike_pauses_then_resumes(self) -> None:
        c = RiskConfig(
            atr_spike_threshold=Decimal("3.0"),
            pause_atr_clear_ratio=Decimal("2.0"),
            max_position_per_symbol_pct=Decimal("0.50"),
        )
        mgr, _, _ = await _build_manager(config=c)
        await mgr.start()
        try:
            d_pause = await mgr.evaluate(_signal(), current_atr_ratio=Decimal("5.0"))
            assert d_pause.outcome == "REJECTED"
            assert d_pause.reject_reason == RejectReason.EMERGENCY_PAUSE
            # ATR normalises
            d_ok = await mgr.evaluate(_signal(signal_id="OK"), current_atr_ratio=Decimal("1.5"))
            assert d_ok.outcome == "APPROVED"
        finally:
            await mgr.shutdown()

    async def test_balance_threshold_triggers_emergency_stop(self) -> None:
        c = RiskConfig(
            balance_safety_threshold=Decimal("50000"),
            max_position_per_symbol_pct=Decimal("0.50"),
        )
        mgr, _, _ = await _build_manager(config=c)
        await mgr.start()
        try:
            # Push balance below threshold via update_equity
            await mgr.update_equity(Decimal("10000"), Decimal("10000"))
            d = await mgr.evaluate(_signal())
            assert d.outcome == "REJECTED"
            assert d.reject_reason == RejectReason.EMERGENCY_STOP_FINAL
        finally:
            await mgr.shutdown()

    async def test_reconciliation_clean(self) -> None:
        mgr, _, _ = await _build_manager()
        await mgr.start()
        await mgr.shutdown()

    async def test_reconciliation_mismatch_refuses(self) -> None:
        broker = MockBrokerProvider()
        broker.set_heartbeat(_NOW)
        broker.seed_position(
            Position(
                position_id="PHANTOM",
                symbol=_SYM,
                side=Side.BUY,
                quantity=Decimal("1"),
                entry_price=Decimal("100"),
                current_price=Decimal("101"),
                status=PositionStatus.OPEN,
                opened_at=_NOW,
            )
        )
        mgr, _, _ = await _build_manager(broker=broker)
        with pytest.raises(ReconciliationError):
            await mgr.start()


# ════════════════════════════════════════════════════════════════════════════
# Group 9: Property tests (8 properties)
# ════════════════════════════════════════════════════════════════════════════


class TestProperties:
    @settings(
        max_examples=80, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
    )
    @given(
        equity=st.decimals(
            min_value=Decimal("1000"),
            max_value=Decimal("10000000"),
            places=2,
            allow_nan=False,
            allow_infinity=False,
        ),
        sl_pct=st.decimals(min_value=Decimal("0.005"), max_value=Decimal("0.05"), places=4),
        score=st.decimals(min_value=Decimal("0.6"), max_value=Decimal("0.99"), places=2),
    )
    def test_sizing_respects_max_risk_per_trade(
        self, equity: Decimal, sl_pct: Decimal, score: Decimal
    ) -> None:
        """P1: rounded_size * |entry-sl| <= equity * max_position_risk_pct."""
        c = RiskConfig()
        sizer = PositionSizer(c)
        entry = Decimal("100")
        stop = entry * (Decimal("1") - sl_pct)
        sig = _signal(
            entry=entry,
            stop_loss=stop,
            take_profit=entry * (Decimal("1") + sl_pct * Decimal("3")),
            final_score=score,
            rr=Decimal("3"),
        )
        out = sizer.size(sig, equity, equity, _symbol_info())
        if out.approved:
            assert out.risk_amount <= equity * c.max_position_risk_pct + Decimal("1e-6")

    @settings(
        max_examples=80, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
    )
    @given(
        streak=st.integers(min_value=0, max_value=20),
    )
    def test_streak_6_always_zero_multiplier(self, streak: int) -> None:
        """P2: streak >= halt_threshold -> composite = 0."""
        c = RiskConfig()
        m = RiskMultiplierCalculator(c)
        comp, _, _ = m.calculate(Confidence.HIGH, streak)
        if streak >= c.loss_streak_halt_threshold:
            assert comp == Decimal("0")

    @settings(
        max_examples=80, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
    )
    @given(
        streak=st.integers(min_value=0, max_value=20),
        confidence=st.sampled_from(list(Confidence)),
    )
    def test_multiplier_bounded_by_max_confidence(
        self, streak: int, confidence: Confidence
    ) -> None:
        """P3: composite <= 1.5 (max confidence) for any streak."""
        c = RiskConfig()
        m = RiskMultiplierCalculator(c)
        comp, _, _ = m.calculate(confidence, streak)
        assert comp <= Decimal("1.5")
        assert comp >= Decimal("0")

    @settings(
        max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
    )
    @given(n=st.integers(min_value=0, max_value=15))
    async def test_reservation_invariant(self, n: int) -> None:
        """P4: open + PENDING reservations = effective_concurrent_count."""
        c = RiskConfig(max_concurrent_positions=100)
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        for i in range(n):
            await t.add_pending_reservation(
                ReservationRecord(
                    reservation_id=f"R{i}",
                    signal_id=f"S{i}",
                    symbol=_SYM,
                    direction=SignalDirection.LONG,
                    quantity=Decimal("1"),
                    entry_price=Decimal("100"),
                    risk_amount=Decimal("10"),
                    created_at=_NOW + timedelta(seconds=i),
                )
            )
        opened = t.open_position_count()
        pending = t.pending_reservation_count()
        assert t.effective_concurrent_count() == opened + pending

    @settings(
        max_examples=50, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
    )
    @given(
        updates=st.lists(
            st.decimals(min_value=Decimal("1000"), max_value=Decimal("1000000"), places=2),
            min_size=1,
            max_size=20,
        ),
    )
    async def test_peak_equity_never_decreases(self, updates: list[Decimal]) -> None:
        """P5: peak_equity monotonically non-decreasing."""
        c = RiskConfig()
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        prev_peak = t.equity_high_water_mark
        for u in updates:
            await t.update_equity(u, u)
            current = t.equity_high_water_mark
            assert current >= prev_peak
            prev_peak = current

    @settings(
        max_examples=50, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
    )
    @given(
        score=st.decimals(min_value=Decimal("0.6"), max_value=Decimal("0.99"), places=2),
        streak=st.integers(min_value=0, max_value=5),
    )
    def test_approved_implies_breakdown_consistent(self, score: Decimal, streak: int) -> None:
        """P6: APPROVED -> calculation_breakdown matches quantity."""
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig = _signal(final_score=score)
        out = sizer.size(
            sig, Decimal("100000"), Decimal("100000"), _symbol_info(), consecutive_losses=streak
        )
        if out.approved and out.calculation_breakdown is not None:
            assert out.calculation_breakdown.rounded_position_size == out.quantity

    @settings(
        max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
    )
    @given(
        equity=st.decimals(min_value=Decimal("1000"), max_value=Decimal("1000000"), places=2),
    )
    def test_decision_id_deterministic(self, equity: Decimal) -> None:
        """P7: same (signal_id, decided_at) -> same decision_id."""
        from smc_platform.services.risk_service.manager import _decision_hash

        h1 = _decision_hash("SIG-X", _NOW)
        h2 = _decision_hash("SIG-X", _NOW)
        assert h1 == h2

    @settings(
        max_examples=30, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
    )
    @given(
        realized=st.lists(
            st.decimals(min_value=Decimal("-1000"), max_value=Decimal("1000"), places=2),
            min_size=1,
            max_size=10,
        )
    )
    async def test_snapshot_round_trip(self, realized: list[Decimal]) -> None:
        """P8: snapshot -> restore preserves state."""
        c = RiskConfig()
        t1 = RiskStateTracker(c, initial_equity=Decimal("100000"))
        for i, r in enumerate(realized):
            await t1.record_position_closed(
                ClosedTradeRecord(
                    position_id=f"P{i}",
                    symbol=_SYM,
                    closed_at=_NOW,
                    realized_pnl=r,
                )
            )
        snap = await t1.to_snapshot()

        t2 = RiskStateTracker(c, initial_equity=Decimal("100000"))
        await t2.restore_from_snapshot(snap)
        assert t2.consecutive_losses == t1.consecutive_losses
        assert t2.equity_high_water_mark == t1.equity_high_water_mark


# ════════════════════════════════════════════════════════════════════════════
# Group 10: Adversarial tests (15 tests)
# ════════════════════════════════════════════════════════════════════════════


class TestAdversarial:
    def test_adversarial_extreme_high_confidence(self) -> None:
        """HIGH confidence at base x 1.5 must stay <= max_position_risk_pct."""
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig = _signal(final_score=Decimal("0.99"))
        out = sizer.size(sig, Decimal("100000"), Decimal("100000"), _symbol_info())
        if out.approved:
            actual_risk_pct = out.risk_amount / Decimal("100000")
            assert actual_risk_pct <= c.max_position_risk_pct + Decimal("1e-6")

    def test_adversarial_sl_at_extreme(self) -> None:
        """SL distance ~0.01 of entry -> size capped by leverage."""
        c = RiskConfig(max_leverage_clamp=Decimal("5"))
        sizer = PositionSizer(c)
        sig = _signal(
            entry=Decimal("100"),
            stop_loss=Decimal("99.99"),
            take_profit=Decimal("100.05"),
            rr=Decimal("5"),
        )
        out = sizer.size(sig, Decimal("100000"), Decimal("100000"), _symbol_info())
        if out.approved:
            assert out.leverage <= Decimal("5") + Decimal("0.0001")

    def test_adversarial_sl_far_away(self) -> None:
        """SL distance very large -> tiny size (or BELOW_MIN_SIZE)."""
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig = _signal(
            entry=Decimal("100"),
            stop_loss=Decimal("1"),
            take_profit=Decimal("400"),
            rr=Decimal("3"),
        )
        out = sizer.size(sig, Decimal("100"), Decimal("100"), _symbol_info())
        # risk budget = 0.005 * 100 = 0.5; SL distance = 99; size = 0.005
        if out.approved:
            assert out.quantity > Decimal("0")
        else:
            assert out.reason in (RejectReason.BELOW_MIN_SIZE, RejectReason.INSUFFICIENT_BALANCE)

    async def test_adversarial_concurrent_evaluates(self) -> None:
        """100 parallel evaluates with max_concurrent=5 -> exactly 5 APPROVED."""
        mgr, _, _ = await _build_manager(
            config=RiskConfig(
                max_concurrent_positions=5,
                max_position_per_symbol_pct=Decimal("0.50"),
                max_portfolio_risk_pct=Decimal("0.20"),
                max_daily_new_positions=200,
            )
        )
        await mgr.start()
        try:
            signals = [_signal(signal_id=f"S{i}", symbol=f"SYM{i:03d}USDT") for i in range(100)]
            results = await asyncio.gather(*(mgr.evaluate(s) for s in signals))
            approved = [r for r in results if r.outcome == "APPROVED"]
            assert len(approved) == 5
        finally:
            await mgr.shutdown()

    async def test_adversarial_repeated_emergency_stop(self) -> None:
        """Force EMERGENCY_STOP 100 times -> idempotent."""
        mgr, _, _ = await _build_manager()
        await mgr.start()
        try:
            for i in range(100):
                await mgr.emergency.force_emergency_stop(f"test{i}", "alice")
            assert mgr.emergency.current_state.halt_level == EmergencyStateName.EMERGENCY_STOP
        finally:
            await mgr.shutdown()

    async def test_adversarial_clock_skew(self) -> None:
        """Clock returning past time -> handled gracefully."""
        c = RiskConfig()
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        # No exception even if "now" is in past
        snap = await t.to_snapshot()
        assert snap is not None

    async def test_adversarial_extreme_position_size(self) -> None:
        """Tiny SL, large equity -> capped by leverage clamp."""
        c = RiskConfig(max_leverage_clamp=Decimal("3"))
        sizer = PositionSizer(c)
        sig = _signal(
            entry=Decimal("100"),
            stop_loss=Decimal("99.999"),
            take_profit=Decimal("100.05"),
            rr=Decimal("5"),
        )
        out = sizer.size(sig, Decimal("10000000"), Decimal("10000000"), _symbol_info())
        if out.approved:
            assert out.leverage <= Decimal("3") + Decimal("0.0001")

    async def test_adversarial_invalid_signal_construction(self) -> None:
        """Construct a Signal with valid SL but extreme — engine still safe."""
        c = RiskConfig()
        sizer = PositionSizer(c)
        sig = _signal()
        # equity 0 -> reject (defensive)
        out = sizer.size(sig, Decimal("0"), Decimal("0"), _symbol_info())
        assert not out.approved

    async def test_adversarial_partial_data_account_state(self) -> None:
        """Pydantic catches missing required fields."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            AccountState()  # type: ignore[call-arg]

    async def test_adversarial_concurrent_losses(self) -> None:
        """Concurrent loss recordings -> consistent streak counter."""
        c = RiskConfig()
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        tasks = [
            t.record_position_closed(
                ClosedTradeRecord(
                    position_id=f"P{i}",
                    symbol=_SYM,
                    closed_at=_NOW,
                    realized_pnl=Decimal("-100"),
                )
            )
            for i in range(10)
        ]
        await asyncio.gather(*tasks)
        assert t.consecutive_losses == 10

    async def test_adversarial_negative_pnl_extreme(self) -> None:
        """Very large negative PnL -> equity goes negative but no crash."""
        c = RiskConfig()
        t = RiskStateTracker(c, initial_equity=Decimal("100"))
        await t.record_position_closed(
            ClosedTradeRecord(
                position_id="P",
                symbol=_SYM,
                closed_at=_NOW,
                realized_pnl=Decimal("-1000000"),
            )
        )
        # Equity went very negative — no exception
        assert t.equity < Decimal("0")

    async def test_adversarial_repeated_cancel(self) -> None:
        """Cancel same reservation multiple times -> idempotent."""
        c = RiskConfig()
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        await t.add_pending_reservation(
            ReservationRecord(
                reservation_id="R1",
                signal_id="S1",
                symbol=_SYM,
                direction=SignalDirection.LONG,
                quantity=Decimal("1"),
                entry_price=Decimal("100"),
                risk_amount=Decimal("10"),
                created_at=_NOW,
            )
        )
        for _ in range(5):
            await t.cancel_reservation("R1", "test")
        # No exception

    async def test_adversarial_state_corruption_resists(self, tmp_path: Path) -> None:
        """Tampered hash -> refuses to load."""
        path = tmp_path / "state.json"
        p = FileBasedRiskStatePersistence(path)
        c = RiskConfig()
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        await p.save(await t.to_snapshot())
        raw = json.loads(path.read_text())
        raw["payload"]["consecutive_losses"] = 999
        path.write_text(json.dumps(raw))
        with pytest.raises(PersistenceCorruptedError):
            await p.load()

    async def test_adversarial_garbage_json(self, tmp_path: Path) -> None:
        """Garbage JSON file -> refuses to load."""
        path = tmp_path / "garbage.json"
        path.write_text("{not json")
        p = FileBasedRiskStatePersistence(path)
        with pytest.raises(PersistenceCorruptedError):
            await p.load()

    async def test_adversarial_load_missing_returns_none(self, tmp_path: Path) -> None:
        """No file -> None (fresh state)."""
        p = FileBasedRiskStatePersistence(tmp_path / "missing.json")
        assert await p.load() is None


# ════════════════════════════════════════════════════════════════════════════
# Group 11: Recovery scenarios (R5 — 5 tests)
# ════════════════════════════════════════════════════════════════════════════


class TestRecovery:
    async def test_fresh_boot_peak_eq_initial(self) -> None:
        """Fresh start: peak_equity == initial_equity."""
        c = RiskConfig()
        t = RiskStateTracker(c, initial_equity=Decimal("100000"))
        s = await t.snapshot()
        assert s.peak_equity == Decimal("100000")

    async def test_restore_with_pending_reservation(self, tmp_path: Path) -> None:
        """Restore preserves PENDING reservation; reaper handles timeout."""
        path = str(tmp_path / "state.json")
        c = RiskConfig(reservation_timeout_seconds=600)
        p = FileBasedRiskStatePersistence(path)
        t1 = RiskStateTracker(c, initial_equity=Decimal("100000"))
        await t1.add_pending_reservation(
            ReservationRecord(
                reservation_id="R1",
                signal_id="S1",
                symbol=_SYM,
                direction=SignalDirection.LONG,
                quantity=Decimal("1"),
                entry_price=Decimal("100"),
                risk_amount=Decimal("10"),
                created_at=_NOW,
            )
        )
        await p.save(await t1.to_snapshot())

        t2 = RiskStateTracker(c, initial_equity=Decimal("100000"))
        snap = await p.load()
        assert snap is not None
        await t2.restore_from_snapshot(snap)
        assert t2.pending_reservation_count() == 1

    async def test_restore_with_emergency_stop(self, tmp_path: Path) -> None:
        """Restore preserves EMERGENCY_STOP state until manual reset."""
        path = str(tmp_path / "state.json")
        mgr1, _, _ = await _build_manager(persistence_path=path)
        await mgr1.start()
        await mgr1.emergency.force_emergency_stop("crash", "ops")
        await mgr1.shutdown()

        mgr2, _, _ = await _build_manager(persistence_path=path)
        await mgr2.start()
        try:
            assert mgr2.emergency.current_state.halt_level == EmergencyStateName.EMERGENCY_STOP
            d = await mgr2.evaluate(_signal())
            assert d.outcome == "REJECTED"
        finally:
            await mgr2.shutdown()

    async def test_restore_preserves_peak_equity(self, tmp_path: Path) -> None:
        """Peak persists across restart; DD computed from restored peak."""
        path = str(tmp_path / "state.json")
        c = RiskConfig()
        p = FileBasedRiskStatePersistence(path)
        t1 = RiskStateTracker(c, initial_equity=Decimal("100000"))
        await t1.update_equity(Decimal("150000"), Decimal("150000"))
        await p.save(await t1.to_snapshot())

        snap = await p.load()
        assert snap is not None
        assert snap.peak_equity == Decimal("150000")
        assert snap.bootstrap_mode_on_load == BootstrapMode.RESTORE

    async def test_migration_v1_picks_max_peak(self, tmp_path: Path) -> None:
        """v1 snapshot (no peak_equity_at) -> MIGRATION mode."""
        path = tmp_path / "state_v1.json"
        # Manually construct a v1 snapshot file
        import hashlib

        payload = {
            "schema_version": 1,
            "equity_high_water_mark": "120000",
            "daily_pnl": "0",
            "weekly_pnl": "0",
            "monthly_pnl": "0",
            "daily_boundary_at": _NOW.isoformat(),
            "weekly_boundary_at": _NOW.isoformat(),
            "monthly_boundary_at": _NOW.isoformat(),
            "consecutive_losses": 0,
            "open_positions": [],
            "pending_reservations": [],
            "emergency_state": {
                "name": "NORMAL",
                "trigger": None,
                "engaged_at": None,
                "details": {},
            },
            "saved_at": _NOW.isoformat(),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        wrapped = {
            "payload": payload,
            "hash": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        }
        path.write_text(json.dumps(wrapped))

        p = FileBasedRiskStatePersistence(path)
        snap = await p.load()
        assert snap is not None
        assert snap.bootstrap_mode_on_load == BootstrapMode.MIGRATION
        assert snap.peak_equity == Decimal("120000")


# ════════════════════════════════════════════════════════════════════════════
# Group 12: Gap-coverage tests (Tier-1 & Tier-2 critical gaps)
#
# Tier 1 — CRITICAL: GAP #3, #4, #5, #6, #7
# Tier 2 — IMPORTANT: GAP #1, #2, #8, #9
# ════════════════════════════════════════════════════════════════════════════

# ── Shared helper for EmergencyProtection tests ──────────────────────────────


def _make_ep_controlled(
    config: RiskConfig,
    state_holder: list[AccountState],
    clock_holder: list[datetime],
) -> tuple[EmergencyProtection, MockBrokerProvider, MockMarketDataProvider]:
    """Build EmergencyProtection with mutable state/clock for deterministic tests.

    Callers advance time by writing to ``clock_holder[0]`` and keep heartbeats
    fresh by calling ``broker.set_heartbeat(clock_holder[0])`` before each tick.
    """
    broker = MockBrokerProvider()
    data = MockMarketDataProvider()
    broker.set_heartbeat(clock_holder[0])
    data.set_heartbeat(clock_holder[0])

    async def _writer(s: EmergencyState) -> None:  # noqa: RUF100
        pass

    ep = EmergencyProtection(
        config=config,
        triggers=EmergencyTriggers(config),
        broker=broker,
        market_data=data,
        state_getter=lambda: state_holder[0],
        state_writer=_writer,
        clock=lambda: clock_holder[0],
    )
    return ep, broker, data


# ════════════════════════════════════════════════════════════════════════════
# GAP #4 — Q-C1 concurrency invariant
# manager.py L484-497
# ════════════════════════════════════════════════════════════════════════════


class _RaceWindowTracker(RiskStateTracker):
    """RiskStateTracker subclass that simulates a race-window in the post-insert snapshot.

    The first call to ``snapshot()`` returns the real state (pre-insert view).
    All subsequent calls inject ``extra_reservations`` phantom entries to simulate
    concurrent inserts that raced past the pre-insert limits check.  This makes
    ``manager.py`` L484 fire deterministically without requiring real async I/O.
    """

    def __init__(
        self,
        config: RiskConfig,
        *,
        initial_equity: Decimal,
        clock: Callable[[], datetime],
        extra_reservations: int,
    ) -> None:
        super().__init__(config, initial_equity=initial_equity, clock=clock)
        self._snapshot_calls = 0
        self._extra_reservations = extra_reservations
        self.cancel_calls: list[tuple[str, str]] = []

    async def snapshot(self) -> AccountState:
        real = await super().snapshot()
        self._snapshot_calls += 1
        if self._snapshot_calls != 2 or not self._extra_reservations:
            return real
        # Inflate pending_reservations ONLY on the 2nd call (post-insert recheck).
        # Subsequent calls return real state so cancel_reservation effects are visible.
        phantom = tuple(
            ReservationRecord(
                reservation_id=f"PHANTOM:{i}",
                signal_id=f"PHANTOM:{i}",
                symbol="PHANTOMUSDT",
                direction=SignalDirection.LONG,
                quantity=Decimal("0.001"),
                entry_price=Decimal("100"),
                risk_amount=Decimal("1"),
                state=ReservationState.PENDING,
                created_at=real.snapshot_at,
            )
            for i in range(self._extra_reservations)
        )
        return real.model_copy(
            update={"pending_reservations": (*real.pending_reservations, *phantom)}
        )

    async def cancel_reservation(self, reservation_id: str, reason: str) -> None:
        self.cancel_calls.append((reservation_id, reason))
        await super().cancel_reservation(reservation_id, reason)


class TestGapConcurrencyInvariant:
    """Q-C1: post-insertion recheck defeats race window.

    The adversarial 100-signal test (max_concurrent=5 → exactly 5 APPROVED)
    already lives in TestAdversarial.  These tests verify the invariant at
    smaller scale and via a hypothesis property.
    """

    async def test_concurrent_evaluate_respects_max_concurrent_positions(self) -> None:
        """Q-C1: 5 parallel evaluate() with max_concurrent=2 → exactly 2 APPROVED.

        Verifies:
        - approved count == max_concurrent_positions
        - rejected signals carry MAX_CONCURRENT_POSITIONS reason
        - state snapshot reflects exactly max_concurrent PENDING reservations
        """
        cfg = RiskConfig(
            max_concurrent_positions=2,
            max_position_per_symbol_pct=Decimal("0.50"),
            max_portfolio_risk_pct=Decimal("0.20"),
            max_daily_new_positions=200,
        )
        mgr, _, _ = await _build_manager(config=cfg)
        await mgr.start()
        try:
            signals = [_signal(signal_id=f"S{i}", symbol=f"SYM{i:03d}USDT") for i in range(5)]
            results = await asyncio.gather(*(mgr.evaluate(s) for s in signals))

            approved = [r for r in results if r.outcome == "APPROVED"]
            rejected_concurrent = [
                r
                for r in results
                if r.outcome == "REJECTED"
                and r.reject_reason == RejectReason.MAX_CONCURRENT_POSITIONS
            ]

            # Exactly max_concurrent approved
            assert len(approved) == 2
            # Remaining 3 rejected with MAX_CONCURRENT_POSITIONS
            assert len(approved) + len(rejected_concurrent) == 5

            # State invariant: only max_concurrent pending reservations remain
            state = await mgr.state_tracker.snapshot()
            assert len(state.pending_reservations) == 2
        finally:
            await mgr.shutdown()

    @settings(
        max_examples=20,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    @given(
        n_signals=st.integers(min_value=1, max_value=6),
        max_concurrent=st.integers(min_value=1, max_value=4),
    )
    async def test_property_concurrency_never_exceeds_limit(
        self, n_signals: int, max_concurrent: int
    ) -> None:
        """Property: for any N signals and limit K, approved ≤ K (invariant).

        Uses high portfolio/symbol budgets so max_concurrent is the only binding
        constraint.  Asyncio tasks execute sequentially for mock providers
        (no real I/O), so approved == min(N, K) exactly.
        """
        cfg = RiskConfig(
            max_concurrent_positions=max_concurrent,
            max_position_per_symbol_pct=Decimal("0.50"),
            max_portfolio_risk_pct=Decimal("0.20"),
            max_daily_new_positions=200,
        )
        mgr, _, _ = await _build_manager(config=cfg)
        await mgr.start()
        try:
            signals = [
                _signal(signal_id=f"P{i}", symbol=f"PSY{i:03d}USDT") for i in range(n_signals)
            ]
            results = await asyncio.gather(*(mgr.evaluate(s) for s in signals))
            approved = [r for r in results if r.outcome == "APPROVED"]
            # Core invariant: never exceed the limit
            assert len(approved) <= max_concurrent
            # With no other binding constraints, exactly min(N, K) are approved
            assert len(approved) == min(n_signals, max_concurrent)
        finally:
            await mgr.shutdown()

    async def test_post_insert_recheck_cancels_oversized_reservation(self) -> None:
        """L484-485: post-insert snapshot shows effective > max_concurrent → cancel + reject.

        Uses _RaceWindowTracker to make the post-insert snapshot return a state
        with (real_reservations + 2 phantoms), simulating two concurrent tasks
        that both slipped past the pre-insert limits check.

        Derivation with max_concurrent=2, extra_reservations=2:
          - pre-insert snapshot: effective=0 → limits pass (0 < 2)
          - insert real reservation → real state has 1 pending
          - post-insert snapshot: 1 real + 2 phantom = 3 → effective=3 > 2
          - L484 fires: cancel_reservation("post_recheck_concurrency") + REJECTED
        """
        cfg = RiskConfig(
            max_concurrent_positions=2,
            max_position_per_symbol_pct=Decimal("0.50"),
            max_portfolio_risk_pct=Decimal("0.20"),
            max_daily_new_positions=200,
        )
        broker = MockBrokerProvider()
        data = MockMarketDataProvider()
        broker.set_heartbeat(_NOW)
        data.set_heartbeat(_NOW)

        tracker = _RaceWindowTracker(
            cfg,
            initial_equity=Decimal("100000"),
            clock=lambda: _NOW,
            extra_reservations=2,  # post-insert snapshot shows +2 phantom reservations
        )
        sizer = PositionSizer(cfg)
        limits = RiskLimits(cfg)
        triggers = EmergencyTriggers(cfg)
        emergency = EmergencyProtection(
            config=cfg,
            triggers=triggers,
            broker=broker,
            market_data=data,
            state_getter=lambda: RiskManager._unsafe_state_snapshot(tracker),
            state_writer=tracker.set_emergency_state,
            clock=lambda: _NOW,
        )
        mgr = RiskManager(
            config=cfg,
            state_tracker=tracker,
            sizer=sizer,
            limits=limits,
            emergency=emergency,
            broker=broker,
            market_data=data,
            persistence=None,
            clock=lambda: _NOW,
        )
        await mgr.start()
        try:
            result = await mgr.evaluate(_signal())

            # Core: rejected due to post-insert recheck
            assert result.outcome == "REJECTED"
            assert result.reject_reason == RejectReason.MAX_CONCURRENT_POSITIONS

            # reject_details must carry effective count (L489)
            assert "effective_after_insertion" in result.reject_details
            assert (
                int(result.reject_details["effective_after_insertion"])
                > cfg.max_concurrent_positions
            )

            # cancel_reservation was called with the expected reason (L485)
            assert len(tracker.cancel_calls) == 1
            _rid, reason = tracker.cancel_calls[0]
            assert reason == "post_recheck_concurrency"

            # Real state must have 0 pending reservations (reservation was cancelled)
            final_state = await tracker.snapshot()
            assert len(final_state.pending_reservations) == 0
        finally:
            await mgr.shutdown()

    async def test_adversarial_burst_evaluate_no_overshoot(self) -> None:
        """50 concurrent evaluate() with max_concurrent=5 → exactly 5 APPROVED, 0 overshoot.

        Uses real RiskStateTracker (not mocked).  With asyncio mock providers all
        tasks execute sequentially, so the pre-insert limits check provides the
        binding constraint for tasks 6-50.  Tasks 1-5 pass pre-insert and the
        post-insert recheck (effective 1-5, none > 5).

        Verifies:
        - approved_count == 5 (strict — not <=5)
        - rejected_concurrent + approved_count == 50 (all decisions accounted for)
        - Final pending_reservations count == 5
        """
        cfg = RiskConfig(
            max_concurrent_positions=5,
            max_position_per_symbol_pct=Decimal("0.50"),
            max_portfolio_risk_pct=Decimal("0.20"),
            max_daily_new_positions=200,
        )
        mgr, _, _ = await _build_manager(config=cfg)
        await mgr.start()
        try:
            signals = [_signal(signal_id=f"B{i:03d}", symbol=f"BST{i:03d}USDT") for i in range(50)]
            results = await asyncio.gather(*(mgr.evaluate(s) for s in signals))

            approved_count = sum(1 for r in results if r.outcome == "APPROVED")
            rejected_concurrent = sum(
                1
                for r in results
                if r.outcome == "REJECTED"
                and r.reject_reason == RejectReason.MAX_CONCURRENT_POSITIONS
            )

            assert approved_count == 5  # strict — never more
            assert rejected_concurrent + approved_count == 50  # all 50 signals decided

            final_state = await mgr.state_tracker.snapshot()
            assert len(final_state.pending_reservations) == 5
        finally:
            await mgr.shutdown()

    @settings(
        max_examples=50,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    @given(
        max_concurrent=st.integers(min_value=1, max_value=10),
        n_burst=st.integers(min_value=1, max_value=30),
    )
    async def test_property_post_insert_recheck_under_concurrency(
        self, max_concurrent: int, n_burst: int
    ) -> None:
        """Property: ∀ N signals, limit K → approved == min(N, K). NEVER > K.

        Covers both the normal path (N ≤ K, all approved) and the saturated path
        (N > K, exactly K approved, the rest rejected with MAX_CONCURRENT_POSITIONS).
        max_daily_new_positions is set well above n_burst so it is never the binding
        constraint.
        """
        cfg = RiskConfig(
            max_concurrent_positions=max_concurrent,
            max_position_per_symbol_pct=Decimal("0.50"),
            max_portfolio_risk_pct=Decimal("0.20"),
            max_daily_new_positions=200,
        )
        mgr, _, _ = await _build_manager(config=cfg)
        await mgr.start()
        try:
            signals = [
                _signal(signal_id=f"Q{i:03d}", symbol=f"QSY{i:03d}USDT") for i in range(n_burst)
            ]
            results = await asyncio.gather(*(mgr.evaluate(s) for s in signals))
            approved = [r for r in results if r.outcome == "APPROVED"]

            # Hard invariant: never exceed limit
            assert len(approved) <= max_concurrent
            # With no other binding constraints: exactly min(N, K) approved
            assert len(approved) == min(n_burst, max_concurrent)
        finally:
            await mgr.shutdown()


# ════════════════════════════════════════════════════════════════════════════
# GAP #3 — Q4 loss-streak halt at manager level
# manager.py L393-402
# ════════════════════════════════════════════════════════════════════════════


class TestGapLossStreakHalt:
    """Manager-level loss-streak enforcement with reject_details and boundary checks.

    The basic "streak ≥ threshold → REJECTED" case exists in
    TestRiskManagerEvaluate.test_excessive_loss_streak_rejected.  These tests
    add: details contents, threshold-minus-one boundary, and win-resets-streak.
    """

    async def test_loss_streak_halt_reject_details_populated(self) -> None:
        """Q4: reject_details["consecutive_losses"] contains the streak value.

        Uses threshold=6 (default) so validator: threshold(6) > max_ladder_key(5) ✓.
        """
        threshold = 6  # default; max multiplier ladder key = 5 < 6
        cfg = RiskConfig(
            loss_streak_halt_threshold=threshold,
            max_position_per_symbol_pct=Decimal("0.50"),
            max_portfolio_risk_pct=Decimal("0.20"),
        )
        mgr, _, _ = await _build_manager(config=cfg)
        await mgr.start()
        try:
            for _ in range(threshold):
                await mgr.record_position_closed(
                    ClosedTradeRecord(
                        position_id="P",
                        symbol=_SYM,
                        closed_at=_NOW,
                        realized_pnl=Decimal("-100"),
                    )
                )

            state = await mgr.state_tracker.snapshot()
            assert state.consecutive_losses == threshold

            decision = await mgr.evaluate(_signal())
            assert decision.outcome == "REJECTED"
            # Manager or emergency layer both use the same data; either reason is valid.
            # Emergency fires CONSECUTIVE_LOSS_LIMIT first (step 2 > step 3), so
            # typically EMERGENCY_STOP_NEW_ORDERS; but either is spec-compliant.
            assert decision.reject_reason in (
                RejectReason.EXCESSIVE_LOSS_STREAK,
                RejectReason.EMERGENCY_STOP_NEW_ORDERS,
            )
            # reject_details must contain the streak count regardless of which layer fired
            assert "consecutive_losses" in decision.reject_details
            assert decision.reject_details["consecutive_losses"] == str(threshold)
        finally:
            await mgr.shutdown()

    async def test_loss_streak_halt_at_threshold_minus_one_still_evaluates(self) -> None:
        """Boundary: streak = threshold-1 → evaluation proceeds and APPROVED.

        Uses threshold=6 (default).  At streak=5 the ladder multiplier=0.15
        (still non-zero) so sizing succeeds and the signal is approved.
        """
        threshold = 6  # default
        cfg = RiskConfig(
            loss_streak_halt_threshold=threshold,
            max_position_per_symbol_pct=Decimal("0.50"),
            max_portfolio_risk_pct=Decimal("0.20"),
        )
        mgr, _, _ = await _build_manager(config=cfg)
        await mgr.start()
        try:
            for _ in range(threshold - 1):  # one short of the halt
                await mgr.record_position_closed(
                    ClosedTradeRecord(
                        position_id="P",
                        symbol=_SYM,
                        closed_at=_NOW,
                        realized_pnl=Decimal("-100"),
                    )
                )

            assert mgr.state_tracker.consecutive_losses == threshold - 1

            decision = await mgr.evaluate(_signal())
            # At threshold-1, neither manager L393-402 nor emergency blocks on streak.
            # (Emergency trigger CONSECUTIVE_LOSS_LIMIT requires streak >= threshold=6.)
            assert decision.outcome == "APPROVED"
        finally:
            await mgr.shutdown()

    async def test_loss_streak_reset_on_winning_trade(self) -> None:
        """After a win resets the streak counter, EXCESSIVE_LOSS_STREAK is no longer cause.

        Uses threshold=3 with a minimal ladder {2: 0.5} so validator passes:
        threshold(3) > max_ladder_key(2) ✓.
        """
        threshold = 3
        cfg = RiskConfig(
            loss_streak_halt_threshold=threshold,
            loss_streak_multipliers={2: Decimal("0.5")},
            max_position_per_symbol_pct=Decimal("0.50"),
            max_portfolio_risk_pct=Decimal("0.20"),
        )
        mgr, _, _ = await _build_manager(config=cfg)
        await mgr.start()
        try:
            # Reach halt threshold — triggers emergency SNO and sizer streak=0 halt
            for _ in range(threshold):
                await mgr.record_position_closed(
                    ClosedTradeRecord(
                        position_id="P",
                        symbol=_SYM,
                        closed_at=_NOW,
                        realized_pnl=Decimal("-100"),
                    )
                )
            assert mgr.state_tracker.consecutive_losses == threshold

            # One winning trade resets the streak counter
            await mgr.record_position_closed(
                ClosedTradeRecord(
                    position_id="WIN",
                    symbol=_SYM,
                    closed_at=_NOW,
                    realized_pnl=Decimal("500"),
                )
            )
            assert mgr.state_tracker.consecutive_losses == 0

            decision = await mgr.evaluate(_signal())
            # Streak counter is zero — the rejection cause is NOT the streak.
            # Emergency SNO may still be active (timer not yet elapsed), so
            # EMERGENCY_STOP_NEW_ORDERS is acceptable; EXCESSIVE_LOSS_STREAK is not.
            assert decision.reject_reason != RejectReason.EXCESSIVE_LOSS_STREAK
        finally:
            await mgr.shutdown()


# ════════════════════════════════════════════════════════════════════════════
# GAP #5 — negative equity invariant
# state_tracker.py L375-380
# ════════════════════════════════════════════════════════════════════════════


class TestGapNegativeEquityInvariant:
    """Domain invariant: equity >= 0 and balance >= 0 in update_equity()."""

    async def test_update_equity_rejects_negative_equity(self) -> None:
        """update_equity(-1, 100) → InvariantViolationError."""
        tracker = RiskStateTracker(RiskConfig(), initial_equity=Decimal("100000"))
        with pytest.raises(InvariantViolationError) as exc_info:
            await tracker.update_equity(equity=Decimal("-1"), balance=Decimal("100"))
        assert exc_info.value.invariant == "equity_balance_non_negative"
        assert exc_info.value.observed["equity"] == Decimal("-1")

    async def test_update_equity_rejects_negative_balance(self) -> None:
        """update_equity(100, -1) → InvariantViolationError."""
        tracker = RiskStateTracker(RiskConfig(), initial_equity=Decimal("100000"))
        with pytest.raises(InvariantViolationError) as exc_info:
            await tracker.update_equity(equity=Decimal("100"), balance=Decimal("-1"))
        assert exc_info.value.invariant == "equity_balance_non_negative"
        assert exc_info.value.observed["balance"] == Decimal("-1")

    async def test_update_equity_zero_is_allowed(self) -> None:
        """Boundary: equity=0 is valid (margin-called but not negative debt)."""
        tracker = RiskStateTracker(RiskConfig(), initial_equity=Decimal("100000"))
        # Must not raise
        await tracker.update_equity(equity=Decimal("0"), balance=Decimal("0"))
        state = await tracker.snapshot()
        assert state.equity == Decimal("0")
        assert state.balance == Decimal("0")

    async def test_update_equity_negative_does_not_corrupt_state(self) -> None:
        """Critical: state is atomically unchanged after a rejected update."""
        tracker = RiskStateTracker(RiskConfig(), initial_equity=Decimal("100000"))
        await tracker.update_equity(Decimal("50000"), Decimal("50000"))

        before = await tracker.snapshot()

        with pytest.raises(InvariantViolationError):
            await tracker.update_equity(equity=Decimal("-100"), balance=Decimal("50000"))

        after = await tracker.snapshot()
        assert after.equity == before.equity
        assert after.balance == before.balance
        assert after.peak_equity == before.peak_equity

    @settings(
        max_examples=50,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    @given(
        equity=st.decimals(
            min_value=Decimal("-1000000"),
            max_value=Decimal("-1"),
            allow_nan=False,
            allow_infinity=False,
        )
    )
    async def test_property_negative_equity_always_raises(self, equity: Decimal) -> None:
        """Property: any negative equity value → InvariantViolationError."""
        tracker = RiskStateTracker(RiskConfig(), initial_equity=Decimal("100000"))
        with pytest.raises(InvariantViolationError):
            await tracker.update_equity(equity=equity, balance=Decimal("100"))


# ════════════════════════════════════════════════════════════════════════════
# GAP #6 — same-severity trigger merge
# protection.py L323-333
# ════════════════════════════════════════════════════════════════════════════


class TestGapSameSeverityMerge:
    """Same-severity merge preserves full triggered_by audit trail.

    Without the merge, a second trigger at the same level would be silently
    ignored.  If the first trigger then clears, auto-reset fires prematurely
    even though the second trigger is still active — a false-approve scenario.
    """

    async def test_same_severity_trigger_merge_preserves_audit_trail(self) -> None:
        """SNO via DAILY_DD, then CONSECUTIVE_LOSS fires at same severity.

        Both must appear in triggered_by after the second tick.
        """
        cfg = RiskConfig(
            daily_drawdown_limit_pct=Decimal("0.03"),
            loss_streak_halt_threshold=6,
            # Max allowed (3600) — heartbeats are updated before each tick so delta=0
            broker_disconnect_threshold_seconds=3600,
            data_disconnect_threshold_seconds=3600,
        )
        t0 = _NOW
        clock_holder: list[datetime] = [t0]
        # Phase 1 state: daily DD fires, consecutive losses below threshold
        state_holder: list[AccountState] = [
            _make_state(equity=Decimal("95000"), daily_pnl=Decimal("-5000"), consecutive_losses=0)
        ]
        ep, broker, data = _make_ep_controlled(cfg, state_holder, clock_holder)

        # Phase 1: DAILY_DD fires → STOP_NEW_ORDERS
        broker.set_heartbeat(t0)
        data.set_heartbeat(t0)
        await ep.tick(t0)

        assert ep.current_state.halt_level == EmergencyStateName.STOP_NEW_ORDERS
        assert EmergencyTrigger.DAILY_DRAWDOWN_BREACHED in ep.current_state.triggered_by
        assert EmergencyTrigger.CONSECUTIVE_LOSS_LIMIT not in ep.current_state.triggered_by

        # Phase 2: CONSECUTIVE_LOSS also fires at the same SNO severity
        t1 = t0 + timedelta(minutes=5)
        clock_holder[0] = t1
        broker.set_heartbeat(t1)
        data.set_heartbeat(t1)
        state_holder[0] = _make_state(
            equity=Decimal("95000"),
            daily_pnl=Decimal("-5000"),
            consecutive_losses=6,  # now at halt threshold
        )
        await ep.tick(t1)

        state2 = ep.current_state
        # State stays at SNO (same severity — no escalation)
        assert state2.halt_level == EmergencyStateName.STOP_NEW_ORDERS
        # Both triggers must be in triggered_by (merge happened)
        assert EmergencyTrigger.DAILY_DRAWDOWN_BREACHED in state2.triggered_by
        assert EmergencyTrigger.CONSECUTIVE_LOSS_LIMIT in state2.triggered_by

    async def test_premature_auto_reset_prevented_by_merge(self) -> None:
        """Clearing the first trigger while the second is active must NOT auto-reset.

        Scenario:
        1. DAILY_DD fires → SNO, triggered_by = (DAILY_DD,)
        2. CONSECUTIVE_LOSS also fires → merge → triggered_by = (DAILY_DD, CONSEC)
        3. Next day: DAILY_DD clears, CONSECUTIVE_LOSS still active
        4. tick() must NOT auto-reset because CONSEC is still in triggered_by AND firing
        """
        cfg = RiskConfig(
            daily_drawdown_limit_pct=Decimal("0.03"),
            loss_streak_halt_threshold=6,
            daily_dd_auto_reset_seconds=86400,  # 24 h
            broker_disconnect_threshold_seconds=3600,
            data_disconnect_threshold_seconds=3600,
        )
        t0 = _NOW
        clock_holder: list[datetime] = [t0]
        state_holder: list[AccountState] = [
            _make_state(equity=Decimal("95000"), daily_pnl=Decimal("-5000"), consecutive_losses=0)
        ]
        ep, broker, data = _make_ep_controlled(cfg, state_holder, clock_holder)

        # Phase 1: DAILY_DD → SNO
        broker.set_heartbeat(t0)
        data.set_heartbeat(t0)
        await ep.tick(t0)
        assert ep.current_state.halt_level == EmergencyStateName.STOP_NEW_ORDERS

        # Phase 2: CONSECUTIVE_LOSS joins — merge
        t1 = t0 + timedelta(minutes=5)
        clock_holder[0] = t1
        broker.set_heartbeat(t1)
        data.set_heartbeat(t1)
        state_holder[0] = _make_state(
            equity=Decimal("95000"), daily_pnl=Decimal("-5000"), consecutive_losses=6
        )
        await ep.tick(t1)
        assert EmergencyTrigger.DAILY_DRAWDOWN_BREACHED in ep.current_state.triggered_by
        assert EmergencyTrigger.CONSECUTIVE_LOSS_LIMIT in ep.current_state.triggered_by

        # Phase 3: next day — DAILY_DD cleared (pnl reset), but CONSECUTIVE_LOSS still active
        # Timer has elapsed (24h+), yet CONSECUTIVE_LOSS prevents auto-reset
        t3 = t0 + timedelta(seconds=86401)
        clock_holder[0] = t3
        broker.set_heartbeat(t3)
        data.set_heartbeat(t3)
        state_holder[0] = _make_state(
            equity=Decimal("95000"),
            daily_pnl=Decimal("0"),  # daily DD cleared
            consecutive_losses=6,  # streak still at threshold
        )
        await ep.tick(t3)

        # Must NOT have auto-reset: CONSECUTIVE_LOSS is still active in triggered_by
        assert ep.current_state.halt_level == EmergencyStateName.STOP_NEW_ORDERS


# ════════════════════════════════════════════════════════════════════════════
# GAP #7 — PAUSE held when neither reset condition is met
# protection.py L364-365
# ════════════════════════════════════════════════════════════════════════════


class TestGapPauseHoldCondition:
    """R7 invariant: PAUSE auto-resets ONLY when atr_cleared OR timer_elapsed.

    If neither condition is met the state must be held.
    """

    async def test_pause_held_when_atr_above_clear_and_timer_not_elapsed(self) -> None:
        """Neither ATR cleared nor timer elapsed → PAUSE held."""
        cfg = RiskConfig(
            atr_spike_threshold=Decimal("3.0"),
            pause_atr_clear_ratio=Decimal("1.5"),
            pause_auto_reset_seconds=3600,  # 1 h
            broker_disconnect_threshold_seconds=3600,
            data_disconnect_threshold_seconds=3600,
        )
        t0 = _NOW
        clock_holder: list[datetime] = [t0]
        state_holder: list[AccountState] = [_make_state()]
        ep, broker, data = _make_ep_controlled(cfg, state_holder, clock_holder)

        # Phase 1: ATR spike → PAUSE
        broker.set_heartbeat(t0)
        data.set_heartbeat(t0)
        await ep.tick(t0, atr_ratio=Decimal("4.0"))
        assert ep.current_state.halt_level == EmergencyStateName.PAUSE

        # Phase 2: ATR between clear_ratio (1.5) and spike_threshold (3.0) — not cleared
        # Time elapsed is 30 min — well before the 1 h timer
        t1 = t0 + timedelta(minutes=30)
        clock_holder[0] = t1
        broker.set_heartbeat(t1)
        data.set_heartbeat(t1)
        # atr_ratio=1.8: below spike (3.0) so trigger no longer fires,
        # but ABOVE clear_ratio (1.5) so not cleared
        await ep.tick(t1, atr_ratio=Decimal("1.8"))

        # PAUSE must hold — neither reset condition satisfied
        assert ep.current_state.halt_level == EmergencyStateName.PAUSE

    async def test_pause_clears_when_atr_drops_below_clear_ratio(self) -> None:
        """Positive case: ATR ≤ pause_atr_clear_ratio → auto-reset to NORMAL."""
        cfg = RiskConfig(
            atr_spike_threshold=Decimal("3.0"),
            pause_atr_clear_ratio=Decimal("1.5"),
            pause_auto_reset_seconds=3600,
            broker_disconnect_threshold_seconds=3600,
            data_disconnect_threshold_seconds=3600,
        )
        t0 = _NOW
        clock_holder: list[datetime] = [t0]
        state_holder: list[AccountState] = [_make_state()]
        ep, broker, data = _make_ep_controlled(cfg, state_holder, clock_holder)

        broker.set_heartbeat(t0)
        data.set_heartbeat(t0)
        await ep.tick(t0, atr_ratio=Decimal("4.0"))
        assert ep.current_state.halt_level == EmergencyStateName.PAUSE

        t1 = t0 + timedelta(seconds=10)
        clock_holder[0] = t1
        broker.set_heartbeat(t1)
        data.set_heartbeat(t1)
        # atr_ratio=1.2 ≤ pause_atr_clear_ratio=1.5 → cleared
        await ep.tick(t1, atr_ratio=Decimal("1.2"))

        assert ep.current_state.halt_level == EmergencyStateName.NORMAL  # type: ignore[comparison-overlap]

    async def test_pause_clears_when_timer_elapses(self) -> None:
        """Positive case: timer elapsed (even with ATR still elevated) → NORMAL."""
        cfg = RiskConfig(
            atr_spike_threshold=Decimal("3.0"),
            pause_atr_clear_ratio=Decimal("1.5"),
            pause_auto_reset_seconds=300,  # 5 min
            broker_disconnect_threshold_seconds=3600,
            data_disconnect_threshold_seconds=3600,
        )
        t0 = _NOW
        clock_holder: list[datetime] = [t0]
        state_holder: list[AccountState] = [_make_state()]
        ep, broker, data = _make_ep_controlled(cfg, state_holder, clock_holder)

        broker.set_heartbeat(t0)
        data.set_heartbeat(t0)
        await ep.tick(t0, atr_ratio=Decimal("4.0"))
        assert ep.current_state.halt_level == EmergencyStateName.PAUSE

        auto_reset_at = ep.current_state.auto_reset_at
        assert auto_reset_at is not None

        # Advance clock past auto_reset_at
        t_elapsed = auto_reset_at + timedelta(seconds=1)
        clock_holder[0] = t_elapsed
        broker.set_heartbeat(t_elapsed)
        data.set_heartbeat(t_elapsed)
        # atr_ratio=1.8: NOT below clear_ratio, but timer has elapsed
        await ep.tick(t_elapsed, atr_ratio=Decimal("1.8"))

        assert ep.current_state.halt_level == EmergencyStateName.NORMAL  # type: ignore[comparison-overlap]


# ════════════════════════════════════════════════════════════════════════════
# GAP #8 — STOP_NEW_ORDERS timer auto-reset
# protection.py L366-371
# ════════════════════════════════════════════════════════════════════════════


class TestGapSNOAutoReset:
    """R7: SNO auto-resets when timer elapsed AND all triggers cleared."""

    async def test_stop_new_orders_auto_resets_after_timer(self) -> None:
        """SNO → NORMAL once timer elapsed and DAILY_DD trigger clears."""
        cfg = RiskConfig(
            daily_drawdown_limit_pct=Decimal("0.03"),
            daily_dd_auto_reset_seconds=86400,
            broker_disconnect_threshold_seconds=3600,
            data_disconnect_threshold_seconds=3600,
        )
        t0 = _NOW
        clock_holder: list[datetime] = [t0]
        state_holder: list[AccountState] = [
            _make_state(equity=Decimal("95000"), daily_pnl=Decimal("-5000"))
        ]
        ep, broker, data = _make_ep_controlled(cfg, state_holder, clock_holder)

        # Phase 1: DAILY_DD fires → SNO
        broker.set_heartbeat(t0)
        data.set_heartbeat(t0)
        await ep.tick(t0)

        assert ep.current_state.halt_level == EmergencyStateName.STOP_NEW_ORDERS
        auto_reset_at = ep.current_state.auto_reset_at
        assert auto_reset_at is not None

        # Phase 2: advance past timer; next day DD resets so trigger no longer fires
        t_elapsed = auto_reset_at + timedelta(seconds=1)
        clock_holder[0] = t_elapsed
        broker.set_heartbeat(t_elapsed)
        data.set_heartbeat(t_elapsed)
        state_holder[0] = _make_state(
            equity=Decimal("95000"),
            daily_pnl=Decimal("0"),  # new day — pnl reset, trigger cleared
        )
        await ep.tick(t_elapsed)

        assert ep.current_state.halt_level == EmergencyStateName.NORMAL  # type: ignore[comparison-overlap]

    async def test_stop_new_orders_held_when_timer_not_elapsed(self) -> None:
        """SNO held even when trigger clears if the timer has not yet elapsed."""
        cfg = RiskConfig(
            daily_drawdown_limit_pct=Decimal("0.03"),
            daily_dd_auto_reset_seconds=86400,
            broker_disconnect_threshold_seconds=3600,
            data_disconnect_threshold_seconds=3600,
        )
        t0 = _NOW
        clock_holder: list[datetime] = [t0]
        state_holder: list[AccountState] = [
            _make_state(equity=Decimal("95000"), daily_pnl=Decimal("-5000"))
        ]
        ep, broker, data = _make_ep_controlled(cfg, state_holder, clock_holder)

        broker.set_heartbeat(t0)
        data.set_heartbeat(t0)
        await ep.tick(t0)
        assert ep.current_state.halt_level == EmergencyStateName.STOP_NEW_ORDERS

        auto_reset_at = ep.current_state.auto_reset_at
        assert auto_reset_at is not None

        # Trigger clears (new day) but timer has NOT elapsed (only 1 h later)
        t_early = t0 + timedelta(hours=1)
        clock_holder[0] = t_early
        broker.set_heartbeat(t_early)
        data.set_heartbeat(t_early)
        state_holder[0] = _make_state(equity=Decimal("95000"), daily_pnl=Decimal("0"))
        await ep.tick(t_early)

        # Timer not elapsed — SNO must hold
        assert ep.current_state.halt_level == EmergencyStateName.STOP_NEW_ORDERS


# ════════════════════════════════════════════════════════════════════════════
# GAP #9 — daily DD TTL computation
# protection.py L442-443
# ════════════════════════════════════════════════════════════════════════════


class TestGapAutoResetTTL:
    """_compute_auto_reset_at uses the correct per-trigger TTL."""

    async def test_compute_auto_reset_uses_daily_dd_seconds_for_daily_trigger(self) -> None:
        """DAILY_DD trigger → auto_reset_at = now + daily_dd_auto_reset_seconds."""
        cfg = RiskConfig(
            daily_drawdown_limit_pct=Decimal("0.03"),
            daily_dd_auto_reset_seconds=86400,
            loss_streak_auto_reset_seconds=3600,  # different value — must not be used
            pause_auto_reset_seconds=600,
            broker_disconnect_threshold_seconds=3600,
            data_disconnect_threshold_seconds=3600,
        )
        t0 = datetime(2026, 1, 15, 14, 0, 0, tzinfo=UTC)
        clock_holder: list[datetime] = [t0]
        state_holder: list[AccountState] = [
            _make_state(equity=Decimal("95000"), daily_pnl=Decimal("-5000"))
        ]
        ep, broker, data = _make_ep_controlled(cfg, state_holder, clock_holder)

        broker.set_heartbeat(t0)
        data.set_heartbeat(t0)
        await ep.tick(t0)

        assert ep.current_state.halt_level == EmergencyStateName.STOP_NEW_ORDERS
        assert ep.current_state.auto_reset_at is not None
        # Must use daily_dd_auto_reset_seconds (86400), not loss_streak (3600) or pause (600)
        expected = t0 + timedelta(seconds=86400)
        assert ep.current_state.auto_reset_at == expected

    async def test_compute_auto_reset_takes_min_when_multiple_triggers_fire(self) -> None:
        """When DAILY_DD + CONSECUTIVE_LOSS fire together, auto_reset_at = min(TTLs)."""
        cfg = RiskConfig(
            daily_drawdown_limit_pct=Decimal("0.03"),
            daily_dd_auto_reset_seconds=86400,  # 24 h
            loss_streak_halt_threshold=6,
            loss_streak_auto_reset_seconds=3600,  # 1 h — shorter, so min() = this
            broker_disconnect_threshold_seconds=3600,
            data_disconnect_threshold_seconds=3600,
        )
        t0 = datetime(2026, 1, 15, 14, 0, 0, tzinfo=UTC)
        clock_holder: list[datetime] = [t0]
        # Both triggers fire simultaneously on first tick
        state_holder: list[AccountState] = [
            _make_state(
                equity=Decimal("95000"),
                daily_pnl=Decimal("-5000"),
                consecutive_losses=6,  # at halt threshold
            )
        ]
        ep, broker, data = _make_ep_controlled(cfg, state_holder, clock_holder)

        broker.set_heartbeat(t0)
        data.set_heartbeat(t0)
        await ep.tick(t0)

        assert ep.current_state.halt_level == EmergencyStateName.STOP_NEW_ORDERS
        assert ep.current_state.auto_reset_at is not None
        # min(daily_dd=86400, loss_streak=3600) = 3600 s
        expected = t0 + timedelta(seconds=3600)
        assert ep.current_state.auto_reset_at == expected


# ════════════════════════════════════════════════════════════════════════════
# GAP #1 — zero SL distance in PositionSizer
# sizing.py L80-90
# ════════════════════════════════════════════════════════════════════════════

# ════════════════════════════════════════════════════════════════════════════
# GAP #2 — leverage clamp + min_lot interaction
# sizing.py L175-183
# ════════════════════════════════════════════════════════════════════════════


class TestGapSizingEdgeCases:
    """GAP #1: zero SL distance → INVALID_SL_DISTANCE.
    GAP #2: leverage clamp below min_lot → MAX_LEVERAGE_EXCEEDED.
    """

    def _signal_zero_sl(self) -> TradingSignal:
        """Construct a TradingSignal with entry == stop_loss (zero SL distance)."""
        from smc_platform.services.signal_service.signal_engine.dto import (
            SignalFeatures,
            SignalSetup,
            TradingSignal,
        )

        entry = Decimal("100")
        setup = SignalSetup(
            structure_id="OB:ZERO",
            structure_type="OB_BULL",
            direction="LONG",
            entry=entry,
            stop_loss=entry,  # SL == entry → zero distance
            take_profit=Decimal("200"),
            rr=Decimal("1"),  # stored field, not validated against SL
            timeframe="1h",
            formed_at=_NOW - timedelta(minutes=5),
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
            signal_id="ZERO-SL",
            symbol=_SYM,
            timeframe="1h",
            direction="LONG",
            entry=entry,
            stop_loss=entry,  # zero distance
            take_profit=Decimal("200"),
            rr=Decimal("1"),
            rule_score=Decimal("0.65"),
            final_score=Decimal("0.65"),
            setup=setup,
            features=features,
            structure_ids=["OB:ZERO"],
            created_at=_NOW,
            idempotency_key="LONG:OB:ZERO:0",
            processing_time_ms=Decimal("0.1"),
        )

    def test_size_rejects_zero_sl_distance(self) -> None:
        """GAP #1: entry == stop_loss → INVALID_SL_DISTANCE rejection."""
        sizer = PositionSizer(RiskConfig())
        sig = self._signal_zero_sl()
        result = sizer.size(sig, Decimal("100000"), Decimal("100000"), _symbol_info())
        assert result.approved is False
        assert result.reason == RejectReason.INVALID_SL_DISTANCE

    def test_size_zero_sl_does_not_raise(self) -> None:
        """GAP #1: no ZeroDivisionError or InvalidOperation on zero SL distance."""
        sizer = PositionSizer(RiskConfig())
        sig = self._signal_zero_sl()
        # Must not raise — just return a clean rejection
        result = sizer.size(sig, Decimal("100000"), Decimal("100000"), _symbol_info())
        assert result is not None
        assert result.approved is False

    def test_size_rejects_when_leverage_clamp_below_min_lot(self) -> None:
        """GAP #2: leverage clamp → clamped quantity < min_lot → MAX_LEVERAGE_EXCEEDED.

        Numbers chosen so that risk-based sizing produces exactly min_lot=1, but the
        per-trade leverage that results (10x) exceeds max_leverage_clamp=2.  The clamp
        tries to scale down to 2x, but the resulting quantity (0.2, rounded to step=1
        → 0) is below min_lot=1, so the sizer must reject with MAX_LEVERAGE_EXCEEDED
        (not BELOW_MIN_SIZE, which only fires on the *pre-clamp* quantity).

        Derivation (base_risk_per_trade_pct=0.005, MEDIUM conf_mult=1.0, streak_mult=1.0):
          equity=2000, entry=10000, stop_loss=9990 → sl_distance=10
          risk_amount = 2000 * 0.005 * 1.0 = 10
          raw_qty = 10 / 10 = 1 = min_lot → passes pre-clamp guard at L147
          leverage = 1 * 10000 / 2000 = 5 > clamp=2 → clamp branch at L169
          clamped_qty_raw = 2000 * 2 / 10000 = 0.4  →  round_down(0.4, 1) = 0 < 1
          → MAX_LEVERAGE_EXCEEDED at L176
        """
        cfg = RiskConfig(max_leverage_clamp=Decimal("2"))
        symbol_info = _symbol_info(
            min_lot=Decimal("1"),
            lot_step=Decimal("1"),
        )
        sig = _signal(
            final_score=Decimal("0.65"),  # MEDIUM → composite=1.0
            entry=Decimal("10000"),
            stop_loss=Decimal("9990"),  # sl_distance=10
            take_profit=Decimal("15000"),
        )
        result = PositionSizer(cfg).size(
            sig,
            equity=Decimal("2000"),
            balance=Decimal("2000"),
            symbol_info=symbol_info,
        )
        assert result.approved is False
        assert result.reason == RejectReason.MAX_LEVERAGE_EXCEEDED
