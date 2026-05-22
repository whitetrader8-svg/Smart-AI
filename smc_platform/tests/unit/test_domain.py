"""Unit tests for shared domain value objects."""
import decimal
from datetime import UTC, datetime
from decimal import Decimal

import pydantic
import pytest

from smc_platform.shared.domain.candle import Candle
from smc_platform.shared.domain.enums import (
    Confidence,
    MarketRegime,
    OrderStatus,
    OrderType,
    PositionStatus,
    Side,
    SignalDirection,
    TimeInForce,
    Trend,
)
from smc_platform.shared.domain.order import Fill, Order
from smc_platform.shared.domain.position import Position
from smc_platform.shared.domain.signal import Signal
from smc_platform.shared.domain.structure import (
    FVG,
    BOSEvent,
    CHoCHEvent,
    LiquidityZone,
    OrderBlock,
    SwingPoint,
)

UTC = UTC
NOW = datetime(2024, 1, 15, 12, 0, 0, tzinfo=UTC)


# ── helpers ────────────────────────────────────────────────────────────────────


def _candle(**overrides: object) -> Candle:
    defaults: dict[str, object] = dict(
        symbol="BTCUSDT",
        timeframe="1h",
        timestamp=NOW,
        open=Decimal("50000"),
        high=Decimal("51000"),
        low=Decimal("49000"),
        close=Decimal("50500"),
        volume=Decimal("100"),
    )
    return Candle(**{**defaults, **overrides})  # type: ignore[arg-type]


def _order(**overrides: object) -> Order:
    defaults: dict[str, object] = dict(
        order_id="ord-1",
        symbol="BTCUSDT",
        side=Side.BUY,
        order_type=OrderType.MARKET,
        quantity=Decimal("0.1"),
        created_at=NOW,
        updated_at=NOW,
    )
    return Order(**{**defaults, **overrides})  # type: ignore[arg-type]


def _position(**overrides: object) -> Position:
    defaults: dict[str, object] = dict(
        position_id="pos-1",
        symbol="BTCUSDT",
        side=Side.BUY,
        quantity=Decimal("0.1"),
        entry_price=Decimal("50000"),
        current_price=Decimal("51000"),
        opened_at=NOW,
    )
    return Position(**{**defaults, **overrides})  # type: ignore[arg-type]


def _signal(**overrides: object) -> Signal:
    defaults: dict[str, object] = dict(
        signal_id="sig-1",
        symbol="BTCUSDT",
        timeframe="4h",
        direction=SignalDirection.LONG,
        entry=Decimal("50000"),
        sl=Decimal("49000"),
        tp=Decimal("52000"),
        score=0.85,
        confidence=Confidence.HIGH,
        generated_at=NOW,
    )
    return Signal(**{**defaults, **overrides})  # type: ignore[arg-type]


# ── Candle ─────────────────────────────────────────────────────────────────────


class TestCandle:
    def test_valid_candle(self) -> None:
        c = _candle()
        assert c.symbol == "BTCUSDT"
        assert c.high == Decimal("51000")
        assert c.timestamp.tzinfo is not None

    def test_low_greater_than_high_raises(self) -> None:
        with pytest.raises(pydantic.ValidationError, match="low"):
            _candle(low=Decimal("52000"), high=Decimal("51000"))

    def test_open_above_high_raises(self) -> None:
        with pytest.raises(pydantic.ValidationError, match="open"):
            _candle(open=Decimal("52000"))

    def test_open_below_low_raises(self) -> None:
        with pytest.raises(pydantic.ValidationError, match="open"):
            _candle(open=Decimal("48000"))

    def test_close_above_high_raises(self) -> None:
        with pytest.raises(pydantic.ValidationError, match="close"):
            _candle(close=Decimal("52000"))

    def test_close_below_low_raises(self) -> None:
        with pytest.raises(pydantic.ValidationError, match="close"):
            _candle(close=Decimal("48000"))

    def test_negative_volume_raises(self) -> None:
        with pytest.raises(pydantic.ValidationError):
            _candle(volume=Decimal("-1"))

    def test_naive_timestamp_raises(self) -> None:
        with pytest.raises(pydantic.ValidationError, match="timezone"):
            _candle(timestamp=datetime(2024, 1, 15, 12, 0, 0))

    def test_non_utc_timestamp_normalised(self) -> None:
        import datetime as dt

        eastern = dt.timezone(dt.timedelta(hours=-5))
        ts = datetime(2024, 1, 15, 7, 0, 0, tzinfo=eastern)
        c = _candle(timestamp=ts)
        assert c.timestamp.tzinfo == UTC
        assert c.timestamp.hour == 12

    def test_json_round_trip(self) -> None:
        c = _candle()
        restored = Candle.model_validate_json(c.model_dump_json())
        assert restored == c

    def test_immutable(self) -> None:
        c = _candle()
        with pytest.raises(pydantic.ValidationError):
            c.close = Decimal("99999")  # type: ignore[misc]

    def test_str_contains_symbol_and_timeframe(self) -> None:
        s = str(_candle())
        assert "BTCUSDT" in s
        assert "1h" in s


# ── Fill & Order ───────────────────────────────────────────────────────────────


class TestFill:
    def _fill(self, **overrides: object) -> Fill:
        defaults: dict[str, object] = dict(
            fill_id="fill-1",
            order_id="ord-1",
            timestamp=NOW,
            price=Decimal("50000"),
            quantity=Decimal("0.1"),
            commission=Decimal("5"),
        )
        return Fill(**{**defaults, **overrides})  # type: ignore[arg-type]

    def test_valid_fill(self) -> None:
        f = self._fill()
        assert f.price == Decimal("50000")

    def test_zero_price_raises(self) -> None:
        with pytest.raises(pydantic.ValidationError):
            self._fill(price=Decimal("0"))

    def test_negative_commission_raises(self) -> None:
        with pytest.raises(pydantic.ValidationError):
            self._fill(commission=Decimal("-1"))

    def test_json_round_trip(self) -> None:
        f = self._fill()
        assert Fill.model_validate_json(f.model_dump_json()) == f

    def test_str(self) -> None:
        assert "fill-1" in str(self._fill())


class TestOrder:
    def test_market_order(self) -> None:
        o = _order()
        assert o.order_type == OrderType.MARKET
        assert o.price is None

    def test_limit_order_requires_price(self) -> None:
        with pytest.raises(pydantic.ValidationError, match="price"):
            _order(order_type=OrderType.LIMIT)

    def test_valid_limit_order(self) -> None:
        o = _order(order_type=OrderType.LIMIT, price=Decimal("49500"))
        assert o.price == Decimal("49500")

    def test_stop_order_requires_stop_price(self) -> None:
        with pytest.raises(pydantic.ValidationError, match="stop_price"):
            _order(order_type=OrderType.STOP)

    def test_stop_limit_requires_both_prices(self) -> None:
        with pytest.raises(pydantic.ValidationError):
            _order(order_type=OrderType.STOP_LIMIT, price=Decimal("49500"))

    def test_valid_stop_limit_order(self) -> None:
        o = _order(
            order_type=OrderType.STOP_LIMIT,
            price=Decimal("49500"),
            stop_price=Decimal("49600"),
        )
        assert o.stop_price == Decimal("49600")

    def test_zero_quantity_raises(self) -> None:
        with pytest.raises(pydantic.ValidationError):
            _order(quantity=Decimal("0"))

    def test_default_status_pending(self) -> None:
        assert _order().status == OrderStatus.PENDING

    def test_fills_default_empty_tuple(self) -> None:
        assert _order().fills == ()

    def test_json_round_trip(self) -> None:
        o = _order()
        assert Order.model_validate_json(o.model_dump_json()) == o

    def test_json_round_trip_with_fills(self) -> None:
        fill = Fill(
            fill_id="f1",
            order_id="ord-1",
            timestamp=NOW,
            price=Decimal("50000"),
            quantity=Decimal("0.1"),
            commission=Decimal("5"),
        )
        o = _order(fills=(fill,), status=OrderStatus.FILLED)
        restored = Order.model_validate_json(o.model_dump_json())
        assert restored == o
        assert len(restored.fills) == 1

    def test_immutable(self) -> None:
        o = _order()
        with pytest.raises(pydantic.ValidationError):
            o.status = OrderStatus.FILLED  # type: ignore[misc]

    def test_str(self) -> None:
        assert "BTCUSDT" in str(_order())


# ── Position ───────────────────────────────────────────────────────────────────


class TestPosition:
    def test_long_unrealized_pnl_profit(self) -> None:
        p = _position(entry_price=Decimal("50000"), current_price=Decimal("51000"))
        assert p.unrealized_pnl == Decimal("100")  # (51000-50000)*0.1

    def test_long_unrealized_pnl_loss(self) -> None:
        p = _position(entry_price=Decimal("50000"), current_price=Decimal("49000"))
        assert p.unrealized_pnl == Decimal("-100")

    def test_short_unrealized_pnl_profit(self) -> None:
        p = _position(
            side=Side.SELL,
            entry_price=Decimal("50000"),
            current_price=Decimal("49000"),
        )
        assert p.unrealized_pnl == Decimal("100")  # (50000-49000)*0.1

    def test_short_unrealized_pnl_loss(self) -> None:
        p = _position(
            side=Side.SELL,
            entry_price=Decimal("50000"),
            current_price=Decimal("51000"),
        )
        assert p.unrealized_pnl == Decimal("-100")

    def test_total_pnl(self) -> None:
        p = _position(
            entry_price=Decimal("50000"),
            current_price=Decimal("51000"),
            realized_pnl=Decimal("50"),
        )
        assert p.total_pnl == Decimal("150")

    def test_closed_position_requires_closed_at(self) -> None:
        with pytest.raises(pydantic.ValidationError, match="closed_at"):
            _position(status=PositionStatus.CLOSED)

    def test_valid_closed_position(self) -> None:
        p = _position(status=PositionStatus.CLOSED, closed_at=NOW)
        assert p.closed_at == NOW

    def test_zero_quantity_raises(self) -> None:
        with pytest.raises(pydantic.ValidationError):
            _position(quantity=Decimal("0"))

    def test_json_round_trip(self) -> None:
        p = _position()
        assert Position.model_validate_json(p.model_dump_json()) == p

    def test_json_round_trip_preserves_high_precision_pnl(self) -> None:
        # These two prices differ by exactly 1 ULP at 17 decimal places.
        # The subtraction yields Decimal("1"), so unrealized_pnl == quantity
        # — which has 18 significant digits, beyond float64's 15-17 digit limit.
        entry = Decimal("1.00000000000000001")
        current = Decimal("2.00000000000000001")
        qty = Decimal("1.23456789012345678")  # 18 significant digits

        p = _position(entry_price=entry, current_price=current, quantity=qty)

        expected_upnl = p.unrealized_pnl  # == qty == 1.23456789012345678
        assert len(str(expected_upnl).split(".")[-1]) > 15, (
            "test precondition: unrealized_pnl must have >15 decimal places"
        )

        json_str = p.model_dump_json()
        restored = Position.model_validate_json(json_str)

        # 1. Numeric equality of the computed property
        assert restored.unrealized_pnl == expected_upnl

        # 2. Bit-for-bit: exact Decimal coefficient + exponent must match.
        #    Decimal.as_tuple() exposes (sign, digits-tuple, exponent) —
        #    the only comparison that catches silent trailing-zero loss.
        assert restored.quantity.as_tuple() == p.quantity.as_tuple()
        assert restored.entry_price.as_tuple() == p.entry_price.as_tuple()
        assert restored.current_price.as_tuple() == p.current_price.as_tuple()

        # 3. Demonstrate the failure mode: float cannot represent qty exactly.
        #    If Pydantic had serialised Decimal as float, this would corrupt data.
        import json as _json

        raw = _json.loads(json_str)
        assert isinstance(raw["quantity"], str), (
            "Decimal must be serialised as JSON string, not float"
        )
        assert raw["quantity"] == str(qty)
        assert Decimal(str(float(qty))) != qty, (
            "float(qty) loses precision — confirms string serialisation is required"
        )

    def test_immutable(self) -> None:
        p = _position()
        with pytest.raises(pydantic.ValidationError):
            p.current_price = Decimal("99999")  # type: ignore[misc]

    def test_str_contains_symbol(self) -> None:
        assert "BTCUSDT" in str(_position())


# ── Signal ─────────────────────────────────────────────────────────────────────


class TestSignal:
    def test_valid_long_signal(self) -> None:
        s = _signal()
        assert s.direction == SignalDirection.LONG
        assert s.sl < s.entry < s.tp

    def test_valid_short_signal(self) -> None:
        s = _signal(
            direction=SignalDirection.SHORT,
            entry=Decimal("50000"),
            sl=Decimal("51000"),
            tp=Decimal("48000"),
        )
        assert s.tp < s.entry < s.sl

    def test_long_signal_bad_sl_raises(self) -> None:
        with pytest.raises(pydantic.ValidationError, match="LONG"):
            _signal(sl=Decimal("51000"))  # sl > entry

    def test_long_signal_bad_tp_raises(self) -> None:
        with pytest.raises(pydantic.ValidationError, match="LONG"):
            _signal(tp=Decimal("48000"))  # tp < entry

    def test_short_signal_bad_relationship_raises(self) -> None:
        with pytest.raises(pydantic.ValidationError, match="SHORT"):
            _signal(
                direction=SignalDirection.SHORT,
                entry=Decimal("50000"),
                sl=Decimal("49000"),  # sl < entry for SHORT — wrong
                tp=Decimal("48000"),
            )

    def test_score_above_one_raises(self) -> None:
        with pytest.raises(pydantic.ValidationError):
            _signal(score=1.1)

    def test_score_below_zero_raises(self) -> None:
        with pytest.raises(pydantic.ValidationError):
            _signal(score=-0.1)

    def test_risk_reward(self) -> None:
        # entry=50000, sl=49000, tp=52000 → risk=1000, reward=2000, R:R=2
        s = _signal()
        assert s.risk_reward == Decimal("2")

    def test_features_default_empty(self) -> None:
        assert _signal().features == {}

    def test_features_stored(self) -> None:
        s = _signal(features={"rsi": 65.0, "atr": 1200.5})
        assert s.features["rsi"] == 65.0

    def test_json_round_trip(self) -> None:
        s = _signal(features={"rsi": 65.0})
        assert Signal.model_validate_json(s.model_dump_json()) == s

    def test_immutable(self) -> None:
        s = _signal()
        with pytest.raises(pydantic.ValidationError):
            s.score = 0.1  # type: ignore[misc]

    def test_str(self) -> None:
        s = str(_signal())
        assert "BTCUSDT" in s
        assert "LONG" in s


# ── SMC Structures ─────────────────────────────────────────────────────────────


class TestOrderBlock:
    def test_valid(self) -> None:
        ob = OrderBlock(
            symbol="BTCUSDT",
            timeframe="4h",
            direction=SignalDirection.LONG,
            high=Decimal("51000"),
            low=Decimal("50000"),
            formed_at=NOW,
        )
        assert not ob.is_mitigated

    def test_low_gte_high_raises(self) -> None:
        with pytest.raises(pydantic.ValidationError, match="low"):
            OrderBlock(
                symbol="BTCUSDT",
                timeframe="4h",
                direction=SignalDirection.LONG,
                high=Decimal("50000"),
                low=Decimal("51000"),
                formed_at=NOW,
            )

    def test_json_round_trip(self) -> None:
        ob = OrderBlock(
            symbol="BTCUSDT",
            timeframe="4h",
            direction=SignalDirection.SHORT,
            high=Decimal("51000"),
            low=Decimal("50000"),
            formed_at=NOW,
        )
        assert OrderBlock.model_validate_json(ob.model_dump_json()) == ob

    def test_str(self) -> None:
        ob = OrderBlock(
            symbol="BTCUSDT",
            timeframe="4h",
            direction=SignalDirection.LONG,
            high=Decimal("51000"),
            low=Decimal("50000"),
            formed_at=NOW,
        )
        assert "OB(" in str(ob)


class TestFVG:
    def test_valid(self) -> None:
        fvg = FVG(
            symbol="BTCUSDT",
            timeframe="1h",
            direction=SignalDirection.LONG,
            upper=Decimal("50500"),
            lower=Decimal("50100"),
            formed_at=NOW,
        )
        assert fvg.size == Decimal("400")

    def test_lower_gte_upper_raises(self) -> None:
        with pytest.raises(pydantic.ValidationError, match="lower"):
            FVG(
                symbol="BTCUSDT",
                timeframe="1h",
                direction=SignalDirection.LONG,
                upper=Decimal("50000"),
                lower=Decimal("50500"),
                formed_at=NOW,
            )

    def test_json_round_trip(self) -> None:
        fvg = FVG(
            symbol="BTCUSDT",
            timeframe="1h",
            direction=SignalDirection.SHORT,
            upper=Decimal("50500"),
            lower=Decimal("50100"),
            formed_at=NOW,
        )
        assert FVG.model_validate_json(fvg.model_dump_json()) == fvg

    def test_str(self) -> None:
        fvg = FVG(
            symbol="BTCUSDT",
            timeframe="1h",
            direction=SignalDirection.LONG,
            upper=Decimal("50500"),
            lower=Decimal("50100"),
            formed_at=NOW,
        )
        assert "FVG(" in str(fvg)


class TestSwingPoint:
    def test_swing_high(self) -> None:
        sp = SwingPoint(
            symbol="BTCUSDT", timeframe="4h", is_high=True,
            price=Decimal("51000"), formed_at=NOW,
        )
        assert "SH" in str(sp)

    def test_swing_low(self) -> None:
        sp = SwingPoint(
            symbol="BTCUSDT", timeframe="4h", is_high=False,
            price=Decimal("49000"), formed_at=NOW,
        )
        assert "SL" in str(sp)

    def test_json_round_trip(self) -> None:
        sp = SwingPoint(
            symbol="BTCUSDT", timeframe="4h", is_high=True,
            price=Decimal("51000"), formed_at=NOW,
        )
        assert SwingPoint.model_validate_json(sp.model_dump_json()) == sp


class TestLiquidityZone:
    def test_valid(self) -> None:
        lz = LiquidityZone(
            symbol="BTCUSDT", timeframe="1d",
            level=Decimal("50000"), formed_at=NOW,
        )
        assert not lz.is_swept
        assert "intact" in str(lz)

    def test_json_round_trip(self) -> None:
        lz = LiquidityZone(
            symbol="BTCUSDT", timeframe="1d",
            level=Decimal("50000"), formed_at=NOW, is_swept=True,
        )
        assert LiquidityZone.model_validate_json(lz.model_dump_json()) == lz


class TestBOSEvent:
    def test_valid(self) -> None:
        bos = BOSEvent(
            symbol="BTCUSDT", timeframe="4h",
            direction=SignalDirection.LONG,
            break_level=Decimal("51000"), occurred_at=NOW,
        )
        assert "BOS(" in str(bos)

    def test_json_round_trip(self) -> None:
        bos = BOSEvent(
            symbol="BTCUSDT", timeframe="4h",
            direction=SignalDirection.SHORT,
            break_level=Decimal("49000"), occurred_at=NOW,
        )
        assert BOSEvent.model_validate_json(bos.model_dump_json()) == bos


class TestCHoCHEvent:
    def test_valid(self) -> None:
        choch = CHoCHEvent(
            symbol="BTCUSDT", timeframe="1h",
            direction=SignalDirection.LONG,
            break_level=Decimal("50500"), occurred_at=NOW,
        )
        assert "CHoCH(" in str(choch)

    def test_json_round_trip(self) -> None:
        choch = CHoCHEvent(
            symbol="BTCUSDT", timeframe="1h",
            direction=SignalDirection.LONG,
            break_level=Decimal("50500"), occurred_at=NOW,
        )
        assert CHoCHEvent.model_validate_json(choch.model_dump_json()) == choch


# ── Enums ──────────────────────────────────────────────────────────────────────


class TestEnums:
    def test_side_values(self) -> None:
        assert Side.BUY == "BUY"
        assert Side.SELL == "SELL"

    def test_order_type_values(self) -> None:
        assert OrderType.MARKET == "MARKET"
        assert OrderType.STOP_LIMIT == "STOP_LIMIT"

    def test_order_status_values(self) -> None:
        assert OrderStatus.PARTIALLY_FILLED == "PARTIALLY_FILLED"

    def test_time_in_force_values(self) -> None:
        assert TimeInForce.GTC == "GTC"
        assert TimeInForce.FOK == "FOK"

    def test_signal_direction_values(self) -> None:
        assert SignalDirection.LONG == "LONG"
        assert SignalDirection.SHORT == "SHORT"

    def test_confidence_values(self) -> None:
        assert Confidence.LOW == "LOW"
        assert Confidence.HIGH == "HIGH"

    def test_trend_values(self) -> None:
        assert Trend.BULLISH == "BULLISH"
        assert Trend.RANGE == "RANGE"

    def test_market_regime_values(self) -> None:
        assert MarketRegime.CRISIS == "CRISIS"
        assert MarketRegime.TRENDING_LOW_VOL == "TRENDING_LOW_VOL"

    def test_position_status_values(self) -> None:
        assert PositionStatus.OPEN == "OPEN"
        assert PositionStatus.CLOSED == "CLOSED"


# ── Decimal context ────────────────────────────────────────────────────────────


class TestDecimalContext:
    """Verify configure_decimal_context() sets the correct arithmetic guarantees."""

    def setup_method(self) -> None:
        from smc_platform.shared.domain.precision import configure_decimal_context

        configure_decimal_context()

    def test_precision_is_28(self) -> None:
        from smc_platform.shared.domain.precision import get_context

        assert get_context().prec == 28

    def test_rounding_is_half_even(self) -> None:
        from smc_platform.shared.domain.precision import get_context

        assert get_context().rounding == decimal.ROUND_HALF_EVEN

    def test_trap_division_by_zero(self) -> None:
        with pytest.raises(decimal.DivisionByZero):
            Decimal("1") / Decimal("0")

    def test_trap_invalid_operation(self) -> None:
        with pytest.raises(decimal.InvalidOperation):
            Decimal("0") / Decimal("0")  # 0/0 is indeterminate → InvalidOperation

    def test_trap_overflow(self) -> None:
        from smc_platform.shared.domain.precision import PRECISION, get_context

        ctx = get_context()
        assert ctx.traps[decimal.Overflow]
        assert ctx.prec == PRECISION

    def test_default_context_patched(self) -> None:
        from smc_platform.shared.domain.precision import PRECISION, ROUNDING

        assert decimal.DefaultContext.prec == PRECISION
        assert decimal.DefaultContext.rounding == ROUNDING

    def test_constants_values(self) -> None:
        from smc_platform.shared.domain.precision import PRECISION, ROUNDING

        assert PRECISION == 28
        assert ROUNDING == decimal.ROUND_HALF_EVEN
