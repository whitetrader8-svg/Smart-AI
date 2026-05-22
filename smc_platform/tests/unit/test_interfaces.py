"""Unit tests for shared/interfaces — providers, DTOs, and exceptions."""
from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pydantic
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from smc_platform.shared.domain.candle import Candle
from smc_platform.shared.domain.enums import (
    Confidence,
    OrderStatus,
    OrderType,
    PositionStatus,
    Side,
)
from smc_platform.shared.domain.order import Order
from smc_platform.shared.domain.position import Position
from smc_platform.shared.interfaces.broker import BrokerProvider
from smc_platform.shared.interfaces.dto import (
    AccountInfo,
    Balance,
    NewsEvent,
    OrderResult,
    OrderUpdate,
    PositionUpdate,
    Quote,
    SymbolInfo,
    ValidationIssue,
    ValidationReport,
)
from smc_platform.shared.interfaces.exceptions import (
    AuthenticationError,
    DataValidationError,
    InconsistentDataError,
    InsufficientBalanceError,
    OrderRejectedError,
    ProviderError,
    RateLimitError,
    SymbolNotSupportedError,
)
from smc_platform.shared.interfaces.exceptions import ConnectionError as ProviderConnectionError
from smc_platform.shared.interfaces.market_data import MarketDataProvider
from smc_platform.shared.interfaces.news import NewsProvider
from smc_platform.tests.mocks import (
    MockBrokerProvider,
    MockMarketDataProvider,
    MockNewsProvider,
)

UTC = UTC
NOW = datetime(2024, 6, 1, 12, 0, 0, tzinfo=UTC)


# ── Fixtures ───────────────────────────────────────────────────────────────────


def _candle(ts: datetime = NOW, symbol: str = "BTCUSDT", tf: str = "1h") -> Candle:
    return Candle(
        symbol=symbol,
        timeframe=tf,
        timestamp=ts,
        open=Decimal("50000"),
        high=Decimal("51000"),
        low=Decimal("49000"),
        close=Decimal("50500"),
        volume=Decimal("100"),
    )


def _order(ts: datetime = NOW) -> Order:
    return Order(
        order_id="cli-001",
        symbol="BTCUSDT",
        side=Side.BUY,
        order_type=OrderType.MARKET,
        quantity=Decimal("0.1"),
        created_at=ts,
        updated_at=ts,
    )


def _position(ts: datetime = NOW) -> Position:
    return Position(
        position_id="pos-001",
        symbol="BTCUSDT",
        side=Side.BUY,
        quantity=Decimal("0.1"),
        entry_price=Decimal("50000"),
        current_price=Decimal("51000"),
        opened_at=ts,
    )


# ── 1. Abstract classes cannot be instantiated directly ───────────────────────


class TestAbstractInstantiation:
    def test_market_data_provider_is_abstract(self) -> None:
        with pytest.raises(TypeError):
            MarketDataProvider()  # type: ignore[abstract]

    def test_broker_provider_is_abstract(self) -> None:
        with pytest.raises(TypeError):
            BrokerProvider()  # type: ignore[abstract]

    def test_news_provider_is_abstract(self) -> None:
        with pytest.raises(TypeError):
            NewsProvider()  # type: ignore[abstract]


# ── 2. Incomplete implementations cannot be instantiated ──────────────────────


class TestIncompleteImplementation:
    def test_partial_market_data_cannot_instantiate(self) -> None:
        class Partial(MarketDataProvider):
            @property
            def supported_timeframes(self) -> frozenset[str]:
                return frozenset()

            # missing: supported_symbols, max_history_bars, is_connected,
            #          get_historical_candles, stream_candles,
            #          get_current_quote, validate_data

        with pytest.raises(TypeError):
            Partial()  # type: ignore[abstract]

    def test_partial_broker_cannot_instantiate(self) -> None:
        class Partial(BrokerProvider):
            @property
            def is_connected(self) -> bool:
                return True

            # missing: all other abstract methods

        with pytest.raises(TypeError):
            Partial()  # type: ignore[abstract]

    def test_partial_news_cannot_instantiate(self) -> None:
        class Partial(NewsProvider):
            async def get_events(self, start, end, impact_filter=None, currency_filter=None):  # type: ignore[override]
                return []

            # missing: stream_events

        with pytest.raises(TypeError):
            Partial()  # type: ignore[abstract]


# ── 3. Minimal stub implementations ───────────────────────────────────────────


class TestMockMarketDataProvider:
    def test_creates_successfully(self) -> None:
        mock = MockMarketDataProvider()
        assert mock.is_connected is True
        assert "1h" in mock.supported_timeframes
        assert mock.supported_symbols is None
        assert mock.max_history_bars is None

    @pytest.mark.asyncio
    async def test_get_historical_candles_filters_correctly(self) -> None:

        t0 = NOW
        t1 = NOW.replace(hour=13)
        t2 = NOW.replace(hour=14)
        candles = [_candle(t0), _candle(t1), _candle(t2)]
        mock = MockMarketDataProvider(candles=candles)

        result = await mock.get_historical_candles(
            "BTCUSDT", "1h", t0, t1.replace(hour=13, minute=30)
        )
        assert len(result) == 2

    @pytest.mark.asyncio
    async def test_get_historical_candles_limit(self) -> None:
        t0, t1, t2 = NOW.replace(hour=10), NOW.replace(hour=11), NOW.replace(hour=12)
        mock = MockMarketDataProvider(candles=[_candle(t0), _candle(t1), _candle(t2)])
        result = await mock.get_historical_candles("BTCUSDT", "1h", t0, t2, limit=2)
        assert len(result) == 2
        assert result[0].timestamp == t1
        assert result[1].timestamp == t2

    @pytest.mark.asyncio
    async def test_stream_candles_yields_matching(self) -> None:
        mock = MockMarketDataProvider(candles=[_candle()])
        it = await mock.stream_candles("BTCUSDT", "1h")
        items = [c async for c in it]
        assert len(items) == 1

    @pytest.mark.asyncio
    async def test_stream_candles_empty_for_unknown_symbol(self) -> None:
        mock = MockMarketDataProvider(candles=[_candle()])
        it = await mock.stream_candles("ETHUSDT", "1h")
        assert [c async for c in it] == []

    @pytest.mark.asyncio
    async def test_get_current_quote_from_last_candle(self) -> None:
        mock = MockMarketDataProvider(candles=[_candle()])
        quote = await mock.get_current_quote("BTCUSDT")
        assert quote.bid > 0
        assert quote.ask >= quote.bid

    @pytest.mark.asyncio
    async def test_validate_data_clean(self) -> None:
        t0, t1 = NOW.replace(hour=10), NOW.replace(hour=11)
        mock = MockMarketDataProvider()
        report = await mock.validate_data([_candle(t0), _candle(t1)])
        assert report.valid is True
        assert report.issues == ()

    @pytest.mark.asyncio
    async def test_validate_data_duplicate_timestamps(self) -> None:
        mock = MockMarketDataProvider()
        report = await mock.validate_data([_candle(NOW), _candle(NOW)])
        assert report.valid is False
        assert any(i.code == "DUPLICATE_TIMESTAMP" for i in report.issues)

    @pytest.mark.asyncio
    async def test_validate_data_non_monotonic(self) -> None:
        t0, t_earlier = NOW.replace(hour=12), NOW.replace(hour=11)
        mock = MockMarketDataProvider()
        report = await mock.validate_data([_candle(t0), _candle(t_earlier)])
        assert report.valid is False
        assert any(i.code == "NON_MONOTONIC" for i in report.issues)

    @pytest.mark.asyncio
    async def test_inconsistent_data_error_on_duplicate_after_sort(self) -> None:
        # Two candles with identical timestamps trigger InconsistentDataError
        mock = MockMarketDataProvider(candles=[_candle(NOW), _candle(NOW)])
        with pytest.raises(InconsistentDataError):
            await mock.get_historical_candles("BTCUSDT", "1h", NOW, NOW)


class TestMockBrokerProvider:
    def test_creates_successfully(self) -> None:
        broker = MockBrokerProvider()
        assert broker.is_connected is True

    @pytest.mark.asyncio
    async def test_ping_returns_float(self) -> None:
        assert await MockBrokerProvider().ping() == 1.0

    @pytest.mark.asyncio
    async def test_place_order_returns_result(self) -> None:
        broker = MockBrokerProvider()
        result = await broker.place_order(_order())
        assert result.order_id.startswith("BROKER-")
        assert result.status == OrderStatus.SUBMITTED

    @pytest.mark.asyncio
    async def test_cancel_order_succeeds(self) -> None:
        broker = MockBrokerProvider()
        result = await broker.place_order(_order())
        assert await broker.cancel_order(result.order_id) is True
        cancelled = await broker.get_order(result.order_id)
        assert cancelled is not None
        assert cancelled.status == OrderStatus.CANCELLED

    @pytest.mark.asyncio
    async def test_cancel_order_unknown_returns_false(self) -> None:
        assert await MockBrokerProvider().cancel_order("no-such-id") is False

    @pytest.mark.asyncio
    async def test_cancel_filled_order_returns_false(self) -> None:
        broker = MockBrokerProvider()
        result = await broker.place_order(_order())
        broker.fill_order(result.order_id)
        assert await broker.cancel_order(result.order_id) is False

    @pytest.mark.asyncio
    async def test_amend_order_returns_false(self) -> None:
        assert await MockBrokerProvider().amend_order("x", price=Decimal("1")) is False

    @pytest.mark.asyncio
    async def test_get_open_orders_filters_by_symbol(self) -> None:
        broker = MockBrokerProvider()
        await broker.place_order(_order())
        btc_orders = await broker.get_open_orders(symbol="BTCUSDT")
        eth_orders = await broker.get_open_orders(symbol="ETHUSDT")
        assert len(btc_orders) == 1
        assert eth_orders == []

    @pytest.mark.asyncio
    async def test_get_positions_excludes_closed(self) -> None:
        closed_pos = Position(
            position_id="p1",
            symbol="BTCUSDT",
            side=Side.BUY,
            quantity=Decimal("0.1"),
            entry_price=Decimal("50000"),
            current_price=Decimal("50000"),
            status=PositionStatus.CLOSED,
            opened_at=NOW,
            closed_at=NOW,
        )
        broker = MockBrokerProvider(positions=[closed_pos])
        assert await broker.get_positions() == []

    @pytest.mark.asyncio
    async def test_get_balance(self) -> None:
        balance = await MockBrokerProvider().get_balance()
        assert balance.currency == "USDT"
        assert balance.available > 0

    @pytest.mark.asyncio
    async def test_get_symbol_info(self) -> None:
        info = await MockBrokerProvider().get_symbol_info("ETHUSDT")
        assert info.symbol == "ETHUSDT"
        assert info.min_lot > 0

    @pytest.mark.asyncio
    async def test_get_account_info(self) -> None:
        info = await MockBrokerProvider().get_account_info()
        assert info.account_id == "MOCK-ACCOUNT-001"
        assert len(info.balances) == 1

    @pytest.mark.asyncio
    async def test_stream_order_updates_empty(self) -> None:
        it = await MockBrokerProvider().stream_order_updates()
        assert [u async for u in it] == []

    @pytest.mark.asyncio
    async def test_stream_position_updates_empty(self) -> None:
        it = await MockBrokerProvider().stream_position_updates()
        assert [u async for u in it] == []

    @pytest.mark.asyncio
    async def test_seed_position_visible(self) -> None:
        broker = MockBrokerProvider()
        broker.seed_position(_position())
        positions = await broker.get_positions()
        assert len(positions) == 1


class TestMockNewsProvider:
    def test_creates_successfully(self) -> None:
        MockNewsProvider()

    @pytest.mark.asyncio
    async def test_get_events_filters_by_time(self) -> None:
        e = NewsEvent(
            timestamp=NOW, impact=Confidence.HIGH,
            currency="USD", title="NFP", source="FF",
        )
        provider = MockNewsProvider(events=[e])
        result = await provider.get_events(NOW, NOW)
        assert result == [e]

    @pytest.mark.asyncio
    async def test_get_events_impact_filter(self) -> None:
        low = NewsEvent(timestamp=NOW, impact=Confidence.LOW, currency="EUR", title="x", source="y")
        high = NewsEvent(timestamp=NOW, impact=Confidence.HIGH, currency="EUR", title="x", source="y")
        provider = MockNewsProvider(events=[low, high])
        result = await provider.get_events(NOW, NOW, impact_filter=Confidence.HIGH)
        assert result == [high]

    @pytest.mark.asyncio
    async def test_get_events_currency_filter(self) -> None:
        usd = NewsEvent(timestamp=NOW, impact=Confidence.HIGH, currency="USD", title="x", source="y")
        eur = NewsEvent(timestamp=NOW, impact=Confidence.HIGH, currency="EUR", title="x", source="y")
        provider = MockNewsProvider(events=[usd, eur])
        result = await provider.get_events(NOW, NOW, currency_filter=["USD"])
        assert result == [usd]

    @pytest.mark.asyncio
    async def test_stream_events_yields_all(self) -> None:
        e = NewsEvent(timestamp=NOW, impact=Confidence.MEDIUM, currency="GBP", title="CPI", source="ONS")
        provider = MockNewsProvider(events=[e])
        it = await provider.stream_events()
        assert [ev async for ev in it] == [e]


# ── 4. DTO JSON round-trips ────────────────────────────────────────────────────


class TestDTOJsonRoundTrips:
    def test_quote(self) -> None:
        q = Quote(bid=Decimal("49999.99"), ask=Decimal("50000.01"), timestamp=NOW)
        assert Quote.model_validate_json(q.model_dump_json()) == q

    def test_quote_equal_bid_ask(self) -> None:
        q = Quote(bid=Decimal("50000"), ask=Decimal("50000"), timestamp=NOW)
        assert q.spread == Decimal("0")

    def test_quote_ask_lt_bid_raises(self) -> None:
        with pytest.raises(pydantic.ValidationError, match="ask"):
            Quote(bid=Decimal("50001"), ask=Decimal("50000"), timestamp=NOW)

    def test_balance(self) -> None:
        b = Balance(currency="USDT", available=Decimal("1000"), locked=Decimal("200"), total=Decimal("1200"))
        assert Balance.model_validate_json(b.model_dump_json()) == b

    def test_symbol_info(self) -> None:
        s = SymbolInfo(
            symbol="BTCUSDT",
            min_lot=Decimal("0.001"),
            lot_step=Decimal("0.001"),
            tick_size=Decimal("0.01"),
            max_leverage=Decimal("100"),
            maker_fee_bps=Decimal("2"),
            taker_fee_bps=Decimal("4"),
            margin_rate=Decimal("0.01"),
        )
        assert SymbolInfo.model_validate_json(s.model_dump_json()) == s

    def test_account_info(self) -> None:
        b = Balance(currency="USDT", available=Decimal("100"), locked=Decimal("0"), total=Decimal("100"))
        a = AccountInfo(account_id="acc1", currency="USDT", balances=(b,))
        assert AccountInfo.model_validate_json(a.model_dump_json()) == a

    def test_order_result(self) -> None:
        r = OrderResult(order_id="B-001", status=OrderStatus.SUBMITTED, message="OK")
        assert OrderResult.model_validate_json(r.model_dump_json()) == r

    def test_order_update(self) -> None:
        u = OrderUpdate(
            order_id="B-001", status=OrderStatus.FILLED, timestamp=NOW,
            filled_quantity=Decimal("0.1"), average_price=Decimal("50000"),
        )
        assert OrderUpdate.model_validate_json(u.model_dump_json()) == u

    def test_position_update(self) -> None:
        pu = PositionUpdate(
            position_id="p1", symbol="BTCUSDT", side=Side.BUY,
            quantity=Decimal("0.1"), entry_price=Decimal("50000"),
            current_price=Decimal("51000"), timestamp=NOW,
        )
        assert PositionUpdate.model_validate_json(pu.model_dump_json()) == pu

    def test_validation_issue(self) -> None:
        vi = ValidationIssue(code="DUP", description="Duplicate timestamp", index=3)
        assert ValidationIssue.model_validate_json(vi.model_dump_json()) == vi

    def test_validation_report(self) -> None:
        vi = ValidationIssue(code="X", description="desc", index=0)
        vr = ValidationReport(valid=False, issues=(vi,))
        assert ValidationReport.model_validate_json(vr.model_dump_json()) == vr

    def test_news_event(self) -> None:
        e = NewsEvent(timestamp=NOW, impact=Confidence.HIGH, currency="USD", title="NFP", source="FF")
        assert NewsEvent.model_validate_json(e.model_dump_json()) == e

    def test_dto_str_methods(self) -> None:
        assert "bid=" in str(Quote(bid=Decimal("1"), ask=Decimal("2"), timestamp=NOW))
        assert "USDT" in str(Balance(currency="USDT", available=Decimal("1"), locked=Decimal("0"), total=Decimal("1")))
        assert "BROKER-001" in str(OrderResult(order_id="BROKER-001", status=OrderStatus.PENDING))
        assert "NFP" in str(NewsEvent(timestamp=NOW, impact=Confidence.HIGH, currency="USD", title="NFP", source="FF"))

    def test_dto_str_remaining(self) -> None:
        q = Quote(bid=Decimal("49999"), ask=Decimal("50001"), timestamp=NOW)
        assert q.mid == Decimal("50000")

        si = SymbolInfo(
            symbol="ETHUSDT", min_lot=Decimal("0.01"), lot_step=Decimal("0.01"),
            tick_size=Decimal("0.001"), max_leverage=Decimal("20"),
            maker_fee_bps=Decimal("1"), taker_fee_bps=Decimal("3"),
            margin_rate=Decimal("0.05"),
        )
        assert "ETHUSDT" in str(si)

        b = Balance(currency="USDT", available=Decimal("1"), locked=Decimal("0"), total=Decimal("1"))
        ai = AccountInfo(account_id="A1", currency="USDT", balances=(b,))
        assert "A1" in str(ai)

        ou = OrderUpdate(order_id="O1", status=OrderStatus.FILLED, timestamp=NOW,
                         filled_quantity=Decimal("0.5"))
        assert "O1" in str(ou)

        pu = PositionUpdate(position_id="P1", symbol="BTCUSDT", side=Side.BUY,
                            quantity=Decimal("0.1"), entry_price=Decimal("50000"),
                            current_price=Decimal("51000"), timestamp=NOW)
        assert "P1" in str(pu)

        vi_with_index = ValidationIssue(code="ERR", description="test", index=5)
        assert "[5]" in str(vi_with_index)

        vi_no_index = ValidationIssue(code="ERR", description="dataset issue")
        assert "[dataset]" in str(vi_no_index)

        vr = ValidationReport(valid=False, issues=(vi_with_index,))
        assert "False" in str(vr)


# ── 5. Exception hierarchy ─────────────────────────────────────────────────────


class TestExceptionHierarchy:
    def test_all_inherit_from_provider_error(self) -> None:
        for exc_cls in (
            ProviderConnectionError,
            AuthenticationError,
            RateLimitError,
            OrderRejectedError,
            InsufficientBalanceError,
            SymbolNotSupportedError,
            InconsistentDataError,
            DataValidationError,
        ):
            assert issubclass(exc_cls, ProviderError), f"{exc_cls} not a ProviderError"

    def test_rate_limit_error_carries_retry_after(self) -> None:
        err = RateLimitError("too many requests", retry_after_seconds=30.5)
        assert isinstance(err, ProviderError)
        assert err.retry_after_seconds == 30.5

    def test_order_rejected_error_carries_reason(self) -> None:
        err = OrderRejectedError("rejected", reason="INSUFFICIENT_MARGIN")
        assert isinstance(err, ProviderError)
        assert err.reason == "INSUFFICIENT_MARGIN"

    def test_provider_error_catchable_as_provider_error(self) -> None:
        with pytest.raises(ProviderError):
            raise InconsistentDataError("bad data")

    def test_exceptions_have_message(self) -> None:
        msg = "test message"
        for exc in (
            ProviderConnectionError(msg),
            AuthenticationError(msg),
            InsufficientBalanceError(msg),
            SymbolNotSupportedError(msg),
            InconsistentDataError(msg),
            DataValidationError(msg),
        ):
            assert str(exc) == msg


# ── 6. Hypothesis property-based tests for DTOs ───────────────────────────────

_price_st = st.decimals(
    min_value="1",
    max_value="1000000",
    allow_nan=False,
    allow_infinity=False,
    places=8,
)

_spread_st = st.decimals(
    min_value="0",
    max_value="1000",
    allow_nan=False,
    allow_infinity=False,
    places=8,
)


@given(bid=_price_st, spread=_spread_st)
@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
def test_quote_json_round_trip_hypothesis(bid: Decimal, spread: Decimal) -> None:
    """Quote Decimal fields survive JSON round-trip with exact representation."""
    assume(bid.is_finite() and spread.is_finite() and bid > 0)
    try:
        quote = Quote(bid=bid, ask=bid + spread, timestamp=NOW)
    except pydantic.ValidationError:
        assume(False)
    restored = Quote.model_validate_json(quote.model_dump_json())
    assert restored.bid.as_tuple() == quote.bid.as_tuple()
    assert restored.ask.as_tuple() == quote.ask.as_tuple()


@given(bid=_price_st.filter(lambda d: d > 0))
@settings(max_examples=50, suppress_health_check=[HealthCheck.too_slow])
def test_quote_negative_ask_rejected_hypothesis(bid: Decimal) -> None:
    """Quote with ask < bid is always rejected."""
    assume(bid.is_finite() and bid > 1)
    invalid_ask = bid - Decimal("1")
    assume(invalid_ask > 0)
    with pytest.raises(pydantic.ValidationError):
        Quote(bid=bid, ask=invalid_ask, timestamp=NOW)


@given(
    issues=st.lists(
        st.builds(
            ValidationIssue,
            code=st.text(min_size=1, max_size=20, alphabet=st.characters(whitelist_categories=("L", "N", "P"))),
            description=st.text(min_size=1, max_size=80),
            index=st.one_of(st.none(), st.integers(min_value=0, max_value=999)),
        ),
        max_size=10,
    )
)
@settings(max_examples=50, suppress_health_check=[HealthCheck.too_slow])
def test_validation_report_round_trip_hypothesis(issues: list[ValidationIssue]) -> None:
    """ValidationReport round-trips through JSON regardless of issue count."""
    report = ValidationReport(valid=len(issues) == 0, issues=tuple(issues))
    restored = ValidationReport.model_validate_json(report.model_dump_json())
    assert restored == report


@given(
    impact=st.sampled_from(list(Confidence)),
    currency=st.text(min_size=1, max_size=6, alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
    title=st.text(min_size=1, max_size=100),
    source=st.text(min_size=1, max_size=50),
)
@settings(max_examples=50, suppress_health_check=[HealthCheck.too_slow])
def test_news_event_round_trip_hypothesis(
    impact: Confidence, currency: str, title: str, source: str
) -> None:
    """NewsEvent serialises and deserialises without data loss."""
    event = NewsEvent(timestamp=NOW, impact=impact, currency=currency, title=title, source=source)
    restored = NewsEvent.model_validate_json(event.model_dump_json())
    assert restored == event
