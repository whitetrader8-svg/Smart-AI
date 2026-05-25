"""Data Transfer Objects shared across provider interfaces.

All DTOs are immutable Pydantic v2 models (frozen=True).
Decimal is used for all monetary and quantity fields.
UTCDatetime is used for all temporal fields.
"""

from decimal import Decimal

from pydantic import BaseModel, Field, model_validator

from smc_platform.shared.domain.enums import Confidence, OrderStatus, Side
from smc_platform.shared.domain.types import UTCDatetime


class Quote(BaseModel, frozen=True):
    """Current best bid/ask for a symbol.

    Args:
        bid: Best bid price.
        ask: Best ask price (must be >= bid).
        timestamp: Quote time (UTC).
    """

    bid: Decimal = Field(..., gt=0, description="Best bid price")
    ask: Decimal = Field(..., gt=0, description="Best ask price")
    timestamp: UTCDatetime

    @model_validator(mode="after")
    def _ask_gte_bid(self) -> "Quote":
        if self.ask < self.bid:
            raise ValueError(f"ask {self.ask} must be >= bid {self.bid}")
        return self

    @property
    def spread(self) -> Decimal:
        """Absolute bid-ask spread."""
        return self.ask - self.bid

    @property
    def mid(self) -> Decimal:
        """Mid-price between bid and ask."""
        return (self.bid + self.ask) / 2

    def __str__(self) -> str:
        return f"Quote(bid={self.bid} ask={self.ask} spread={self.spread})"


class Balance(BaseModel, frozen=True):
    """Account balance snapshot for a single currency.

    Args:
        currency: Currency code, e.g. ``USDT``.
        available: Free balance available for new orders.
        locked: Balance reserved in open orders.
        total: Total balance (available + locked as reported by broker).
    """

    currency: str = Field(..., description="Currency code, e.g. USDT")
    available: Decimal = Field(..., ge=0, description="Free balance")
    locked: Decimal = Field(..., ge=0, description="Locked in open orders")
    total: Decimal = Field(..., ge=0, description="Total balance")

    def __str__(self) -> str:
        return f"Balance({self.currency} avail={self.available} locked={self.locked})"


class SymbolInfo(BaseModel, frozen=True):
    """Trading rules and fee schedule for a symbol.

    Args:
        symbol: Trading pair identifier.
        min_lot: Minimum order quantity in base asset.
        lot_step: Quantity increment (quantities must be multiples of this).
        tick_size: Minimum price increment.
        max_leverage: Maximum allowed leverage multiplier.
        maker_fee_bps: Maker rebate/fee in basis points.
        taker_fee_bps: Taker fee in basis points.
        margin_rate: Initial margin rate, e.g. ``Decimal("0.1")`` = 10 %.
    """

    symbol: str
    min_lot: Decimal = Field(..., gt=0, description="Minimum order quantity")
    lot_step: Decimal = Field(..., gt=0, description="Quantity increment")
    tick_size: Decimal = Field(..., gt=0, description="Minimum price increment")
    max_leverage: Decimal = Field(..., gt=0, description="Maximum leverage multiplier")
    maker_fee_bps: Decimal = Field(..., ge=0, description="Maker fee in basis points")
    taker_fee_bps: Decimal = Field(..., ge=0, description="Taker fee in basis points")
    margin_rate: Decimal = Field(..., ge=0, le=1, description="Initial margin rate [0, 1]")
    is_shortable: bool = Field(default=True, description="Whether short positions are allowed")
    min_notional: Decimal = Field(
        default=Decimal("0"), ge=0, description="Minimum order value in quote currency"
    )

    def __str__(self) -> str:
        return (
            f"SymbolInfo({self.symbol} lot≥{self.min_lot} tick={self.tick_size} "
            f"taker={self.taker_fee_bps}bps)"
        )


class AccountInfo(BaseModel, frozen=True):
    """Full account snapshot including all currency balances.

    Args:
        account_id: Broker-assigned account identifier.
        currency: Primary account currency.
        balances: Balances for all held currencies.
        leverage: Current account leverage setting; None if not applicable.
        margin_level: Current margin level percentage; None if not applicable.
    """

    account_id: str
    currency: str
    balances: tuple[Balance, ...]
    leverage: Decimal | None = None
    margin_level: Decimal | None = None

    def __str__(self) -> str:
        return f"AccountInfo({self.account_id} {self.currency} {len(self.balances)} balances)"


class OrderResult(BaseModel, frozen=True):
    """Acknowledgement returned by the broker after placing an order.

    Args:
        order_id: Broker-side order identifier (use for cancel/amend/get).
        status: Initial order status assigned by the broker.
        message: Optional human-readable status message from the broker.
    """

    order_id: str = Field(..., description="Broker-assigned order identifier")
    status: OrderStatus
    message: str | None = None

    def __str__(self) -> str:
        return f"OrderResult({self.order_id} [{self.status}])"


class OrderUpdate(BaseModel, frozen=True):
    """Real-time order lifecycle event streamed from the broker.

    Args:
        order_id: Broker-side order identifier.
        status: Updated order status.
        timestamp: Event time (UTC).
        filled_quantity: Cumulative filled quantity at the time of this update.
        average_price: Volume-weighted average fill price; None if no fills yet.
    """

    order_id: str
    status: OrderStatus
    timestamp: UTCDatetime
    filled_quantity: Decimal = Field(default=Decimal("0"), ge=0)
    average_price: Decimal | None = Field(default=None, gt=0)

    def __str__(self) -> str:
        return f"OrderUpdate({self.order_id} [{self.status}] filled={self.filled_quantity})"


class PositionUpdate(BaseModel, frozen=True):
    """Real-time position snapshot streamed from the broker.

    Args:
        position_id: Broker-side position identifier.
        symbol: Trading pair.
        side: BUY (long) or SELL (short).
        quantity: Current open quantity in base asset.
        entry_price: Average entry price.
        current_price: Mark price used for unrealised P&L calculation.
        timestamp: Event time (UTC).
    """

    position_id: str
    symbol: str
    side: Side
    quantity: Decimal = Field(..., ge=0)
    entry_price: Decimal = Field(..., gt=0)
    current_price: Decimal = Field(..., gt=0)
    timestamp: UTCDatetime

    def __str__(self) -> str:
        return (
            f"PositionUpdate({self.position_id} {self.symbol} " f"{self.side} qty={self.quantity})"
        )


class ValidationIssue(BaseModel, frozen=True):
    """A single data quality problem found during validation.

    Args:
        code: Machine-readable issue code, e.g. ``DUPLICATE_TIMESTAMP``.
        description: Human-readable explanation of the problem.
        index: Zero-based index of the offending candle; None for dataset-level issues.
    """

    code: str = Field(..., description="Machine-readable issue code")
    description: str = Field(..., description="Human-readable explanation")
    index: int | None = Field(default=None, ge=0, description="Offending candle index")

    def __str__(self) -> str:
        loc = f"[{self.index}]" if self.index is not None else "[dataset]"
        return f"Issue{loc} {self.code}: {self.description}"


class ValidationReport(BaseModel, frozen=True):
    """Result of a data validation pass over a candle series.

    Args:
        valid: True if no issues were found.
        issues: Tuple of individual problems discovered.
    """

    valid: bool
    issues: tuple[ValidationIssue, ...]

    def __str__(self) -> str:
        return f"ValidationReport(valid={self.valid}, issues={len(self.issues)})"


class NewsEvent(BaseModel, frozen=True):
    """A single macro or fundamental news event.

    Args:
        timestamp: Scheduled or actual event time (UTC).
        impact: Expected market impact level.
        currency: Affected currency code, e.g. ``USD``.
        title: Short event description, e.g. ``Non-Farm Payrolls``.
        source: Data provider name, e.g. ``ForexFactory``.
    """

    timestamp: UTCDatetime
    impact: Confidence
    currency: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    source: str = Field(..., min_length=1)

    def __str__(self) -> str:
        return f"NewsEvent({self.currency} [{self.impact}] {self.title})"
