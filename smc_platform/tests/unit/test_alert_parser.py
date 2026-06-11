"""Unit tests for Pine alert → SMCEvent mapping."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from smc_platform.services.gateway_service.alert_parser import to_smc_event
from smc_platform.services.gateway_service.dto import PineAlertPayload
from smc_platform.services.signal_service.smc.events import BearishOBEvent, BullishOBEvent
from smc_platform.shared.interfaces.exceptions import DataValidationError, SymbolNotSupportedError

_NOW = datetime(2026, 6, 11, 12, 0, tzinfo=UTC)
_ALLOWED = frozenset({"BTCUSDT"})


def _payload(**overrides: object) -> PineAlertPayload:
    base = {
        "passphrase": "secret",
        "alert_id": "alert-1",
        "symbol": "BTCUSDT",
        "timeframe": "15m",
        "event_type": "OB_BULL",
        "formed_at": _NOW,
        "confirmed_at": _NOW,
        "current_price": Decimal("50050"),
        "current_atr": Decimal("120.5"),
        "structure_id": "OB_BULL:BTCUSDT:15:abc",
        "price_high": Decimal("50100"),
        "price_low": Decimal("49900"),
        "impulse_atr_ratio": Decimal("2.1"),
        "originated_bos_id": "BOS_BULL:BTCUSDT:15:xyz",
    }
    base.update(overrides)
    return PineAlertPayload(**base)  # type: ignore[arg-type]


class TestAlertParser:
    def test_ob_bull_mapping(self) -> None:
        event = to_smc_event(_payload(), allowed_symbols=_ALLOWED)
        assert isinstance(event, BullishOBEvent)
        assert event.ob_id == "OB_BULL:BTCUSDT:15:abc"
        assert event.high == Decimal("50100")
        assert event.low == Decimal("49900")
        assert event.impulse_atr_ratio == Decimal("2.1")
        assert event.event_type == "OB_BULL"
        assert event.event_id.startswith("OB_BULL:BTCUSDT:15m:")

    def test_ob_bear_mapping(self) -> None:
        event = to_smc_event(
            _payload(event_type="OB_BEAR", structure_id="OB_BEAR:BTCUSDT:15:abc"),
            allowed_symbols=_ALLOWED,
        )
        assert isinstance(event, BearishOBEvent)
        assert event.ob_id == "OB_BEAR:BTCUSDT:15:abc"

    def test_disallowed_symbol_raises(self) -> None:
        with pytest.raises(SymbolNotSupportedError):
            to_smc_event(_payload(symbol="ETHUSDT"), allowed_symbols=_ALLOWED)

    def test_unsupported_event_type_raises(self) -> None:
        payload = PineAlertPayload.model_construct(
            passphrase="secret",
            alert_id="alert-1",
            symbol="BTCUSDT",
            timeframe="15m",
            event_type="FVG_BULL",
            formed_at=_NOW,
            confirmed_at=_NOW,
            current_price=Decimal("50050"),
            current_atr=Decimal("120.5"),
            structure_id="FVG_BULL:BTCUSDT:15m:abc",
            price_high=Decimal("50100"),
            price_low=Decimal("49900"),
        )
        with pytest.raises(DataValidationError):
            to_smc_event(payload, allowed_symbols=_ALLOWED)

    def test_decimal_fields_preserved(self) -> None:
        event = to_smc_event(_payload(), allowed_symbols=_ALLOWED)
        assert isinstance(event, BullishOBEvent)
        assert isinstance(event.high, Decimal)
        assert isinstance(event.low, Decimal)

    def test_payload_rejects_inverted_zone(self) -> None:
        with pytest.raises(ValueError):
            _payload(price_high=Decimal("49900"), price_low=Decimal("50100"))
