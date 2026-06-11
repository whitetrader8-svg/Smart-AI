"""Pure mapping from Pine alert payloads to SMC events."""

from __future__ import annotations

from smc_platform.services.signal_service.smc.events import (
    BearishOBEvent,
    BullishOBEvent,
    SMCEvent,
    SMCEventBase,
)
from smc_platform.shared.interfaces.exceptions import DataValidationError, SymbolNotSupportedError

from .dto import PineAlertPayload

_SUPPORTED = frozenset({"OB_BULL", "OB_BEAR"})


def to_smc_event(payload: PineAlertPayload, *, allowed_symbols: frozenset[str]) -> SMCEvent:
    """Convert a validated :class:`PineAlertPayload` into an :class:`SMCEvent`.

    Args:
        payload: Parsed webhook body.
        allowed_symbols: Symbol allowlist from :class:`GatewayConfig`.

    Returns:
        A typed ``OB_BULL`` or ``OB_BEAR`` event ready for ``StructureMemory.apply``.

    Raises:
        SymbolNotSupportedError: If ``payload.symbol`` is not allowed.
        DataValidationError: If ``event_type`` is unsupported in v1.
    """
    if payload.symbol not in allowed_symbols:
        raise SymbolNotSupportedError(f"symbol {payload.symbol!r} is not allowed for live trading")
    if payload.event_type not in _SUPPORTED:
        raise DataValidationError(
            f"unsupported event_type {payload.event_type!r}; v1 supports OB_BULL/OB_BEAR"
        )

    event_id = SMCEventBase.generate_id(
        payload.event_type,
        payload.symbol,
        payload.timeframe,
        payload.formed_at,
    )
    if payload.event_type == "OB_BULL":
        return BullishOBEvent(
            event_id=event_id,
            symbol=payload.symbol,
            timeframe=payload.timeframe,
            formed_at=payload.formed_at,
            confirmed_at=payload.confirmed_at,
            ob_id=payload.structure_id,
            high=payload.price_high,
            low=payload.price_low,
            impulse_atr_ratio=payload.impulse_atr_ratio,
            originated_bos_id=payload.originated_bos_id,
        )
    return BearishOBEvent(
        event_id=event_id,
        symbol=payload.symbol,
        timeframe=payload.timeframe,
        formed_at=payload.formed_at,
        confirmed_at=payload.confirmed_at,
        ob_id=payload.structure_id,
        high=payload.price_high,
        low=payload.price_low,
        impulse_atr_ratio=payload.impulse_atr_ratio,
        originated_bos_id=payload.originated_bos_id,
    )
