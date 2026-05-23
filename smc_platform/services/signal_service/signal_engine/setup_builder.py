"""Step 3 — setup builder: derive entry/SL/TP from a structure.

Setup geometry (Iteration 6 — fixed-RR TP only)
-----------------------------------------------
| Structure   | Direction | Entry           | SL                       | TP             |
|-------------|-----------|-----------------|--------------------------|----------------|
| OB_BULL     | LONG      | midpoint or hi  | low - sl_bufferxATR      | entry+RRxrisk  |
| OB_BEAR     | SHORT     | midpoint or lo  | high + sl_bufferxATR     | entry-RRxrisk  |
| IFVG_BULL   | LONG      | zone_low        | zone_low - sl_bufferxATR | entry+RRxrisk  |
| IFVG_BEAR   | SHORT     | zone_high       | zone_high + sl_bufferxATR| entry-RRxrisk  |
| FVG_*       | optional  | (excluded from default triggering_events)                      |

``setup_quality_hints`` carries debug-level details for backtest analytics.
"""

from decimal import Decimal

from smc_platform.services.signal_service.memory.dto import StructureView

from .config import SignalEngineConfig
from .dto import DirectionLiteral, SignalSetup


def build_setup(
    structure: StructureView,
    atr: Decimal,
    config: SignalEngineConfig,
) -> SignalSetup | None:
    """Construct a ``SignalSetup`` for the given structure.

    Returns ``None`` if the resulting geometry is invalid (risk ≤ 0, RR ≤ 0).

    Args:
        structure: The active structure from memory.
        atr: Current ATR — used for SL buffer.
        config: Engine config (geometry knobs).
    """
    st = structure.structure_type
    direction: DirectionLiteral
    entry: Decimal
    stop_loss: Decimal
    take_profit: Decimal

    sl_buffer = config.sl_buffer_atr_mult * atr

    if st in ("OB_BULL", "IFVG_BULL"):
        direction = "LONG"
        if st == "OB_BULL" and config.use_ob_midpoint_entry:
            entry = (structure.price_high + structure.price_low) / Decimal("2")
        else:
            # OB_BULL with use_ob_midpoint_entry=False → entry at OB high (retest edge)
            # IFVG_BULL → entry at zone_low (mid-zone retest support)
            entry = structure.price_high if st == "OB_BULL" else structure.price_low
        stop_loss = structure.price_low - sl_buffer
        risk = entry - stop_loss
        if risk <= Decimal("0"):
            return None
        take_profit = entry + config.tp_extension_rr * risk

    elif st in ("OB_BEAR", "IFVG_BEAR"):
        direction = "SHORT"
        if st == "OB_BEAR" and config.use_ob_midpoint_entry:
            entry = (structure.price_high + structure.price_low) / Decimal("2")
        else:
            entry = structure.price_low if st == "OB_BEAR" else structure.price_high
        stop_loss = structure.price_high + sl_buffer
        risk = stop_loss - entry
        if risk <= Decimal("0"):  # pragma: no cover — defensive
            # Unreachable for well-formed bearish structures: with midpoint
            # entry, risk = (high - low)/2 + sl_buffer > 0 always.
            return None
        take_profit = entry - config.tp_extension_rr * risk

    elif st in ("FVG_BULL", "FVG_BEAR"):
        # Allowed only if explicitly enabled in triggering_events
        direction = "LONG" if st == "FVG_BULL" else "SHORT"
        if direction == "LONG":
            entry = structure.price_low
            stop_loss = structure.price_low - sl_buffer
            risk = entry - stop_loss
            if risk <= Decimal("0"):  # pragma: no cover — defensive
                # entry - SL = sl_buffer; >0 unless atr == 0.
                return None
            take_profit = entry + config.tp_extension_rr * risk
        else:
            entry = structure.price_high
            stop_loss = structure.price_high + sl_buffer
            risk = stop_loss - entry
            if risk <= Decimal("0"):  # pragma: no cover — defensive
                return None
            take_profit = entry - config.tp_extension_rr * risk

    else:  # pragma: no cover — defensive
        # Unreachable: the relevance filter blocks all non-OB / non-IFVG /
        # non-FVG event types before this function is invoked.
        return None

    rr = config.tp_extension_rr

    height = structure.price_high - structure.price_low
    hints: dict[str, Decimal] = {
        "structure_high": structure.price_high,
        "structure_low": structure.price_low,
        "structure_height_atr": height / atr if atr > Decimal("0") else Decimal("0"),
        "risk_atr_ratio": (
            (entry - stop_loss if direction == "LONG" else stop_loss - entry) / atr
            if atr > Decimal("0")
            else Decimal("0")
        ),
    }

    return SignalSetup(
        structure_id=structure.structure_id,
        structure_type=st,
        direction=direction,
        entry=entry,
        stop_loss=stop_loss,
        take_profit=take_profit,
        rr=rr,
        timeframe=structure.timeframe,
        formed_at=structure.created_at,
        setup_quality_hints=hints,
    )
