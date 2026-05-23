"""Step 1 — relevance filter.

The whitelist of triggering events comes from ``SignalEngineConfig``.  This
filter is the cheapest reject in the pipeline (single set membership check).
"""

from smc_platform.services.signal_service.smc.events import SMCEvent

from ..config import SignalEngineConfig


def is_triggering_event(event: SMCEvent, config: SignalEngineConfig) -> bool:
    """Return ``True`` if *event* is a triggering event per config whitelist.

    Non-triggering events (BOS, CHOCH, SWEEP, SWING, lifecycle events) are
    rejected with ``NoTradeReason.IRRELEVANT_EVENT`` by the pipeline — though
    SWEEP events still update internal sweep-tracking state.
    """
    return event.event_type in config.triggering_events
