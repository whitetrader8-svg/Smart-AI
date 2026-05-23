"""Structure Memory configuration."""

from pydantic import BaseModel, Field


class StructureMemoryConfig(BaseModel, frozen=True):
    """Immutable configuration for the Structure Memory module.

    Args:
        snapshot_every_n_events: Take an auto-snapshot after this many ``apply()``
            calls have accumulated since the last snapshot.
        snapshot_every_seconds: Take an auto-snapshot if at least this many seconds
            have elapsed since the last one (whichever trigger fires first).
        dedup_window_days: Within this window, a second signal on the same
            structure_id is rejected by ``dedup_signal()``.
        max_active_structures_per_type: Cap on active structures of each type
            (OB_BULL, OB_BEAR, FVG_*, IFVG_*, LIQUIDITY_*). Oldest evicted first.
        cache_recent_events_limit: Soft cap on the in-memory event-id de-dup set
            size. Older event IDs may be evicted; repository remains source of truth.
        enable_snapshots: If ``False``, ``apply()`` never auto-triggers snapshots.
            ``force_snapshot()`` still works.
    """

    snapshot_every_n_events: int = Field(1000, ge=100)
    snapshot_every_seconds: int = Field(3600, ge=60)
    dedup_window_days: int = Field(30, ge=1)
    max_active_structures_per_type: int = Field(50, ge=10)
    cache_recent_events_limit: int = Field(10000, ge=1000)
    enable_snapshots: bool = True
