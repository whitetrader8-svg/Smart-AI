"""Signal Engine configuration."""

from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class SignalEngineConfig(BaseModel, frozen=True):
    """Immutable configuration for the Signal Engine.

    Args:
        signal_threshold: ``final_score`` must reach this to emit (default 0.6).
        min_rr: Minimum risk-reward ratio for a setup (hard filter).
        sl_buffer_atr_mult: SL distance from structure boundary = ``k x ATR``.
        tp_extension_rr: TP target = ``entry ± tp_extension_rr x risk``.
        triggering_events: Whitelisted event types that can produce signals.
            Defaults to ``{OB_BULL, OB_BEAR, IFVG_BULL, IFVG_BEAR}``.  Unfilled
            FVGs excluded by default — high false-positive rate.
        weight_rule: Weight for rule-based score in final combination.
        weight_ml: Weight for ML probability — slot reserved; defaults to 0.
        w_impulse, w_freshness, w_rr, w_htf_align, w_confluence: rule-score
            component weights; should sum to ≈ 1.0.
        require_htf_alignment: If True, HTF misalignment is a hard reject.
            If False, HTF alignment contributes via ``w_htf_align`` only.
        session_utc_ranges: List of ``(start_hour, end_hour)`` UTC ranges
            during which signals may emit.  Default ``[(7, 16)]`` = London-NY.
        htf_alignment_map: Per-timeframe mapping → which higher timeframe to
            consult for trend alignment.  ``None`` from ``get_htf_for`` means
            no HTF check for that timeframe.
        use_ob_midpoint_entry: Entry at OB midpoint vs OB edge (default True).
        sweep_lookback_bars: A sweep within this many bars counts as confluence.
    """

    signal_threshold: Decimal = Field(Decimal("0.6"), gt=Decimal("0"), le=Decimal("1"))
    min_rr: Decimal = Field(Decimal("1.5"), gt=Decimal("0"))
    sl_buffer_atr_mult: Decimal = Field(Decimal("0.25"), gt=Decimal("0"))
    tp_extension_rr: Decimal = Field(Decimal("2.0"), gt=Decimal("0"))

    triggering_events: frozenset[
        Literal[
            "OB_BULL",
            "OB_BEAR",
            "IFVG_BULL",
            "IFVG_BEAR",
            "FVG_BULL",
            "FVG_BEAR",
        ]
    ] = Field(
        default_factory=lambda: frozenset[
            Literal["OB_BULL", "OB_BEAR", "IFVG_BULL", "IFVG_BEAR", "FVG_BULL", "FVG_BEAR"]
        ]({"OB_BULL", "OB_BEAR", "IFVG_BULL", "IFVG_BEAR"})
    )

    # Score combination — a + b must sum to 1.0
    weight_rule: Decimal = Field(Decimal("1.0"), ge=Decimal("0"), le=Decimal("1"))
    weight_ml: Decimal = Field(Decimal("0.0"), ge=Decimal("0"), le=Decimal("1"))

    # Freshness decay window: component = clip(1 - age_bars / freshness_decay_bars).
    # 100 bars = 25h on 15m; OBs are often retested later — tune per timeframe.
    freshness_decay_bars: int = Field(100, ge=1, le=10_000)

    # Rule-score component weights (sum ≈ 1.0)
    w_impulse: Decimal = Field(Decimal("0.30"), ge=Decimal("0"), le=Decimal("1"))
    w_freshness: Decimal = Field(Decimal("0.20"), ge=Decimal("0"), le=Decimal("1"))
    w_rr: Decimal = Field(Decimal("0.20"), ge=Decimal("0"), le=Decimal("1"))
    w_htf_align: Decimal = Field(Decimal("0.20"), ge=Decimal("0"), le=Decimal("1"))
    w_confluence: Decimal = Field(Decimal("0.10"), ge=Decimal("0"), le=Decimal("1"))

    # Hard filter knobs
    require_htf_alignment: bool = False
    session_utc_ranges: list[tuple[int, int]] = Field(default_factory=lambda: [(7, 16)])

    # HTF map — empty mapping means no HTF check anywhere
    htf_alignment_map: dict[str, str] = Field(
        default_factory=lambda: {
            "1m": "15m",
            "3m": "30m",
            "5m": "1h",
            "15m": "4h",
            "30m": "4h",
            "1h": "4h",
            "4h": "1d",
            "1d": "1w",
        }
    )

    # Setup geometry
    use_ob_midpoint_entry: bool = True

    # Confluence
    sweep_lookback_bars: int = Field(10, ge=1, le=50)

    # News filter window (minutes around an event)
    news_minutes_before: int = Field(15, ge=0, le=120)
    news_minutes_after: int = Field(15, ge=0, le=120)
    news_block_impact: frozenset[Literal["LOW", "MEDIUM", "HIGH"]] = Field(
        default_factory=lambda: frozenset[Literal["LOW", "MEDIUM", "HIGH"]]({"HIGH"})
    )

    # ── Iteration 6.5 — performance optimization knobs ────────────────────────
    # Each switch is individually toggleable so operators can rollback any
    # optimization without disabling the others.
    enable_htf_cache: bool = True
    """Cache HTF trend lookups with TTL = HTF bar duration.

    When ``True``: ``_htf_trend`` reads from in-engine cache first; on miss,
    queries memory and stores ``(trend, cached_at, valid_until)``.  Saves the
    async dispatch + dict lookup overhead on hits.

    Trade-off: up to one HTF bar of staleness on trend changes.  Acceptable
    because tracking trend version cross-process would require memory↔engine
    coupling — deferred until backtest empirically demonstrates harm.
    """

    htf_cache_ttl_override_seconds: int | None = Field(default=None, ge=1)
    """If set, overrides the natural HTF bar duration for cache TTL."""

    enable_preflight_dedup: bool = True
    """Pre-check incoming events against a bounded ring of recently-emitted
    idempotency keys *before* features/filters/scoring run.

    Math correctness: the preflight key is computed from
    ``{direction}:{structure_id}:{structure.created_at_ns}`` — the same
    formula used for the final ``idempotency_key``.  Property test enforces
    ``preflight_key ≡ final_idempotency_key``.

    Reading the dedup-reason metric:
        DEDUP_DUPLICATE_PREFLIGHT — caught by in-engine ring buffer (fast path)
        DEDUP_DUPLICATE           — caught by Structure Memory full dedup
        DEDUP_WINDOW              — same structure/direction within window

    Healthy ratio: PREFLIGHT >> DUPLICATE.  If DUPLICATE exceeds PREFLIGHT —
    either the ring is too small for the workload, or there are concurrent
    writes bypassing the ring (regression).
    """

    preflight_dedup_buffer_size: int = Field(100, ge=10, le=10_000)
    """Capacity of the in-engine FIFO ring of last-emitted idempotency keys."""

    @model_validator(mode="after")
    def _validate_weights(self) -> "SignalEngineConfig":
        # a + b = 1.0
        total = self.weight_rule + self.weight_ml
        if total != Decimal("1.0"):
            raise ValueError(
                f"weight_rule ({self.weight_rule}) + weight_ml ({self.weight_ml}) "
                f"must equal 1.0, got {total}"
            )
        # Session ranges must be well-formed (0 <= start < end <= 24)
        for start, end in self.session_utc_ranges:
            if not (0 <= start < end <= 24):
                raise ValueError(
                    f"session_utc_ranges must satisfy 0 <= start < end <= 24, "
                    f"got ({start}, {end})"
                )
        return self

    def get_htf_for(self, timeframe: str) -> str | None:
        """Return the higher timeframe for trend-alignment checks, or ``None``."""
        return self.htf_alignment_map.get(timeframe)
