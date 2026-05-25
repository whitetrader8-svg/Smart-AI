"""Risk Service configuration.

A single frozen Pydantic v2 model holds every knob that affects sizing,
limits, emergency protection, persistence, and background-task cadence.
The configuration is immutable for the lifetime of a :class:`RiskManager`
instance — hot-reload semantics are deferred to a future HotConfig
integration.

Defaults are conservative production values appropriate for crypto spot
trading.  All numerical defaults are documented inline so reviewers can
verify them against the IPS without cross-referencing.
"""

from __future__ import annotations

from decimal import Decimal

from pydantic import BaseModel, Field, model_validator

from smc_platform.shared.domain.enums import Confidence


class RiskConfig(BaseModel, frozen=True):
    """Immutable configuration for the Risk Manager.

    Sizing knobs
    ------------
    Args:
        base_risk_per_trade_pct: Fraction of equity risked per trade at
            ``Confidence.MEDIUM`` before multipliers.  ``Decimal("0.01")``
            = 1 %.  Strict upper bound: ``0.05`` (5 %) — anything above
            triggers ``RiskConfigError`` in :meth:`_validate`.
        confidence_multipliers: Per-confidence multiplier applied to
            ``base_risk_per_trade_pct``.  Default: ``{HIGH: 1.5, MEDIUM: 1.0,
            LOW: 0.5}`` — yields ``[0.5%, 1.0%, 1.5%]`` effective risk for
            the default ``base_risk_per_trade_pct=1%``.
        max_position_risk_pct: Hard cap on per-trade risk after multipliers.
            Trades whose computed risk exceeds this are REJECTED with
            ``MAX_RISK_PER_TRADE_EXCEEDED``.  Default ``2 %``.
        max_position_per_symbol_pct: Hard cap on aggregate exposure
            (pending + open) for a single symbol, expressed as fraction of
            equity.  Default ``5 %``.
        max_leverage_clamp: Hard cap on per-position leverage derived from
            ``notional / equity``.  Default ``5x`` — never breach broker
            ``max_leverage`` without operator approval.

    Limit knobs
    -----------
    Args:
        max_concurrent_positions: Number of (pending + open) positions
            allowed at any instant.  Default ``5``.
        min_rr_required: Minimum risk-reward ratio for a signal to pass
            limits.  Defaults to ``1.5``, identical to ``SignalEngineConfig``.
        daily_drawdown_limit_pct: Daily realised drawdown that triggers
            ``DAILY_DRAWDOWN_BREACHED`` rejection until the next UTC day
            boundary.  Default ``3 %``.
        weekly_drawdown_limit_pct: Weekly realised drawdown.  Default ``5 %``.
        monthly_drawdown_limit_pct: Monthly realised drawdown.  Default
            ``10 %``.
        equity_floor_pct: Account equity below this fraction of the
            high-water mark engages ``EmergencyState.HALT_NEW``.  Default
            ``0.85`` — ie. a 15 % portfolio drawdown halts new entries.

    Confidence-mapping knobs
    ------------------------
    Args:
        confidence_thresholds: Score → Confidence mapping.  A
            ``final_score`` below ``confidence_thresholds[Confidence.MEDIUM]``
            maps to ``Confidence.LOW``; between MEDIUM and HIGH → MEDIUM;
            ``>= HIGH threshold`` → HIGH.  ``Confidence.LOW`` value in the
            map is ignored (used only as the floor).

    Emergency-protection knobs
    --------------------------
    Args:
        consecutive_loss_limit: After this many consecutive losing trades
            the system enters ``HALT_NEW`` until manual reset.  Default ``3``.
        data_disconnect_threshold_seconds: Market-data heartbeat gap that
            engages ``DATA_DISCONNECTED`` trigger.  Default ``60``.
        broker_disconnect_threshold_seconds: Broker heartbeat gap that
            engages ``BROKER_DISCONNECTED`` trigger.  Default ``60``.
        flash_crash_threshold_pct: Per-bar adverse move (fraction of
            entry price) that engages ``FLASH_CRASH`` trigger.  Default
            ``0.05`` (5 %).
        emergency_watcher_interval_seconds: Cadence of the background
            watcher that polls disconnects independently of signal flow.
            Default ``30`` — half of the default 60 s threshold (Nyquist).

    Reservation knobs
    -----------------
    Args:
        reservation_timeout_seconds: Pending reservations older than this
            are auto-cancelled by the background reaper.  Default ``60``.
        reservation_reaper_interval_seconds: Reaper poll cadence.  Default
            ``15`` = ``reservation_timeout_seconds / 4``.

    Persistence knobs
    -----------------
    Args:
        persistence_path: Filesystem path for the atomic JSON snapshot.
            ``None`` disables persistence (in-memory only — *not* recommended
            for production).
        persistence_heartbeat_seconds: Cadence of background heartbeat
            writes when no state-changing event occurs.  Default ``30``.
        reconcile_on_startup: If True, mismatched broker/local position
            counts at startup overwrite local state from broker data.  If
            False (default), startup raises :class:`ReconciliationError`
            — safer for critical-path.
    """

    # ── Sizing ────────────────────────────────────────────────────────────────
    base_risk_per_trade_pct: Decimal = Field(
        default=Decimal("0.01"), gt=Decimal("0"), le=Decimal("0.05")
    )
    confidence_multipliers: dict[Confidence, Decimal] = Field(
        default_factory=lambda: {
            Confidence.HIGH: Decimal("1.5"),
            Confidence.MEDIUM: Decimal("1.0"),
            Confidence.LOW: Decimal("0.5"),
        }
    )
    max_position_risk_pct: Decimal = Field(
        default=Decimal("0.02"), gt=Decimal("0"), le=Decimal("0.10")
    )
    max_position_per_symbol_pct: Decimal = Field(
        default=Decimal("0.05"), gt=Decimal("0"), le=Decimal("0.50")
    )
    max_leverage_clamp: Decimal = Field(default=Decimal("5"), gt=Decimal("0"))

    # ── Limits ────────────────────────────────────────────────────────────────
    max_concurrent_positions: int = Field(default=5, ge=1, le=100)
    min_rr_required: Decimal = Field(default=Decimal("1.5"), gt=Decimal("0"))
    daily_drawdown_limit_pct: Decimal = Field(
        default=Decimal("0.03"), gt=Decimal("0"), le=Decimal("0.50")
    )
    weekly_drawdown_limit_pct: Decimal = Field(
        default=Decimal("0.05"), gt=Decimal("0"), le=Decimal("0.50")
    )
    monthly_drawdown_limit_pct: Decimal = Field(
        default=Decimal("0.10"), gt=Decimal("0"), le=Decimal("0.50")
    )
    equity_floor_pct: Decimal = Field(default=Decimal("0.85"), gt=Decimal("0"), lt=Decimal("1"))

    # ── Confidence mapping ────────────────────────────────────────────────────
    confidence_thresholds: dict[Confidence, Decimal] = Field(
        default_factory=lambda: {
            Confidence.HIGH: Decimal("0.75"),
            Confidence.MEDIUM: Decimal("0.60"),
            Confidence.LOW: Decimal("0.0"),
        }
    )

    # ── Emergency protection ──────────────────────────────────────────────────
    consecutive_loss_limit: int = Field(default=3, ge=1, le=100)
    data_disconnect_threshold_seconds: int = Field(default=60, ge=1, le=3600)
    broker_disconnect_threshold_seconds: int = Field(default=60, ge=1, le=3600)
    flash_crash_threshold_pct: Decimal = Field(
        default=Decimal("0.05"), gt=Decimal("0"), le=Decimal("0.50")
    )
    emergency_watcher_interval_seconds: int = Field(default=30, ge=1, le=600)

    # ── Reservations ──────────────────────────────────────────────────────────
    reservation_timeout_seconds: int = Field(default=60, ge=10, le=600)
    reservation_reaper_interval_seconds: int = Field(default=15, ge=1, le=120)

    # ── Persistence ───────────────────────────────────────────────────────────
    persistence_path: str | None = Field(default=None)
    persistence_heartbeat_seconds: int = Field(default=30, ge=1, le=3600)
    reconcile_on_startup: bool = Field(default=False)

    # ── Symbol info cache ─────────────────────────────────────────────────────
    symbol_info_cache_ttl_seconds: int = Field(default=3600, ge=1, le=86400)

    @model_validator(mode="after")
    def _validate(self) -> RiskConfig:
        """Cross-field consistency checks.

        * Each :class:`Confidence` level must have a multiplier defined.
        * Each :class:`Confidence` level must have a score threshold defined.
        * HIGH threshold must be > MEDIUM threshold > LOW threshold.
        * max_position_risk_pct must be >= worst-case
          ``base_risk_per_trade_pct * confidence_multipliers[HIGH]``.
        * weekly_drawdown >= daily_drawdown, monthly >= weekly.
        """
        for level in Confidence:
            if level not in self.confidence_multipliers:
                raise ValueError(f"confidence_multipliers missing {level}")
            if level not in self.confidence_thresholds:
                raise ValueError(f"confidence_thresholds missing {level}")
            if self.confidence_multipliers[level] < Decimal("0"):
                raise ValueError(
                    f"confidence_multipliers[{level}] must be >= 0, got "
                    f"{self.confidence_multipliers[level]}"
                )

        high_t = self.confidence_thresholds[Confidence.HIGH]
        med_t = self.confidence_thresholds[Confidence.MEDIUM]
        low_t = self.confidence_thresholds[Confidence.LOW]
        if not (low_t < med_t < high_t):
            raise ValueError(
                f"confidence_thresholds must satisfy LOW < MEDIUM < HIGH, got "
                f"LOW={low_t} MEDIUM={med_t} HIGH={high_t}"
            )

        max_mult = max(self.confidence_multipliers.values())
        worst_case_risk = self.base_risk_per_trade_pct * max_mult
        if worst_case_risk > self.max_position_risk_pct:
            raise ValueError(
                f"base_risk_per_trade_pct ({self.base_risk_per_trade_pct}) * "
                f"max(confidence_multipliers)={max_mult} = {worst_case_risk} "
                f"exceeds max_position_risk_pct ({self.max_position_risk_pct})"
            )

        if self.weekly_drawdown_limit_pct < self.daily_drawdown_limit_pct:
            raise ValueError("weekly_drawdown_limit_pct must be >= daily_drawdown_limit_pct")
        if self.monthly_drawdown_limit_pct < self.weekly_drawdown_limit_pct:
            raise ValueError("monthly_drawdown_limit_pct must be >= weekly_drawdown_limit_pct")

        return self

    def derive_confidence(self, final_score: Decimal) -> Confidence:
        """Map a model score onto a :class:`Confidence` bucket.

        Args:
            final_score: Combined model score in ``[0.0, 1.0]``.

        Returns:
            ``HIGH`` if ``score >= thresholds[HIGH]``;
            ``MEDIUM`` if ``score >= thresholds[MEDIUM]``;
            ``LOW`` otherwise.
        """
        if final_score >= self.confidence_thresholds[Confidence.HIGH]:
            return Confidence.HIGH
        if final_score >= self.confidence_thresholds[Confidence.MEDIUM]:
            return Confidence.MEDIUM
        return Confidence.LOW
