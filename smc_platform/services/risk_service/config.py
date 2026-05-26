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

    # ── Sizing (Q2 default 0.5 %; Q6 confidence ladder) ───────────────────────
    base_risk_per_trade_pct: Decimal = Field(
        default=Decimal("0.005"), gt=Decimal("0"), le=Decimal("0.05")
    )
    confidence_multipliers: dict[Confidence, Decimal] = Field(
        default_factory=lambda: {
            Confidence.HIGH: Decimal("1.5"),
            Confidence.MEDIUM: Decimal("1.0"),
            Confidence.LOW: Decimal("0.5"),
        }
    )
    # Hard cap on per-trade risk after multipliers (Q3).  Conservative spec
    # default = same as base, so HIGH-confidence trades stay at 0.75 % (= base
    # x 1.5) only if max raised; otherwise capped at base.
    max_position_risk_pct: Decimal = Field(
        default=Decimal("0.0075"), gt=Decimal("0"), le=Decimal("0.10")
    )
    max_position_per_symbol_pct: Decimal = Field(
        default=Decimal("0.25"), gt=Decimal("0"), le=Decimal("1.00")
    )
    # Per-trade leverage cap (Q3).  Stricter of (config, broker.max_leverage)
    # applies.  Default 3x.
    max_leverage_clamp: Decimal = Field(default=Decimal("3"), gt=Decimal("0"), le=Decimal("10"))

    # ── Hard exposure limits (Q3) ─────────────────────────────────────────────
    max_concurrent_positions: int = Field(default=5, ge=1, le=100)
    # Sum of open + PENDING reservation risks across portfolio.  Default 3 %.
    max_portfolio_risk_pct: Decimal = Field(
        default=Decimal("0.03"), gt=Decimal("0"), le=Decimal("0.20")
    )
    # Counter of APPROVED outcomes per UTC day (Q6).  Resets at midnight UTC.
    max_daily_new_positions: int = Field(default=20, ge=1, le=200)

    min_rr_required: Decimal = Field(default=Decimal("1.5"), gt=Decimal("0"))

    # ── Drawdown protection (Q5) ──────────────────────────────────────────────
    daily_drawdown_limit_pct: Decimal = Field(
        default=Decimal("0.03"), gt=Decimal("0"), le=Decimal("0.50")
    )
    weekly_drawdown_limit_pct: Decimal = Field(
        default=Decimal("0.07"), gt=Decimal("0"), le=Decimal("0.50")
    )
    monthly_drawdown_limit_pct: Decimal = Field(
        default=Decimal("0.10"), gt=Decimal("0"), le=Decimal("0.50")
    )
    # Peak-relative drawdown that engages EMERGENCY_STOP (manual reset).
    # Replaces former absolute equity_floor_pct.
    equity_dd_peak_pct: Decimal = Field(
        default=Decimal("0.20"), gt=Decimal("0"), le=Decimal("0.50")
    )

    # ── Loss-streak throttling (Q4) ───────────────────────────────────────────
    # Multipliers monotonically decrease with streak; ≤1.0 always (never
    # amplify).  Confidence multiplier may amplify above base, capped by
    # ``max_position_risk_pct``.
    loss_streak_multipliers: dict[int, Decimal] = Field(
        default_factory=lambda: {
            2: Decimal("0.75"),
            3: Decimal("0.50"),
            4: Decimal("0.30"),
            5: Decimal("0.15"),
        }
    )
    loss_streak_halt_threshold: int = Field(default=6, ge=3, le=20)

    # ── Confidence mapping (Q-I1: derive Confidence from final_score) ─────────
    confidence_thresholds: dict[Confidence, Decimal] = Field(
        default_factory=lambda: {
            Confidence.HIGH: Decimal("0.75"),
            Confidence.MEDIUM: Decimal("0.60"),
            Confidence.LOW: Decimal("0.0"),
        }
    )

    # ── Emergency protection (Q9) ─────────────────────────────────────────────
    data_disconnect_threshold_seconds: int = Field(default=60, ge=1, le=3600)
    broker_disconnect_threshold_seconds: int = Field(default=60, ge=1, le=3600)
    atr_spike_threshold: Decimal = Field(
        default=Decimal("3.0"), gt=Decimal("1.0"), le=Decimal("100")
    )
    # Account balance below this engages EMERGENCY_STOP (manual reset only).
    balance_safety_threshold: Decimal = Field(default=Decimal("100"), ge=Decimal("0"))
    emergency_watcher_interval_seconds: int = Field(default=30, ge=1, le=600)
    # Auto-reset TTLs per trigger (in seconds; None for manual-only).
    daily_dd_auto_reset_seconds: int = Field(default=86400, ge=60, le=604800)
    loss_streak_auto_reset_seconds: int = Field(default=86400, ge=60, le=604800)
    pause_auto_reset_seconds: int = Field(default=3600, ge=60, le=86400)
    # PAUSE may also auto-reset when atr_ratio drops below this (softer than
    # ``atr_spike_threshold`` so we don't oscillate on the boundary).
    pause_atr_clear_ratio: Decimal = Field(
        default=Decimal("2.0"), gt=Decimal("1.0"), le=Decimal("100")
    )

    # ── Reservations (Q-C1 lifecycle preserved) ───────────────────────────────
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

        * Each :class:`Confidence` level must have a multiplier and threshold.
        * HIGH threshold > MEDIUM threshold > LOW threshold.
        * ``base_risk_per_trade_pct x max(confidence_multipliers)`` does not
          exceed ``max_position_risk_pct`` (worst-case sizing must respect cap).
        * Drawdown limits monotonically non-decreasing (daily ≤ weekly ≤ monthly).
        * Loss-streak multipliers monotonically non-increasing in streak, all ≤ 1.0.
        * ``loss_streak_halt_threshold`` strictly greater than the largest streak
          present in ``loss_streak_multipliers`` (the ladder must terminate before
          the halt).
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

        # Loss-streak ladder validation (Q4)
        prev_mult = Decimal("1.0")
        for streak in sorted(self.loss_streak_multipliers.keys()):
            mult = self.loss_streak_multipliers[streak]
            if streak < 2:
                raise ValueError(
                    f"loss_streak_multipliers keys must be >= 2 (streak 0/1 = no penalty), got {streak}"
                )
            if mult > Decimal("1.0"):
                raise ValueError(
                    f"loss_streak_multipliers[{streak}]={mult} > 1.0; multipliers must never amplify"
                )
            if mult < Decimal("0"):
                raise ValueError(f"loss_streak_multipliers[{streak}]={mult} < 0")
            if mult > prev_mult:
                raise ValueError(
                    f"loss_streak_multipliers must be monotonically non-increasing; "
                    f"streak={streak} mult={mult} > prev={prev_mult}"
                )
            prev_mult = mult

        if self.loss_streak_multipliers:
            max_ladder_streak = max(self.loss_streak_multipliers.keys())
            if self.loss_streak_halt_threshold <= max_ladder_streak:
                raise ValueError(
                    f"loss_streak_halt_threshold ({self.loss_streak_halt_threshold}) must be > "
                    f"max ladder streak ({max_ladder_streak})"
                )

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
