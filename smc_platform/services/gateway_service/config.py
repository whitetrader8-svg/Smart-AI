"""Gateway and live-service configuration.

Frozen Pydantic models hold runtime knobs for the TradingView webhook
gateway and the in-process live orchestrator.  Secrets (Bybit credentials,
webhook passphrase) are sourced from the environment — never from TOML.
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, SecretStr

from smc_platform.services.execution_service.config import ExecutionConfig
from smc_platform.services.risk_service.config import RiskConfig
from smc_platform.services.signal_service.memory.config import StructureMemoryConfig
from smc_platform.services.signal_service.signal_engine.config import SignalEngineConfig
from smc_platform.shared.domain.enums import Confidence
from smc_platform.shared.interfaces.exceptions import AuthenticationError

ENV_WEBHOOK_PASSPHRASE = "TV_WEBHOOK_PASSPHRASE"  # nosec B105 — env var name, not a credential


class GatewayConfig(BaseModel, frozen=True):
    """HTTP gateway settings for the TradingView webhook.

    Args:
        webhook_passphrase: Shared secret validated against each alert body.
        allowed_symbols: Symbols permitted for live trading.
        alert_dedup_ttl_seconds: How long processed ``alert_id`` values are
            remembered to reject duplicates.
        host: Uvicorn bind address.
        port: Uvicorn bind port.
    """

    webhook_passphrase: SecretStr
    allowed_symbols: frozenset[str] = Field(default_factory=lambda: frozenset({"BTCUSDT"}))
    alert_dedup_ttl_seconds: int = Field(default=3600, ge=60, le=86400)
    host: str = Field(default="0.0.0.0")  # nosec B104 — intentional bind-all for container deploy
    port: int = Field(default=8080, ge=1, le=65535)

    @classmethod
    def from_env(
        cls,
        *,
        env: Mapping[str, str] | None = None,
        **overrides: Any,
    ) -> GatewayConfig:
        """Build gateway config with passphrase from the environment.

        Raises:
            AuthenticationError: If ``TV_WEBHOOK_PASSPHRASE`` is missing.
        """
        source = os.environ if env is None else env
        passphrase = source.get(ENV_WEBHOOK_PASSPHRASE, "")
        if not passphrase:
            raise AuthenticationError(f"{ENV_WEBHOOK_PASSPHRASE} environment variable must be set")
        return cls(webhook_passphrase=SecretStr(passphrase), **overrides)


class LiveServiceConfig(BaseModel, frozen=True):
    """Aggregated configuration for the live trading monolith.

    Args:
        initial_symbol: Primary trading pair for v1 (single-symbol orchestrator).
        gateway: Webhook gateway settings.
        signal_engine: Signal Engine pipeline config.
        memory: Structure Memory config.
        risk: Risk Manager config.
        execution: Execution / Bybit transport config.
        risk_persistence_path: Optional filesystem path for atomic risk-state
            snapshots; ``None`` disables persistence.
    """

    initial_symbol: str = Field(default="BTCUSDT", min_length=1)
    gateway: GatewayConfig
    signal_engine: SignalEngineConfig
    memory: StructureMemoryConfig
    risk: RiskConfig
    execution: ExecutionConfig
    risk_persistence_path: str | None = None


def _dec(raw: dict[str, Any], key: str) -> Decimal:
    return Decimal(str(raw[key]))


def _risk_config_from(raw: dict[str, Any]) -> RiskConfig:
    """Build :class:`RiskConfig` from TOML sections (mirrors run_backtest)."""
    r = raw.get("risk", {})
    el = raw.get("exposure_limits", {})
    ls = raw.get("loss_streak", {})
    dd = raw.get("drawdown", {})
    cm = raw.get("confidence_multipliers", {})
    ct = raw.get("confidence_thresholds", {})
    em = raw.get("emergency", {})

    loss_streak_mults: dict[int, Decimal] = {
        int(k): Decimal(str(v)) for k, v in ls.get("multipliers", {}).items()
    }
    conf_mults: dict[Confidence, Decimal] = {Confidence[k]: Decimal(str(v)) for k, v in cm.items()}
    conf_thresholds: dict[Confidence, Decimal] = {
        Confidence[k]: Decimal(str(v)) for k, v in ct.items()
    }

    persistence_path = r.get("persistence_path")
    if persistence_path is not None and not isinstance(persistence_path, str):
        persistence_path = None

    kwargs: dict[str, Any] = {}
    if loss_streak_mults:
        kwargs["loss_streak_multipliers"] = loss_streak_mults
    if conf_mults:
        kwargs["confidence_multipliers"] = conf_mults
    if conf_thresholds:
        kwargs["confidence_thresholds"] = conf_thresholds

    return RiskConfig(
        base_risk_per_trade_pct=_dec(r, "base_risk_per_trade_pct")
        if "base_risk_per_trade_pct" in r
        else Decimal("0.005"),
        max_position_risk_pct=_dec(r, "max_position_risk_pct")
        if "max_position_risk_pct" in r
        else Decimal("0.0075"),
        max_position_per_symbol_pct=Decimal(str(r.get("max_position_per_symbol_pct", "0.25"))),
        max_leverage_clamp=Decimal(str(r.get("max_leverage_clamp", "3.0"))),
        max_concurrent_positions=el.get("max_concurrent_positions", 5),
        max_portfolio_risk_pct=Decimal(str(el.get("max_portfolio_risk_pct", "0.03"))),
        max_daily_new_positions=el.get("max_daily_new_positions", 20),
        loss_streak_halt_threshold=ls.get("halt_threshold", 6),
        daily_drawdown_limit_pct=Decimal(str(dd.get("daily_dd_halt_pct", "0.03"))),
        weekly_drawdown_limit_pct=Decimal(str(dd.get("weekly_dd_halt_pct", "0.07"))),
        monthly_drawdown_limit_pct=Decimal(str(dd.get("monthly_dd_halt_pct", "0.10"))),
        equity_dd_peak_pct=Decimal(str(dd.get("equity_dd_peak_pct", "0.20"))),
        data_disconnect_threshold_seconds=em.get("data_disconnect_threshold_seconds", 60),
        broker_disconnect_threshold_seconds=em.get("broker_disconnect_threshold_seconds", 60),
        atr_spike_threshold=Decimal(str(em.get("atr_spike_multiplier", "3.0"))),
        balance_safety_threshold=Decimal(str(em.get("balance_safety_threshold", "100.0"))),
        daily_dd_auto_reset_seconds=em.get("daily_dd_auto_reset_seconds", 86400),
        loss_streak_auto_reset_seconds=em.get("loss_streak_auto_reset_seconds", 86400),
        pause_auto_reset_seconds=em.get("pause_auto_reset_seconds", 3600),
        reconcile_on_startup=bool(r.get("reconcile_on_startup", False)),
        persistence_path=persistence_path,
        **kwargs,
    )


def _signal_config_from(raw: dict[str, Any]) -> SignalEngineConfig:
    e = raw["signal_engine"]
    decimal_keys = frozenset(
        {
            "signal_threshold",
            "min_rr",
            "sl_buffer_atr_mult",
            "tp_extension_rr",
            "weight_rule",
            "weight_ml",
            "w_impulse",
            "w_freshness",
            "w_rr",
            "w_htf_align",
            "w_confluence",
        }
    )
    data: dict[str, Any] = {}
    for key, value in e.items():
        if key == "session_utc_ranges":
            data[key] = [tuple(r) for r in value]
        elif key in decimal_keys:
            data[key] = Decimal(str(value))
        else:
            data[key] = value
    return SignalEngineConfig.model_validate(data)


def _memory_config_from(raw: dict[str, Any]) -> StructureMemoryConfig:
    m = raw["memory"]
    return StructureMemoryConfig(
        snapshot_every_n_events=m["snapshot_every_n_events"],
        snapshot_every_seconds=m["snapshot_every_seconds"],
        dedup_window_days=m["dedup_window_days"],
        max_active_structures_per_type=m["max_active_structures_per_type"],
        cache_recent_events_limit=m["cache_recent_events_limit"],
        enable_snapshots=m["enable_snapshots"],
    )


def load_live_config(
    path: Path,
    *,
    env: Mapping[str, str] | None = None,
) -> LiveServiceConfig:
    """Load :class:`LiveServiceConfig` from a TOML file and the environment.

    Args:
        path: Path to the live-trading TOML preset.
        env: Environment mapping; defaults to ``os.environ``.

    Returns:
        Fully validated live-service configuration.

    Raises:
        AuthenticationError: If required env vars are missing.
        FileNotFoundError: If *path* does not exist.
    """
    raw = tomllib.loads(path.read_text())
    live = raw.get("live", {})
    gw = raw.get("gateway", {})
    ex = raw.get("execution", {})

    gateway = GatewayConfig.from_env(
        env=env,
        allowed_symbols=frozenset(
            gw.get("allowed_symbols", [live.get("initial_symbol", "BTCUSDT")])
        ),
        alert_dedup_ttl_seconds=gw.get("alert_dedup_ttl_seconds", 3600),
        host=live.get("host", "0.0.0.0"),  # nosec B104 — TOML default for container deploy
        port=live.get("port", 8080),
    )
    execution = ExecutionConfig.from_env(
        env=env,
        testnet=ex.get("testnet", True),
        fill_timeout_seconds=float(ex.get("fill_timeout_seconds", 30.0)),
    )
    risk = _risk_config_from(raw)
    persistence = live.get("risk_state_path") or risk.persistence_path

    return LiveServiceConfig(
        initial_symbol=live.get("initial_symbol", "BTCUSDT"),
        gateway=gateway,
        signal_engine=_signal_config_from(raw),
        memory=_memory_config_from(raw),
        risk=risk,
        execution=execution,
        risk_persistence_path=persistence,
    )
