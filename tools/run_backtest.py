# mypy: ignore-errors
"""CLI: run a backtest on a JSON candle file using a TOML config.

Usage:
    python -m tools.run_backtest \
        --data data/btc_15m_2023.json \
        --config configs/default_backtest.toml \
        --output reports/

    # With RiskManager (Variant B):
    python -m tools.run_backtest \
        --data data/btc_15m_2024-Q1.json \
        --config configs/default_backtest.toml \
        --risk-config configs/risk_manager_production.toml \
        --output reports/backtest_iter7a_with_risk/

Outputs:
    {output}/text_summary.txt
    {output}/markdown_report.md
    {output}/trades.csv
    {output}/equity_curve.csv

If --data is missing or unreadable, optionally falls back to synthetic data
via --synthetic-fallback (used when Binance was unreachable).
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import tomllib
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from smc_platform.services.backtest_service import (
    BacktestConfig,
    BinanceDataLoader,
    NaiveBacktestEngine,
    equity_curve_csv,
    generate_synthetic_candles,
    markdown_report,
    text_summary,
    trades_csv,
)
from smc_platform.services.backtest_service.exceptions import DataLoadError
from smc_platform.services.signal_service.memory import StructureMemoryConfig
from smc_platform.services.signal_service.signal_engine import SignalEngineConfig
from smc_platform.services.signal_service.smc.config import SMCConfig


def _dec(d: dict, key: str) -> Decimal:
    return Decimal(str(d[key]))


# ── RiskConfig factory ────────────────────────────────────────────────────────


def _risk_config_from(risk_cfg: dict[str, Any]):  # -> RiskConfig
    """Build a :class:`RiskConfig` from the risk-manager TOML sections."""
    from smc_platform.services.risk_service import RiskConfig
    from smc_platform.shared.domain.enums import Confidence

    r = risk_cfg.get("risk", {})
    el = risk_cfg.get("exposure_limits", {})
    ls = risk_cfg.get("loss_streak", {})
    dd = risk_cfg.get("drawdown", {})
    cm = risk_cfg.get("confidence_multipliers", {})
    ct = risk_cfg.get("confidence_thresholds", {})
    em = risk_cfg.get("emergency", {})

    loss_streak_mults: dict[int, Decimal] = {
        int(k): Decimal(str(v)) for k, v in ls.get("multipliers", {}).items()
    }
    conf_mults: dict[Confidence, Decimal] = {Confidence[k]: Decimal(str(v)) for k, v in cm.items()}
    conf_thresholds: dict[Confidence, Decimal] = {
        Confidence[k]: Decimal(str(v)) for k, v in ct.items()
    }

    return RiskConfig(
        base_risk_per_trade_pct=Decimal(str(r["base_risk_per_trade_pct"])),
        max_position_risk_pct=Decimal(str(r["max_position_risk_pct"])),
        max_position_per_symbol_pct=Decimal(str(r.get("max_position_per_symbol_pct", "0.25"))),
        max_leverage_clamp=Decimal(str(r.get("max_leverage_clamp", "3.0"))),
        max_concurrent_positions=el.get("max_concurrent_positions", 5),
        max_portfolio_risk_pct=Decimal(str(el.get("max_portfolio_risk_pct", "0.03"))),
        max_daily_new_positions=el.get("max_daily_new_positions", 20),
        loss_streak_multipliers=loss_streak_mults,
        loss_streak_halt_threshold=ls.get("halt_threshold", 6),
        daily_drawdown_limit_pct=Decimal(str(dd.get("daily_dd_halt_pct", "0.03"))),
        weekly_drawdown_limit_pct=Decimal(str(dd.get("weekly_dd_halt_pct", "0.07"))),
        monthly_drawdown_limit_pct=Decimal(str(dd.get("monthly_dd_halt_pct", "0.10"))),
        equity_dd_peak_pct=Decimal(str(dd.get("equity_dd_peak_pct", "0.20"))),
        # Pass only when the TOML provided the section; otherwise
        # RiskConfig uses its own default_factory.
        **({"confidence_multipliers": conf_mults} if conf_mults else {}),
        **({"confidence_thresholds": conf_thresholds} if conf_thresholds else {}),
        data_disconnect_threshold_seconds=em.get("data_disconnect_threshold_seconds", 60),
        broker_disconnect_threshold_seconds=em.get("broker_disconnect_threshold_seconds", 60),
        atr_spike_threshold=Decimal(str(em.get("atr_spike_multiplier", "3.0"))),
        balance_safety_threshold=Decimal(str(em.get("balance_safety_threshold", "100.0"))),
        daily_dd_auto_reset_seconds=em.get("daily_dd_auto_reset_seconds", 86400),
        loss_streak_auto_reset_seconds=em.get("loss_streak_auto_reset_seconds", 86400),
        pause_auto_reset_seconds=em.get("pause_auto_reset_seconds", 3600),
    )


def _build_risk_manager(risk_cfg: dict[str, Any], initial_equity: Decimal):  # -> RiskManager
    """Instantiate a fully-wired RiskManager backed by in-memory stubs."""
    from smc_platform.services.risk_service import RiskManager
    from smc_platform.tests.mocks.mock_broker import MockBrokerProvider
    from smc_platform.tests.mocks.mock_market_data import MockMarketDataProvider

    risk_config = _risk_config_from(risk_cfg)
    broker = MockBrokerProvider()
    market_data = MockMarketDataProvider()
    return RiskManager.build(
        config=risk_config,
        broker=broker,
        market_data=market_data,
        initial_equity=initial_equity,
    )


# ── Backtest config parsers ───────────────────────────────────────────────────


def _backtest_config_from(cfg: dict[str, Any]) -> BacktestConfig:
    bt = cfg["backtest"]
    return BacktestConfig(
        initial_capital=_dec(bt, "initial_capital"),
        fixed_position_size=_dec(bt, "fixed_position_size"),
        commission_bps=_dec(bt, "commission_bps"),
        fill_at_next_bar_open=bt["fill_at_next_bar_open"],
        sl_priority_over_tp=bt["sl_priority_over_tp"],
        compute_drawdown_curve=bt["compute_drawdown_curve"],
        compute_per_signal_metrics=bt["compute_per_signal_metrics"],
        max_bars_in_position=bt["max_bars_in_position"],
        stop_on_critical_error=bt["stop_on_critical_error"],
    )


def _smc_config_from(cfg: dict[str, Any]) -> SMCConfig:
    s = cfg["smc"]
    return SMCConfig(
        swing_length=s["swing_length"],
        impulse_atr_mult=_dec(s, "impulse_atr_mult"),
        atr_period=s["atr_period"],
        fvg_fill_threshold=_dec(s, "fvg_fill_threshold"),
        liquidity_sweep_lookback=s["liquidity_sweep_lookback"],
        sliding_window_size=s["sliding_window_size"],
        min_impulse_bars=s["min_impulse_bars"],
        max_active_order_blocks=s["max_active_order_blocks"],
        max_active_fvgs=s["max_active_fvgs"],
    )


def _signal_config_from(cfg: dict[str, Any]) -> SignalEngineConfig:
    e = cfg["signal_engine"]
    return SignalEngineConfig(
        signal_threshold=_dec(e, "signal_threshold"),
        min_rr=_dec(e, "min_rr"),
        sl_buffer_atr_mult=_dec(e, "sl_buffer_atr_mult"),
        tp_extension_rr=_dec(e, "tp_extension_rr"),
        session_utc_ranges=[tuple(r) for r in e["session_utc_ranges"]],
        weight_rule=_dec(e, "weight_rule"),
        weight_ml=_dec(e, "weight_ml"),
        require_htf_alignment=e["require_htf_alignment"],
        use_ob_midpoint_entry=e["use_ob_midpoint_entry"],
        sweep_lookback_bars=e["sweep_lookback_bars"],
    )


def _memory_config_from(cfg: dict[str, Any]) -> StructureMemoryConfig:
    m = cfg["memory"]
    return StructureMemoryConfig(
        snapshot_every_n_events=m["snapshot_every_n_events"],
        snapshot_every_seconds=m["snapshot_every_seconds"],
        dedup_window_days=m["dedup_window_days"],
        max_active_structures_per_type=m["max_active_structures_per_type"],
        cache_recent_events_limit=m["cache_recent_events_limit"],
        enable_snapshots=m["enable_snapshots"],
    )


async def _run(args: argparse.Namespace) -> int:
    cfg_path = Path(args.config)
    if not cfg_path.exists():
        print(f"ERROR: config not found: {cfg_path}", file=sys.stderr)
        return 2
    cfg = tomllib.loads(cfg_path.read_text())

    # Load candles
    data_path = Path(args.data) if args.data else None
    candles: list = []
    if data_path and data_path.exists():
        try:
            candles = await BinanceDataLoader.load_from_file(data_path)
            print(f"Loaded {len(candles):,} candles from {data_path}")
        except DataLoadError as e:
            print(f"WARN: {e}", file=sys.stderr)
    if not candles and args.synthetic_fallback:
        n = args.synthetic_n
        start = datetime(2024, 1, 1, tzinfo=UTC)
        print(f"Falling back to {n} synthetic candles starting {start.date()}")
        candles = generate_synthetic_candles(
            symbol=args.symbol or "BTCUSDT",
            timeframe=args.tf or "15m",
            start=start,
            n=n,
        )
    if not candles:
        print("ERROR: no candles loaded and no synthetic fallback enabled", file=sys.stderr)
        return 2

    symbol = candles[0].symbol
    timeframe = candles[0].timeframe

    # Optional RiskManager (Variant B)
    risk_manager = None
    if args.risk_config:
        risk_cfg_path = Path(args.risk_config)
        if not risk_cfg_path.exists():
            print(f"ERROR: risk config not found: {risk_cfg_path}", file=sys.stderr)
            return 2
        initial_capital = Decimal(str(cfg["backtest"]["initial_capital"]))
        risk_cfg = tomllib.loads(risk_cfg_path.read_text())
        risk_manager = _build_risk_manager(risk_cfg, initial_capital)
        print(f"RiskManager enabled — config: {risk_cfg_path}")

    engine = NaiveBacktestEngine(
        config=_backtest_config_from(cfg),
        smc_config=_smc_config_from(cfg),
        signal_config=_signal_config_from(cfg),
        memory_config=_memory_config_from(cfg),
        risk_manager=risk_manager,
    )
    print(f"Running backtest: {symbol} {timeframe} bars={len(candles):,} ...")
    try:
        result = await engine.run(symbol, timeframe, candles)
    finally:
        if risk_manager is not None:
            await risk_manager.shutdown()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "text_summary.txt").write_text(text_summary(result))
    (out_dir / "markdown_report.md").write_text(markdown_report(result))
    (out_dir / "trades.csv").write_text(trades_csv(result))
    (out_dir / "equity_curve.csv").write_text(equity_curve_csv(result))

    print("\n" + text_summary(result))
    print(f"\nReports written to {out_dir}/")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=False, help="Path to candle JSON")
    parser.add_argument("--config", required=True, help="TOML config")
    parser.add_argument(
        "--risk-config",
        default=None,
        dest="risk_config",
        help="Optional risk-manager TOML (enables Variant B — RiskManager sizing)",
    )
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument(
        "--synthetic-fallback",
        action="store_true",
        help="If --data missing or unreadable, generate synthetic candles",
    )
    parser.add_argument("--synthetic-n", type=int, default=10_000)
    parser.add_argument("--symbol", default=None, help="Override (synthetic only)")
    parser.add_argument("--tf", default=None, help="Override (synthetic only)")
    args = parser.parse_args()
    return asyncio.run(_run(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
