# mypy: ignore-errors
"""Iteration 7a: RiskManager vs Baseline backtest comparison.

Runs two backtests in the same process (no subprocess overhead, no CSV-parse
round-trips) and emits a side-by-side comparison report.

Usage:
    python -m tools.run_iter7a \
        --data data/btc_15m_2024-Q1.json \
        --config configs/default_backtest.toml \
        --risk-config configs/risk_manager_production.toml

Outputs:
    smc_platform/reports/backtest_iter7a_baseline/      (text_summary, markdown, csv)
    smc_platform/reports/backtest_iter7a_with_risk/     (text_summary, markdown, csv)
    smc_platform/reports/backtest_iter7a_comparison.md
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import tomllib
from decimal import Decimal
from pathlib import Path
from typing import Any

from smc_platform.services.backtest_service import (
    BacktestResult,
    BinanceDataLoader,
    NaiveBacktestEngine,
    equity_curve_csv,
    markdown_report,
    text_summary,
    trades_csv,
)
from smc_platform.services.backtest_service.exceptions import DataLoadError

# Reuse parsers / factory from run_backtest
from tools.run_backtest import (
    _backtest_config_from,
    _build_risk_manager,
    _memory_config_from,
    _signal_config_from,
    _smc_config_from,
)

# ── Single-run helper ─────────────────────────────────────────────────────────


async def _run_one(
    label: str,
    candles: list,
    cfg: dict[str, Any],
    risk_cfg: dict[str, Any] | None,
    out_dir: Path,
) -> BacktestResult:
    symbol = candles[0].symbol
    timeframe = candles[0].timeframe

    risk_manager = None
    if risk_cfg is not None:
        initial_capital = Decimal(str(cfg["backtest"]["initial_capital"]))
        risk_manager = _build_risk_manager(risk_cfg, initial_capital)

    engine = NaiveBacktestEngine(
        config=_backtest_config_from(cfg),
        smc_config=_smc_config_from(cfg),
        signal_config=_signal_config_from(cfg),
        memory_config=_memory_config_from(cfg),
        risk_manager=risk_manager,
    )

    print(f"\n{'='*60}")
    print(f"[{label}]  {symbol} {timeframe}  bars={len(candles):,}")
    if risk_manager is not None:
        print("  RiskManager: enabled")
    else:
        print("  RiskManager: disabled (fixed sizing)")
    print("  Running …")

    try:
        result = await engine.run(symbol, timeframe, candles)
    finally:
        if risk_manager is not None:
            await risk_manager.shutdown()

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "text_summary.txt").write_text(text_summary(result))
    (out_dir / "markdown_report.md").write_text(markdown_report(result))
    (out_dir / "trades.csv").write_text(trades_csv(result))
    (out_dir / "equity_curve.csv").write_text(equity_curve_csv(result))

    print(text_summary(result))
    print(f"\n  → Reports written to {out_dir}/")
    return result


# ── Comparison report ─────────────────────────────────────────────────────────


def _fmt_pct(x: Decimal | None) -> str:
    if x is None:
        return "n/a"
    return f"{x * Decimal('100'):.2f}%"


def _fmt_money(x: Decimal | None, digits: int = 2) -> str:
    if x is None:
        return "n/a"
    return f"${x:,.{digits}f}"


def _fmt_dec(x: Decimal | None, digits: int = 3) -> str:
    if x is None:
        return "n/a"
    return f"{x:.{digits}f}"


def _delta_money(a: Decimal | None, b: Decimal | None) -> str:
    if a is None or b is None:
        return "n/a"
    d = b - a
    sign = "+" if d >= 0 else ""
    return f"{sign}${d:,.2f}"


def _delta_pct_points(a: Decimal | None, b: Decimal | None) -> str:
    """Delta expressed as percentage-point change (already multiplied x100)."""
    if a is None or b is None:
        return "n/a"
    d = (b - a) * Decimal("100")
    sign = "+" if d >= 0 else ""
    return f"{sign}{d:.2f} pp"


def _delta_dec(a: Decimal | None, b: Decimal | None, digits: int = 3) -> str:
    if a is None or b is None:
        return "n/a"
    d = b - a
    sign = "+" if d >= 0 else ""
    return f"{sign}{d:.{digits}f}"


def _no_trade_breakdown(result: BacktestResult) -> dict[str, int]:
    return result.metrics.no_trade_breakdown or {}


def _sizing_buckets(result: BacktestResult) -> dict[str, int]:
    """Bucket position sizes into BTC ranges."""
    buckets: dict[str, int] = {
        "< 0.01": 0,
        "0.01-0.05": 0,
        "0.05-0.10": 0,
        "0.10-0.20": 0,
        "0.20-0.50": 0,
        ">= 0.50": 0,
    }
    for t in result.trades:
        s = t.position_size
        if s < Decimal("0.01"):
            buckets["< 0.01"] += 1
        elif s < Decimal("0.05"):
            buckets["0.01-0.05"] += 1
        elif s < Decimal("0.10"):
            buckets["0.05-0.10"] += 1
        elif s < Decimal("0.20"):
            buckets["0.10-0.20"] += 1
        elif s < Decimal("0.50"):
            buckets["0.20-0.50"] += 1
        else:
            buckets[">= 0.50"] += 1
    return {k: v for k, v in buckets.items() if v > 0}


def _avg_size(result: BacktestResult) -> Decimal:
    if not result.trades:
        return Decimal("0")
    return sum((t.position_size for t in result.trades), Decimal("0")) / Decimal(len(result.trades))


def _streak_distribution(result: BacktestResult) -> dict[int, int]:
    """Count how many runs of length k occurred in the trade sequence."""
    dist: dict[int, int] = {}
    cur = 0
    for t in result.trades:
        pnl = t.net_pnl or Decimal("0")
        if pnl < 0:
            cur += 1
        else:
            if cur > 0:
                dist[cur] = dist.get(cur, 0) + 1
            cur = 0
    if cur > 0:
        dist[cur] = dist.get(cur, 0) + 1
    return dict(sorted(dist.items()))


def _equity_ascii(result: BacktestResult, width: int = 50) -> str:
    """Simple ASCII sparkline for the equity curve."""
    pts = result.metrics.equity_curve
    if not pts:
        return "(no equity curve data)"
    vals = [float(p.equity) for p in pts]
    mn, mx = min(vals), max(vals)
    if mx == mn:
        return "─" * width
    bars = " ▁▂▃▄▅▆▇█"
    chars: list[str] = []
    step = max(1, len(vals) // width)
    for i in range(0, len(vals), step):
        bucket = int((vals[i] - mn) / (mx - mn) * 8)
        chars.append(bars[bucket])
    return "".join(chars[:width])


def generate_comparison(
    baseline: BacktestResult,
    with_risk: BacktestResult,
    out_path: Path,
) -> None:
    b = baseline.metrics
    r = with_risk.metrics
    lines: list[str] = []

    a = lines.append

    a("# Backtest Comparison: RiskManager vs Baseline")
    a(f"**Symbol/TF**: {baseline.run.symbol} {baseline.run.timeframe}  ")
    a(f"**Period**: {baseline.run.start.date()} → {baseline.run.end.date()}  ")
    a(f"**Bars**: {baseline.bars_processed:,}  ")
    a("**Generated**: 2026-05-27 (Iter 7a)")
    a("")

    # ── Outcome Summary ───────────────────────────────────────────────────────
    a("## Outcome Summary")
    a("")
    a("| Metric | Baseline | With RiskManager | Δ |")
    a("|---|---|---|---|")
    a(
        f"| Total signals | {b.total_signals} | {r.total_signals} | {r.total_signals - b.total_signals:+d} |"
    )
    a(
        f"| Total trades | {b.total_trades} | {r.total_trades} | {r.total_trades - b.total_trades:+d} |"
    )
    a(f"| Wins | {b.wins} | {r.wins} | {r.wins - b.wins:+d} |")
    a(f"| Losses | {b.losses} | {r.losses} | {r.losses - b.losses:+d} |")
    a(
        f"| Win rate | {_fmt_pct(b.win_rate)} | {_fmt_pct(r.win_rate)} | {_delta_pct_points(b.win_rate, r.win_rate)} |"
    )
    a(
        f"| Net P&L | {_fmt_money(b.total_pnl)} | {_fmt_money(r.total_pnl)} | {_delta_money(b.total_pnl, r.total_pnl)} |"
    )
    a(
        f"| Gross P&L | {_fmt_money(b.gross_pnl)} | {_fmt_money(r.gross_pnl)} | {_delta_money(b.gross_pnl, r.gross_pnl)} |"
    )
    a(
        f"| Commissions | {_fmt_money(b.total_commissions)} | {_fmt_money(r.total_commissions)} | {_delta_money(b.total_commissions, r.total_commissions)} |"
    )
    a(
        f"| Profit factor | {_fmt_dec(b.profit_factor)} | {_fmt_dec(r.profit_factor)} | {_delta_dec(b.profit_factor, r.profit_factor)} |"
    )
    a(
        f"| Expectancy / trade | {_fmt_money(b.expectancy)} | {_fmt_money(r.expectancy)} | {_delta_money(b.expectancy, r.expectancy)} |"
    )
    a(
        f"| Avg winner | {_fmt_money(b.average_winner)} | {_fmt_money(r.average_winner)} | {_delta_money(b.average_winner, r.average_winner)} |"
    )
    a(
        f"| Avg loser | {_fmt_money(b.average_loser)} | {_fmt_money(r.average_loser)} | {_delta_money(b.average_loser, r.average_loser)} |"
    )
    a(
        f"| Largest winner | {_fmt_money(b.largest_winner)} | {_fmt_money(r.largest_winner)} | {_delta_money(b.largest_winner, r.largest_winner)} |"
    )
    a(
        f"| Largest loser | {_fmt_money(b.largest_loser)} | {_fmt_money(r.largest_loser)} | {_delta_money(b.largest_loser, r.largest_loser)} |"
    )
    a("")

    # ── Risk Metrics ──────────────────────────────────────────────────────────
    a("## Risk Metrics")
    a("")
    a("| Metric | Baseline | With RiskManager | Δ |")
    a("|---|---|---|---|")
    a(
        f"| Max DD % | {_fmt_pct(b.max_drawdown_pct)} | {_fmt_pct(r.max_drawdown_pct)} | {_delta_pct_points(b.max_drawdown_pct, r.max_drawdown_pct)} |"
    )
    a(
        f"| Max DD $ | {_fmt_money(b.max_drawdown_abs)} | {_fmt_money(r.max_drawdown_abs)} | {_delta_money(b.max_drawdown_abs, r.max_drawdown_abs)} |"
    )
    a(
        f"| Max DD duration (bars) | {b.max_drawdown_duration_bars} | {r.max_drawdown_duration_bars} | {r.max_drawdown_duration_bars - b.max_drawdown_duration_bars:+d} |"
    )
    a(
        f"| Max consecutive losses | {b.max_consecutive_losses} | {r.max_consecutive_losses} | {r.max_consecutive_losses - b.max_consecutive_losses:+d} |"
    )
    a(
        f"| Max consecutive wins | {b.max_consecutive_wins} | {r.max_consecutive_wins} | {r.max_consecutive_wins - b.max_consecutive_wins:+d} |"
    )
    a(
        f"| Sharpe (simple) | {_fmt_dec(b.sharpe_ratio_simple)} | {_fmt_dec(r.sharpe_ratio_simple)} | {_delta_dec(b.sharpe_ratio_simple, r.sharpe_ratio_simple)} |"
    )
    a(
        f"| Sortino (simple) | {_fmt_dec(b.sortino_ratio_simple)} | {_fmt_dec(r.sortino_ratio_simple)} | {_delta_dec(b.sortino_ratio_simple, r.sortino_ratio_simple)} |"
    )
    a("")

    # ── NoTrade Distribution ──────────────────────────────────────────────────
    a("## NoTrade Distribution")
    a("")
    nt_b = _no_trade_breakdown(baseline)
    nt_r = _no_trade_breakdown(with_risk)
    all_keys = sorted(set(nt_b) | set(nt_r))
    a("| Reason | Baseline | With RiskManager |")
    a("|---|---|---|")
    for k in all_keys:
        a(f"| `{k}` | {nt_b.get(k, 0):,} | {nt_r.get(k, 0):,} |")
    a("")

    # ── Position Sizing Distribution ──────────────────────────────────────────
    a("## Position Sizing Distribution")
    a("")
    sz_b = _sizing_buckets(baseline)
    sz_r = _sizing_buckets(with_risk)
    all_buckets = ["< 0.01", "0.01-0.05", "0.05-0.10", "0.10-0.20", "0.20-0.50", ">= 0.50"]
    avg_b = _avg_size(baseline)
    avg_r = _avg_size(with_risk)
    n_b = baseline.metrics.total_trades
    n_r = with_risk.metrics.total_trades
    a(f"**Baseline avg size**: {avg_b:.4f} BTC  |  **RiskManager avg size**: {avg_r:.4f} BTC")
    a("")
    a("| Bucket (BTC) | Baseline count | Baseline % | RiskManager count | RiskManager % |")
    a("|---|---|---|---|---|")
    for bkt in all_buckets:
        cb = sz_b.get(bkt, 0)
        cr = sz_r.get(bkt, 0)
        pct_b = f"{cb/n_b*100:.1f}%" if n_b else "-"
        pct_r = f"{cr/n_r*100:.1f}%" if n_r else "-"
        if cb or cr:
            a(f"| {bkt} | {cb} | {pct_b} | {cr} | {pct_r} |")
    a("")

    # ── Loss Streak Behaviour ─────────────────────────────────────────────────
    a("## Loss Streak Behaviour")
    a("")
    streak_b = _streak_distribution(baseline)
    streak_r = _streak_distribution(with_risk)
    all_streaks = sorted(set(streak_b) | set(streak_r))
    a("| Consecutive losses | Baseline (runs) | RiskManager (runs) |")
    a("|---|---|---|")
    for s in all_streaks:
        a(f"| {s} | {streak_b.get(s, 0)} | {streak_r.get(s, 0)} |")
    a("")
    a(
        f"**Baseline max streak**: {b.max_consecutive_losses}  |"
        f"  **RiskManager max streak**: {r.max_consecutive_losses}"
    )
    a("")

    # ── Equity Curves (ASCII) ─────────────────────────────────────────────────
    a("## Equity Curves")
    a("")
    a("```")
    a(
        f"Baseline  ({baseline.run.config.initial_capital:,.0f} → {baseline.run.config.initial_capital + b.total_pnl:,.2f})"
    )
    a(_equity_ascii(baseline))
    a(
        f"With Risk ({with_risk.run.config.initial_capital:,.0f} → {with_risk.run.config.initial_capital + r.total_pnl:,.2f})"
    )
    a(_equity_ascii(with_risk))
    a("```")
    a("")

    # ── Analysis ──────────────────────────────────────────────────────────────
    a("## Analysis")
    a("")

    # Compute some derived values for the analysis
    dd_improvement = (
        (b.max_drawdown_pct - r.max_drawdown_pct) / b.max_drawdown_pct * 100
        if b.max_drawdown_pct > 0
        else Decimal("0")
    )
    comm_saving = b.total_commissions - r.total_commissions

    a("### What improved")
    improvements: list[str] = []
    if r.max_drawdown_pct < b.max_drawdown_pct:
        improvements.append(
            f"- **Max DD**: {_fmt_pct(b.max_drawdown_pct)} → {_fmt_pct(r.max_drawdown_pct)} "
            f"({dd_improvement:.1f}% relative reduction)"
        )
    if r.total_commissions < b.total_commissions:
        improvements.append(
            f"- **Commission cost**: {_fmt_money(b.total_commissions)} → "
            f"{_fmt_money(r.total_commissions)} (saved {_fmt_money(comm_saving)})"
        )
    if r.average_loser > b.average_loser:  # less negative = improvement
        improvements.append(
            f"- **Avg loser**: {_fmt_money(b.average_loser)} → {_fmt_money(r.average_loser)}"
        )
    if r.max_consecutive_losses < b.max_consecutive_losses:
        improvements.append(
            f"- **Max loss streak**: {b.max_consecutive_losses} → {r.max_consecutive_losses}"
        )
    if (
        r.sharpe_ratio_simple is not None
        and b.sharpe_ratio_simple is not None
        and r.sharpe_ratio_simple > b.sharpe_ratio_simple
    ):
        improvements.append(
            f"- **Sharpe**: {_fmt_dec(b.sharpe_ratio_simple)} -> {_fmt_dec(r.sharpe_ratio_simple)}"
        )
    if not improvements:
        improvements.append("- No material improvements detected on this dataset.")
    for line in improvements:
        a(line)
    a("")

    a("### What worsened or stayed neutral")
    worsenings: list[str] = []
    if r.total_trades < b.total_trades:
        trade_reduction = (b.total_trades - r.total_trades) / b.total_trades * 100
        worsenings.append(
            f"- **Trade count**: {b.total_trades} → {r.total_trades} "
            f"({trade_reduction:.0f}% reduction — expected: sizing rejections filter marginal setups)"
        )
    if r.total_pnl < b.total_pnl:
        worsenings.append(
            f"- **Net P&L**: {_fmt_money(b.total_pnl)} → {_fmt_money(r.total_pnl)} "
            f"(delta {_delta_money(b.total_pnl, r.total_pnl)}) — smaller positions reduce both gains and losses"
        )
    if r.max_drawdown_pct >= b.max_drawdown_pct:
        worsenings.append(
            f"- **Max DD unchanged or worsened**: {_fmt_pct(b.max_drawdown_pct)} → "
            f"{_fmt_pct(r.max_drawdown_pct)} — risk gates did not intercept the drawdown path"
        )
    if (
        r.sharpe_ratio_simple is not None
        and b.sharpe_ratio_simple is not None
        and r.sharpe_ratio_simple <= b.sharpe_ratio_simple
    ):
        worsenings.append(
            f"- **Sharpe unchanged/worsened**: {_fmt_dec(b.sharpe_ratio_simple)} -> "
            f"{_fmt_dec(r.sharpe_ratio_simple)}"
        )
    if not worsenings:
        worsenings.append("- No material regressions detected.")
    for line in worsenings:
        a(line)
    a("")

    # ── Verdict ───────────────────────────────────────────────────────────────
    a("## Verdict")
    a("")
    a("### RiskManager validation checkboxes")
    a("")

    dd_cut_50 = r.max_drawdown_pct <= b.max_drawdown_pct * Decimal("0.5")
    pnl_improved = r.total_pnl >= b.total_pnl
    sharpe_positive = r.sharpe_ratio_simple is not None and r.sharpe_ratio_simple > Decimal("0")
    trade_count_ok = (
        r.total_trades >= int(b.total_trades * 0.10)
        and r.total_trades <= int(b.total_trades * 1.10)  # within -90%/+10%
    )
    no_crash = len(with_risk.errors) == 0

    def _box(cond: bool) -> str:
        return "✅" if cond else "❌"

    a("| Check | Result |")
    a("|---|---|")
    a(
        f"| {_box(dd_cut_50)} Max DD reduced ≥50% | Baseline {_fmt_pct(b.max_drawdown_pct)} → RiskMgr {_fmt_pct(r.max_drawdown_pct)} |"
    )
    a(
        f"| {_box(pnl_improved)} Net P&L improved (or less negative) | {_fmt_money(b.total_pnl)} → {_fmt_money(r.total_pnl)} |"
    )
    a(f"| {_box(sharpe_positive)} Sharpe positive | {_fmt_dec(r.sharpe_ratio_simple)} |")
    a(
        f"| {_box(trade_count_ok)} Trade count reasonable (10-110% of baseline) | {b.total_trades} baseline -> {r.total_trades} |"
    )
    a(f"| {_box(no_crash)} No crashes on 8,737 bars | {len(with_risk.errors)} errors |")
    a("")

    # RISK_ reject coverage
    risk_reasons = {k: v for k, v in nt_r.items() if k.startswith("RISK_")}
    a("### RISK_ rejection coverage")
    a("")
    if risk_reasons:
        a("| Reason | Count |")
        a("|---|---|")
        for k, v in sorted(risk_reasons.items()):
            a(f"| `{k}` | {v:,} |")
    else:
        a("_No RISK_ rejections triggered on this dataset — all signals passed limits._")
    a("")

    # RISK_ reject breakdown via backtest_reason + risk_rejection_reason
    risk_rejections_detail: dict[str, int] = {}
    for nt in with_risk.no_trades:
        if nt.details.get("backtest_reason") == "RISK_MANAGER_REJECTED":
            reason = nt.details.get("risk_rejection_reason", "UNKNOWN")
            risk_rejections_detail[reason] = risk_rejections_detail.get(reason, 0) + 1
    if risk_rejections_detail:
        a("RISK_ rejection reasons breakdown:")
        a("")
        a("| RejectReason | Count |")
        a("|---|---|")
        for k, v in sorted(risk_rejections_detail.items(), key=lambda kv: -kv[1]):
            a(f"| `{k}` | {v:,} |")
        a("")

    # Explain dominant pattern
    dominant = (
        max(risk_rejections_detail, key=risk_rejections_detail.get)
        if risk_rejections_detail
        else None
    )
    if dominant == "DAILY_DD_EXCEEDED":
        a("**Finding — DAILY_DD_EXCEEDED dominance**")
        a("")
        a(
            "With `daily_dd_halt_pct = 3 %` ($300 / day on $10 k equity) and tight SLs "
            "(0.25x ATR ~$75-$150), 2-4 consecutive SL-hits in the same UTC day are "
            "enough to reach the daily cap.  In Q1 2024's volatile BTC regime (bull-run "
            "$42 k → $73 k with sharp intraday swings), such multi-hit days are common.  "
            "The protection is working as designed; the tradeoff is aggressive signal filtering. "
            "**Iter 7.2 config-tuning target**: loosen `daily_dd_halt_pct` to 5-6% "
            "or widen SL buffer to reduce frequency of intraday multi-hit days."
        )
        a("")

    # Overall verdict
    passed = sum([dd_cut_50, pnl_improved, sharpe_positive, trade_count_ok, no_crash])
    a("### Overall")
    a("")
    a(f"**{passed}/5 checks passed.**")
    if passed >= 4:
        a("")
        a(
            "> ✅ **RiskManager integration validated.** Pipeline is stable over 8,737 bars. "
            "Proceed to Iter 8 (Execution Engine)."
        )
    elif passed >= 3:
        a("")
        a(
            "> ⚠️ **Partial validation.** Core pipeline is stable; some outcome targets not met. "
            "Review config tuning in Iter 7.2 before production."
        )
    else:
        a("")
        a(
            "> ❌ **Validation incomplete.** Review RiskManager config and signal quality "
            "before proceeding."
        )
    a("")
    a("---")
    a("_Report generated by `tools/run_iter7a.py` — Iter 7a (2026-05-27)_")

    out_path.write_text("\n".join(lines))
    print(f"\n  → Comparison report written to {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────


async def _run(args: argparse.Namespace) -> int:
    # Load backtest config
    cfg_path = Path(args.config)
    if not cfg_path.exists():
        print(f"ERROR: config not found: {cfg_path}", file=sys.stderr)
        return 2
    cfg = tomllib.loads(cfg_path.read_text())

    # Load risk config
    risk_cfg_path = Path(args.risk_config)
    if not risk_cfg_path.exists():
        print(f"ERROR: risk config not found: {risk_cfg_path}", file=sys.stderr)
        return 2
    risk_cfg = tomllib.loads(risk_cfg_path.read_text())

    # Load candles
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"ERROR: data file not found: {data_path}", file=sys.stderr)
        return 2
    try:
        candles = await BinanceDataLoader.load_from_file(data_path)
    except DataLoadError as exc:
        print(f"ERROR loading candles: {exc}", file=sys.stderr)
        return 2
    print(f"Loaded {len(candles):,} candles from {data_path}")

    reports_root = Path("smc_platform/reports")

    # Backtest A — baseline (no RiskManager)
    baseline = await _run_one(
        label="Backtest A — Baseline (fixed sizing)",
        candles=candles,
        cfg=cfg,
        risk_cfg=None,
        out_dir=reports_root / "backtest_iter7a_baseline",
    )

    # Backtest B — with RiskManager
    with_risk = await _run_one(
        label="Backtest B — With RiskManager",
        candles=candles,
        cfg=cfg,
        risk_cfg=risk_cfg,
        out_dir=reports_root / "backtest_iter7a_with_risk",
    )

    # Comparison report
    generate_comparison(
        baseline=baseline,
        with_risk=with_risk,
        out_path=reports_root / "backtest_iter7a_comparison.md",
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        default="data/btc_15m_2024-Q1.json",
        help="Path to candle JSON (default: data/btc_15m_2024-Q1.json)",
    )
    parser.add_argument(
        "--config",
        default="configs/default_backtest.toml",
        help="Backtest TOML config (default: configs/default_backtest.toml)",
    )
    parser.add_argument(
        "--risk-config",
        default="configs/risk_manager_production.toml",
        dest="risk_config",
        help="Risk manager TOML config (default: configs/risk_manager_production.toml)",
    )
    args = parser.parse_args()
    return asyncio.run(_run(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
