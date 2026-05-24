"""Human-readable report generation from ``BacktestResult``."""

from __future__ import annotations

import csv
import io
from decimal import Decimal

from .dto import BacktestResult, iter_score_buckets


def _fmt_pct(x: Decimal) -> str:
    return f"{x * Decimal('100'):.2f}%"


def _fmt_money(x: Decimal) -> str:
    return f"{x:>12,.4f}"


def _fmt_dec(x: Decimal | None, digits: int = 4) -> str:
    if x is None:
        return "n/a"
    return f"{x:.{digits}f}"


def text_summary(result: BacktestResult) -> str:
    """Console-friendly compact summary."""
    m = result.metrics
    lines: list[str] = []
    lines.append("=" * 72)
    lines.append(f"Backtest {result.run.run_id[:8]} — {result.run.symbol} {result.run.timeframe}")
    lines.append(f"Period: {result.run.start.isoformat()} → {result.run.end.isoformat()}")
    lines.append(f"Bars processed: {result.bars_processed:,}")
    lines.append(f"Wall time:      {result.processing_time_seconds:.2f}s")
    lines.append("-" * 72)
    lines.append(f"Signals seen:   {m.total_signals}")
    lines.append(f"Trades opened:  {m.total_trades}")
    lines.append(f"Wins:           {m.wins}  ({_fmt_pct(m.win_rate)})")
    lines.append(f"Losses:         {m.losses}")
    lines.append(f"Breakeven:      {m.breakeven}")
    lines.append("-" * 72)
    lines.append(f"Net P&L:        {_fmt_money(m.total_pnl)}")
    lines.append(f"Gross P&L:      {_fmt_money(m.gross_pnl)}")
    lines.append(f"Commissions:    {_fmt_money(m.total_commissions)}")
    lines.append(f"Expectancy:     {_fmt_money(m.expectancy)}")
    lines.append(f"Profit factor:  {_fmt_dec(m.profit_factor, 3)}")
    lines.append("-" * 72)
    lines.append(
        f"Max drawdown:   {_fmt_pct(m.max_drawdown_pct)} ({_fmt_money(m.max_drawdown_abs)})"
    )
    lines.append(f"Max DD bars:    {m.max_drawdown_duration_bars}")
    lines.append(f"Max cons. wins: {m.max_consecutive_wins}")
    lines.append(f"Max cons. lose: {m.max_consecutive_losses}")
    lines.append(f"Sharpe simple:  {_fmt_dec(m.sharpe_ratio_simple, 3)}")
    lines.append(f"Sortino simple: {_fmt_dec(m.sortino_ratio_simple, 3)}")
    lines.append("=" * 72)
    return "\n".join(lines)


def markdown_report(result: BacktestResult) -> str:
    """Full markdown report with tables and breakdowns."""
    m = result.metrics
    out: list[str] = []
    out.append(f"# Backtest Report — {result.run.symbol} {result.run.timeframe}")
    out.append("")
    out.append(f"- **Run ID**: `{result.run.run_id}`")
    out.append(f"- **Period**: {result.run.start.isoformat()} → {result.run.end.isoformat()}")
    out.append(f"- **Bars**: {result.bars_processed:,}")
    out.append(f"- **Wall time**: {result.processing_time_seconds:.2f}s")
    out.append("")
    out.append("## Outcome Summary")
    out.append("")
    out.append("| Metric | Value |")
    out.append("|---|---|")
    out.append(f"| Total signals | {m.total_signals} |")
    out.append(f"| Total trades | {m.total_trades} |")
    out.append(f"| Wins | {m.wins} ({_fmt_pct(m.win_rate)}) |")
    out.append(f"| Losses | {m.losses} |")
    out.append(f"| Breakeven | {m.breakeven} |")
    out.append(f"| **Net P&L** | **{m.total_pnl:,.4f}** |")
    out.append(f"| Gross P&L | {m.gross_pnl:,.4f} |")
    out.append(f"| Commissions | {m.total_commissions:,.4f} |")
    out.append(f"| Expectancy / trade | {m.expectancy:,.4f} |")
    out.append(f"| Profit factor | {_fmt_dec(m.profit_factor, 3)} |")
    out.append(f"| Avg winner | {m.average_winner:,.4f} |")
    out.append(f"| Avg loser | {m.average_loser:,.4f} |")
    out.append(f"| Largest winner | {m.largest_winner:,.4f} |")
    out.append(f"| Largest loser | {m.largest_loser:,.4f} |")
    out.append("")
    out.append("## Risk Metrics")
    out.append("")
    out.append("| Metric | Value |")
    out.append("|---|---|")
    out.append(f"| Max drawdown | {_fmt_pct(m.max_drawdown_pct)} ({m.max_drawdown_abs:,.4f}) |")
    out.append(f"| Max DD duration (bars) | {m.max_drawdown_duration_bars} |")
    out.append(f"| Max consecutive wins | {m.max_consecutive_wins} |")
    out.append(f"| Max consecutive losses | {m.max_consecutive_losses} |")
    out.append(f"| Sharpe (simple, per-trade) | {_fmt_dec(m.sharpe_ratio_simple, 3)} |")
    out.append(f"| Sortino (simple, per-trade) | {_fmt_dec(m.sortino_ratio_simple, 3)} |")
    out.append("")

    if m.no_trade_breakdown:
        out.append("## NoTrade Reasons")
        out.append("")
        out.append("| Reason | Count |")
        out.append("|---|---|")
        for reason, count in sorted(m.no_trade_breakdown.items(), key=lambda kv: -kv[1]):
            out.append(f"| `{reason}` | {count} |")
        out.append("")

    if m.performance_by_score_bucket:
        out.append("## Performance by Score Bucket")
        out.append("")
        out.append("| Bucket | Trades | Win-rate | Expectancy | Profit factor |")
        out.append("|---|---|---|---|---|")
        for bucket in iter_score_buckets():
            if bucket not in m.performance_by_score_bucket:
                continue
            bm = m.performance_by_score_bucket[bucket]
            out.append(
                f"| {bucket} | {bm.trades} | {_fmt_pct(bm.win_rate)} | "
                f"{bm.expectancy:,.4f} | {_fmt_dec(bm.profit_factor, 3)} |"
            )
        out.append("")

    if result.errors:
        out.append("## Errors Captured")
        out.append("")
        for err in result.errors[:50]:  # cap to avoid mega-reports
            out.append(f"- `{err.error_type}` at {err.bar_timestamp.isoformat()}: {err.message}")
        if len(result.errors) > 50:
            out.append(f"- ... and {len(result.errors) - 50} more")
        out.append("")

    return "\n".join(out)


def equity_curve_csv(result: BacktestResult) -> str:
    """CSV of the equity curve (empty if curve disabled)."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["timestamp", "equity", "open_pnl"])
    if result.metrics.equity_curve:
        for p in result.metrics.equity_curve:
            writer.writerow([p.timestamp.isoformat(), str(p.equity), str(p.open_pnl)])
    return buf.getvalue()


def trades_csv(result: BacktestResult) -> str:
    """CSV of all closed trades for external analysis."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "trade_id",
            "signal_id",
            "symbol",
            "direction",
            "structure_type",
            "structure_id",
            "entry_time",
            "entry_price",
            "exit_time",
            "exit_price",
            "exit_reason",
            "initial_sl",
            "initial_tp",
            "size",
            "net_pnl",
            "gross_pnl",
            "rr_realized",
            "bars_held",
            "signal_score",
        ]
    )
    for t in result.trades:
        writer.writerow(
            [
                t.trade_id,
                t.signal_id,
                t.symbol,
                t.direction,
                t.structure_type,
                t.structure_id,
                t.entry_time.isoformat(),
                str(t.entry_price),
                t.exit_time.isoformat() if t.exit_time else "",
                str(t.exit_price) if t.exit_price else "",
                t.exit_reason or "",
                str(t.initial_sl),
                str(t.initial_tp),
                str(t.position_size),
                str(t.net_pnl) if t.net_pnl is not None else "",
                str(t.gross_pnl) if t.gross_pnl is not None else "",
                str(t.rr_realized) if t.rr_realized is not None else "",
                t.bars_held,
                str(t.signal_score),
            ]
        )
    return buf.getvalue()
