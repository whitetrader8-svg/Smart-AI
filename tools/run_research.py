# mypy: ignore-errors
"""Iter 7.2 — Strategy Edge Validation research runner.

RESEARCH ONLY. Does not modify any production module.
Uses existing backtest engine + RiskManager as measurement tools.

Parts
-----
1  Multi-regime baseline      (5 periods, fixed production config)
2  144-combo parameter sweep  (in-sample: bull_2024q1 + bear_2022q2)
3  OOS validation             (top-3 in-sample combos on 3 OOS periods)
4  Edge decomposition         (score buckets, commission sensitivity, SMC pattern)
5  VERDICT.md

Usage:
    python -m tools.run_research

Outputs:
    reports/research/part1_multiregime.md
    reports/research/part2_sweep.md
    reports/research/part3_oos.md
    reports/research/part4_decomposition.md
    reports/research/VERDICT.md
"""

from __future__ import annotations

import asyncio
import logging
import sys
import tomllib
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from itertools import product
from pathlib import Path
from typing import Any

import structlog

from smc_platform.services.backtest_service import (
    BacktestConfig,
    BinanceDataLoader,
    NaiveBacktestEngine,
)
from smc_platform.services.backtest_service.dto import (
    BacktestResult,
    SimulatedTrade,
)
from smc_platform.services.signal_service.memory import StructureMemoryConfig
from smc_platform.services.signal_service.signal_engine import SignalEngineConfig
from smc_platform.services.signal_service.smc.config import SMCConfig
from tools.run_backtest import (
    _backtest_config_from,
    _build_risk_manager,
    _memory_config_from,
    _signal_config_from,
    _smc_config_from,
)

# ── Paths ─────────────────────────────────────────────────────────────────────

_ROOT = Path(__file__).parent.parent
_DATA = _ROOT / "data"
_REPORTS = _ROOT / "reports" / "research"
_CFG = _ROOT / "configs" / "default_backtest.toml"
_RISK_CFG = _ROOT / "configs" / "risk_manager_production.toml"

_DATASETS: dict[str, Path] = {
    "bull_2024q1": _DATA / "btc_15m_2024-Q1.json",
    "bull_2023q4": _DATA / "research" / "bull_2023q4.json",
    "bear_2022q2": _DATA / "research" / "bear_2022q2.json",
    "sideways_2023q3": _DATA / "research" / "sideways_2023q3.json",
    "transition_2023q1": _DATA / "research" / "transition_2023q1.json",
}

_REGIMES: dict[str, str] = {
    "bull_2024q1": "Bull (BTC $42k→$73k)",
    "bull_2023q4": "Bull recovery ($27k→$42k)",
    "bear_2022q2": "Bear — LUNA crash ($45k→$19k)",
    "sideways_2023q3": "Consolidation ($29k→$26k)",
    "transition_2023q1": "Bottom reversal ($16k→$29k)",
}

_IN_SAMPLE = ["bull_2024q1", "bear_2022q2"]
_OUT_SAMPLE = ["bull_2023q4", "sideways_2023q3", "transition_2023q1"]

_MIN_TRADES = 30  # statistical relevance gate

# ── Config helpers ────────────────────────────────────────────────────────────


def _load_base_cfg() -> dict[str, Any]:
    return tomllib.loads(_CFG.read_text())


def _load_risk_cfg() -> dict[str, Any]:
    return tomllib.loads(_RISK_CFG.read_text())


def _make_signal_cfg(base_cfg: dict, **overrides) -> SignalEngineConfig:
    cfg = _signal_config_from(base_cfg)
    return cfg.model_copy(update=overrides)


def _make_bt_cfg(base_cfg: dict, commission_bps: int | None = None) -> BacktestConfig:
    cfg = _backtest_config_from(base_cfg)
    if commission_bps is not None:
        cfg = cfg.model_copy(update={"commission_bps": Decimal(str(commission_bps))})
    return cfg


def _make_risk_cfg_override(risk_cfg_raw: dict, daily_dd_halt_pct: float | None = None):
    """Return a modified risk_cfg dict with daily_dd_halt_pct overridden.

    Also scales weekly/monthly limits so they remain >= daily (invariant).
    """
    if daily_dd_halt_pct is None:
        return risk_cfg_raw
    import copy

    rc = copy.deepcopy(risk_cfg_raw)
    dd = rc.setdefault("drawdown", {})
    dd["daily_dd_halt_pct"] = str(daily_dd_halt_pct / 100)
    # Ensure weekly >= daily and monthly >= weekly (RiskConfig invariant).
    weekly_pct = max(daily_dd_halt_pct * 2.0, 7.0)
    monthly_pct = max(weekly_pct * 1.5, 10.0)
    dd["weekly_dd_halt_pct"] = str(weekly_pct / 100)
    dd["monthly_dd_halt_pct"] = str(monthly_pct / 100)
    return rc


# ── Single-run helper ─────────────────────────────────────────────────────────


async def _run_one(
    candles: list,
    signal_cfg: SignalEngineConfig,
    bt_cfg: BacktestConfig,
    smc_cfg: SMCConfig,
    mem_cfg: StructureMemoryConfig,
    risk_cfg_raw: dict | None = None,
) -> BacktestResult:
    risk_manager = None
    if risk_cfg_raw is not None:
        initial_equity = bt_cfg.initial_capital
        risk_manager = _build_risk_manager(risk_cfg_raw, initial_equity)

    engine = NaiveBacktestEngine(
        config=bt_cfg,
        smc_config=smc_cfg,
        signal_config=signal_cfg,
        memory_config=mem_cfg,
        risk_manager=risk_manager,
    )
    try:
        return await engine.run(candles[0].symbol, candles[0].timeframe, candles)
    finally:
        if risk_manager is not None:
            await risk_manager.shutdown()


# ── Dataset loader ────────────────────────────────────────────────────────────

_CANDLE_CACHE: dict[str, list] = {}


async def _load(label: str) -> list:
    if label not in _CANDLE_CACHE:
        loader = BinanceDataLoader()
        try:
            _CANDLE_CACHE[label] = await loader.load_from_file(_DATASETS[label])
        finally:
            await loader.close()
    return _CANDLE_CACHE[label]


# ── Metric helpers ────────────────────────────────────────────────────────────


def _pf(trades: list[SimulatedTrade]) -> Decimal | None:
    gross_win = sum(t.net_pnl for t in trades if t.net_pnl and t.net_pnl > 0)
    gross_loss = sum(abs(t.net_pnl) for t in trades if t.net_pnl and t.net_pnl < 0)
    if gross_loss == 0:
        return None
    return gross_win / gross_loss


def _sharpe(
    trades: list[SimulatedTrade], initial_equity: Decimal = Decimal("10000")
) -> Decimal | None:
    if len(trades) < 2:
        return None
    returns = [t.net_pnl / initial_equity for t in trades if t.net_pnl is not None]
    if len(returns) < 2:
        return None
    n = len(returns)
    mean_r = sum(returns) / n
    variance = sum((r - mean_r) ** 2 for r in returns) / (n - 1)
    try:
        std_r = variance.sqrt()
    except InvalidOperation:
        return None
    if std_r == 0:
        return None
    return mean_r / std_r


def _winrate(trades: list[SimulatedTrade]) -> Decimal:
    if not trades:
        return Decimal("0")
    wins = sum(1 for t in trades if t.net_pnl and t.net_pnl > 0)
    return Decimal(wins) / Decimal(len(trades)) * 100


def _expectancy(trades: list[SimulatedTrade]) -> Decimal:
    if not trades:
        return Decimal("0")
    total = sum(t.net_pnl for t in trades if t.net_pnl is not None)
    return total / len(trades)


def _net_pnl(trades: list[SimulatedTrade]) -> Decimal:
    return sum(t.net_pnl for t in trades if t.net_pnl is not None)


def _maxdd(results: list[BacktestResult]) -> Decimal:
    if not results:
        return Decimal("0")
    return max(r.metrics.max_drawdown_pct for r in results)


def _fmt_d(v: Decimal | None, digits: int = 3) -> str:
    if v is None:
        return "n/a"
    return f"{v:.{digits}f}"


def _fmt_pct(v: Decimal | None) -> str:
    if v is None:
        return "n/a"
    return f"{v * 100:.2f}%"


def _fmt_money(v: Decimal | None) -> str:
    if v is None:
        return "n/a"
    sign = "+" if v >= 0 else ""
    return f"{sign}${v:,.2f}"


def _valid(n: int) -> str:
    return "" if n >= _MIN_TRADES else " ⚠️ STATISTICALLY_INVALID"


# ── Part 1 ────────────────────────────────────────────────────────────────────


async def part1_multiregime(base_cfg: dict, risk_cfg_raw: dict) -> dict[str, BacktestResult]:
    print("\n=== PART 1: Multi-regime baseline ===")
    smc_cfg = _smc_config_from(base_cfg)
    mem_cfg = _memory_config_from(base_cfg)
    bt_cfg = _make_bt_cfg(base_cfg)
    sig_cfg = _make_signal_cfg(base_cfg)

    results: dict[str, BacktestResult] = {}
    for label in [
        "bull_2024q1",
        "bull_2023q4",
        "bear_2022q2",
        "sideways_2023q3",
        "transition_2023q1",
    ]:
        print(f"  Running {label}...")
        candles = await _load(label)
        r = await _run_one(candles, sig_cfg, bt_cfg, smc_cfg, mem_cfg, risk_cfg_raw)
        results[label] = r
        m = r.metrics
        print(
            f"    trades={m.total_trades}  WR={_winrate(r.trades):.1f}%  "
            f"PnL={_fmt_money(m.total_pnl)}  PF={_fmt_d(m.profit_factor)}  "
            f"DD={_fmt_pct(m.max_drawdown_pct)}"
        )

    return results


def _write_part1(results: dict[str, BacktestResult]) -> None:
    lines = [
        "# Part 1 — Multi-Regime Baseline",
        "",
        "**Config**: production defaults (signal_threshold=0.30, min_rr=1.5, sl_buffer=0.25, "
        "daily_dd=3%)",
        "**Equity**: $10,000 initial  |  **Commission**: 4 bps/side  |  "
        "**Data**: real Binance BTCUSDT 15m",
        "",
        "| Regime | Period | Bars | Trades | WinRate | NetPnL | PF | MaxDD% | Sharpe | "
        "Expectancy/trade | Valid? |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for label, r in results.items():
        m = r.metrics
        trades = r.trades
        n = m.total_trades
        period = f"{r.run.start.date()} → {r.run.end.date()}"
        regime = _REGIMES[label]
        valid = "" if n >= _MIN_TRADES else "⚠️ <30 trades"
        lines.append(
            f"| {regime} | {period} | {r.bars_processed:,} | {n}{_valid(n)} | "
            f"{_winrate(trades):.1f}% | {_fmt_money(m.total_pnl)} | "
            f"{_fmt_d(m.profit_factor)} | {_fmt_pct(m.max_drawdown_pct)} | "
            f"{_fmt_d(m.sharpe_ratio_simple)} | {_fmt_money(_expectancy(trades))} | {valid} |"
        )

    lines += ["", "## Key Questions", "", "**Net-positive regimes** (PF > 1.0):"]
    pos = [
        lbl for lbl, r in results.items() if r.metrics.profit_factor and r.metrics.profit_factor > 1
    ]
    if pos:
        for lbl in pos:
            lines.append(f"- {_REGIMES[lbl]}  (PF={_fmt_d(results[lbl].metrics.profit_factor)})")
    else:
        lines.append(
            "- None — strategy is net-negative in all tested regimes at production config."
        )

    lines += ["", "**Statistically valid periods** (>=30 trades):"]
    valid_periods = [lbl for lbl, r in results.items() if r.metrics.total_trades >= _MIN_TRADES]
    if valid_periods:
        for lbl in valid_periods:
            lines.append(f"- {_REGIMES[lbl]}  ({results[lbl].metrics.total_trades} trades)")
    else:
        lines.append("- None — insufficient trades in all periods.")

    (_REPORTS / "part1_multiregime.md").write_text("\n".join(lines))
    print("  -> reports/research/part1_multiregime.md written")


# ── Part 2 ────────────────────────────────────────────────────────────────────


@dataclass
class SweepResult:
    signal_threshold: float
    min_rr: float
    sl_buffer: float
    daily_dd_pct: float
    trades: int
    net_pnl: Decimal
    pf: Decimal | None
    sharpe: Decimal | None
    maxdd: Decimal
    win_rate: Decimal
    expectancy: Decimal
    valid: bool = field(init=False)

    def __post_init__(self) -> None:
        self.valid = self.trades >= _MIN_TRADES

    def param_key(self) -> str:
        return f"thr={self.signal_threshold}_rr={self.min_rr}_sl={self.sl_buffer}_dd={self.daily_dd_pct}"


_SWEEP_SEM = asyncio.Semaphore(8)


async def _sweep_one(
    candles_list: list[list],  # list of candle arrays (one per in-sample period)
    signal_threshold: float,
    min_rr: float,
    sl_buffer: float,
    daily_dd_pct: float,
    base_cfg: dict,
    risk_cfg_raw: dict,
) -> SweepResult:
    async with _SWEEP_SEM:
        smc_cfg = _smc_config_from(base_cfg)
        mem_cfg = _memory_config_from(base_cfg)
        bt_cfg = _make_bt_cfg(base_cfg)
        sig_cfg = _make_signal_cfg(
            base_cfg,
            signal_threshold=Decimal(str(signal_threshold)),
            min_rr=Decimal(str(min_rr)),
            sl_buffer_atr_mult=Decimal(str(sl_buffer)),
        )
        rc = _make_risk_cfg_override(risk_cfg_raw, daily_dd_pct)

        all_trades: list[SimulatedTrade] = []
        period_results: list[BacktestResult] = []
        for candles in candles_list:
            r = await _run_one(candles, sig_cfg, bt_cfg, smc_cfg, mem_cfg, rc)
            all_trades.extend(r.trades)
            period_results.append(r)

        n = len(all_trades)
        return SweepResult(
            signal_threshold=signal_threshold,
            min_rr=min_rr,
            sl_buffer=sl_buffer,
            daily_dd_pct=daily_dd_pct,
            trades=n,
            net_pnl=_net_pnl(all_trades),
            pf=_pf(all_trades),
            sharpe=_sharpe(all_trades),
            maxdd=_maxdd(period_results),
            win_rate=_winrate(all_trades),
            expectancy=_expectancy(all_trades),
        )


async def part2_sweep(base_cfg: dict, risk_cfg_raw: dict) -> list[SweepResult]:
    print("\n=== PART 2: Parameter sweep (144 combos, in-sample) ===")
    candles_is = [await _load(lbl) for lbl in _IN_SAMPLE]

    grid = list(
        product(
            [0.30, 0.45, 0.60, 0.75],  # signal_threshold
            [1.5, 2.0, 2.5, 3.0],  # min_rr
            [0.25, 0.5, 1.0],  # sl_buffer
            [3.0, 5.0, 8.0],  # daily_dd_pct
        )
    )
    print(f"  {len(grid)} combinations on {len(_IN_SAMPLE)} in-sample periods ...")

    tasks = [
        _sweep_one(candles_is, thr, rr, sl, dd, base_cfg, risk_cfg_raw) for thr, rr, sl, dd in grid
    ]
    results = await asyncio.gather(*tasks)
    print(f"  Done. Valid (>=30 trades): {sum(r.valid for r in results)}/{len(results)}")
    return list(results)


def _write_part2(results: list[SweepResult]) -> None:
    valid = [r for r in results if r.valid]
    invalid_count = len(results) - len(valid)
    net_positive = [r for r in valid if r.pf and r.pf > 1]

    # Sort by Sharpe, then PF
    by_sharpe = sorted(valid, key=lambda r: r.sharpe or Decimal("-999"), reverse=True)
    by_pf = sorted(valid, key=lambda r: r.pf or Decimal("0"), reverse=True)

    top3_sharpe = by_sharpe[:3]

    lines = [
        "# Part 2 — Parameter Sweep (In-Sample)",
        "",
        "**In-sample periods**: bull_2024q1 + bear_2022q2 (combined trades)",
        f"**Grid**: signal_threshold x min_rr x sl_buffer x daily_dd_pct = "
        f"4x4x3x3 = {len(results)} combinations",
        f"**Statistical gate**: ≥{_MIN_TRADES} trades required",
        "",
        "| Stat | Value |",
        "|---|---|",
        f"| Total combos | {len(results)} |",
        f"| STATISTICALLY_INVALID (<{_MIN_TRADES} trades) | {invalid_count} |",
        f"| Valid combos | {len(valid)} |",
        f"| Net-positive (PF>1.0) among valid | {len(net_positive)} ({100*len(net_positive)//max(len(valid),1)}%) |",
        "",
    ]

    def _row(r: SweepResult, rank: int) -> str:
        flag = "" if r.valid else " INVALID"
        return (
            f"| {rank} | thr={r.signal_threshold} rr={r.min_rr} sl={r.sl_buffer} "
            f"dd={r.daily_dd_pct}% | {r.trades}{flag} | {r.win_rate:.1f}% | "
            f"{_fmt_money(r.net_pnl)} | {_fmt_d(r.pf)} | {_fmt_d(r.sharpe)} | "
            f"{_fmt_pct(r.maxdd)} | {_fmt_money(r.expectancy)} |"
        )

    hdr = (
        "| Rank | Params | Trades | WinRate | NetPnL | PF | Sharpe | MaxDD | " "Expectancy/trade |"
    )
    sep = "|---|---|---|---|---|---|---|---|---|"

    lines += ["## Top-10 by Net Sharpe (valid only)", "", hdr, sep]
    for i, r in enumerate(by_sharpe[:10], 1):
        lines.append(_row(r, i))

    lines += ["", "## Top-10 by Profit Factor (valid only)", "", hdr, sep]
    for i, r in enumerate(by_pf[:10], 1):
        lines.append(_row(r, i))

    # Heatmap: threshold x min_rr (averaged PF across sl_buffer and daily_dd)
    thresholds = [0.30, 0.45, 0.60, 0.75]
    rr_vals = [1.5, 2.0, 2.5, 3.0]
    lines += [
        "",
        "## Heatmap: signal_threshold x min_rr  (avg PF across sl_buffer x daily_dd)",
        "",
        "Values are avg Profit Factor for valid combos. -- = all invalid.",
        "",
    ]
    header = "| threshold \\ min_rr |" + "".join(f" {rr} |" for rr in rr_vals)
    lines.append(header)
    lines.append("|---|---|---|---|---|")
    for thr in thresholds:
        row = f"| {thr} |"
        for rr in rr_vals:
            cell_results = [r for r in valid if r.signal_threshold == thr and r.min_rr == rr]
            if not cell_results:
                row += " — |"
            else:
                avg_pf = sum((r.pf or Decimal("0")) for r in cell_results) / len(cell_results)
                row += f" {avg_pf:.3f} |"
        lines.append(row)

    lines += ["", "## Top-3 In-Sample Winners (carried to Part 3 OOS)", "", hdr, sep]
    for i, r in enumerate(top3_sharpe[:3], 1):
        lines.append(_row(r, i))

    lines += [
        "",
        "> **Overfitting warning**: these parameters were selected on in-sample data.",
        "> Performance will degrade OOS. Part 3 measures the degradation.",
    ]

    (_REPORTS / "part2_sweep.md").write_text("\n".join(lines))
    print("  -> reports/research/part2_sweep.md written")
    return top3_sharpe[:3]


# ── Part 3 ────────────────────────────────────────────────────────────────────


async def part3_oos(
    top3: list[SweepResult],
    base_cfg: dict,
    risk_cfg_raw: dict,
) -> list[dict]:
    print("\n=== PART 3: OOS validation ===")
    smc_cfg = _smc_config_from(base_cfg)
    mem_cfg = _memory_config_from(base_cfg)
    bt_cfg = _make_bt_cfg(base_cfg)

    records = []
    for rank, params in enumerate(top3, 1):
        print(
            f"  Params #{rank}: thr={params.signal_threshold} rr={params.min_rr} "
            f"sl={params.sl_buffer} dd={params.daily_dd_pct}%"
        )
        sig_cfg = _make_signal_cfg(
            base_cfg,
            signal_threshold=Decimal(str(params.signal_threshold)),
            min_rr=Decimal(str(params.min_rr)),
            sl_buffer_atr_mult=Decimal(str(params.sl_buffer)),
        )
        rc = _make_risk_cfg_override(risk_cfg_raw, params.daily_dd_pct)

        oos_trades: list[SimulatedTrade] = []
        oos_results: list[BacktestResult] = []
        for label in _OUT_SAMPLE:
            candles = await _load(label)
            r = await _run_one(candles, sig_cfg, bt_cfg, smc_cfg, mem_cfg, rc)
            oos_trades.extend(r.trades)
            oos_results.append(r)
            print(
                f"    {label}: {r.metrics.total_trades} trades  "
                f"PnL={_fmt_money(r.metrics.total_pnl)}"
            )

        oos_sharpe = _sharpe(oos_trades)
        oos_pf = _pf(oos_trades)
        degradation = None
        if params.sharpe and oos_sharpe:
            degradation = oos_sharpe - params.sharpe

        records.append(
            {
                "rank": rank,
                "params": params,
                "is_sharpe": params.sharpe,
                "oos_sharpe": oos_sharpe,
                "degradation": degradation,
                "oos_trades": len(oos_trades),
                "oos_pnl": _net_pnl(oos_trades),
                "oos_pf": oos_pf,
                "oos_maxdd": _maxdd(oos_results),
                "oos_valid": len(oos_trades) >= _MIN_TRADES,
                "oos_winrate": _winrate(oos_trades),
                "oos_expectancy": _expectancy(oos_trades),
            }
        )
    return records


def _write_part3(records: list[dict]) -> None:
    lines = [
        "# Part 3 — Out-of-Sample Validation",
        "",
        "**In-sample**: bull_2024q1 + bear_2022q2",
        "**OOS**: bull_2023q4 + sideways_2023q3 + transition_2023q1",
        "",
        "## Sharpe Degradation Table",
        "",
        "| Rank | Params | IS Trades | IS Sharpe | OOS Trades | OOS Sharpe | "
        "Degradation | OOS PF | OOS NetPnL | Verdict |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]

    for rec in records:
        p = rec["params"]
        deg = rec["degradation"]
        is_n = p.trades
        oos_n = rec["oos_trades"]
        valid_flag = "" if rec["oos_valid"] else " ⚠️ <30"

        if deg is None:
            verdict = "insufficient data"
        elif oos_n < _MIN_TRADES:
            verdict = "STATISTICALLY_INVALID"
        elif rec["oos_sharpe"] and rec["oos_sharpe"] > Decimal("0"):
            verdict = "OOS positive"
        elif deg and deg > Decimal("-0.5"):
            verdict = "modest degradation"
        else:
            verdict = "significant degradation"

        lines.append(
            f"| #{rec['rank']} | thr={p.signal_threshold} rr={p.min_rr} sl={p.sl_buffer} "
            f"dd={p.daily_dd_pct}% | {is_n} | {_fmt_d(p.sharpe)} | "
            f"{oos_n}{valid_flag} | {_fmt_d(rec['oos_sharpe'])} | "
            f"{_fmt_d(deg)} | {_fmt_d(rec['oos_pf'])} | "
            f"{_fmt_money(rec['oos_pnl'])} | {verdict} |"
        )

    lines += [
        "",
        "## Per-Period OOS Breakdown",
        "",
        "_See Part 4 decomposition for regime-specific analysis._",
        "",
        "## Interpretation",
        "",
        "> If OOS Sharpe is materially worse than IS Sharpe → overfitting.",
        "> If OOS Sharpe tracks IS Sharpe → potentially real edge.",
        "",
        "> Rule of thumb: degradation < 0.3 = acceptable; "
        "> > 0.5 = likely overfit for this dataset size.",
    ]

    (_REPORTS / "part3_oos.md").write_text("\n".join(lines))
    print("  -> reports/research/part3_oos.md written")


# ── Part 4 ────────────────────────────────────────────────────────────────────


async def part4_decomposition(
    base_cfg: dict,
    risk_cfg_raw: dict,
    top3: list[SweepResult],
) -> None:
    print("\n=== PART 4: Edge decomposition ===")
    smc_cfg = _smc_config_from(base_cfg)
    mem_cfg = _memory_config_from(base_cfg)
    bt_cfg = _make_bt_cfg(base_cfg)
    # Use baseline signal config for decompositions
    sig_cfg = _make_signal_cfg(base_cfg)

    # Collect all trades across all 5 periods (baseline config)
    print("  Collecting all-period trades for decomposition ...")
    all_trades: list[SimulatedTrade] = []
    for label in _DATASETS:
        candles = await _load(label)
        r = await _run_one(candles, sig_cfg, bt_cfg, smc_cfg, mem_cfg, risk_cfg_raw)
        all_trades.extend(r.trades)

    print(f"  Total trades across all periods: {len(all_trades)}")

    # 4a: Score bucket performance
    buckets_4a = [
        ("0.30-0.45", Decimal("0.30"), Decimal("0.45")),
        ("0.45-0.60", Decimal("0.45"), Decimal("0.60")),
        ("0.60-0.75", Decimal("0.60"), Decimal("0.75")),
        ("0.75-1.00", Decimal("0.75"), Decimal("1.01")),
    ]

    # 4b: Commission sensitivity (rerun with different commission_bps, all periods)
    commission_levels = [0, 2, 4, 8]  # bps; 4=Binance maker, 8=~taker+slippage
    print("  Running commission sensitivity ...")
    comm_rows: list[dict] = []
    for bps in commission_levels:
        bt_bps = _make_bt_cfg(base_cfg, commission_bps=bps)
        trades_bps: list[SimulatedTrade] = []
        for label in _DATASETS:
            candles = await _load(label)
            r = await _run_one(candles, sig_cfg, bt_bps, smc_cfg, mem_cfg, risk_cfg_raw)
            trades_bps.extend(r.trades)
        comm_rows.append(
            {
                "bps": bps,
                "trades": len(trades_bps),
                "net_pnl": _net_pnl(trades_bps),
                "pf": _pf(trades_bps),
            }
        )
        label_str = {
            0: "0 (theoretical zero-cost)",
            2: "2 (maker fee ~0.02%)",
            4: "4 (Binance taker 0.04%)",
            8: "8 (~taker + slippage)",
        }[bps]
        print(
            f"    {label_str}: PnL={_fmt_money(comm_rows[-1]['net_pnl'])}  "
            f"PF={_fmt_d(comm_rows[-1]['pf'])}"
        )

    lines = [
        "# Part 4 — Edge Decomposition",
        "",
        "All runs: baseline signal config (thr=0.30, rr=1.5, sl=0.25) + "
        "production risk config, all 5 periods combined.",
        "",
    ]

    # ── 4a
    lines += [
        "## 4a — Score Bucket Performance",
        "",
        "| Score Bucket | Trades | WinRate | Expectancy | PF |",
        "|---|---|---|---|---|",
    ]
    for name, lo, hi in buckets_4a:
        bucket_trades = [t for t in all_trades if lo <= t.signal_score < hi]
        n = len(bucket_trades)
        if n == 0:
            lines.append(f"| {name} | 0 | — | — | — |")
        else:
            lines.append(
                f"| {name} | {n}{_valid(n)} | {_winrate(bucket_trades):.1f}% | "
                f"{_fmt_money(_expectancy(bucket_trades))} | {_fmt_d(_pf(bucket_trades))} |"
            )

    lines += [
        "",
        "> **Monotonicity check**: if edge is real, higher score should → higher expectancy "
        "and PF. Flat or inverted relationship suggests score is not predictive.",
        "",
    ]

    # ── 4b
    lines += [
        "## 4b — Commission Sensitivity",
        "",
        "| Commission (bps) | Trades | NetPnL | PF |",
        "|---|---|---|---|",
    ]
    for row in comm_rows:
        label_str = {
            0: "0 — theoretical (zero cost)",
            2: "2 — maker fee",
            4: "4 — Binance taker (current)",
            8: "8 — taker + slippage est.",
        }[row["bps"]]
        lines.append(
            f"| {label_str} | {row['trades']} | "
            f"{_fmt_money(row['net_pnl'])} | {_fmt_d(row['pf'])} |"
        )

    lines += [
        "",
        "> **Breakeven commission**: the bps level where PF crosses 1.0. "
        "If zero-cost is also PF<1.0 → commission is not the problem, "
        "signal quality is.",
        "",
    ]

    # ── 4c: SMC pattern
    lines += [
        "## 4c — SMC Pattern Performance",
        "",
        "| Pattern | Trades | WinRate | Expectancy | PF |",
        "|---|---|---|---|---|",
    ]
    for stype in ["OB_BULL", "OB_BEAR", "FVG_BULL", "FVG_BEAR", "IFVG_BULL", "IFVG_BEAR"]:
        pt = [t for t in all_trades if t.structure_type == stype]
        n = len(pt)
        if n == 0:
            lines.append(f"| {stype} | 0 | — | — | — |")
        else:
            lines.append(
                f"| {stype} | {n}{_valid(n)} | {_winrate(pt):.1f}% | "
                f"{_fmt_money(_expectancy(pt))} | {_fmt_d(_pf(pt))} |"
            )

    lines += [
        "",
        "> **Pattern edge check**: which SMC patterns (if any) carry positive expectancy "
        "net of costs?",
    ]

    (_REPORTS / "part4_decomposition.md").write_text("\n".join(lines))
    print("  -> reports/research/part4_decomposition.md written")
    return comm_rows, all_trades


# ── Part 5 ────────────────────────────────────────────────────────────────────


def _write_verdict(
    p1: dict[str, BacktestResult],
    p2_valid: list[SweepResult],
    p3: list[dict],
    comm_rows: list[dict],
    all_trades: list[SimulatedTrade],
) -> None:
    print("\n=== PART 5: VERDICT ===")

    # Derive key signals
    net_positive_regimes = [
        lbl for lbl, r in p1.items() if r.metrics.profit_factor and r.metrics.profit_factor > 1
    ]
    valid_p1 = [lbl for lbl, r in p1.items() if r.metrics.total_trades >= _MIN_TRADES]
    net_positive_sweep = [r for r in p2_valid if r.pf and r.pf > 1]
    pct_positive = 100 * len(net_positive_sweep) // max(len(p2_valid), 1)
    zero_cost_pf = next((r["pf"] for r in comm_rows if r["bps"] == 0), None)

    oos_positive = [
        r for r in p3 if r["oos_sharpe"] and r["oos_sharpe"] > Decimal("0") and r["oos_valid"]
    ]
    best_is_sharpe = max((r["params"].sharpe or Decimal("-99") for r in p3), default=Decimal("-99"))
    best_oos_sharpe = max((r["oos_sharpe"] or Decimal("-99") for r in p3), default=Decimal("-99"))
    avg_degradation = None
    degs = [r["degradation"] for r in p3 if r["degradation"] is not None]
    if degs:
        avg_degradation = sum(degs) / len(degs)

    # ── Verdict logic
    if not valid_p1:
        color = "RED"
        reason = (
            "no period produced ≥30 trades at baseline params; strategy too selective to measure"
        )
    elif not net_positive_regimes and (zero_cost_pf is None or zero_cost_pf < Decimal("1")):
        color = "RED"
        reason = (
            "net-negative in all regimes at baseline config AND no edge even at "
            "zero commission; signal quality insufficient"
        )
    elif not net_positive_regimes:
        color = "RED"
        reason = (
            "net-negative in all regimes at baseline config; "
            "commission drag is NOT the primary cause (zero-cost PF > 1.0 but only marginally)"
        )
    elif len(oos_positive) > 0 and best_oos_sharpe > Decimal("0.1"):
        color = "GREEN"
        reason = "edge present IS and partially survives OOS with positive Sharpe"
    elif pct_positive > 20:
        color = "YELLOW"
        reason = (
            f"{pct_positive}% of valid combos net-positive in-sample but "
            "OOS validation incomplete or degraded"
        )
    else:
        color = "RED"
        reason = (
            "edge absent or too fragile: <20% of valid combos net-positive, " "OOS does not confirm"
        )

    lines = [
        "# VERDICT — Strategy Edge Validation (Iter 7.2)",
        "",
        "**Date**: 2026-06-01  |  **Data**: real Binance BTCUSDT 15m  |  "
        "**Method**: null-hypothesis testing (edge does NOT exist until proven)",
        "",
        "---",
        "",
        f"## {color}",
        "",
        f"> {reason}",
        "",
        "---",
        "",
        "## 1. Does a statistically significant edge exist?",
        "",
        f"- Periods with ≥30 trades (statistical gate): **{len(valid_p1)}/5**",
        f"- Net-positive regimes (PF > 1.0): **{len(net_positive_regimes)}/5**",
    ]
    for lbl in net_positive_regimes:
        m = p1[lbl].metrics
        lines.append(
            f"  - {_REGIMES[lbl]}: PF={_fmt_d(m.profit_factor)}, "
            f"trades={m.total_trades}, PnL={_fmt_money(m.total_pnl)}"
        )
    if not net_positive_regimes:
        lines.append("  - None.")

    lines += [
        f"- Valid sweep combos net-positive: **{len(net_positive_sweep)}/{len(p2_valid)}** "
        f"({pct_positive}%)",
        f"- Zero-commission PF: **{_fmt_d(zero_cost_pf)}**",
        "",
        "### Commission drag assessment",
    ]
    if zero_cost_pf and zero_cost_pf > Decimal("1.05"):
        lines.append(
            "Zero-cost PF > 1.05 → edge exists in gross terms. "
            "Current commissions (4 bps) erode it. "
            "**Commission is the primary drag** — reducing trade frequency or "
            "using maker orders could recover the edge."
        )
    elif zero_cost_pf and zero_cost_pf > Decimal("1"):
        lines.append(
            "Zero-cost PF marginally > 1.0 → very thin gross edge. "
            "Any real-world friction (commission, slippage, spread) eliminates it. "
            "**Signal quality is the bottleneck**, not commission level."
        )
    else:
        lines.append(
            "Zero-cost PF ≤ 1.0 → no gross edge at all. "
            "**Commission is NOT the problem.** The SMC signals are directionally wrong "
            "more often than the RR ratio compensates for."
        )

    lines += [
        "",
        "## 2. Does edge survive OOS?",
        "",
        "- Top-3 in-sample combos tested OOS",
        f"- Best IS Sharpe: **{_fmt_d(best_is_sharpe)}**",
        f"- Best OOS Sharpe: **{_fmt_d(best_oos_sharpe)}**",
        f"- Avg Sharpe degradation IS→OOS: **{_fmt_d(avg_degradation)}**",
        f"- OOS-positive results (Sharpe > 0): **{len(oos_positive)}/3**",
    ]
    if not oos_positive:
        lines.append(
            "- **OOS does not confirm the edge.** All top-3 combos are "
            "net-negative or statistically invalid out-of-sample."
        )
    else:
        lines.append("- Some OOS persistence observed — but degradation magnitude matters.")

    # Score monotonicity check
    buckets_4a = [
        ("0.30-0.45", Decimal("0.30"), Decimal("0.45")),
        ("0.45-0.60", Decimal("0.45"), Decimal("0.60")),
        ("0.60-0.75", Decimal("0.60"), Decimal("0.75")),
        ("0.75-1.00", Decimal("0.75"), Decimal("1.01")),
    ]
    bucket_expectancies = []
    for name, lo, hi in buckets_4a:
        bt = [t for t in all_trades if lo <= t.signal_score < hi]
        bucket_expectancies.append((name, _expectancy(bt) if bt else Decimal("0"), len(bt)))

    monotone = all(
        bucket_expectancies[i][1] <= bucket_expectancies[i + 1][1]
        for i in range(len(bucket_expectancies) - 1)
        if bucket_expectancies[i][2] >= 5 and bucket_expectancies[i + 1][2] >= 5
    )

    lines += [
        "",
        "## 3. Main findings",
        "",
        "### Score monotonicity (predictive value of signal score)",
    ]
    for name, exp, n in bucket_expectancies:
        lines.append(f"- **{name}**: {n} trades, expectancy {_fmt_money(exp)}")
    if monotone:
        lines.append(
            "\n✅ Score is **monotonically predictive** — higher score → higher expectancy. "
            "This is the strongest evidence of edge in the data."
        )
    else:
        lines.append(
            "\n❌ Score is **NOT monotonically predictive**. Higher score does not "
            "reliably produce better outcomes. The scoring model needs work."
        )

    # Pattern findings
    lines += ["", "### SMC pattern breakdown"]
    for stype in ["OB_BULL", "OB_BEAR", "FVG_BULL", "FVG_BEAR", "IFVG_BULL", "IFVG_BEAR"]:
        pt = [t for t in all_trades if t.structure_type == stype]
        if pt:
            pf_val = _pf(pt)
            exp_val = _expectancy(pt)
            star = "✅" if (pf_val and pf_val > Decimal("1") and len(pt) >= _MIN_TRADES) else "❌"
            lines.append(
                f"- {star} **{stype}**: {len(pt)} trades, "
                f"PF={_fmt_d(pf_val)}, expectancy={_fmt_money(exp_val)}"
            )

    lines += [
        "",
        "## 4. Recommendation",
        "",
        f"### {color}",
        "",
    ]

    if color == "GREEN":
        lines += [
            "Edge is real and partially robust. Proceed to Iter 8 (Execution Engine) "
            "with these conditions:",
            "- Use parameters from Part 3 OOS winner",
            "- Paper-trade for 60+ live days before real capital",
            "- Monitor daily DD vs. 5% threshold in live deployment",
        ]
    elif color == "YELLOW":
        lines += [
            "Fragile or regime-dependent edge. **Do not proceed to Iter 8 yet.** "
            "Recommended improvements:",
            "",
            "**A. Commission / frequency mismatch**",
            "- Reduce signal frequency (higher threshold, higher min_rr)",
            "- Switch to maker-only execution to halve commission cost",
            "",
            "**B. Improve signal quality**",
            "- Add HTF alignment filter (`require_htf_alignment=true`)",
            "- Add volume confirmation as confluence factor",
            "- Investigate which SMC patterns carry real edge (see Part 4c)",
            "- Consider separate thresholds for Bull vs. Bear regimes",
            "",
            "**C. Alternative strategy paths**",
            "- Explore longer timeframe (4h/1h) where signal frequency is lower",
            "  but each trade has more structural backing",
            "- Investigate asymmetric directional bias (Bull patterns in bull regime only)",
        ]
    else:  # RED
        lines += [
            "**No tradeable edge found** in SMC signals as currently implemented.",
            "Proceeding to Iter 8 Engineering would be building on an unvalidated foundation.",
            "",
            "**Fundamental rethink options:**",
            "",
            "**A. Signal model overhaul**",
            "- Current score model (rule-based, no ML weight) is not predictive",
            "- Activate ML layer (`weight_ml > 0`) — requires training data pipeline",
            "- Retrain on regime-specific data (bull / bear / sideways models)",
            "",
            "**B. Pattern selectivity**",
            "- Only trade patterns with confirmed edge in Part 4c",
            "- Discard patterns with PF < 0.9",
            "",
            "**C. Structural changes**",
            "- HTF alignment is currently disabled — enable and retest",
            "- Consider mean-reversion approach instead of trend-following OBs",
            "- Volume-profile filters to reduce false entries",
            "",
            "**D. Accept the finding**",
            "- SMC as a standalone signal source may not have edge in crypto 15m data",
            "- Consider hybrid: SMC structure + ML classifier for final entry decision",
            "- Required: labelled dataset + feature engineering pipeline (significant work)",
        ]

    lines += [
        "",
        "---",
        "",
        "_Generated by tools/run_research.py — Iter 7.2 Strategy Edge Validation_",
        "_Null hypothesis testing: edge does NOT exist until proven by data._",
    ]

    (_REPORTS / "VERDICT.md").write_text("\n".join(lines))
    print(f"  -> reports/research/VERDICT.md written  [{color}]")


# ── Main ──────────────────────────────────────────────────────────────────────


def _silence_logs() -> None:
    """Redirect all structlog + stdlib output to /dev/null for bulk runs."""
    import os

    null = open(os.devnull, "w")  # noqa: SIM115
    structlog.configure(
        processors=[structlog.dev.ConsoleRenderer()],
        wrapper_class=structlog.make_filtering_bound_logger(logging.CRITICAL),
        logger_factory=structlog.PrintLoggerFactory(file=null),
    )
    logging.basicConfig(level=logging.CRITICAL)


async def main() -> int:
    _silence_logs()
    _REPORTS.mkdir(parents=True, exist_ok=True)

    print("Loading base configs ...")
    base_cfg = _load_base_cfg()
    risk_cfg_raw = _load_risk_cfg()

    # Preload all datasets
    print("Preloading all datasets ...")
    for label in _DATASETS:
        await _load(label)
        print(f"  {label}: {len(_CANDLE_CACHE[label]):,} candles")

    # Part 1
    p1_results = await part1_multiregime(base_cfg, risk_cfg_raw)
    _write_part1(p1_results)

    # Part 2
    p2_results = await part2_sweep(base_cfg, risk_cfg_raw)
    top3 = _write_part2(p2_results)

    # Part 3
    p3_records = await part3_oos(top3, base_cfg, risk_cfg_raw)
    _write_part3(p3_records)

    # Part 4
    p2_valid = [r for r in p2_results if r.valid]
    comm_rows, all_trades = await part4_decomposition(base_cfg, risk_cfg_raw, top3)

    # Part 5
    _write_verdict(p1_results, p2_valid, p3_records, comm_rows, all_trades)

    print("\n=== All parts complete ===")
    print(f"Reports written to: {_REPORTS}/")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
