"""Naive bar-level backtest orchestrator.

Algorithm (one iteration per closed candle)
-------------------------------------------
1. Check exits for any open positions against ``candle``.  Close trades that
   hit SL/TP/TIME_EXIT, update equity curve.
2. Process pending entries — signals queued on the previous bar fill at the
   current bar's open (or close, per config).
3. Feed ``candle`` to ``SMCEngine`` → produces ``SMCEvent``s.
4. Apply each event to ``StructureMemory`` (memory must always see ALL events,
   not just triggers — needed for trend context, FVG fills, etc.).
5. For each triggering event, run ``SignalEngine.process_event``.  If it emits
   a ``TradingSignal``, enqueue for entry on the *next* bar.
6. After the loop, close any still-open positions at the final close
   (``END_OF_BACKTEST``).
7. Compute metrics.

Concurrency model: backtest is strictly sequential.  Single open position per
(symbol, timeframe) — a new signal arriving while a position is open is
recorded as ``NoTradeReason.POSITION_OPEN`` and skipped.
"""

from __future__ import annotations

import statistics
import time
import traceback
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal

import structlog

from smc_platform.services.risk_service import (
    ClosedTradeRecord,
    RiskDecision,
    RiskManager,
)
from smc_platform.services.signal_service.memory import (
    InMemoryRepository,
    StructureMemory,
    StructureMemoryConfig,
)
from smc_platform.services.signal_service.signal_engine import (
    NoTradeRecord,
    SignalEngine,
    SignalEngineConfig,
    StubNewsProvider,
    TradingSignal,
)
from smc_platform.services.signal_service.signal_engine.filters import NewsProvider
from smc_platform.services.signal_service.smc import SMCConfig, SMCEngine
from smc_platform.shared.domain.candle import Candle

from .config import BacktestConfig
from .dto import (
    BacktestErrorRecord,
    BacktestMetrics,
    BacktestResult,
    BacktestRun,
    ConfidenceMetrics,
    EquityPoint,
    ScoreBucketMetrics,
    SimulatedTrade,
    iter_score_buckets,
    score_bucket_for,
)
from .exceptions import InsufficientDataError, LookaheadBiasError
from .fill_model import NaiveFillModel

log = structlog.get_logger(__name__)


# Constant included in NoTradeRecord when a position-open conflict skips emit.
# We re-use the NoTradeRecord shape but use a synthetic reason string in details
# because adding to ``NoTradeReason`` would couple backtest into signal_engine.
_POSITION_OPEN_DETAIL = "POSITION_OPEN"
# Synthetic detail string used when ``RiskManager.evaluate`` REJECTS the
# signal — the broker-side machine-readable reason is included as well.
_RISK_REJECTED_DETAIL = "RISK_MANAGER_REJECTED"


class NaiveBacktestEngine:
    """Bar-level backtest orchestrator with idealised fills.

    Args:
        config: Backtest configuration.
        smc_config: SMC engine configuration.
        signal_config: Signal engine configuration.
        memory_config: Structure memory configuration.
        clock: UTC clock override (tests).
        news_provider: Optional news provider; defaults to a stub.
        risk_manager: Optional :class:`RiskManager`.  When supplied,
            every emitted signal is routed through ``risk_manager.evaluate``;
            APPROVED decisions drive sizing (``decision.quantity`` overrides
            ``config.fixed_position_size``); REJECTED decisions are recorded
            as no-trades with ``RISK_MANAGER_REJECTED`` detail.  When
            ``None`` (default), legacy fixed-size behaviour is preserved
            verbatim for backwards-compatibility with the 65 existing
            backtest tests.
    """

    def __init__(
        self,
        config: BacktestConfig,
        smc_config: SMCConfig,
        signal_config: SignalEngineConfig,
        memory_config: StructureMemoryConfig,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        news_provider: NewsProvider | None = None,
        risk_manager: RiskManager | None = None,
    ) -> None:
        self._config = config
        self._smc_config = smc_config
        self._signal_config = signal_config
        self._memory_config = memory_config
        self._clock = clock
        self._news = news_provider or StubNewsProvider()
        self._fill_model = NaiveFillModel(config)
        self._risk_manager = risk_manager

    async def run(
        self,
        symbol: str,
        timeframe: str,
        candles: list[Candle],
    ) -> BacktestResult:
        """Execute a backtest over the supplied candles.

        Args:
            symbol: Trading pair the candles belong to.
            timeframe: Candle timeframe (must match each candle).
            candles: Ordered list of candles (oldest first).

        Raises:
            InsufficientDataError: If fewer than ``smc_config.atr_period + 2``
                candles supplied.
            LookaheadBiasError: If timestamps are not strictly increasing.
        """
        if len(candles) < self._smc_config.atr_period + 2:
            raise InsufficientDataError(
                f"Need at least {self._smc_config.atr_period + 2} candles for "
                f"ATR{self._smc_config.atr_period}, got {len(candles)}"
            )

        # Look-ahead protection — strict monotonic timestamps
        from itertools import pairwise

        for prev, curr in pairwise(candles):
            if curr.timestamp <= prev.timestamp:
                raise LookaheadBiasError(
                    f"Non-monotonic timestamps detected: " f"{prev.timestamp} >= {curr.timestamp}"
                )

        start_wall = time.perf_counter()
        started_at = self._clock()
        run = BacktestRun(
            run_id=uuid.uuid4().hex,
            symbol=symbol,
            timeframe=timeframe,
            start=candles[0].timestamp,
            end=candles[-1].timestamp,
            config=self._config,
            smc_config=self._smc_config,
            signal_config=self._signal_config,
            started_at=started_at,
        )

        # Wire engine stack
        smc_engine = SMCEngine(symbol, timeframe, self._smc_config)
        memory_repo = InMemoryRepository()
        memory = StructureMemory(symbol, self._memory_config, memory_repo)
        await memory.initialize()
        # Simulated clock: SignalEngine must see *candle* time, not wall-clock
        # time.  With the default wall clock every time-based feature is
        # computed against ``datetime.now()`` while structures carry historical
        # candle timestamps — structure_age_bars becomes ~years-in-bars, so
        # freshness clips to 0 and sweep-confluence/dedup windows never match.
        sim_now = candles[0].timestamp
        signal_engine = SignalEngine(
            symbol,
            self._signal_config,
            memory,
            news_provider=self._news,
            clock=lambda: sim_now,
        )

        closed_trades: list[SimulatedTrade] = []
        no_trades: list[NoTradeRecord] = []
        errors: list[BacktestErrorRecord] = []
        equity_curve: list[EquityPoint] = []
        open_trade: SimulatedTrade | None = None
        pending_signal: TradingSignal | None = None
        # When ``risk_manager`` is wired, ``pending_position_size`` carries
        # the sizer-derived quantity for the queued signal; the reservation
        # id is needed to call confirm/cancel after fill / exit.
        pending_position_size: Decimal | None = None
        pending_reservation_id: str | None = None
        # Track the reservation id that belongs to the currently open trade
        # so we can call ``record_position_closed`` on exit.
        open_reservation_id: str | None = None
        bars_held = 0
        equity = self._config.initial_capital
        signals_seen = 0

        # Bring up RiskManager once for the whole run (snapshot reconciliation
        # + background tasks) — caller is responsible for shutdown afterwards.
        if self._risk_manager is not None and not self._risk_manager._started:
            await self._risk_manager.start()

        for candle in candles:
            sim_now = candle.timestamp  # advance the simulated clock
            try:
                # 1. Check exit on any open position
                if open_trade is not None:
                    bars_held += 1
                    exit_result = self._fill_model.check_exit(open_trade, candle, bars_held)
                    if exit_result is not None:
                        commission = self._fill_model.commission_for(
                            exit_result.exit_price, open_trade.position_size
                        )
                        open_trade = open_trade.model_copy(
                            update={
                                "exit_price": exit_result.exit_price,
                                "exit_time": exit_result.triggered_at_bar,
                                "exit_reason": exit_result.exit_reason,
                                "exit_commission": commission,
                                "bars_held": bars_held,
                            }
                        )
                        # Update equity
                        net = open_trade.net_pnl
                        if net is not None:
                            equity = equity + net
                        # Notify RiskManager so it tracks streaks / drawdown.
                        if (
                            self._risk_manager is not None
                            and open_reservation_id is not None
                            and net is not None
                        ):
                            await self._risk_manager.record_position_closed(
                                ClosedTradeRecord(
                                    position_id=open_reservation_id,
                                    symbol=open_trade.symbol,
                                    closed_at=exit_result.triggered_at_bar,
                                    realized_pnl=net,
                                )
                            )
                        closed_trades.append(open_trade)
                        open_trade = None
                        open_reservation_id = None
                        bars_held = 0

                # 2. Process pending entry (signal queued on previous bar)
                if open_trade is None and pending_signal is not None:
                    entry = self._fill_model.simulate_entry(pending_signal, candle)
                    position_size = (
                        pending_position_size
                        if pending_position_size is not None
                        else self._config.fixed_position_size
                    )
                    if entry.executed and entry.entry_price is not None:
                        commission = self._fill_model.commission_for(
                            entry.entry_price, position_size
                        )
                        open_trade = SimulatedTrade(
                            trade_id=uuid.uuid4().hex,
                            signal_id=pending_signal.signal_id,
                            symbol=pending_signal.symbol,
                            direction=pending_signal.direction,
                            entry_price=entry.entry_price,
                            entry_time=candle.timestamp,
                            entry_commission=commission,
                            initial_sl=pending_signal.stop_loss,
                            initial_tp=pending_signal.take_profit,
                            position_size=position_size,
                            signal_score=pending_signal.final_score,
                            signal_features=pending_signal.features,
                            structure_id=pending_signal.structure_ids[0]
                            if pending_signal.structure_ids
                            else "",
                            structure_type=pending_signal.setup.structure_type,
                        )
                        bars_held = 0
                        # Confirm the reservation with the actual fill.
                        if self._risk_manager is not None and pending_reservation_id is not None:
                            await self._risk_manager.confirm_executed(
                                pending_reservation_id,
                                position_id=pending_reservation_id,
                                actual_quantity=position_size,
                                actual_entry_price=entry.entry_price,
                                opened_at=candle.timestamp,
                            )
                            open_reservation_id = pending_reservation_id
                    else:
                        # Fill failed — release the reservation.
                        if self._risk_manager is not None and pending_reservation_id is not None:
                            await self._risk_manager.cancel_reservation(
                                pending_reservation_id, "fill_failed"
                            )
                    pending_signal = None
                    pending_position_size = None
                    pending_reservation_id = None

                # 3. Feed candle to SMC engine
                events = smc_engine.process_candle(candle)

                # 4. Apply each event to memory
                for ev in events:
                    await memory.apply(ev)

                # 5. Triggering events → signal engine
                #    (signal_engine itself filters by triggering_events whitelist;
                #     non-triggers return IRRELEVANT_EVENT NoTradeRecord)
                current_price = candle.close
                # ATR is internal to smc_engine; pull current value
                current_atr = smc_engine.state.atr_value or Decimal("0")
                for ev in events:
                    if current_atr <= Decimal("0"):
                        continue  # ATR not yet bootstrapped — skip
                    result = await signal_engine.process_event(
                        ev,
                        current_price=current_price,
                        current_atr=current_atr,
                    )
                    if isinstance(result, TradingSignal):
                        signals_seen += 1
                        if open_trade is not None:
                            # Concurrent constraint — record as no-trade
                            no_trades.append(self._make_position_open_record(result, candle))
                        elif pending_signal is not None:
                            # Another signal already queued for next bar
                            no_trades.append(self._make_position_open_record(result, candle))
                        elif self._risk_manager is not None:
                            decision = await self._risk_manager.evaluate(result)
                            if decision.outcome == "APPROVED" and decision.quantity is not None:
                                pending_signal = result
                                pending_position_size = decision.quantity
                                pending_reservation_id = decision.reservation_id
                            else:
                                no_trades.append(
                                    self._make_risk_rejection_record(result, candle, decision)
                                )
                        else:
                            pending_signal = result
                            pending_position_size = self._config.fixed_position_size
                    elif isinstance(result, NoTradeRecord):
                        no_trades.append(result)

                # 6. Equity curve sample (after exits applied)
                if self._config.compute_drawdown_curve:
                    open_pnl = self._open_pnl(open_trade, candle)
                    equity_curve.append(
                        EquityPoint(
                            timestamp=candle.timestamp,
                            equity=equity + open_pnl,
                            open_pnl=open_pnl,
                        )
                    )

            except Exception as exc:
                errors.append(
                    BacktestErrorRecord(
                        bar_timestamp=candle.timestamp,
                        error_type=type(exc).__name__,
                        message=str(exc),
                        traceback=traceback.format_exc(),
                    )
                )
                if self._config.stop_on_critical_error:
                    raise

        # 7. Force-close any still-open position at final candle close
        if open_trade is not None:
            last = candles[-1]
            commission = self._fill_model.commission_for(last.close, open_trade.position_size)
            open_trade = open_trade.model_copy(
                update={
                    "exit_price": last.close,
                    "exit_time": last.timestamp,
                    "exit_reason": "END_OF_BACKTEST",
                    "exit_commission": commission,
                    "bars_held": bars_held,
                }
            )
            net = open_trade.net_pnl
            if net is not None:
                equity = equity + net
            closed_trades.append(open_trade)

        # 8. Compute metrics
        metrics = self._compute_metrics(closed_trades, no_trades, equity_curve, signals_seen)

        elapsed = Decimal(str(time.perf_counter() - start_wall))
        return BacktestResult(
            run=run,
            trades=closed_trades,
            no_trades=no_trades,
            metrics=metrics,
            finished_at=self._clock(),
            processing_time_seconds=elapsed,
            bars_processed=len(candles),
            errors=errors,
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _open_pnl(trade: SimulatedTrade | None, candle: Candle) -> Decimal:
        if trade is None or trade.is_closed:
            return Decimal("0")
        mark = candle.close
        if trade.direction == "LONG":
            return (mark - trade.entry_price) * trade.position_size
        return (trade.entry_price - mark) * trade.position_size

    @staticmethod
    def _make_risk_rejection_record(
        signal: TradingSignal, candle: Candle, decision: RiskDecision
    ) -> NoTradeRecord:
        """Wrap a REJECTED RiskDecision into a NoTradeRecord.

        Uses ``IRRELEVANT_EVENT`` as the carrier reason (same trick as
        ``_make_position_open_record``) and stores the real risk reason
        in ``details``.
        """
        from smc_platform.services.signal_service.signal_engine import NoTradeReason

        return NoTradeRecord(
            reason=NoTradeReason.IRRELEVANT_EVENT,
            event_id=signal.signal_id,
            structure_id=signal.structure_ids[0] if signal.structure_ids else None,
            symbol=signal.symbol,
            timeframe=signal.timeframe,
            details={
                "backtest_reason": _RISK_REJECTED_DETAIL,
                "risk_rejection_reason": (
                    decision.reason.value if decision.reason is not None else "UNKNOWN"
                ),
                "signal_id": signal.signal_id,
                "decision_id": decision.decision_id,
            },
            timestamp=candle.timestamp,
            processing_time_ms=Decimal("0"),
        )

    @staticmethod
    def _make_position_open_record(signal: TradingSignal, candle: Candle) -> NoTradeRecord:
        """Synthesize a NoTradeRecord for the concurrent-constraint case.

        Uses ``IRRELEVANT_EVENT`` as the closest existing reason since we
        deliberately don't add a backtest-only reason to the signal_engine enum
        (would couple modules).  The ``details`` carry the real cause.
        """
        from smc_platform.services.signal_service.signal_engine import NoTradeReason

        return NoTradeRecord(
            reason=NoTradeReason.IRRELEVANT_EVENT,
            event_id=signal.signal_id,
            structure_id=signal.structure_ids[0] if signal.structure_ids else None,
            symbol=signal.symbol,
            timeframe=signal.timeframe,
            details={
                "backtest_reason": _POSITION_OPEN_DETAIL,
                "signal_id": signal.signal_id,
            },
            timestamp=candle.timestamp,
            processing_time_ms=Decimal("0"),
        )

    # ── Metrics computation ──────────────────────────────────────────────────

    def _compute_metrics(
        self,
        trades: list[SimulatedTrade],
        no_trades: list[NoTradeRecord],
        equity_curve: list[EquityPoint],
        signals_seen: int,
    ) -> BacktestMetrics:
        # No-trade reason breakdown — synthesise from the NoTradeRecord list
        no_trade_breakdown: dict[str, int] = {}
        for nt in no_trades:
            backtest_reason = nt.details.get("backtest_reason")
            key = backtest_reason if backtest_reason else nt.reason.value
            no_trade_breakdown[key] = no_trade_breakdown.get(key, 0) + 1

        # Trade outcomes
        wins = [t for t in trades if (t.net_pnl or Decimal("0")) > Decimal("0")]
        losses = [t for t in trades if (t.net_pnl or Decimal("0")) < Decimal("0")]
        breakeven = [t for t in trades if (t.net_pnl or Decimal("0")) == Decimal("0")]

        n = len(trades)
        win_rate = Decimal(len(wins)) / Decimal(n) if n > 0 else Decimal("0")

        gross_profit = sum((t.gross_pnl or Decimal("0") for t in wins), Decimal("0"))
        gross_loss = sum((t.gross_pnl or Decimal("0") for t in losses), Decimal("0"))
        gross_pnl_total = sum((t.gross_pnl or Decimal("0") for t in trades), Decimal("0"))
        commissions = sum(
            ((t.entry_commission + (t.exit_commission or Decimal("0"))) for t in trades),
            Decimal("0"),
        )
        net_pnl_total = sum((t.net_pnl or Decimal("0") for t in trades), Decimal("0"))

        profit_factor: Decimal | None
        if gross_loss < Decimal("0"):
            profit_factor = gross_profit / abs(gross_loss)
        elif gross_profit > Decimal("0"):
            profit_factor = None  # infinite — represent as None
        else:
            profit_factor = Decimal("0")

        expectancy = net_pnl_total / Decimal(n) if n > 0 else Decimal("0")

        winner_pnls = [t.net_pnl or Decimal("0") for t in wins]
        loser_pnls = [t.net_pnl or Decimal("0") for t in losses]
        avg_winner = (
            sum(winner_pnls, Decimal("0")) / Decimal(len(winner_pnls))
            if winner_pnls
            else Decimal("0")
        )
        avg_loser = (
            sum(loser_pnls, Decimal("0")) / Decimal(len(loser_pnls)) if loser_pnls else Decimal("0")
        )
        largest_winner = max(winner_pnls, default=Decimal("0"))
        largest_loser = min(loser_pnls, default=Decimal("0"))

        # Drawdown
        max_dd_pct = Decimal("0")
        max_dd_abs = Decimal("0")
        max_dd_dur = 0
        if equity_curve:
            peak = equity_curve[0].equity
            dd_start_idx: int | None = None
            current_dd_dur = 0
            longest_dd_dur = 0
            for i, p in enumerate(equity_curve):
                if p.equity > peak:
                    peak = p.equity
                    if dd_start_idx is not None:
                        longest_dd_dur = max(longest_dd_dur, current_dd_dur)
                    dd_start_idx = None
                    current_dd_dur = 0
                else:
                    if dd_start_idx is None:
                        dd_start_idx = i
                    current_dd_dur = i - dd_start_idx + 1
                    abs_dd = peak - p.equity
                    if abs_dd > max_dd_abs:
                        max_dd_abs = abs_dd
                    if peak > Decimal("0"):
                        pct_dd = abs_dd / peak
                        if pct_dd > max_dd_pct:
                            max_dd_pct = pct_dd
            longest_dd_dur = max(longest_dd_dur, current_dd_dur)
            max_dd_dur = longest_dd_dur

        # Streaks
        max_cons_wins = 0
        max_cons_losses = 0
        cur_wins = 0
        cur_losses = 0
        for t in trades:
            pnl = t.net_pnl or Decimal("0")
            if pnl > Decimal("0"):
                cur_wins += 1
                cur_losses = 0
                max_cons_wins = max(max_cons_wins, cur_wins)
            elif pnl < Decimal("0"):
                cur_losses += 1
                cur_wins = 0
                max_cons_losses = max(max_cons_losses, cur_losses)
            else:
                cur_wins = 0
                cur_losses = 0

        # Sharpe / Sortino — simple per-trade returns (not annualised)
        sharpe: Decimal | None = None
        sortino: Decimal | None = None
        if n >= 2:
            returns = [float(t.net_pnl or Decimal("0")) for t in trades]
            mean_r = statistics.mean(returns)
            std_r = statistics.stdev(returns)
            if std_r > 0:
                sharpe = Decimal(str(mean_r / std_r))
            downside = [r for r in returns if r < 0]
            if len(downside) >= 2:
                down_std = statistics.stdev(downside)
                if down_std > 0:
                    sortino = Decimal(str(mean_r / down_std))

        # Per-score-bucket
        bucket_metrics: dict[str, ScoreBucketMetrics] = {}
        if self._config.compute_per_signal_metrics:
            for bucket in iter_score_buckets():
                in_bucket = [t for t in trades if score_bucket_for(t.signal_score) == bucket]
                if not in_bucket:
                    continue
                bw = [t for t in in_bucket if (t.net_pnl or Decimal("0")) > Decimal("0")]
                bl = [t for t in in_bucket if (t.net_pnl or Decimal("0")) < Decimal("0")]
                b_n = len(in_bucket)
                b_win_rate = Decimal(len(bw)) / Decimal(b_n)
                b_expectancy = sum(
                    (t.net_pnl or Decimal("0") for t in in_bucket), Decimal("0")
                ) / Decimal(b_n)
                b_gp = sum((t.gross_pnl or Decimal("0") for t in bw), Decimal("0"))
                b_gl = sum((t.gross_pnl or Decimal("0") for t in bl), Decimal("0"))
                if b_gl < Decimal("0"):
                    b_pf: Decimal | None = b_gp / abs(b_gl)
                elif b_gp > Decimal("0"):
                    b_pf = None
                else:
                    b_pf = Decimal("0")
                bucket_metrics[bucket] = ScoreBucketMetrics(
                    trades=b_n,
                    win_rate=b_win_rate,
                    expectancy=b_expectancy,
                    profit_factor=b_pf,
                )

        # Per-confidence — placeholder since TradingSignal doesn't yet carry Confidence
        confidence_metrics: dict[str, ConfidenceMetrics] = {}

        return BacktestMetrics(
            total_signals=signals_seen,
            total_trades=n,
            no_trade_breakdown=no_trade_breakdown,
            wins=len(wins),
            losses=len(losses),
            breakeven=len(breakeven),
            win_rate=win_rate,
            total_pnl=net_pnl_total,
            gross_pnl=gross_pnl_total,
            total_commissions=commissions,
            profit_factor=profit_factor,
            expectancy=expectancy,
            average_winner=avg_winner,
            average_loser=avg_loser,
            largest_winner=largest_winner,
            largest_loser=largest_loser,
            max_drawdown_pct=max_dd_pct,
            max_drawdown_abs=max_dd_abs,
            max_drawdown_duration_bars=max_dd_dur,
            max_consecutive_losses=max_cons_losses,
            max_consecutive_wins=max_cons_wins,
            sharpe_ratio_simple=sharpe,
            sortino_ratio_simple=sortino,
            performance_by_score_bucket=bucket_metrics,
            performance_by_confidence=confidence_metrics,
            equity_curve=equity_curve if self._config.compute_drawdown_curve else None,
        )
