# mypy: ignore-errors
"""Iteration 6.5a Phase 1 — Signal Engine regression diagnosis.

NOT production code.  Profiling-only tool that runs four scenarios against the
current ``SignalEngine`` and dumps cProfile, tracemalloc, and timing data to
``reports/profiles/``.  Does NOT modify production code.

Scenarios:
    1. ``emit``       — 100% unique events that emit signals (slowest path)
    2. ``preflight``  — 100% duplicates that hit the in-engine ring (fastest)
    3. ``miss``       — events for structures that don't exist (STRUCTURE_NOT_FOUND)
    4. ``contention`` — N parallel tasks for the same event (lock contention)

Output files (per scenario where applicable):
    reports/profiles/{scenario}_cprofile.prof   — binary cProfile dump
    reports/profiles/{scenario}_cprofile.txt    — top-N cumulative + tottime view
    reports/profiles/{scenario}_tracemalloc.txt — top allocations + diff
    reports/profiles/contention_summary.txt     — N=1/10/100/1000 timings
    reports/profiles/microbreakdown.txt         — sub-stage timings (features split)

Usage:
    .venv/bin/python -m tools.profile_signal_engine [--scenario all|emit|preflight|miss|contention]
"""

from __future__ import annotations

import argparse
import asyncio
import cProfile
import io
import pstats
import statistics
import sys
import time
import tracemalloc
from collections.abc import Awaitable, Callable
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

# Project imports — never modify any of these from this tool
from smc_platform.services.signal_service.memory import (
    InMemoryRepository,
    StructureMemory,
    StructureMemoryConfig,
)
from smc_platform.services.signal_service.memory.dto import StructureView
from smc_platform.services.signal_service.signal_engine import (
    NoTradeRecord,
    SignalEngine,
    SignalEngineConfig,
    StubNewsProvider,
    TradingSignal,
)
from smc_platform.services.signal_service.smc.events import BullishOBEvent
from smc_platform.shared.domain.enums import Trend

REPORTS_DIR = Path("reports/profiles")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

_NOW = datetime(2026, 6, 1, 10, 0, 0, tzinfo=UTC)
_SYMBOL = "BTCUSDT"
_TIMEFRAME = "1h"


# ── Engine factory ───────────────────────────────────────────────────────────


async def _make_engine() -> tuple[SignalEngine, StructureMemory]:
    """Build a wired engine with realistic config and a stub clock."""
    cfg = SignalEngineConfig(
        signal_threshold=Decimal("0.3"),
        session_utc_ranges=[(0, 24)],
    )
    mem_cfg = StructureMemoryConfig(snapshot_every_n_events=10_000)
    repo = InMemoryRepository()
    memory = StructureMemory(_SYMBOL, mem_cfg, repo, clock=lambda: _NOW)
    await memory.initialize()
    memory._cache._trend_context["4h"] = Trend.BULLISH  # pre-seed HTF
    engine = SignalEngine(
        _SYMBOL, cfg, memory, news_provider=StubNewsProvider(), clock=lambda: _NOW
    )
    return engine, memory


# ── Scenario data builders ──────────────────────────────────────────────────


def _seed_structure(memory: StructureMemory, ob_id: str) -> None:
    memory._cache._structures[ob_id] = StructureView(
        structure_id=ob_id,
        structure_type="OB_BULL",
        symbol=_SYMBOL,
        timeframe=_TIMEFRAME,
        price_high=Decimal("110"),
        price_low=Decimal("100"),
        created_at=_NOW - timedelta(hours=5),
        last_updated_at=_NOW,
        metadata={"impulse_atr_ratio": "2.4", "originated_bos_id": "b"},
    )


def _ob_event(i: int, ob_id: str | None = None) -> BullishOBEvent:
    sid = ob_id or f"OB:{i}"
    return BullishOBEvent(
        event_id=f"EV:{i}",
        event_type="OB_BULL",
        symbol=_SYMBOL,
        timeframe=_TIMEFRAME,
        formed_at=_NOW - timedelta(seconds=i),
        confirmed_at=_NOW,
        ob_id=sid,
        high=Decimal("110"),
        low=Decimal("100"),
        impulse_atr_ratio=Decimal("2"),
        originated_bos_id="b",
    )


# ── Scenario runners ────────────────────────────────────────────────────────


async def scenario_emit(n: int = 500) -> list[float]:
    """100% unique events → all emit (slowest path)."""
    engine, memory = await _make_engine()
    timings: list[float] = []
    for i in range(n):
        _seed_structure(memory, f"OB:{i}")
        t0 = time.perf_counter()
        result = await engine.process_event(
            _ob_event(i), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        timings.append((time.perf_counter() - t0) * 1000)
        assert isinstance(result, TradingSignal), f"expected emit, got {type(result).__name__}"
    return timings


async def scenario_preflight(n: int = 500) -> list[float]:
    """Same structure repeatedly → first emits, rest are preflight rejects (fastest)."""
    engine, memory = await _make_engine()
    _seed_structure(memory, "OB:1")
    # Warm: first call emits
    await engine.process_event(
        _ob_event(0, "OB:1"), current_price=Decimal("105"), current_atr=Decimal("5")
    )
    # Measure preflight rejects
    timings: list[float] = []
    for i in range(1, n + 1):
        t0 = time.perf_counter()
        result = await engine.process_event(
            _ob_event(i, "OB:1"), current_price=Decimal("105"), current_atr=Decimal("5")
        )
        timings.append((time.perf_counter() - t0) * 1000)
        assert isinstance(result, NoTradeRecord)
    return timings


async def scenario_miss(n: int = 500) -> list[float]:
    """Events for structures that don't exist → STRUCTURE_NOT_FOUND fast reject."""
    engine, _ = await _make_engine()
    timings: list[float] = []
    for i in range(n):
        t0 = time.perf_counter()
        result = await engine.process_event(
            _ob_event(i, f"OB:nonexistent:{i}"),
            current_price=Decimal("105"),
            current_atr=Decimal("5"),
        )
        timings.append((time.perf_counter() - t0) * 1000)
        assert isinstance(result, NoTradeRecord)
    return timings


async def scenario_contention(concurrency: int, runs: int = 5) -> list[float]:
    """N parallel tasks for the same event → measure total wall time per batch."""
    timings_ms: list[float] = []
    for _ in range(runs):
        engine, memory = await _make_engine()
        _seed_structure(memory, "OB:1")
        ev = _ob_event(0, "OB:1")
        tasks = [
            engine.process_event(ev, current_price=Decimal("105"), current_atr=Decimal("5"))
            for _ in range(concurrency)
        ]
        t0 = time.perf_counter()
        await asyncio.gather(*tasks)
        timings_ms.append((time.perf_counter() - t0) * 1000)
    return timings_ms


# ── Micro-breakdown — sub-stage timings ─────────────────────────────────────


@contextmanager
def _timer(samples: dict[str, list[float]], name: str) -> Any:
    """Lightweight sample collector — appends elapsed µs to the named list."""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        samples.setdefault(name, []).append((time.perf_counter() - t0) * 1e6)


async def micro_breakdown(n: int = 200) -> dict[str, list[float]]:
    """Manually time sub-stages within ``features`` and ``dedup`` to identify
    which internal call dominates.  Uses monkey-patching to instrument private
    methods WITHOUT modifying production code — restores them after run.
    """
    engine, memory = await _make_engine()
    samples: dict[str, list[float]] = {}

    # Save originals
    orig_htf = engine._htf_trend
    orig_fvg = engine._fvg_present_in_zone
    orig_sweep = engine._sweep_within_lookback

    async def timed_htf(tf: str) -> Trend:
        with _timer(samples, "features.htf_trend"):
            return await orig_htf(tf)

    async def timed_fvg(setup: Any) -> bool:
        with _timer(samples, "features.fvg_in_zone"):
            return await orig_fvg(setup)

    def timed_sweep(tf: str, now: datetime) -> bool:
        with _timer(samples, "features.sweep_lookback"):
            return orig_sweep(tf, now)

    engine._htf_trend = timed_htf  # type: ignore[method-assign,assignment]
    engine._fvg_present_in_zone = timed_fvg  # type: ignore[method-assign,assignment]
    engine._sweep_within_lookback = timed_sweep  # type: ignore[method-assign,assignment]

    # Also instrument memory.dedup_signal
    orig_dedup = memory.dedup_signal

    async def timed_dedup(req: Any) -> Any:
        with _timer(samples, "dedup.full_dedup_signal"):
            return await orig_dedup(req)

    memory.dedup_signal = timed_dedup  # type: ignore[method-assign,assignment]

    try:
        for i in range(n):
            _seed_structure(memory, f"OB:{i}")
            await engine.process_event(
                _ob_event(i), current_price=Decimal("105"), current_atr=Decimal("5")
            )
    finally:
        # Restore originals
        engine._htf_trend = orig_htf  # type: ignore[method-assign]
        engine._fvg_present_in_zone = orig_fvg  # type: ignore[method-assign]
        engine._sweep_within_lookback = orig_sweep  # type: ignore[method-assign]
        memory.dedup_signal = orig_dedup  # type: ignore[method-assign]
    return samples


# ── cProfile wrapper ────────────────────────────────────────────────────────


def _profile_async(coro_factory: Callable[[], Awaitable[Any]], out_prefix: str) -> None:
    """Profile an async coroutine and dump results to reports/profiles/."""
    profiler = cProfile.Profile()
    profiler.enable()
    asyncio.run(coro_factory())
    profiler.disable()

    # Binary dump
    bin_path = REPORTS_DIR / f"{out_prefix}_cprofile.prof"
    profiler.dump_stats(str(bin_path))

    # Text dump — top 30 by cumulative
    txt_path = REPORTS_DIR / f"{out_prefix}_cprofile.txt"
    stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stream).sort_stats("cumulative")
    print("=" * 100, file=stream)
    print(f"cProfile — {out_prefix} (sorted by CUMULATIVE TIME, top 30)", file=stream)
    print("=" * 100, file=stream)
    stats.print_stats(30)
    print("\n" + "=" * 100, file=stream)
    print(f"cProfile — {out_prefix} (sorted by TOTAL TIME, top 30)", file=stream)
    print("=" * 100, file=stream)
    stats.sort_stats("tottime").print_stats(30)
    txt_path.write_text(stream.getvalue())


def _profile_memory(coro_factory: Callable[[], Awaitable[Any]], out_prefix: str) -> None:
    """Tracemalloc snapshot before/after, dump top 30 allocations."""
    tracemalloc.start()
    snap_before = tracemalloc.take_snapshot()
    asyncio.run(coro_factory())
    snap_after = tracemalloc.take_snapshot()
    tracemalloc.stop()

    out = REPORTS_DIR / f"{out_prefix}_tracemalloc.txt"
    lines: list[str] = []
    lines.append("=" * 100)
    lines.append(f"tracemalloc — {out_prefix} (top 30 allocations by size, after run)")
    lines.append("=" * 100)
    for stat in snap_after.statistics("lineno")[:30]:
        lines.append(str(stat))
    lines.append("\n" + "=" * 100)
    lines.append(f"tracemalloc — {out_prefix} (DIFF before→after, top 30)")
    lines.append("=" * 100)
    for stat in snap_after.compare_to(snap_before, "lineno")[:30]:
        lines.append(str(stat))
    out.write_text("\n".join(lines))


# ── Stats helpers ───────────────────────────────────────────────────────────


def _summarise(label: str, samples: list[float]) -> str:
    if not samples:
        return f"{label}: no samples"
    s = sorted(samples)
    n = len(s)
    return (
        f"{label}: n={n} "
        f"mean={statistics.mean(s):.4f}ms "
        f"median={statistics.median(s):.4f}ms "
        f"p95={s[int(n * 0.95)]:.4f}ms "
        f"p99={s[int(n * 0.99)] if n >= 100 else s[-1]:.4f}ms "
        f"max={s[-1]:.4f}ms"
    )


def _summarise_us(label: str, samples_us: list[float]) -> str:
    if not samples_us:
        return f"{label}: no samples"
    s = sorted(samples_us)
    n = len(s)
    return (
        f"{label}: n={n} "
        f"mean={statistics.mean(s):.2f}µs "
        f"median={statistics.median(s):.2f}µs "
        f"p95={s[int(n * 0.95)]:.2f}µs "
        f"max={s[-1]:.2f}µs"
    )


# ── Main driver ─────────────────────────────────────────────────────────────


async def _run_timings_only() -> dict[str, list[float]]:
    """Run all four scenarios without cProfile overhead — pure wall-clock."""
    print("[1/5] Running emit scenario (500 unique events)...")
    emit = await scenario_emit(500)
    print("[2/5] Running preflight scenario (500 duplicates)...")
    preflight = await scenario_preflight(500)
    print("[3/5] Running miss scenario (500 STRUCTURE_NOT_FOUND)...")
    miss = await scenario_miss(500)
    print("[4/5] Running contention scenarios (1/10/100/1000 concurrent x 5 runs)...")
    contention = {
        f"contention_n={c}": await scenario_contention(c, runs=5) for c in (1, 10, 100, 1000)
    }
    return {"emit": emit, "preflight": preflight, "miss": miss, **contention}


async def _run_microbreakdown() -> dict[str, list[float]]:
    print("[5/5] Running micro-breakdown (200 events with sub-stage instrumentation)...")
    return await micro_breakdown(200)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario",
        choices=("all", "emit", "preflight", "miss", "contention", "micro"),
        default="all",
    )
    parser.add_argument("--no-cprofile", action="store_true", help="Skip cProfile dumps (faster)")
    parser.add_argument("--no-memory", action="store_true", help="Skip tracemalloc (faster)")
    args = parser.parse_args()

    # Wall-clock timings (no cProfile overhead)
    timings = asyncio.run(_run_timings_only())

    # Write per-scenario summary
    summary_lines: list[str] = []
    summary_lines.append("=" * 100)
    summary_lines.append("Iter 6.5a Phase 1 — wall-clock timings (no profiler overhead)")
    summary_lines.append("=" * 100)
    for name, samples in timings.items():
        summary_lines.append(_summarise(name, samples))
    summary_lines.append("")
    (REPORTS_DIR / "wall_clock_summary.txt").write_text("\n".join(summary_lines))
    print("\n".join(summary_lines))

    # Micro-breakdown
    micro = asyncio.run(_run_microbreakdown())
    micro_lines: list[str] = []
    micro_lines.append("=" * 100)
    micro_lines.append("Micro-breakdown — sub-stage timings (µs) for emit-path events")
    micro_lines.append("=" * 100)
    for name, samples in micro.items():
        micro_lines.append(_summarise_us(name, samples))
    (REPORTS_DIR / "microbreakdown.txt").write_text("\n".join(micro_lines))
    print("\n" + "\n".join(micro_lines))

    # cProfile for each scenario
    if not args.no_cprofile:
        print("\n[cProfile] Running profiled scenarios — this is slower than wall-clock...")
        _profile_async(lambda: scenario_emit(500), "emit")
        _profile_async(lambda: scenario_preflight(500), "preflight")
        _profile_async(lambda: scenario_miss(500), "miss")
        _profile_async(lambda: scenario_contention(100, runs=5), "contention_n100")

    if not args.no_memory:
        print("\n[tracemalloc] Running memory profile for emit path...")
        _profile_memory(lambda: scenario_emit(500), "emit")
        _profile_memory(lambda: scenario_preflight(500), "preflight")

    print(f"\nAll outputs in {REPORTS_DIR}/")


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
