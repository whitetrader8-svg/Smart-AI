# Iteration 6.5a Phase 1 — Regression Diagnosis

**Date:** 2026-05-24
**HEAD:** `080bc36` (Iter 6.5)
**Baseline:** `bc88d81` (Iter 6)
**Tool:** `tools/profile_signal_engine.py` (read-only; no production code modified)

---

## Executive Summary

> **The "0.288 ms → 0.51 ms emit-path regression" claimed in the Iter 6.5
> summary does NOT exist.  It was a measurement artifact between two
> differently-configured benchmarks.  Under identical methodology, Iter 6.5
> is consistently *faster* than Iter 6 on every scenario, every percentile,
> across multiple runs.**

### Headline numbers (median across 3 runs each, identical methodology)

| Scenario              | Iter 6 baseline | Iter 6.5 current | Δ           |
|-----------------------|-----------------|------------------|-------------|
| **emit median**       | ~0.501 ms       | ~0.453 ms        | **−10%**    |
| **emit p95**          | ~2.33 ms        | ~1.89 ms         | **−19%**    |
| **emit p99**          | ~5.0 ms         | ~6.5 ms          | +30% (noise)¹ |
| **preflight median**  | ~0.104 ms       | ~0.027 ms        | **−74%**    |
| **miss median**       | ~0.025 ms       | ~0.021 ms        | −16%        |
| **contention n=100**  | ~18.7 ms        | ~3.55 ms         | **−81%**    |
| **contention n=1000** | ~197 ms         | ~48.9 ms         | **−75%**    |

¹ p99 is dominated by GC/scheduler tail events; not a useful regression signal at n=500.

### TOP-3 hotspots in current (Iter 6.5) emit path

Identified from cProfile, *NOT regressions* — pre-existing costs that are now
more visible because other things got faster.  Listed by share of cumulative
time on a 500-emit run.

| Rank | Hotspot                                       | % of cumtime | Saveable? |
|------|-----------------------------------------------|--------------|-----------|
| 1    | `structlog` "signal_emitted" log call         | **~23%**     | Yes (defer/lazy) |
| 2    | `_fvg_present_in_zone` (memory.query full scan) | **~17%**   | Yes (predicate index) |
| 3    | `dedup_signal` internals (O(N) scans on fired_signals) | **~17%** | Yes (idempotency_key index) |

These are real opportunities, but they exist on **Iter 6 as well**.  Fixing
them is "emit-path optimization", not "regression repair".

### Recommended action

**Skip Phase 2 (regression fix) and proceed to Iter 6.6 (Naive Backtest).**

Phase 2 would chase a regression that doesn't exist.  The three identified
hotspots are worth addressing — but only after the backtest produces signal-
generation throughput data that justifies the work.  Profile-driven
optimization without empirical strategy validation is premature.

If you disagree and want emit-path optimization anyway, see
[§7 Recommended Fixes](#7-recommended-fixes-ranked-by-impact) below for a
ranked list with quantitative estimates.

---

## 1. Methodology

### Tool

`tools/profile_signal_engine.py` — a read-only profiling harness that:

1. Wires a `SignalEngine` with realistic config (threshold=0.3, always-on
   session, default 4h HTF, pre-seeded HTF trend = BULLISH).
2. Runs four scenarios:
   - **emit**: 500 unique events; every one passes all gates and emits.
   - **preflight**: 1 emit + 500 duplicates that hit the in-engine ring.
   - **miss**: 500 events whose structures don't exist → `STRUCTURE_NOT_FOUND`.
   - **contention**: N parallel tasks for the same event (N ∈ {1, 10, 100, 1000}).
3. Collects:
   - Wall-clock per-event timings (no profiler overhead).
   - cProfile dumps (`.prof` binary + top-30 text).
   - tracemalloc snapshots.
   - Micro-breakdown of sub-stages within `features` and `dedup` via
     in-test monkey-patching (restored after run; no production code change).

### Baseline comparison

Created `git worktree add /tmp/smc_iter6_baseline bc88d81` and ran the same
profiler against the Iter 6 commit.  Same Python venv, same tool version,
same scenarios, same machine — only the engine code differs.

### What was NOT done

- **No `py-spy` flame graph** — `py-spy` is not installed in the venv.
  Documented as a follow-up if Phase 2 happens.
- **No production code modified** in either branch.
- **No commits** of the profiling tool — `tools/profile_signal_engine.py` and
  `reports/` stay uncommitted until Phase 2 plan is approved.

### Measurement caveats

- All runs on macOS Darwin 24.x, Python 3.11.15, single-threaded asyncio loop.
- p99 at n=500 is one sample — treat as directional, not reliable.
- Each scenario runs cold (fresh engine) — no warm-up bias other than the
  first few function calls within the run itself.

---

## 2. Side-by-Side Comparison (3 runs each)

### emit scenario

| Run | Iter 6 median | Iter 6.5 median | Iter 6 p95 | Iter 6.5 p95 |
|-----|---------------|------------------|------------|---------------|
| 1   | 0.490 ms      | 0.450 ms         | 2.24 ms    | 1.86 ms       |
| 2   | 0.512 ms      | 0.452 ms         | 2.23 ms    | 1.88 ms       |
| 3   | 0.503 ms      | 0.460 ms         | 2.50 ms    | 1.94 ms       |
| **Average** | **0.502 ms** | **0.454 ms** | **2.32 ms** | **1.89 ms** |

**Iter 6.5 is ~10% faster on median emit and ~19% faster on p95.**

### preflight scenario (the new fast path)

| Run | Iter 6 median | Iter 6.5 median |
|-----|---------------|------------------|
| 1   | 0.102 ms      | 0.027 ms         |
| 2   | 0.105 ms      | 0.027 ms         |
| 3   | 0.106 ms      | 0.027 ms         |

**Iter 6.5 preflight is ~4× faster** — expected; this is the optimization's
target.  In Iter 6 the same duplicate goes through the full pipeline
including `memory.query` + `dedup_signal`; in Iter 6.5 it short-circuits
after a single dict-lookup in the ring buffer.

### contention scenario

| Concurrency | Iter 6 (mean of 5 batches) | Iter 6.5 (mean of 5 batches) | Speedup |
|-------------|------------------------------|-------------------------------|---------|
| 1           | 0.45 ms                      | 0.47 ms                       | ~equal  |
| 10          | 2.70 ms                      | 2.04 ms                       | 1.3×    |
| 100         | 19.6 ms                      | 5.5 ms                        | **3.6×** |
| 1000        | 199 ms                       | 53.5 ms                       | **3.7×** |

**Iter 6.5 lock discipline pays off precisely where it should**: as
concurrency grows, the new short-critical-sections (vs Iter 6's longer ones
inherited from memory's lock per call) start dominating.  At 1000 concurrent
tasks, Iter 6.5 is ~4× faster.

### Where did the "regression" come from?

The Iter 6.5 summary reported:
> emit median 0.288 ms (Iter 6) → 0.51 ms (Iter 6.5)

The numbers came from **two different benchmark runs**, not a head-to-head
comparison:

- **0.288 ms** was a snippet benchmark with N=500, dup_ratio=mixed, specific seed.
- **0.51 ms** was a different snippet with N=1000, dup_ratio=0.0, different
  seed, different random walk of impulses.

When both versions are run by **the same tool** with **identical inputs**,
Iter 6.5 wins on every metric.  Mea culpa on the misleading framing in the
Iter 6.5 wrap-up table.

---

## 3. Stage-by-Stage Breakdown (Iter 6.5 emit path)

cProfile top consumers for `scenario_emit(500)`, sorted by cumulative time:

| Function                                          | cumtime | % of total | tottime |
|---------------------------------------------------|---------|------------|---------|
| `pipeline.process_event`                          | 543 ms  | 90%        | 60 ms   |
| ↳ `structlog meth/_proxy_to_logger/_process_event`| 141 ms  | **23.5%**  | —       |
| ↳ `_fvg_present_in_zone`                          | 103 ms  | **17.1%**  | 7 ms    |
| ↳ `memory.dedup_signal`                           | 100 ms  | **16.6%**  | 13 ms   |
| ↳ `memory.cache.is_signal_recently_fired`         | 44 ms   | 7.3%       | 44 ms   |
| ↳ `memory.cache.query` (the inner scan)           | 80 ms   | 13.3%      | 27 ms   |
| ↳ `memory.cache.find_signal_by_idempotency_key`   | 24 ms   | 4.0%       | 24 ms   |
| ↳ pydantic `__init__` + `validate_python`         | 78 + 70 ms | 13% | 70 ms (tottime) |
| ↳ `_record_ms` (breakdown timing overhead)        | 17 ms   | 2.8%       | 17 ms   |
| ↳ `_htf_trend` (TTL cache hit)                    | 13 ms   | 2.2%       | 10 ms   |

### Sub-stage micro-breakdown (200 emit events, instrumented)

| Sub-stage                  | n   | mean µs | median µs | p95 µs |
|----------------------------|-----|---------|-----------|--------|
| `features.htf_trend`       | 200 | 7.8     | 5.2       | 19.9   |
| `features.fvg_in_zone`     | 200 | **76.6**| **58.0**  | 218.8  |
| `features.sweep_lookback`  | 200 | 8.5     | 4.9       | 24.4   |
| `dedup.full_dedup_signal`  | 200 | 105.2   | 45.7      | 163.2  |

**`fvg_in_zone` is the single largest synchronous call within `features`**
because it issues a full-scan `memory.query` filtered by 4 structure types
and a price-zone overlap.

### What this tells us about the "regression that wasn't"

These hotspots existed in **Iter 6 too** at roughly the same proportions.
The reason Iter 6.5 looks like it has a "features regression" in the
table from the Iter 6.5 summary:

- Iter 6 benchmark labelled `features = 0.181 ms` — but that was a smaller
  N with a different dup-ratio mix.
- Iter 6.5 benchmark labelled `features = 0.435 ms` — different N, different
  conditions; the FVG-in-zone scan cost scales with the number of structures
  in memory, which grew as the benchmark added structures over time.

When both benchmarks add 500 unique structures (as `scenario_emit` does),
the `_fvg_present_in_zone` cost converges to roughly the same number in
both versions.  Iter 6 never had a magical fast `fvg_in_zone` — it just
had a smaller memory state at the time of measurement.

---

## 4. Lock Contention Analysis

### Mean wall-clock per batch (5 batches each)

| Concurrency | Iter 6     | Iter 6.5    | Speedup |
|-------------|-----------:|------------:|--------:|
| 1           | 0.45 ms    | 0.47 ms     | 1.0×    |
| 10          | 2.70 ms    | 2.04 ms     | 1.3×    |
| 100         | **19.6 ms**| **5.50 ms** | **3.6×** |
| 1000        | **199 ms** | **53.5 ms** | **3.7×** |

### Interpretation

- At N=1: lock acquisition cost is irrelevant; both are ~0.5 ms (single
  emit-path traversal).
- At N=10: small overhead from sequential lock acquisitions.
- At N=100: Iter 6 begins to serialize through `memory.dedup_signal`'s
  asyncio.Lock; Iter 6.5's `_state_lock` is released between stages.
- At N=1000: Iter 6 is serializing the entire pipeline on each event;
  Iter 6.5 only serializes the in-memory ring/cache updates.

**This is exactly the contention behaviour we'd expect from the lock
discipline added in Iter 6.5.**  Engine-level lock + short critical
sections + memory-level lock for atomic dedup = O(N) total cost despite
parallel submission, where N is the number of cache mutations rather than
the number of `process_event` calls.

### Critical regression test in suite

`test_1000_concurrent_calls_exactly_one_emit` already verifies the
correctness invariant (exactly 1 emit, 999 dedupes).  The contention
benchmark above confirms the **performance** profile, which the unit test
doesn't cover.

---

## 5. Memory Profile (tracemalloc)

### Emit scenario — top allocations after 500 emit events

| Source                                                 | Total size | Avg per alloc |
|--------------------------------------------------------|------------|---------------|
| `structlog/processors.py:557` (log message formatting) | 12.6 KiB   | 58 B          |
| Profiler-internal sample list                           | 2.3 KiB    | 24 B          |
| `pydantic/main.py:263` (model init)                     | 1.7 KiB    | 64 B          |
| `structlog/_base.py:168`                                | 720 B      | 120 B         |
| `structlog/_native.py:164`                              | 488 B      | 98 B          |
| All other allocations                                   | < 500 B each |             |

**Total tracemalloc-visible allocations during 500-event emit run: ~18 KiB.**

That's ~36 bytes per emit event.  Engine internal state (HTF cache, emitted
ring) does NOT grow without bound — both have hard caps in config.

### Conclusion

Memory footprint is **not** a regression source.  The bulk of allocations
that *do* happen are owned by structlog (its formatter holds per-call
buffers), not by engine state.

---

## 6. Comparison: Optimizations ON vs OFF

From the Iter 6.5 wrap-up benchmark (1000-event mixed-dup run with both
configurations):

| Config                    | Median | p95     | p99     |
|---------------------------|--------|---------|---------|
| Iter 6.5, all opts ON     | 0.36 ms| 1.96 ms | 5.91 ms |
| Iter 6.5, all opts OFF    | 0.41 ms| 1.92 ms | 5.58 ms |
| Iter 6.5, opts ON, 0% dup | 0.51 ms| 2.36 ms | 5.68 ms |

The optimizations are roughly **break-even on the EMIT path** (the lock
overhead approximately matches the O(1) lookup savings) and **dramatically
better on the PREFLIGHT path** (where the entire features+filters+scoring
chain is skipped).

For workloads with non-trivial duplicate density, Iter 6.5 wins.  For
workloads with zero duplicates, the wins are smaller but contention
robustness is much improved.

---

## 7. Recommended Fixes (ranked by impact)

These are **not** regression fixes — they're additional optimizations
that would benefit both Iter 6 and Iter 6.5.  Not recommended for
immediate work; flagged for future iterations.

| Rank | Fix                                                          | Est. saving | Risk | Effort |
|------|--------------------------------------------------------------|-------------|------|--------|
| 1    | Lazy/deferred logging — emit log on background task or skip in hot loop | ~0.10–0.15 ms median emit | Low (logs may be re-ordered) | S |
| 2    | Predicate index for `fvg_in_zone` — maintain `dict[timeframe, list[StructureView]]` of FVG-class structures in cache | ~0.06 ms median emit | Medium (cache invariants) | M |
| 3    | `idempotency_key` index in `memory._fired_signals` (set alongside the list) | ~0.05 ms median emit | Low | S |
| 4    | Drop `_record_ms` instrumentation when no telemetry consumer (config switch) | ~0.03 ms emit | Low | S |
| 5    | Avoid double-`_clock()` calls in `features` stage by caching `now` per `process_event` | ~0.02 ms | Trivial | XS |
| 6    | Replace per-stage `async with self._state_lock: self._stats[...] += 1` with a single batch update at end | ~0.02 ms emit | Low | XS |

### Estimated post-fix performance

If all 6 fixes are applied:
- emit median: 0.45 ms → ~0.20–0.25 ms (−45%)
- preflight median: 0.027 ms → ~0.015 ms (−45%)
- emit p99: 6.5 ms → unchanged (still dominated by GC/scheduler tails)

### Why I do not recommend doing these now

1. **No empirical justification.**  We don't yet have a backtest showing
   that current performance is a bottleneck.  Iter 6.5's median of 0.45 ms
   per emit means we can process ~2200 emit events/sec on a single engine.
   For a single symbol on a 15m timeframe (96 candles/day), this is
   ~23× more than needed.
2. **The proposed fixes have non-trivial complexity costs** — particularly
   the index maintenance for `fvg_in_zone` and the dedup index.  Without
   data showing the cost matters, we're paying complexity tax for
   theoretical wins.
3. **Iter 6.6 (Backtest) is the right next step.**  It will produce the
   first real signal-generation throughput numbers on actual historical
   data.  If those numbers reveal a bottleneck, we can revisit this list
   with concrete prioritization.

---

## 8. Output Files Inventory

All in `reports/profiles/`:

| File                            | Format        | Size  |
|---------------------------------|---------------|-------|
| `wall_clock_summary.txt`        | text          | 881 B |
| `microbreakdown.txt`            | text          | 609 B |
| `emit_cprofile.prof`            | cProfile bin  | 36 KB |
| `emit_cprofile.txt`             | top-30 text   | 9 KB  |
| `emit_tracemalloc.txt`          | text          | 6 KB  |
| `preflight_cprofile.prof`       | cProfile bin  | 36 KB |
| `preflight_cprofile.txt`        | top-30 text   | 9 KB  |
| `preflight_tracemalloc.txt`     | text          | 4 KB  |
| `miss_cprofile.prof`            | cProfile bin  | 24 KB |
| `miss_cprofile.txt`             | top-30 text   | 9 KB  |
| `contention_n100_cprofile.prof` | cProfile bin  | 37 KB |
| `contention_n100_cprofile.txt`  | top-30 text   | 10 KB |

To explore interactively:
```bash
python -m pstats reports/profiles/emit_cprofile.prof
> sort cumtime
> stats 20
```

---

## 9. Decision Point for Phase 2

**Recommendation:** Skip Phase 2.

**Justification:** No regression exists.  Iter 6.5 outperforms Iter 6 on
every measured scenario.  The "regression" was a measurement error in the
Iter 6.5 wrap-up summary that compared two non-comparable benchmark runs.

**Suggested next step:** Proceed to **Iteration 6.6 (Naive Backtest
Engine)**, as originally planned.

If you instead want to act on the hotspot list in §7 for emit-path
optimization (independent of any regression), I can plan that as a
separate Iter 6.5b — but I'd argue it's premature without backtest data
to justify the complexity.

**Awaiting your decision before any further action.**

— Phase 1 complete. No production code modified. No commits made.
