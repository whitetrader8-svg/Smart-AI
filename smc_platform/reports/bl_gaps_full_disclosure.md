# BUSINESS_LOGIC Coverage Gaps — Full Disclosure

**Generated**: 2026-05-27
**Iteration**: 7.1 — Phase 1.5 Checkpoint (read-only; no tests written)
**Scope**: 9 logical BUSINESS_LOGIC branches across 4 critical-path modules
**Status**: AWAITING PHASE 2 STRATEGY DECISION — do not act

---

## Index

| # | File | Function | Lines | Severity | Risk Direction |
|---|------|----------|-------|----------|----------------|
| 1 | sizing.py | `PositionSizer.size` | L80–90 | HIGH | false_reject → missed trade |
| 2 | sizing.py | `PositionSizer.size` | L175–183 | MEDIUM | false_approve → broker_error |
| 3 | manager.py | `RiskManager.evaluate` | L393–402 | HIGH | false_approve → over-size |
| 4 | manager.py | `RiskManager.evaluate` | L484–497 | HIGH | silent_corruption → double-booking |
| 5 | state_tracker.py | `RiskStateTracker.update_equity` | L375–380 | HIGH | silent_corruption → negative equity |
| 6 | protection.py | `EmergencyProtection._apply_evaluation` | L323–333 | HIGH | audit_gap → premature auto-reset |
| 7 | protection.py | `EmergencyProtection._try_auto_reset` | L364–365 | HIGH | false_approve → trades during PAUSE |
| 8 | protection.py | `EmergencyProtection._try_auto_reset` | L366–371 | MEDIUM | false_approve OR missed_signals |
| 9 | protection.py | `EmergencyProtection._compute_auto_reset_at` | L442–443 | MEDIUM | wrong_deadline → policy_violation |

---

================================================================
GAP #1
================================================================

**File**: `services/risk_service/sizing.py`
**Function**: `PositionSizer.size`
**Line range**: L80–90

### Surrounding context (L74–L101)

```python
74          confidence = self._config.derive_confidence(signal.final_score)
75          composite, applied, mult_breakdown = self._mults.calculate(
76              confidence=confidence, consecutive_losses=consecutive_losses
77          )
78          confidence_mult = mult_breakdown["confidence"]
79          streak_mult = mult_breakdown["streak"]
80
81          # Pre-checks that don't depend on equity
82          risk_per_unit = abs(signal.entry - signal.stop_loss)
83  >>>     if risk_per_unit <= Decimal("0"):
84  >>>         return SizingResult(
85  >>>             approved=False,
86  >>>             reason=RejectReason.INVALID_SL_DISTANCE,
87  >>>             confidence=confidence,
88  >>>             applied_multipliers=applied,
89  >>>             multipliers_breakdown=mult_breakdown,
90  >>>             calculation_breakdown=self._empty_breakdown(
91  >>>                 confidence_mult, streak_mult, symbol_info
92  >>>             ),
93  >>>         )
94
95          if equity <= Decimal("0"):
96              return SizingResult(
97                  approved=False,
98                  reason=RejectReason.INSUFFICIENT_BALANCE,
99  ...
```

### Branch description

**Path**: `risk_per_unit <= Decimal("0")` → return `SizingResult(approved=False, reason=INVALID_SL_DISTANCE)`.

Triggered when `signal.entry == signal.stop_loss` (degenerate signal) or when `signal.stop_loss` is on the wrong side such that `abs(entry - stop_loss) == 0`. Without this guard, `effective_risk_amount / risk_per_unit` at L127 would raise `InvalidOperation` (Decimal division by zero), crashing the entire evaluate() coroutine with an unhandled exception.

### Why BUSINESS_LOGIC (not RECOVERY)

This is not an infrastructure failure path (network, DB, file). It is a **domain-level validation rule** tied directly to the sizing specification: "position size = risk_amount / SL_distance". The guard enforces a mathematical invariant that is part of the sizer's contract. Any signal with entry == stop_loss is either malformed (Pine Script bug) or a replay artifact; the correct domain response is a structured INVALID_SL_DISTANCE rejection, not an exception. The rejection code is part of the public DTO API (`RejectReason` enum). Tests should verify the caller receives the correct structured rejection.

### Why not tested by 179 existing tests

All existing sizing tests construct signals with `entry != stop_loss`. The fixture factory `make_signal()` always sets `stop_loss = entry - Decimal("50")` for LONG or `entry + Decimal("50")` for SHORT. No test ever passes `stop_loss = entry`. The path exists but is completely dark.

### Risk in production

- **Direction**: `false_reject` → the signal never reaches the broker.
  More critically: if the guard were absent, `ZeroDivisionError` would propagate through `evaluate()` uncaught, causing the entire RiskManager coroutine to raise — which is equivalent to a silent APPROVE at the caller level if the caller swallows exceptions, or a hard crash otherwise.
- **Trading scenario**: Pine Script generates a signal on a flat instrument where high == low == open == close for the bar. `entry = close`, `stop_loss = close`. Zero SL distance.
- **Impact**: Guard present → correct INVALID_SL_DISTANCE rejection logged. Guard absent → unhandled `InvalidOperation` propagates. Either the signal is silently dropped (if evaluate() is wrapped in broad except) or the task crashes.
- **Severity**: HIGH — branch is the only defense against a Decimal division-by-zero in the hot path.

---

================================================================
GAP #2
================================================================

**File**: `services/risk_service/sizing.py`
**Function**: `PositionSizer.size`
**Line range**: L175–183

### Surrounding context (L167–L197)

```python
167          # Per-trade leverage cap — stricter of config and broker.
168          effective_leverage_cap = min(self._config.max_leverage_clamp, symbol_info.max_leverage)
169          if leverage > effective_leverage_cap:
170              # Try to clamp size down to the leverage cap.  If even
171              # ``min_lot * entry`` exceeds the cap, reject.
172              max_notional_by_leverage = equity * effective_leverage_cap
173              clamped_qty_raw = max_notional_by_leverage / signal.entry
174              clamped_qty = self._round_down_to_step(clamped_qty_raw, symbol_info.lot_step)
175  >>>         if clamped_qty < symbol_info.min_lot:
176  >>>             return SizingResult(
177  >>>                 approved=False,
178  >>>                 reason=RejectReason.MAX_LEVERAGE_EXCEEDED,
179  >>>                 confidence=confidence,
180  >>>                 applied_multipliers=applied,
181  >>>                 multipliers_breakdown=mult_breakdown,
182  >>>                 calculation_breakdown=breakdown,
183  >>>             )
184              rounded_quantity = clamped_qty
185              notional = rounded_quantity * signal.entry
186              leverage = notional / equity
187              required_margin = notional * symbol_info.margin_rate
188              breakdown = breakdown.model_copy(...)
189              applied.append(f"leverage_clamp:{_fmt(effective_leverage_cap)}")
```

### Branch description

**Path**: Outer condition `leverage > effective_leverage_cap` is TRUE → `clamped_qty < symbol_info.min_lot` is TRUE → return `SizingResult(approved=False, reason=MAX_LEVERAGE_EXCEEDED)`.

This is the "second layer" inside the leverage-clamp block. The outer `if leverage > effective_leverage_cap` branch **is** covered (tests verify that leverage clamping produces a smaller valid quantity). But the inner check — "even the minimum possible clamped quantity is too small to be a valid lot" — is never reached. This happens when equity is so small relative to entry price that even 1 lot at the leverage cap would exceed the allowable leverage × equity budget.

### Why BUSINESS_LOGIC (not RECOVERY)

This is a domain constraint: the broker's `min_lot` is the minimum tradeable quantity. If clamping quantity down to the leverage cap produces a quantity below `min_lot`, there is no valid lot size that satisfies both the leverage constraint and the broker's minimum. The rejection is the correct domain outcome. It is a multi-constraint interaction — leverage cap AND min_lot — both are hard broker rules. Missing test means this interaction is untested policy.

### Why not tested by 179 existing tests

Existing leverage tests set `equity` large enough that the clamped quantity is always ≥ `min_lot`. No test constructs the scenario: `equity` tiny, `entry` very large, `max_leverage_clamp` low, so that `(equity × leverage_cap / entry)` rounds down below `min_lot`. Example: equity=100, entry=50000 (BTC price), max_leverage_clamp=2 → `max_notional = 200`, `clamped_qty_raw = 200/50000 = 0.004`, `lot_step = 0.01` → `clamped_qty = 0.00 < min_lot = 0.001`... needs careful construction.

### Risk in production

- **Direction**: `false_approve` if guard is absent (position would be over-leveraged), or correct reject if guard fires.
- **Trading scenario**: Trader with small account (100 USDT) attempts to trade BTCUSDT at entry=50000. Leverage cap = 2×. Max notional = 200 USDT. `clamped_qty = 200/50000 = 0.004`, rounded to lot_step=0.01 → 0.00 < min_lot. Without guard, `rounded_quantity = 0.00` and the approve path sends an order for 0.00 BTC.
- **Impact**: An approved order with `quantity = 0` would be rejected by the broker (order validation error), creating a dangling PENDING reservation that must be manually cancelled or reaped. Also corrupts the position counter until the reaper runs.
- **Severity**: MEDIUM — broker will reject the order, so no actual position opened, but causes reservation leak and degraded state consistency.

---

================================================================
GAP #3
================================================================

**File**: `services/risk_service/manager.py`
**Function**: `RiskManager.evaluate`
**Line range**: L393–402

### Surrounding context (L381–L415)

```python
381          # 2. Emergency check using snapshot context + atr_ratio (R2)
382          await self._emergency.tick(now=decided_at, atr_ratio=current_atr_ratio)
383          emergency_state = self._emergency.current_state
384          if not self._emergency.allows_new_entries():
385              return self._make_rejection(
386                  signal=signal,
387                  reason=self._emergency.rejection_reason() or RejectReason.EMERGENCY_HALT_ALL,
388                  reject_details=dict(emergency_state.details),
389                  decided_at=decided_at,
390                  emergency_state=emergency_state,
391                  confidence=confidence,
392                  state_snapshot=state,
393              )
394
395          # 3. Excessive loss streak (Q4) - hard reject before sizing
396  >>>     if state.consecutive_losses >= self._config.loss_streak_halt_threshold:
397  >>>         return self._make_rejection(
398  >>>             signal=signal,
399  >>>             reason=RejectReason.EXCESSIVE_LOSS_STREAK,
400  >>>             reject_details={"consecutive_losses": str(state.consecutive_losses)},
401  >>>             decided_at=decided_at,
402  >>>             emergency_state=emergency_state,
403  >>>             confidence=confidence,
404  >>>             state_snapshot=state,
405  >>>         )
406
407          # 4. Symbol info + short permission
408          symbol_info = await self._symbol_cache.get(signal.symbol)
409          is_short_allowed = await self._broker.is_short_allowed(signal.symbol)
```

### Branch description

**Path**: `state.consecutive_losses >= self._config.loss_streak_halt_threshold` → return `REJECTED(EXCESSIVE_LOSS_STREAK)`.

This is step 3 in the 12-step evaluate algorithm, implementing Q4 spec. The manager's state snapshot contains `consecutive_losses`. If this count reaches or exceeds `loss_streak_halt_threshold`, evaluate() must immediately reject ALL new signals, regardless of size, limits, or emergency state. It is the "loss streak hard stop" at the manager level (separate from the sizer-level consecutive-loss multiplier).

Note: The **sizer** also has a `EXCESSIVE_LOSS_STREAK` path (when composite multiplier = 0), but that path is never reached when manager step 3 fires first. Both paths are independent policy layers; the manager check is the coarser, earlier gate.

### Why BUSINESS_LOGIC (not RECOVERY)

Q4 spec explicitly states: "If consecutive_losses ≥ halt_threshold, block all new signals." This is core risk policy — a decision rule, not an error handling path. The test gap means Q4 loss-streak enforcement at the manager level has never been exercised. This is a spec requirement with direct financial impact.

### Why not tested by 179 existing tests

All tests that call `evaluate()` start with a freshly constructed `RiskStateTracker` with `consecutive_losses = 0`. No test calls `state_tracker.record_position_closed()` with a losing trade enough times to reach `loss_streak_halt_threshold` (typically 3–5) before calling `evaluate()`. The `state.consecutive_losses` in the snapshot is always 0 in all existing manager tests.

### Risk in production

- **Direction**: `false_approve` — signals are approved AFTER `loss_streak_halt_threshold` consecutive losses.
- **Trading scenario**: System takes 5 consecutive losing trades (threshold = 5). The 6th signal arrives. Without this guard, evaluate() proceeds to sizing, limits, and reservation — approves the signal. With the guard, it returns EXCESSIVE_LOSS_STREAK immediately.
- **Impact**: After a sequence of losses indicating a broken strategy or market regime change, the risk manager fails to halt new entries. Q4 policy is silently bypassed. Could amplify losses in a drawdown period.
- **Severity**: HIGH — direct policy bypass, core risk enforcement failure.

---

================================================================
GAP #4
================================================================

**File**: `services/risk_service/manager.py`
**Function**: `RiskManager.evaluate`
**Line range**: L484–497

### Full function context (evaluate, L341–L540)

The complete `evaluate()` function is reproduced here as required. Key: gaps #3 and #4 are both inside this function.

```python
341      async def evaluate(
342          self,
343          signal: TradingSignal,
344          current_atr_ratio: Decimal = Decimal("1"),
345      ) -> RiskDecision:
346          """Evaluate *signal* and either APPROVE (registering a reservation)
347          or REJECT.
348          ...
349          Algorithm (spec order):
350          1. Build snapshot (Q-C2 — single lock acquisition).
351          2. Emergency.tick(now, atr_ratio) using snapshot fields.
352             Reject if halt level blocks new entries.
353          3. Short-allowed check.
354          4. Excessive loss streak (>= halt threshold) reject.
355          5. Symbol info (cached).
356          6. Sizer.calculate_size (with multipliers).
357          7. Sizer rejection paths.
358          8. Build proposed Order DTO.
359          9. ExposureLimits.check_all -> first failing reason.
360          10. Add pending reservation (Q-C1).
361          11. Post-reservation concurrency recheck.
362          12. Return APPROVED RiskDecision.
363          """
364          decided_at = self._clock()
365          confidence = self._config.derive_confidence(signal.final_score)
366
367          # 1. Build snapshot first (R4 — atomicity)
368          state = await self._state.snapshot()
369
370          # 2. Emergency check using snapshot context + atr_ratio (R2)
371          await self._emergency.tick(now=decided_at, atr_ratio=current_atr_ratio)
372          emergency_state = self._emergency.current_state
373          if not self._emergency.allows_new_entries():
374              return self._make_rejection(...)
375
376          # 3. Excessive loss streak (Q4) - hard reject before sizing
377  >>>     if state.consecutive_losses >= self._config.loss_streak_halt_threshold:
378  >>>         return self._make_rejection(...)  # GAP #3 — ABOVE
379
380          # 4. Symbol info + short permission
381          symbol_info = await self._symbol_cache.get(signal.symbol)
382          is_short_allowed = await self._broker.is_short_allowed(signal.symbol)
383
384          # 5. Sizing
385          sized = self._sizer.size(signal=signal, equity=state.equity,
386                                   balance=state.balance, symbol_info=symbol_info,
387                                   consecutive_losses=state.consecutive_losses)
388          if not sized.approved:
389              return self._make_rejection(...)
390
391          # 6. Limits check
392          limit_result = self._limits.check(signal=signal, sized=sized,
393                                            state=state, is_short_allowed=is_short_allowed)
394          if not limit_result.approved:
395              return self._make_rejection(...)
396
397          # 7. Reserve under lock (Q-C1)
398          reservation_id = self._build_order_id(signal.signal_id, decided_at)
399          reservation = ReservationRecord(
400              reservation_id=reservation_id, signal_id=signal.signal_id,
401              symbol=signal.symbol, direction=_signal_direction(signal),
402              quantity=sized.quantity, entry_price=signal.entry,
403              risk_amount=sized.risk_amount, state=ReservationState.PENDING,
404              created_at=decided_at,
405          )
406          try:
407              await self._state.add_pending_reservation(reservation)
408          except Exception:  # pragma: no cover — duplicate id
409              log.exception("risk_reservation_insert_failed", ...)
410              return self._make_rejection(...)
411
412          # 8. Post-insertion concurrency recheck (Q-C1 race-window defeat)
413          post_state = await self._state.snapshot()
414          effective = len(post_state.open_positions) + len(post_state.pending_reservations)
415  >>>     if effective > self._config.max_concurrent_positions:
416  >>>         await self._state.cancel_reservation(reservation_id,
417  >>>                                               reason="post_recheck_concurrency")
418  >>>         return self._make_rejection(
419  >>>             signal=signal,
420  >>>             reason=RejectReason.MAX_CONCURRENT_POSITIONS,
421  >>>             reject_details={"effective_after_insertion": str(effective)},
422  >>>             decided_at=decided_at,
423  >>>             emergency_state=emergency_state,
424  >>>             confidence=sized.confidence,
425  >>>             state_snapshot=state,
426  >>>             calculation_breakdown=sized.calculation_breakdown,
427  >>>             applied_multipliers=sized.applied_multipliers,
428  >>>             multipliers_breakdown=sized.multipliers_breakdown,
429  >>>         )
430
431          # 9. Build Order DTO (intent) + return APPROVED decision
432          order = Order(order_id=reservation_id, ...)
433          decision = RiskDecision(outcome="APPROVED", order=order, ...)
434          log.info("risk_decision_approved", ...)
435          return decision
```

Full verbatim code at L481–L497:

```python
481          # 8. Post-insertion concurrency recheck (Q-C1 race-window defeat)
482          post_state = await self._state.snapshot()
483          effective = len(post_state.open_positions) + len(post_state.pending_reservations)
484  >>>     if effective > self._config.max_concurrent_positions:
485  >>>         await self._state.cancel_reservation(reservation_id, reason="post_recheck_concurrency")
486  >>>         return self._make_rejection(
487  >>>             signal=signal,
488  >>>             reason=RejectReason.MAX_CONCURRENT_POSITIONS,
489  >>>             reject_details={"effective_after_insertion": str(effective)},
490  >>>             decided_at=decided_at,
491  >>>             emergency_state=emergency_state,
492  >>>             confidence=sized.confidence,
493  >>>             state_snapshot=state,
494  >>>             calculation_breakdown=sized.calculation_breakdown,
495  >>>             applied_multipliers=sized.applied_multipliers,
496  >>>             multipliers_breakdown=sized.multipliers_breakdown,
497  >>>         )
```

### Branch description

**Path**: After `add_pending_reservation()` succeeds → re-snapshot → `effective > max_concurrent_positions` → cancel the just-inserted reservation → return `REJECTED(MAX_CONCURRENT_POSITIONS)`.

This implements Q-C1 race-window defeat. Without it: two concurrent `evaluate()` calls for the same account could both read a pre-reservation snapshot showing `effective < max`, both pass limits check, both call `add_pending_reservation()`, and both be approved. After both inserts, the account has `max+1` or `max+2` reservations. The post-insertion recheck detects this: after inserting, the snapshot now includes all concurrent reservations, so the later-arriving coroutine sees `effective > max` and cancels its own reservation.

### Why BUSINESS_LOGIC (not RECOVERY)

This is the core concurrency guarantee of Q-C1 spec: "pessimistic reservation + post-insertion recheck". It is not an error path — it is the **intended normal operation** when two signals arrive simultaneously. Double-booking is a correctness invariant of the risk system, not an exception to handle. The cancel + reject is the designed protocol response to a race condition, not a defensive fallback.

### Why not tested by 179 existing tests

All existing `evaluate()` tests call it **sequentially** — `await manager.evaluate(sig1)` then `await manager.evaluate(sig2)`. At no point do two coroutines run concurrently. The race window requires `asyncio.gather(manager.evaluate(sig1), manager.evaluate(sig2))` where both proceed past step 6 (limits check) before either reaches step 7 (reservation insert). Existing test suite never uses `asyncio.gather()` on two evaluate() calls.

### Risk in production

- **Direction**: `silent_corruption` → double-booking → more open positions than `max_concurrent_positions` allows.
- **Trading scenario**: NATS burst: 3 signals arrive 1ms apart during a volatile open. Three `evaluate()` coroutines are spawned. All three read the same snapshot (0 open, 0 pending → effective = 0 < 3). All three pass limits. All three insert reservations. Without post-recheck, all three are APPROVED. Account now has 3 reservations for max=2 system. All three proceed to broker. All three fill. Account has 3 open positions exceeding the risk limit.
- **Impact**: Concurrency limit is exceeded silently. Drawdown limits and exposure calculations are now incorrect (they were computed against a snapshot with 0 positions). The oversize exposure is real money.
- **Severity**: HIGH — this is the only enforcement mechanism for `max_concurrent_positions` under concurrent load. Without the test, we cannot verify the concurrency invariant holds.

---

================================================================
GAP #5
================================================================

**File**: `services/risk_service/state_tracker.py`
**Function**: `RiskStateTracker.update_equity`
**Line range**: L375–380

### Surrounding context (L371–L392)

```python
371      # ── Balance / equity refresh ──────────────────────────────────────────────
372
373      async def update_equity(self, equity: Decimal, balance: Decimal) -> None:
374          """Refresh equity and balance from broker; updates HWM if new max."""
375  >>>     if equity < Decimal("0") or balance < Decimal("0"):
376  >>>         raise InvariantViolationError(
377  >>>             "equity/balance must be non-negative",
378  >>>             invariant="equity_balance_non_negative",
379  >>>             observed={"equity": equity, "balance": balance},
380  >>>         )
381          async with self._lock:
382              self._equity = equity
383              self._balance = balance
384              if equity > self._peak_equity:
385                  self._peak_equity = equity
386                  self._peak_equity_at = self._clock()
```

### Branch description

**Path**: `equity < Decimal("0") or balance < Decimal("0")` → raise `InvariantViolationError`.

Called when `RiskManager.update_equity()` forwards a broker equity update with negative values. The broker API could return negative equity during a margin call event, or the provider adapter could decode a response incorrectly (e.g., sign error, currency conversion bug). Without the guard, negative equity is silently written to `self._equity`, corrupting all downstream calculations that read equity:
- `PositionSizer.size()` uses equity to compute `effective_risk_amount = equity × risk_pct` → produces negative risk amount
- `RiskLimits.check()` uses equity for drawdown calculations
- `EmergencyTriggers.evaluate()` uses equity for peak-equity drawdown trigger

### Why BUSINESS_LOGIC (not RECOVERY)

This is a **domain invariant enforcement**: equity and balance are always non-negative by definition (they are account values from a broker, bounded below by zero). The `InvariantViolationError` is not a "something went wrong in infrastructure" path — it is the system asserting its domain model is being violated. Unlike config validator raises (which are RECOVERY paths triggered by misconfiguration during startup), this guard runs in the hot path of live market operation. Whether to raise or to clamp/log-and-continue is a business policy decision. The test gap means the policy is unverified.

### Why not tested by 179 existing tests

All calls to `update_equity()` in existing tests pass valid non-negative values: `await tracker.update_equity(Decimal("10000"), Decimal("10000"))`. No test passes `Decimal("-1")`. The fixture setup never simulates a broker returning negative equity, because it would require mocking the broker's response at the adapter level.

### Risk in production

- **Direction**: `silent_corruption` — if the raise is removed or bypassed, negative equity propagates.
- **Trading scenario**: Broker API returns `{"equity": -500.0}` due to a parsing bug in the provider adapter (e.g., margin call balance sheet not yet reconciled). `update_equity(Decimal("-500"), ...)` is called. Without guard: `self._equity = -500`. Next `evaluate()` call: `effective_risk_amount = -500 × 0.01 = -5` → negative risk → `risk_per_unit` computation inverted → potentially a large position size (negative/negative = positive).
- **Impact**: The risk manager would compute sizing against a corrupted equity value, potentially approving wildly wrong position sizes until the next valid equity update.
- **Severity**: HIGH — equity is the fundamental input to every sizing and drawdown calculation. Corruption here cascades to all downstream policy enforcement.

---

================================================================
GAP #6
================================================================

**File**: `services/risk_service/emergency/protection.py`
**Function**: `EmergencyProtection._apply_evaluation`
**Line range**: L323–333

### Surrounding context (L304–L337) — with full state-machine context

```python
304      async def _apply_evaluation(
305          self,
306          evaluation: TriggerEvaluation,
307          now: datetime,
308          atr_ratio: Decimal | None,
309      ) -> None:
310          if not evaluation.any:
311              return
312
313          # Highest-severity state implied by all fired triggers.
314          target_state = EmergencyStateName.NORMAL
315          for trig in evaluation.fired:
316              implied = _TRIGGER_TO_STATE.get(trig, EmergencyStateName.STOP_NEW_ORDERS)
317              if _STATE_SEVERITY[implied] > _STATE_SEVERITY[target_state]:
318                  target_state = implied
319
320          if _STATE_SEVERITY[target_state] <= _STATE_SEVERITY[self._current.halt_level]:
321              # Already at equal or higher severity.  Refresh triggered_by
322              # (in case new triggers joined at the same severity level).
323  >>>         if evaluation.fired and target_state == self._current.halt_level:
324  >>>             merged = tuple(dict.fromkeys((*self._current.triggered_by, *evaluation.fired)))
325  >>>             if merged != self._current.triggered_by:
326  >>>                 async with self._lock:
327  >>>                     self._current = self._current.model_copy(
328  >>>                         update={
329  >>>                             "triggered_by": merged,
330  >>>                             "details": {**self._current.details, **evaluation.details},
331  >>>                         }
332  >>>                     )
333  >>>                     await self._publish(self._current)
334              return
335
336          await self._transition(target_state, evaluation.fired, evaluation.details, now=now)
```

### Related state transitions and severity map

```python
_STATE_SEVERITY = {
    NORMAL: 0, PAUSE: 1, STOP_NEW_ORDERS: 2, HALT_ALL: 3, EMERGENCY_STOP: 4
}

_TRIGGER_TO_STATE = {
    ATR_SPIKE → PAUSE,
    DAILY_DRAWDOWN_BREACHED → STOP_NEW_ORDERS,
    CONSECUTIVE_LOSS_LIMIT → STOP_NEW_ORDERS,   # same target level!
    BROKER_DISCONNECTED → HALT_ALL,
    DATA_DISCONNECTED → HALT_ALL,               # same target level!
    WEEKLY_DRAWDOWN_BREACHED → HALT_ALL,
    MONTHLY_DRAWDOWN_BREACHED → HALT_ALL,       # same target level!
    EQUITY_DD_PEAK → EMERGENCY_STOP,
    BALANCE_THRESHOLD → EMERGENCY_STOP,         # same target level!
    MANUAL_HALT → EMERGENCY_STOP,
}
```

### Branch description

**Path**: Outer condition `_STATE_SEVERITY[target_state] <= _STATE_SEVERITY[self._current.halt_level]` is TRUE (already at this severity or higher) → inner condition `evaluation.fired and target_state == self._current.halt_level` is TRUE (same level, not lower) → `merged != self._current.triggered_by` is TRUE (new trigger added) → acquire lock → `model_copy(update={triggered_by: merged, details: merged})` → `_publish`.

This merges a second trigger firing at the same severity level into the existing `triggered_by` tuple. Example: state is already `STOP_NEW_ORDERS` due to `DAILY_DRAWDOWN_BREACHED`. On the next tick, `CONSECUTIVE_LOSS_LIMIT` also fires (same `STOP_NEW_ORDERS` severity). Without this merge, `triggered_by` would remain `(DAILY_DRAWDOWN_BREACHED,)` only. With merge: `triggered_by = (DAILY_DRAWDOWN_BREACHED, CONSECUTIVE_LOSS_LIMIT)`.

This matters for auto-reset: `_try_auto_reset` checks ALL `triggered_by` against active triggers. If `CONSECUTIVE_LOSS_LIMIT` is in `triggered_by` but the state was never updated to include it, when `DAILY_DRAWDOWN_BREACHED` clears, the auto-reset proceeds even though `CONSECUTIVE_LOSS_LIMIT` is still active.

### Why BUSINESS_LOGIC (not RECOVERY)

The `triggered_by` field is not just an audit trail — it drives auto-reset logic. The merge operation is a **state machine update with functional consequences**: an incomplete `triggered_by` causes premature auto-reset from `STOP_NEW_ORDERS` even when one of the triggering conditions is still active. This is core policy correctness, not error handling.

### Why not tested by 179 existing tests

All existing `tick()` tests either: (a) start from NORMAL and trigger to a new state (escalation path, L336), or (b) stay in NORMAL (no triggers). No test constructs the scenario: state already at STOP_NEW_ORDERS due to trigger A, then fires tick with trigger B also at STOP_NEW_ORDERS level. The "same-severity merge" path requires setting up state at STOP_NEW_ORDERS and then firing a second tick where a different STOP_NEW_ORDERS-level trigger fires.

### Risk in production

- **Direction**: `false_approve` (via premature auto-reset) — if `triggered_by` is incomplete, auto-reset may fire when one trigger clears but the other is still active.
- **Trading scenario**: STOP_NEW_ORDERS engaged by `DAILY_DRAWDOWN_BREACHED`. An hour later, `CONSECUTIVE_LOSS_LIMIT` also fires. But `triggered_by` still only contains `DAILY_DRAWDOWN_BREACHED`. Next day, daily DD resets (midnight). `_try_auto_reset` sees all `triggered_by` triggers cleared (only daily DD, which has reset). Resets to NORMAL. But `CONSECUTIVE_LOSS_LIMIT` is still firing. System re-approves new entries during a loss streak.
- **Impact**: Risk policy bypassed for the duration between `CONSECUTIVE_LOSS_LIMIT` active and the next tick that would re-engage `STOP_NEW_ORDERS`. Duration could be an entire trading session.
- **Severity**: HIGH — audit trail incompleteness causes silent auto-reset through a genuine risk condition.

---

================================================================
GAP #7
================================================================

**File**: `services/risk_service/emergency/protection.py`
**Function**: `EmergencyProtection._try_auto_reset`
**Line range**: L364–365

### Surrounding context (L338–L386)

```python
338      async def _try_auto_reset(
339          self,
340          evaluation: TriggerEvaluation,
341          now: datetime,
342          atr_ratio: Decimal | None,
343      ) -> None:
344          """Step down if active triggers cleared AND reset conditions met (R7)."""
345          if self._current.halt_level == EmergencyStateName.NORMAL:
346              return
347
348          # If any current trigger requires manual reset, never auto-reset.
349          if any(t in _MANUAL_RESET_TRIGGERS for t in self._current.triggered_by):
350              return
350
351          active_triggers = set(evaluation.fired)
352          still_active = [t for t in self._current.triggered_by if t in active_triggers]
353          if still_active:
354              # Some original triggers are still firing - hold the state.
355              return
356
357          # Per-trigger auto-reset condition check.
358          if self._current.halt_level == EmergencyStateName.PAUSE:
359              atr_cleared = atr_ratio is not None and atr_ratio <= self._config.pause_atr_clear_ratio
360              timer_elapsed = (
361                  self._current.auto_reset_at is not None and now >= self._current.auto_reset_at
362              )
363  >>>         if not (atr_cleared or timer_elapsed):
364  >>>             return  # GAP #7 — PAUSE held despite cleared triggers
365          elif self._current.halt_level == EmergencyStateName.STOP_NEW_ORDERS:  # GAP #8 below
```

### Full PAUSE block context

The PAUSE auto-reset logic has three paths:

```
PAUSE state + triggers cleared → check (atr_cleared OR timer_elapsed):
  A. atr_cleared=True  → proceed to actual reset  [COVERED]
  B. timer_elapsed=True → proceed to actual reset  [COVERED]
  C. neither → return (hold PAUSE)               [GAP #7 — UNCOVERED]
```

Existing tests cover paths A and B: they either pass `atr_ratio <= pause_atr_clear_ratio` (A) or set `auto_reset_at` in the past (B). No test covers path C: ATR trigger cleared (not in `evaluation.fired`) but `atr_ratio > pause_atr_clear_ratio` AND `now < auto_reset_at`.

### Why BUSINESS_LOGIC (not RECOVERY)

This is the "hold PAUSE" policy: the system must NOT auto-reset from PAUSE simply because the ATR trigger stopped firing. It must also wait for either ATR to drop below clear threshold OR the timer to expire. Path C is the enforcement of this "both conditions must clear" policy. Testing it verifies that PAUSE is not prematurely released when the trigger stops but conditions haven't normalized.

### Why not tested by 179 existing tests

To reach path C: start in PAUSE (via ATR_SPIKE trigger), then call tick() with a signal where `evaluation.fired` does NOT include `ATR_SPIKE` (trigger fire condition no longer met, e.g., ATR dropped slightly but not below `pause_atr_clear_ratio`), AND `atr_ratio > pause_atr_clear_ratio`, AND `now < auto_reset_at`. This requires careful construction of all three conditions simultaneously. Existing tests use `atr_ratio=None` (watcher) or pass the clear ratio directly.

### Risk in production

- **Direction**: `false_approve` — PAUSE is prematurely released, new entries allowed during elevated ATR.
- **Trading scenario**: PAUSE engaged at 09:30 due to ATR spike. At 09:45, the ATR trigger evaluation slightly misses the fire threshold (trigger not in `fired`). But ATR is still elevated (1.8× vs clear threshold of 1.5×). Timer: 1 hour from engagement, so `auto_reset_at = 10:30`. Without path C: system auto-resets to NORMAL at 09:45. With path C: system stays in PAUSE.
- **Impact**: New entries approved during an ATR-elevated market environment, bypassing the PAUSE policy.
- **Severity**: HIGH — PAUSE is a genuine risk state; premature release during volatile conditions violates its purpose.

---

================================================================
GAP #8
================================================================

**File**: `services/risk_service/emergency/protection.py`
**Function**: `EmergencyProtection._try_auto_reset`
**Line range**: L366–371

### Surrounding context (L358–L387)

```python
358          if self._current.halt_level == EmergencyStateName.PAUSE:
359              atr_cleared = ...
360              timer_elapsed = (...)
361              if not (atr_cleared or timer_elapsed):
362                  return  # GAP #7 above
363
364  >>>     elif self._current.halt_level == EmergencyStateName.STOP_NEW_ORDERS:
365  >>>         timer_elapsed = (
366  >>>             self._current.auto_reset_at is not None and now >= self._current.auto_reset_at
367  >>>         )
368  >>>         if not timer_elapsed:
369  >>>             return
370
371          elif self._current.halt_level == EmergencyStateName.HALT_ALL:
372              # Disconnect-based HALT_ALL auto-resets when triggers cleared
373              # (heartbeats recovered).  No timer needed for disconnects.
374              pass
375          else:  # pragma: no cover - EMERGENCY_STOP filtered above
376              return
377
378          async with self._lock:
379              log.warning(
380                  "emergency_state_auto_reset",
381                  previous_state=self._current.halt_level.value,
382                  previous_triggers=[t.value for t in self._current.triggered_by],
383              )
384              self._current = EmergencyState()
385              await self._publish(self._current)
```

### Branch description

**Path**: `halt_level == STOP_NEW_ORDERS` → compute `timer_elapsed = (auto_reset_at is not None and now >= auto_reset_at)` → if NOT elapsed → return (hold SNO).

The entire `elif STOP_NEW_ORDERS:` block is unreached. This includes:
- The `timer_elapsed` computation (L365–367)
- The `if not timer_elapsed: return` guard (L368–369)

And — critically — the fallthrough to the auto-reset execution block at L378–385 via the `STOP_NEW_ORDERS` path is also unreached.

STOP_NEW_ORDERS state is engaged by `DAILY_DRAWDOWN_BREACHED` or `CONSECUTIVE_LOSS_LIMIT`. It auto-resets on a timer (`daily_dd_auto_reset_seconds` / `loss_streak_auto_reset_seconds`). No test brings the system to SNO state, clears the triggers, and then advances the clock past `auto_reset_at`.

### Why BUSINESS_LOGIC (not RECOVERY)

The SNO auto-reset is the R7 specification requirement: "STOP_NEW_ORDERS auto-resets after N hours once triggers clear". This is day-cycle policy: after a daily drawdown limit is hit, the system should automatically resume next trading session. If the timer logic is broken (e.g., `auto_reset_at` is never computed correctly for this state, or the comparison is wrong), the system stays in SNO permanently until a manual reset. Alternatively if it resets too early, new positions are opened while the drawdown condition is still present. Neither is tested.

### Why not tested by 179 existing tests

No test constructs the full SNO lifecycle:
1. `evaluate_triggers()` fires `CONSECUTIVE_LOSS_LIMIT` → SNO engaged.
2. Mock broker/data heartbeats so next tick: `CONSECUTIVE_LOSS_LIMIT` no longer fires.
3. Advance mock clock past `auto_reset_at`.
4. Call `tick()` and verify state returns to NORMAL.

This requires a mock clock and a two-phase tick sequence. Existing tests only test immediate escalation.

### Risk in production

- **Direction**: Either `false_approve` (if reset logic is wrong and fires early) or `missed_signals` (if SNO never auto-resets, trapping the account permanently).
- **Trading scenario A (missed_signals)**: Daily drawdown limit hit at 14:00. `auto_reset_at = 14:00 + 24h = next day 14:00`. Next day market opens at 09:30. SNO timer check broken → system stays in SNO all day despite timer having elapsed. No new positions allowed for the entire next trading day.
- **Trading scenario B (false_approve)**: Timer computation wrong (off-by-one, UTC vs local timezone bug). SNO auto-resets at 14:01 the same day. Drawdown condition still present. New positions approved within minutes of hitting the drawdown limit.
- **Impact**: Either a full trading-day loss of signals (opportunity cost) or continued trading against an active drawdown condition.
- **Severity**: MEDIUM — the trigger clearance check (L352–355) provides partial protection (if triggers are still firing, auto-reset won't happen). But once triggers clear and timer logic is broken, the policy is incorrect.

---

================================================================
GAP #9
================================================================

**File**: `services/risk_service/emergency/protection.py`
**Function**: `EmergencyProtection._compute_auto_reset_at`
**Line range**: L442–443

### Surrounding context (L425–L453)

```python
425      def _compute_auto_reset_at(
426          self,
427          new_state: EmergencyStateName,
428          triggers: tuple[EmergencyTrigger, ...],
429          now: datetime,
430      ) -> datetime | None:
431          """Compute earliest possible auto-reset time per spec TTLs.
432
433          Returns None if any active trigger requires manual reset, or the
434          state is HALT_ALL with only disconnect triggers (condition-based
435          reset only).
436          """
437          if any(t in _MANUAL_RESET_TRIGGERS for t in triggers):
438              return None
439
440          ttls: list[int] = []
441          for trig in triggers:
442  >>>         if trig in (EmergencyTrigger.DAILY_DRAWDOWN_BREACHED,):
443  >>>             ttls.append(self._config.daily_dd_auto_reset_seconds)
444              elif trig == EmergencyTrigger.CONSECUTIVE_LOSS_LIMIT:
445                  ttls.append(self._config.loss_streak_auto_reset_seconds)
446              elif trig == EmergencyTrigger.ATR_SPIKE:
447                  ttls.append(self._config.pause_auto_reset_seconds)
448              # Disconnects: no timer (condition-based reset on reconnect).
449
450          if not ttls:
451              return None
452          return now + timedelta(seconds=min(ttls))
```

### Branch description

**Path**: `trig in (EmergencyTrigger.DAILY_DRAWDOWN_BREACHED,)` → `ttls.append(self._config.daily_dd_auto_reset_seconds)`.

Three triggers have TTL values; two paths are covered:
- `CONSECUTIVE_LOSS_LIMIT` → `loss_streak_auto_reset_seconds` — COVERED (existing tests)
- `ATR_SPIKE` → `pause_auto_reset_seconds` — COVERED (existing tests)
- `DAILY_DRAWDOWN_BREACHED` → `daily_dd_auto_reset_seconds` — **UNCOVERED (GAP #9)**

### Why BUSINESS_LOGIC (not RECOVERY)

The choice of which config field to use for the TTL is a **business rule**: daily drawdown uses a different reset period than loss streak or ATR pause. If the wrong branch fires for `DAILY_DRAWDOWN_BREACHED` (e.g., if the trigger were accidentally matched by one of the other conditions, or this branch were missing), the auto-reset deadline would be set incorrectly. Testing this branch verifies that:
1. `DAILY_DRAWDOWN_BREACHED` correctly computes `auto_reset_at = now + daily_dd_auto_reset_seconds`
2. The value of `daily_dd_auto_reset_seconds` is used (not `loss_streak` or `pause`)
3. When both `DAILY_DRAWDOWN_BREACHED` and `CONSECUTIVE_LOSS_LIMIT` fire together, `min(daily_dd, loss_streak)` is taken correctly

This is policy: the reset window for a drawdown breach is potentially different from a loss streak. If they happen to be equal in default config, the test still serves as a regression guard against config schema changes.

### Why not tested by 179 existing tests

All existing `_compute_auto_reset_at` tests (called indirectly through `_transition()`) use triggers of `ATR_SPIKE` or `CONSECUTIVE_LOSS_LIMIT`. No test fires `DAILY_DRAWDOWN_BREACHED` trigger through the trigger evaluation chain and then inspects the resulting `auto_reset_at`. The trigger evaluation tests for daily DD exercise the `evaluate()` method in `EmergencyTriggers`, but they don't exercise the `_compute_auto_reset_at` path in `EmergencyProtection`.

### Risk in production

- **Direction**: `wrong_deadline` → STOP_NEW_ORDERS auto-reset fires at the wrong time (too early or too late).
- **Trading scenario**: Daily drawdown of 3% hit at 14:00. Config: `daily_dd_auto_reset_seconds = 86400` (24h). If the branch falls through and no TTL is appended for `DAILY_DRAWDOWN_BREACHED`, `ttls = []` → `_compute_auto_reset_at` returns `None` → `auto_reset_at = None`. In `_try_auto_reset`, `timer_elapsed = (None is not None and ...)` = `False` always → SNO never auto-resets. System stays in STOP_NEW_ORDERS permanently.
- **Alternative risk**: If `daily_dd_auto_reset_seconds` is inadvertently zero or very small (config bug), the condition fires but the TTL is wrong — system resets almost immediately after daily DD breach.
- **Impact**: Policy error on the most common trigger for STOP_NEW_ORDERS (daily drawdown is the most frequently hit limit in production trading systems).
- **Severity**: MEDIUM — the stuck-SNO scenario is recoverable via manual reset; but in an automated system with no human oversight, it causes a full trading day loss.

---

## Summary Table

| # | File | Lines | Gap Type | Severity | False direction | Key spec |
|---|------|-------|----------|----------|-----------------|----------|
| 1 | sizing.py | L80–90 | Zero SL distance guard | HIGH | false_reject / crash | — |
| 2 | sizing.py | L175–183 | Leverage+min_lot interaction | MEDIUM | false_approve→broker_error | Q8 |
| 3 | manager.py | L393–402 | Loss streak halt at manager | HIGH | false_approve | Q4 |
| 4 | manager.py | L484–497 | Q-C1 post-insert recheck | HIGH | silent_corruption | Q-C1 |
| 5 | state_tracker.py | L375–380 | Negative equity invariant | HIGH | silent_corruption | — |
| 6 | protection.py | L323–333 | Same-severity trigger merge | HIGH | premature_auto_reset | R7 |
| 7 | protection.py | L364–365 | PAUSE hold (neither clear) | HIGH | false_approve | R7 |
| 8 | protection.py | L366–371 | SNO timer check entire block | MEDIUM | false_approve/stuck | R7 |
| 9 | protection.py | L442–443 | Daily DD TTL branch | MEDIUM | wrong_deadline | R7 |

**5 HIGH, 4 MEDIUM, 0 LOW.**

---

*This document is Phase 1.5 output only. No code has been modified. Awaiting Phase 2 strategy decision.*
