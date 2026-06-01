# Part 4 — Edge Decomposition

All runs: baseline signal config (thr=0.30, rr=1.5, sl=0.25) + production risk config, all 5 periods combined.

## 4a — Score Bucket Performance

| Score Bucket | Trades | WinRate | Expectancy | PF |
|---|---|---|---|---|
| 0.30-0.45 | 69 | 29.0% | $-9.85 | 0.405 |
| 0.45-0.60 | 0 | — | — | — |
| 0.60-0.75 | 0 | — | — | — |
| 0.75-1.00 | 0 | — | — | — |

> **Monotonicity check**: if edge is real, higher score should → higher expectancy and PF. Flat or inverted relationship suggests score is not predictive.

## 4b — Commission Sensitivity

| Commission (bps) | Trades | NetPnL | PF |
|---|---|---|---|
| 0 — theoretical (zero cost) | 83 | $-164.28 | 0.836 |
| 2 — maker fee | 69 | $-439.65 | 0.553 |
| 4 — Binance taker (current) | 69 | $-679.75 | 0.405 |
| 8 — taker + slippage est. | 63 | $-1,028.81 | 0.257 |

> **Breakeven commission**: the bps level where PF crosses 1.0. If zero-cost is also PF<1.0 → commission is not the problem, signal quality is.

## 4c — SMC Pattern Performance

| Pattern | Trades | WinRate | Expectancy | PF |
|---|---|---|---|---|
| OB_BULL | 32 | 34.4% | $-10.94 | 0.327 |
| OB_BEAR | 37 | 24.3% | $-8.91 | 0.470 |
| FVG_BULL | 0 | — | — | — |
| FVG_BEAR | 0 | — | — | — |
| IFVG_BULL | 0 | — | — | — |
| IFVG_BEAR | 0 | — | — | — |

> **Pattern edge check**: which SMC patterns (if any) carry positive expectancy net of costs?
