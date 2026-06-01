# Part 2 — Parameter Sweep (In-Sample)

**In-sample periods**: bull_2024q1 + bear_2022q2 (combined trades)
**Grid**: signal_threshold x min_rr x sl_buffer x daily_dd_pct = 4x4x3x3 = 144 combinations
**Statistical gate**: ≥30 trades required

| Stat | Value |
|---|---|
| Total combos | 144 |
| STATISTICALLY_INVALID (<30 trades) | 129 |
| Valid combos | 15 |
| Net-positive (PF>1.0) among valid | 0 (0%) |

## Top-10 by Net Sharpe (valid only)

| Rank | Params | Trades | WinRate | NetPnL | PF | Sharpe | MaxDD | Expectancy/trade |
|---|---|---|---|---|---|---|---|---|
| 1 | thr=0.3 rr=1.5 sl=1.0 dd=3.0% | 40 | 67.5% | $-230.32 | 0.597 | -0.156 | 2.65% | $-5.76 |
| 2 | thr=0.3 rr=1.5 sl=1.0 dd=5.0% | 40 | 67.5% | $-230.32 | 0.597 | -0.156 | 2.65% | $-5.76 |
| 3 | thr=0.3 rr=1.5 sl=1.0 dd=8.0% | 40 | 67.5% | $-230.32 | 0.597 | -0.156 | 2.65% | $-5.76 |
| 4 | thr=0.3 rr=1.5 sl=0.5 dd=3.0% | 40 | 50.0% | $-365.63 | 0.472 | -0.199 | 3.35% | $-9.14 |
| 5 | thr=0.3 rr=1.5 sl=0.5 dd=5.0% | 40 | 50.0% | $-365.63 | 0.472 | -0.199 | 3.35% | $-9.14 |
| 6 | thr=0.3 rr=1.5 sl=0.5 dd=8.0% | 40 | 50.0% | $-365.63 | 0.472 | -0.199 | 3.35% | $-9.14 |
| 7 | thr=0.3 rr=2.0 sl=0.5 dd=5.0% | 40 | 50.0% | $-413.51 | 0.438 | -0.231 | 3.36% | $-10.34 |
| 8 | thr=0.3 rr=2.0 sl=0.5 dd=8.0% | 40 | 50.0% | $-413.51 | 0.438 | -0.231 | 3.36% | $-10.34 |
| 9 | thr=0.3 rr=2.0 sl=0.25 dd=5.0% | 40 | 47.5% | $-476.08 | 0.454 | -0.235 | 4.07% | $-11.90 |
| 10 | thr=0.3 rr=2.0 sl=0.25 dd=8.0% | 40 | 47.5% | $-476.08 | 0.454 | -0.235 | 4.07% | $-11.90 |

## Top-10 by Profit Factor (valid only)

| Rank | Params | Trades | WinRate | NetPnL | PF | Sharpe | MaxDD | Expectancy/trade |
|---|---|---|---|---|---|---|---|---|
| 1 | thr=0.3 rr=1.5 sl=1.0 dd=3.0% | 40 | 67.5% | $-230.32 | 0.597 | -0.156 | 2.65% | $-5.76 |
| 2 | thr=0.3 rr=1.5 sl=1.0 dd=5.0% | 40 | 67.5% | $-230.32 | 0.597 | -0.156 | 2.65% | $-5.76 |
| 3 | thr=0.3 rr=1.5 sl=1.0 dd=8.0% | 40 | 67.5% | $-230.32 | 0.597 | -0.156 | 2.65% | $-5.76 |
| 4 | thr=0.3 rr=1.5 sl=0.5 dd=3.0% | 40 | 50.0% | $-365.63 | 0.472 | -0.199 | 3.35% | $-9.14 |
| 5 | thr=0.3 rr=1.5 sl=0.5 dd=5.0% | 40 | 50.0% | $-365.63 | 0.472 | -0.199 | 3.35% | $-9.14 |
| 6 | thr=0.3 rr=1.5 sl=0.5 dd=8.0% | 40 | 50.0% | $-365.63 | 0.472 | -0.199 | 3.35% | $-9.14 |
| 7 | thr=0.3 rr=2.0 sl=0.25 dd=5.0% | 40 | 47.5% | $-476.08 | 0.454 | -0.235 | 4.07% | $-11.90 |
| 8 | thr=0.3 rr=2.0 sl=0.25 dd=8.0% | 40 | 47.5% | $-476.08 | 0.454 | -0.235 | 4.07% | $-11.90 |
| 9 | thr=0.3 rr=2.0 sl=0.5 dd=5.0% | 40 | 50.0% | $-413.51 | 0.438 | -0.231 | 3.36% | $-10.34 |
| 10 | thr=0.3 rr=2.0 sl=0.5 dd=8.0% | 40 | 50.0% | $-413.51 | 0.438 | -0.231 | 3.36% | $-10.34 |

## Heatmap: signal_threshold x min_rr  (avg PF across sl_buffer x daily_dd)

Values are avg Profit Factor for valid combos. -- = all invalid.

| threshold \ min_rr | 1.5 | 2.0 | 2.5 | 3.0 |
|---|---|---|---|---|
| 0.3 | 0.535 | 0.403 | — | — |
| 0.45 | — | — | — | — |
| 0.6 | — | — | — | — |
| 0.75 | — | — | — | — |

## Top-3 In-Sample Winners (carried to Part 3 OOS)

| Rank | Params | Trades | WinRate | NetPnL | PF | Sharpe | MaxDD | Expectancy/trade |
|---|---|---|---|---|---|---|---|---|
| 1 | thr=0.3 rr=1.5 sl=1.0 dd=3.0% | 40 | 67.5% | $-230.32 | 0.597 | -0.156 | 2.65% | $-5.76 |
| 2 | thr=0.3 rr=1.5 sl=1.0 dd=5.0% | 40 | 67.5% | $-230.32 | 0.597 | -0.156 | 2.65% | $-5.76 |
| 3 | thr=0.3 rr=1.5 sl=1.0 dd=8.0% | 40 | 67.5% | $-230.32 | 0.597 | -0.156 | 2.65% | $-5.76 |

> **Overfitting warning**: these parameters were selected on in-sample data.
> Performance will degrade OOS. Part 3 measures the degradation.
