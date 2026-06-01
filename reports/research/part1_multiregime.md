# Part 1 — Multi-Regime Baseline

**Config**: production defaults (signal_threshold=0.30, min_rr=1.5, sl_buffer=0.25, daily_dd=3%)
**Equity**: $10,000 initial  |  **Commission**: 4 bps/side  |  **Data**: real Binance BTCUSDT 15m

| Regime | Period | Bars | Trades | WinRate | NetPnL | PF | MaxDD% | Sharpe | Expectancy/trade | Valid? |
|---|---|---|---|---|---|---|---|---|---|---|
| Bull (BTC $42k→$73k) | 2024-01-01 → 2024-04-01 | 8,737 | 15 ⚠️ STATISTICALLY_INVALID | 26.7% | $-378.72 | 0.377 | 3.86% | -0.351 | $-25.25 | ⚠️ <30 trades |
| Bull recovery ($27k→$42k) | 2023-10-01 → 2024-01-01 | 8,833 | 20 ⚠️ STATISTICALLY_INVALID | 45.0% | $-26.66 | 1.641 | 1.50% | -0.041 | $-1.33 | ⚠️ <30 trades |
| Bear — LUNA crash ($45k→$19k) | 2022-04-01 → 2022-07-01 | 8,737 | 8 ⚠️ STATISTICALLY_INVALID | 25.0% | $-93.57 | 0.313 | 1.21% | -0.665 | $-11.70 | ⚠️ <30 trades |
| Consolidation ($29k→$26k) | 2023-07-01 → 2023-10-01 | 8,833 | 20 ⚠️ STATISTICALLY_INVALID | 25.0% | $-121.10 | 1.265 | 1.27% | -0.283 | $-6.06 | ⚠️ <30 trades |
| Bottom reversal ($16k→$29k) | 2023-01-01 → 2023-04-01 | 8,636 | 6 ⚠️ STATISTICALLY_INVALID | 0.0% | $-59.69 | 0.000 | 0.60% | -1.677 | $-9.95 | ⚠️ <30 trades |

## Key Questions

**Net-positive regimes** (PF > 1.0):
- Bull recovery ($27k→$42k)  (PF=1.641)
- Consolidation ($29k→$26k)  (PF=1.265)

**Statistically valid periods** (>=30 trades):
- None — insufficient trades in all periods.
