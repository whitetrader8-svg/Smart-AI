# Part 3 — Out-of-Sample Validation

**In-sample**: bull_2024q1 + bear_2022q2
**OOS**: bull_2023q4 + sideways_2023q3 + transition_2023q1

## Sharpe Degradation Table

| Rank | Params | IS Trades | IS Sharpe | OOS Trades | OOS Sharpe | Degradation | OOS PF | OOS NetPnL | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| #1 | thr=0.3 rr=1.5 sl=1.0 dd=3.0% | 40 | -0.156 | 46 | -0.146 | 0.010 | 0.649 | $-190.88 | modest degradation |
| #2 | thr=0.3 rr=1.5 sl=1.0 dd=5.0% | 40 | -0.156 | 46 | -0.146 | 0.010 | 0.649 | $-190.88 | modest degradation |
| #3 | thr=0.3 rr=1.5 sl=1.0 dd=8.0% | 40 | -0.156 | 46 | -0.146 | 0.010 | 0.649 | $-190.88 | modest degradation |

## Per-Period OOS Breakdown

_See Part 4 decomposition for regime-specific analysis._

## Interpretation

> If OOS Sharpe is materially worse than IS Sharpe → overfitting.
> If OOS Sharpe tracks IS Sharpe → potentially real edge.

> Rule of thumb: degradation < 0.3 = acceptable; > > 0.5 = likely overfit for this dataset size.
