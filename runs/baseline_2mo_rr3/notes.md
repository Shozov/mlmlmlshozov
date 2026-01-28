# Experiment Notes: baseline_2mo_rr3

**Date:** 2026-01-26 20:32:24  
**Duration:** 24.9 seconds  
**Data:** 2 month(s), 86,400 bars

---

## Configuration
- SL: 0.5%
- TP: 1.5% (RR = 1:3)
- Leverage: 10x
- Fees: 0.04% + 5 bps slippage

## Results

| Metric | Value |
|--------|-------|
| Test AUC | 0.4887 |
| Threshold | 0.294 |
| Total Trades | 139 |
| Win Rate | 23.0% |
| Breakeven WR | 25.0% |
| WR vs Breakeven | -2.0% |
| PnL | $-1,654.77 |
| Return | -21.39% |
| Max Drawdown | 26.18% |
| Profit Factor | 0.70 |
| Sharpe Ratio | -11.44 |

## Observations

❌ LOSS: PnL = $-1,654.77

❌ Below breakeven: WR 23.0% vs 25.0% required

## Next Steps

1. Try: higher RR (1:2), different features, 5m timeframe
2. Investigate best trades
3. Check hour-by-hour performance

---

*Generated automatically by run_experiment.py*
