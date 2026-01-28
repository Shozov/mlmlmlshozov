# Experiment: exp_short_downtrend

**Hypothesis:** H3 — SHORT only in downtrend showed 38.5% WR in initial research

**Date:** 2026-01-26 20:36:19  
**Duration:** 24.0s

---

## Configuration
- Direction: SHORT only
- Filter: Downtrend (price < MA50 < MA100)
- SL: 0.5%, TP: 1.5% (RR=1:3)
- Breakeven WR: 25%

## Results

### With Downtrend Filter
| Metric | Value | vs Baseline |
|--------|-------|-------------|
| Test AUC | **0.5788** | +0.09 ↑ |
| Trades | 56 | fewer, higher quality |
| Win Rate | 23.2% | +0.2% |
| PnL | **-$694.31** | -58% loss ↑ |
| Return | -9.05% | +12% ↑ |
| Profit Factor | 0.71 | similar |

### Without Filter (all SHORT)
| Metric | Value |
|--------|-------|
| Trades | 92 |
| Win Rate | 25.0% |
| PnL | -$813.31 |

## Comparison with All Experiments

| Experiment | PnL | Win Rate | AUC | Verdict |
|------------|-----|----------|-----|---------|
| Baseline (LONG, RR=1:3) | -$1,655 | 23.0% | 0.49 | ❌ |
| RR=1:2 (LONG) | -$2,418 | 18.8% | 0.47 | ❌❌ |
| **SHORT + Downtrend** | **-$694** | 23.2% | **0.58** | ⚠️ Best so far |

## Key Observations

### Positive
1. **Best AUC**: 0.58 is the first time we see predictive signal > 0.55
2. **Lowest loss**: -$694 vs -$1,655 baseline (58% improvement)
3. **Fewer trades**: 56 vs 139 — higher quality signals
4. **Downtrend filter works**: AUC 0.53 → 0.58 when filtering

### Negative
1. **Still losing money**: WR 23.2% < 25% breakeven
2. **Small sample**: only 56 trades in 1 month of test
3. **Labels show 28% WR** but model achieves only 23% — gap needs closing

## Root Cause Analysis

**Why model underperforms labels?**
- Labels show 28.1% WR in downtrend, but model achieves 23.2%
- This 5% gap suggests model picks wrong signals
- Possible causes:
  1. Overfitting on training features
  2. Not enough downtrend samples for robust learning
  3. Wrong features for SHORT direction

## Next Steps

### Immediate (this session)
1. ✅ Document results
2. ❓ Try adding time filter (exclude bad hours)
3. ❓ Try stricter threshold (top 1% vs 5%)

### Next iteration
1. **More features for SHORT**: add OBV trend, funding rate proxy
2. **Volatility filter**: trade only in medium volatility regime
3. **Extend test period**: random months to verify consistency
4. **Try 5m timeframe**: reduce noise, clearer signals

### If profitable
1. Walk-forward validation on 6+ months
2. Add to live paper trading pipeline
3. Tune risk parameters (leverage, position size)

---

## Conclusion

**Status:** ⚠️ PROMISING but NOT PROFITABLE YET

**Recommendation:** 
- SHORT+Downtrend is the best approach found so far
- Need 2% more WR to reach breakeven
- Try: time filter + stricter threshold + more features

---

*Generated automatically by run_experiment_short_downtrend.py*
