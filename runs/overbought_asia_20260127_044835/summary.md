# Overbought Asia Research Summary

**Run ID:** 20260127_044835  
**Date:** 2026-01-27  
**Researcher:** Quant-исследователь

---

## Configuration

| Parameter | Value |
|-----------|-------|
| Train Period | 2025-12-01 to 2025-12-31 (44,640 bars) |
| Test Period | 2025-02-01 to 2025-02-07 (10,080 bars) |
| Session | Asia (UTC 00:00-08:00) |
| Direction | SHORT only |
| SL | 0.5% |
| TP Levels | 0.5%, 1.0%, 1.5% |
| Fees | 0.04% × 2 = 0.08% per trade |
| Slippage | 5 bps |

---

## Results Summary

### Best Results by Profit Factor (Test Data)

| Pattern | TP% | Trades | Win Rate | PnL | Profit Factor |
|---------|-----|--------|----------|-----|---------------|
| BTC_Context | 1.5% | 37 | 29.7% | -$130.82 | **0.92** |
| Divergence | 1.5% | 55 | 29.1% | -$264.77 | **0.89** |
| Combined | 1.5% | 63 | 28.6% | -$368.77 | **0.87** |
| Exhaustion | 1.0% | 21 | 38.1% | -$122.92 | **0.85** |

### Patterns Performance

| Pattern | TP=0.5% PF | TP=1.0% PF | TP=1.5% PF | Comment |
|---------|-----------|-----------|-----------|---------|
| OB_Range | N/A | N/A | N/A | **0 signals** - conditions too strict |
| Divergence | 0.42 | 0.66 | **0.89** | Best at higher TP |
| Exhaustion | 0.64 | **0.85** | 0.68 | Best at TP=1.0% |
| BTC_Context | 0.47 | 0.72 | **0.92** | Best at higher TP |
| Combined | 0.46 | 0.70 | **0.87** | Best at higher TP |

---

## Analysis

### Key Findings

1. **OB_Range Pattern Failed**
   - 0 signals generated
   - Conditions too strict: RSI>70 + Top of range + Range market + Asia
   - Need to relax conditions or fix logic

2. **All Patterns Unprofitable**
   - Best PF = 0.92 (still losing money)
   - Fees (0.08% per trade) are significant vs small TP
   - At TP=0.5%, fees = 16% of TP!

3. **Higher TP = Better PF**
   - TP=1.5% consistently shows best PF
   - Lower fees impact relative to profit

4. **Win Rate vs Breakeven**
   | TP | Required WR (with fees) | Actual WR | Gap |
   |----|------------------------|-----------|-----|
   | 0.5% | ~53% | 40-52% | -1 to -13% |
   | 1.0% | ~36% | 30-38% | -6 to +2% |
   | 1.5% | ~28% | 24-30% | -4 to +2% |

### Why It's Not Working

1. **Fees Too High for Small Moves**
   - 0.08% fees vs 0.5-1.5% target = 5-16% of profit eaten
   - Need larger moves or lower fees (maker orders)

2. **Signal Quality Not High Enough**
   - Many false signals
   - Overbought doesn't always lead to correction in 1m timeframe

3. **Market Regime Mismatch**
   - Train (Dec 2025) may have different regime than Test (Feb 2025)
   - Need to verify market conditions

---

## What Survived

**Nothing is profitable** at current configuration.

**Closest to profitable:**
- `BTC_Context TP=1.5%` — PF 0.92, only -$130 on test
- `Exhaustion TP=1.0%` — PF 0.85, only -$122 on test

---

## What Failed

1. **OB_Range** — No signals (broken logic or too strict)
2. **All patterns at TP=0.5%** — PF 0.42-0.64, heavy losses
3. **Short-term overbought signals** — Don't give edge on 1m

---

## Recommendations

### Immediate Fixes (Priority 1)

1. **Fix OB_Range Pattern**
   - Debug why 0 signals
   - Likely `is_range` condition never true
   - Test each condition separately

2. **Increase TP/SL Ratio**
   - Current: SL=0.5%, TP=0.5-1.5%
   - Try: SL=1.0%, TP=2.0-3.0%
   - Reduces relative fee impact

3. **Test Opposite Direction (LONG on Oversold)**
   - Add oversold patterns
   - ETH might recover faster than it corrects

### Medium-Term Improvements (Priority 2)

1. **Higher Timeframe Signals**
   - Generate signals on 5m/15m
   - Enter on 1m confirmation
   - Less noise, cleaner signals

2. **Time-of-Day Filter**
   - Analyze which Asia hours perform best
   - Hours 02, 07 historically worst (from RESEARCH_NOTES)

3. **Volume Confirmation**
   - Require volume spike for entry
   - Low volume overbought = weak signal

4. **Maker Orders (Lower Fees)**
   - 0.02% vs 0.04%
   - Would cut fee impact in half

### Research Questions for Next Iteration

1. Why did OB_Range generate 0 signals?
2. Is overbought-based SHORT better on specific hours?
3. Would higher ATR threshold improve results?
4. Does adding trend filter help (SHORT only in downtrend)?
5. What's the minimum TP for fees to be < 5% of profit?

---

## Next Steps

1. [ ] Debug OB_Range pattern (check each condition)
2. [ ] Re-run with TP=2.0%, 2.5%, 3.0% and SL=1.0%
3. [ ] Add LONG oversold patterns
4. [ ] Test time-of-day filter within Asia session
5. [ ] Try 5m aggregation for signals

---

## Files Generated

```
runs/overbought_asia_20260127_044835/
├── config.json           # Run configuration
├── features_used.md      # List of features
├── pattern_results.csv   # All backtest results
├── trades.csv           # Individual trade log
└── summary.md           # This file
```

---

## Conclusion

**Status:** No profitable patterns found yet.

**Key Insight:** Overbought signals on 1m with 0.5% SL/TP are not profitable due to:
1. High relative fee impact (8-16% of target)
2. Insufficient signal quality
3. One pattern (OB_Range) completely broken

**Promising Direction:** BTC_Context and Exhaustion patterns show PF > 0.85 at higher TP levels. With fee reduction (maker orders) and/or larger moves, these could become profitable.

**Estimated Edge Needed:**
- Current: PF ~0.85-0.92
- Breakeven: PF = 1.0
- Gap: 8-15% improvement needed

---

*Generated: 2026-01-27 04:52*
