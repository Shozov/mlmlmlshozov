# Experiments Summary — 26.01.2026

## Overview

**Goal:** Find patterns for +1-3% / -1-3% ETH moves with profitable virtual trading.  
**Data:** 2 months (Jan-Feb 2025), ~86,400 1m bars  
**Breakeven WR:** 25% for RR=1:3, 33.3% for RR=1:2

---

## Results Comparison

| # | Experiment | Direction | RR | Test AUC | Win Rate | Trades | PnL | Return |
|---|------------|-----------|-----|----------|----------|--------|-----|--------|
| 1 | `baseline_2mo_rr3` | LONG | 1:3 | 0.49 | 23.0% | 139 | **-$1,655** | -21.4% |
| 2 | `exp_rr2_2mo` | LONG | 1:2 | 0.47 | 18.8% | 165 | **-$2,418** | -31.4% |
| 3 | `exp_short_downtrend` | SHORT | 1:3 | **0.58** ↑ | 23.2% | 56 | **-$694** | -9.1% |

---

## Key Findings

### 1. Model Quality
- **Test AUC** is near or below 0.50 for LONG signals → model not better than random
- **SHORT in downtrend** shows AUC = 0.58 — first sign of predictable edge
- Labels show realistic win rates (23-28%), but model can't distinguish good from bad signals

### 2. Direction Matters
- **SHORT** performs better than LONG in current data (Jan-Feb 2025)
- **Downtrend filter** improves AUC significantly (0.53 → 0.58)
- But absolute loss is still negative — not yet tradeable

### 3. RR Trade-off
- **RR=1:3**: Lower breakeven (25%), but harder to achieve with fees
- **RR=1:2**: Much worse results — WR dropped to 18.8%
- Stick with **RR=1:3** for now

### 4. Best Performing Setup
```
Direction: SHORT
Filter: Downtrend (price < MA50 < MA100)
AUC: 0.58 (best)
PnL: -$694 (least loss)
```

---

## Conclusions

| Hypothesis | Status | Result |
|------------|--------|--------|
| H1: 5m/15m timeframe | ❓ Not tested | Need to implement |
| H2: RR=1:2 | ❌ Failed | WR dropped, worse PnL |
| H3: SHORT in downtrend | ⚠️ Partial | Best AUC (0.58), but still loss |
| H4: Time filter (09, 23 UTC) | ❓ Not tested | Add to next iteration |

---

## Recommended Next Steps

### Priority 1: Improve SHORT+Downtrend
1. **Add time filter** — exclude hours 2, 7, 12, 17 (worst hours per research)
2. **Increase threshold** — trade only top 1-2% signals (fewer trades, higher quality)
3. **Test on random months** — verify if pattern is consistent

### Priority 2: Try 5m Timeframe
1. Download 5m data
2. Recompute features and labels
3. Compare AUC and WR

### Priority 3: Feature Engineering
1. Add **volatility regime filter** (medium volatility best per research)
2. Add **OBV trend** (top feature by mutual information)
3. Try **price_vs_ma50** as primary signal

---

## Files

```
runs/
├── baseline_2mo_rr3/      # LONG, RR=1:3
│   ├── config.json
│   ├── metrics.json
│   ├── trades.csv
│   ├── equity.csv
│   └── notes.md
├── exp_rr2_2mo/           # LONG, RR=1:2
│   ├── config.json
│   ├── metrics.json
│   ├── trades.csv
│   └── notes.md
├── exp_short_downtrend/   # SHORT, downtrend filter
│   ├── config.json
│   ├── metrics.json
│   ├── trades.csv
│   └── notes.md
└── SUMMARY.md             # This file
```

---

*Generated: 26.01.2026 20:36*
