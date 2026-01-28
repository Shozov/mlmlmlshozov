# Features Used — Overbought Asia Research

**Date:** 26 January 2026  
**Objective:** Research overbought patterns for ETH SHORT signals during Asia session

---

## 1. RSI Features

| Feature | Description | Signal Logic |
|---------|-------------|--------------|
| `rsi` | 14-period RSI | Base indicator |
| `rsi_overbought` | RSI > 70 flag | SHORT when 1 |
| `rsi_extreme` | RSI > 75 flag | Strong SHORT when 1 |
| `rsi_oversold` | RSI < 30 flag | LONG context |
| `rsi_normalized` | RSI scaled to [-1, 1] | Continuous |
| `rsi_change` | RSI change over 3 bars | Momentum |
| `rsi_falling` | RSI dropping > 5 pts | Reversal signal |

---

## 2. Price Position Features

| Feature | Description | Signal Logic |
|---------|-------------|--------------|
| `price_pos_20/50/100` | Position in N-bar range [0,1] | Top = overbought |
| `price_top_20/50/100` | Price in top 20% of range | SHORT when 1 |
| `dist_from_high_20/50/100` | Distance from recent high | Reversal potential |

---

## 3. Divergence Features

| Feature | Description | Signal Logic |
|---------|-------------|--------------|
| `rsi_bearish_div` | Price HH + RSI LH | SHORT signal |
| `macd_bearish_div` | Price HH + MACD LH | SHORT signal |
| `bearish_divergence` | Combined bearish divergence | Score 0-2 |
| `rsi_bullish_div` | Price LL + RSI HL | LONG context |
| `macd_bullish_div` | Price LL + MACD HL | LONG context |
| `bullish_divergence` | Combined bullish divergence | Score 0-2 |

---

## 4. Momentum Slowdown Features

| Feature | Description | Signal Logic |
|---------|-------------|--------------|
| `body_size` | Candle body size | Absolute |
| `body_shrinking` | Body < 70% of avg | Exhaustion |
| `body_ratio` | Current / avg body | < 1 = slowing |
| `upper_shadow` | Upper wick size | Rejection |
| `lower_shadow` | Lower wick size | Support |
| `total_shadow` | Upper + lower shadow | Indecision |
| `shadows_growing` | Shadows > 130% of avg | Exhaustion |
| `shadow_ratio` | Current / avg shadow | > 1 = hesitation |
| `volume_declining` | Volume MA declining | Weak move |
| `volume_ratio` | Current / prev vol MA | < 1 = fading |
| `rel_volume` | Volume / 50-bar MA | Low = weak |
| `low_volume` | Rel volume < 0.7 | No conviction |
| `momentum_slowdown` | Combined score [0,1] | > 0.5 = exhaustion |

---

## 5. Range/Flat Features

| Feature | Description | Signal Logic |
|---------|-------------|--------------|
| `atr_14` | 14-period ATR | Volatility |
| `atr_50` | 50-period ATR | Baseline vol |
| `atr_ratio` | ATR14 / ATR50 | < 0.5 = range |
| `is_range` | Low volatility flag | Range-bound |
| `volatility_20/100` | Return std dev | Volatility |
| `low_volatility` | Vol20 < 70% Vol100 | Contraction |
| `bb_width` | Bollinger Band width | Squeeze |
| `bb_squeeze` | BB width < 80% avg | Breakout setup |

---

## 6. Session Features

| Feature | Description | Signal Logic |
|---------|-------------|--------------|
| `is_asia` | UTC 00:00-08:00 | Primary filter |
| `is_europe` | UTC 07:00-16:00 | Context |
| `is_us` | UTC 13:00-22:00 | Context |
| `asia_europe_overlap` | UTC 07:00-08:00 | Transition |

---

## 7. BTC Context Features

| Feature | Description | Signal Logic |
|---------|-------------|--------------|
| `btc_return_5` | BTC 5-bar return | Momentum |
| `btc_return_20` | BTC 20-bar return | Trend |
| `btc_momentum` | BTC short-term momentum | Direction |
| `btc_rsi` | BTC 14-period RSI | Overbought/sold |
| `btc_above_ma50` | BTC > 50 MA | Trend |
| `btc_trend` | MA50 > MA200 | Bull/bear |
| `btc_weakening` | BTC falling or RSI dropping | SHORT context |
| `eth_return_5/20` | ETH returns | Comparison |
| `eth_vs_btc_5/20` | ETH - BTC return | Relative strength |
| `eth_outperforming` | ETH >> BTC | Reversal risk |
| `eth_ob_btc_weak` | ETH OB + BTC weak | Combined signal |

---

## 8. Composite Signals

| Pattern | Conditions | Direction |
|---------|------------|-----------|
| `pattern_ob_range` | RSI>70 + Top of range + Range market | SHORT |
| `pattern_divergence` | Bearish RSI/MACD divergence | SHORT |
| `pattern_exhaustion` | RSI>75 + Momentum slowdown | SHORT |
| `pattern_btc_context` | ETH OB + BTC weakening | SHORT |
| `overbought_score` | Sum of pattern flags [0-4] | Signal strength |
| `asia_ob_signal` | Asia + Score >= 2 | Trade signal |

---

## Pattern Details

### Pattern 1: Overbought in Range
```
Conditions:
- RSI > 70
- Price in top 20% of 50-bar range  
- ATR14/ATR50 < 0.5 (range-bound)
- Asia session

Logic: Price stretched in sideways market → mean reversion expected
```

### Pattern 2: Divergence
```
Conditions:
- Price makes higher high (vs 20 bars ago)
- RSI makes lower high OR MACD histogram lower
- Asia session

Logic: Momentum not confirming price → correction likely
```

### Pattern 3: Exhaustion
```
Conditions:
- RSI > 75 (extreme)
- Momentum slowdown >= 0.5:
  - Body shrinking
  - Shadows growing
  - Volume declining
- Asia session

Logic: Buying pressure fading at extreme levels → reversal
```

### Pattern 4: BTC Context
```
Conditions:
- ETH RSI > 70
- BTC weakening (negative return OR RSI falling)
- Asia session

Logic: ETH overbought without BTC support → vulnerable to selling
```

---

## Trading Rules

| Parameter | Value |
|-----------|-------|
| Direction | SHORT (primary) |
| SL | 0.5% |
| TP | 0.5%, 1.0%, 1.5% (tested) |
| Session | Asia (UTC 00:00-08:00) |
| Max positions | 1 |
| Fee | 0.04% taker × 2 |
| Slippage | 5 bps |

---

*Generated: 26.01.2026*
