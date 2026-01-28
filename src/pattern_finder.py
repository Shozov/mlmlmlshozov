"""
Pattern Finder — поиск повторяющихся паттернов для ETH futures.

Подход: вместо ML модели (AUC~0.5), ищем конкретные комбинации условий
с исторически высоким win rate.

Параметры торговли:
- Депозит: $100
- Позиция: $5 (5% от депозита)
- Плечо: 30x
- Position value: $150
"""

import json
import time
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import warnings

import numpy as np
import pandas as pd
from itertools import combinations

from src.logger import setup_logger, get_logger
from src.backtest import BacktestEngine, BacktestConfig, Signal, Direction


# === CONFIGURATION ===
DEPOSIT = 100.0
POSITION_SIZE = 5.0  # $5 per trade
LEVERAGE = 30
MARGIN_PCT = (POSITION_SIZE / DEPOSIT) * 100  # 5%

SL_PCT = 0.5  # 0.5% stop loss
TP_PCT = 1.5  # 1.5% take profit (RR = 1:3)
BREAKEVEN_WR = 0.25  # 25% for RR=1:3

TAKER_FEE = 0.04  # 0.04%
SLIPPAGE_BPS = 5


def progress(msg: str):
    """Print progress with timestamp."""
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}")
    sys.stdout.flush()


def generate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Generate features for pattern detection."""
    df = df.copy()
    
    if "datetime" not in df.columns:
        df["datetime"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    
    # === RETURNS ===
    for p in [5, 10, 20, 50]:
        df[f"ret_{p}"] = df["close"].pct_change(p) * 100  # в процентах
    
    # === TREND ===
    df["ma20"] = df["close"].rolling(20).mean()
    df["ma50"] = df["close"].rolling(50).mean()
    df["ma100"] = df["close"].rolling(100).mean()
    
    # Trend state
    df["uptrend"] = (df["ma20"] > df["ma50"]).astype(int)
    df["downtrend"] = (df["ma20"] < df["ma50"]).astype(int)
    df["strong_uptrend"] = ((df["ma20"] > df["ma50"]) & (df["ma50"] > df["ma100"])).astype(int)
    df["strong_downtrend"] = ((df["ma20"] < df["ma50"]) & (df["ma50"] < df["ma100"])).astype(int)
    
    # Price vs MA
    df["price_vs_ma20"] = ((df["close"] - df["ma20"]) / df["ma20"] * 100)
    df["price_vs_ma50"] = ((df["close"] - df["ma50"]) / df["ma50"] * 100)
    
    # === VOLATILITY ===
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift(1)).abs()
    low_close = (df["low"] - df["close"].shift(1)).abs()
    df["tr"] = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["atr14"] = df["tr"].rolling(14).mean()
    df["atr_pct"] = df["atr14"] / df["close"] * 100
    
    df["volatility"] = df["close"].pct_change().rolling(20).std() * 100
    
    # Volatility regime
    vol_20 = df["volatility"].rolling(100).quantile(0.2)
    vol_80 = df["volatility"].rolling(100).quantile(0.8)
    df["low_vol"] = (df["volatility"] < vol_20).astype(int)
    df["high_vol"] = (df["volatility"] > vol_80).astype(int)
    df["med_vol"] = ((df["volatility"] >= vol_20) & (df["volatility"] <= vol_80)).astype(int)
    
    # === RSI ===
    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta).where(delta < 0, 0).rolling(14).mean()
    rs = gain / (loss + 1e-10)
    df["rsi"] = 100 - (100 / (1 + rs))
    
    df["rsi_oversold"] = (df["rsi"] < 30).astype(int)
    df["rsi_overbought"] = (df["rsi"] > 70).astype(int)
    df["rsi_neutral"] = ((df["rsi"] >= 30) & (df["rsi"] <= 70)).astype(int)
    
    # === VOLUME ===
    df["vol_ma20"] = df["volume"].rolling(20).mean()
    df["vol_ratio"] = df["volume"] / df["vol_ma20"]
    df["vol_spike"] = (df["vol_ratio"] > 2.0).astype(int)
    df["vol_low"] = (df["vol_ratio"] < 0.5).astype(int)
    
    # === TIME ===
    df["hour"] = df["datetime"].dt.hour
    
    # Trading sessions
    df["asia"] = ((df["hour"] >= 0) & (df["hour"] < 8)).astype(int)
    df["europe"] = ((df["hour"] >= 8) & (df["hour"] < 16)).astype(int)
    df["us"] = ((df["hour"] >= 16) & (df["hour"] < 24)).astype(int)
    
    # Bad hours (from research)
    df["bad_hour"] = df["hour"].isin([2, 7, 12, 17]).astype(int)
    df["good_hour"] = df["hour"].isin([9, 23]).astype(int)
    
    # === CANDLE PATTERNS ===
    body = df["close"] - df["open"]
    range_ = df["high"] - df["low"]
    
    df["bullish_candle"] = (body > 0).astype(int)
    df["bearish_candle"] = (body < 0).astype(int)
    df["doji"] = (abs(body) < range_ * 0.1).astype(int)
    
    # Large candles
    avg_range = range_.rolling(20).mean()
    df["large_candle"] = (range_ > avg_range * 1.5).astype(int)
    
    # Consecutive candles
    df["consec_up"] = df["bullish_candle"].rolling(3).sum()
    df["consec_down"] = df["bearish_candle"].rolling(3).sum()
    
    # === MOMENTUM ===
    df["momentum_5"] = df["ret_5"]
    df["momentum_20"] = df["ret_20"]
    
    # Momentum bins
    df["strong_up_mom"] = (df["momentum_5"] > 0.5).astype(int)
    df["strong_down_mom"] = (df["momentum_5"] < -0.5).astype(int)
    
    # === BREAKOUT ===
    df["high_20"] = df["high"].rolling(20).max()
    df["low_20"] = df["low"].rolling(20).min()
    df["breakout_up"] = (df["close"] > df["high_20"].shift(1)).astype(int)
    df["breakout_down"] = (df["close"] < df["low_20"].shift(1)).astype(int)
    
    return df


def create_labels(df: pd.DataFrame, direction: str = "LONG") -> pd.DataFrame:
    """Create target labels for specified direction."""
    df = df.copy()
    n = len(df)
    closes = df["close"].values
    highs = df["high"].values
    lows = df["low"].values
    
    target = np.full(n, np.nan)
    max_bars = 500
    
    is_long = direction == "LONG"
    
    for i in range(100, n - max_bars):
        entry = closes[i]
        
        if is_long:
            sl = entry * (1 - SL_PCT / 100)
            tp = entry * (1 + TP_PCT / 100)
            for j in range(1, max_bars):
                if lows[i + j] <= sl:
                    target[i] = 0
                    break
                if highs[i + j] >= tp:
                    target[i] = 1
                    break
        else:  # SHORT
            sl = entry * (1 + SL_PCT / 100)
            tp = entry * (1 - TP_PCT / 100)
            for j in range(1, max_bars):
                if highs[i + j] >= sl:
                    target[i] = 0
                    break
                if lows[i + j] <= tp:
                    target[i] = 1
                    break
    
    df[f"target_{direction.lower()}"] = target
    return df


def find_patterns(df: pd.DataFrame, direction: str, min_samples: int = 50) -> List[Dict]:
    """Find patterns with high win rate."""
    
    target_col = f"target_{direction.lower()}"
    df_valid = df[df[target_col].notna()].copy()
    
    # Pattern conditions (binary)
    conditions = {
        # Trend
        "uptrend": "uptrend == 1",
        "downtrend": "downtrend == 1",
        "strong_uptrend": "strong_uptrend == 1",
        "strong_downtrend": "strong_downtrend == 1",
        
        # Volatility
        "low_vol": "low_vol == 1",
        "med_vol": "med_vol == 1",
        "high_vol": "high_vol == 1",
        
        # RSI
        "rsi_oversold": "rsi_oversold == 1",
        "rsi_overbought": "rsi_overbought == 1",
        
        # Volume
        "vol_spike": "vol_spike == 1",
        
        # Time
        "asia": "asia == 1",
        "europe": "europe == 1",
        "us": "us == 1",
        "good_hour": "good_hour == 1",
        "no_bad_hour": "bad_hour == 0",
        
        # Candles
        "bullish": "bullish_candle == 1",
        "bearish": "bearish_candle == 1",
        "large_candle": "large_candle == 1",
        "consec_up_3": "consec_up >= 3",
        "consec_down_3": "consec_down >= 3",
        
        # Momentum
        "strong_up_mom": "strong_up_mom == 1",
        "strong_down_mom": "strong_down_mom == 1",
        
        # Breakout
        "breakout_up": "breakout_up == 1",
        "breakout_down": "breakout_down == 1",
        
        # Price vs MA
        "price_above_ma20": "price_vs_ma20 > 0",
        "price_below_ma20": "price_vs_ma20 < 0",
        "price_above_ma50": "price_vs_ma50 > 0",
        "price_below_ma50": "price_vs_ma50 < 0",
    }
    
    # For LONG: look for bullish patterns
    # For SHORT: look for bearish patterns
    if direction == "LONG":
        relevant_conditions = [
            "uptrend", "strong_uptrend", "rsi_oversold", "good_hour", "no_bad_hour",
            "med_vol", "bullish", "consec_up_3", "strong_up_mom", "breakout_up",
            "price_above_ma20", "price_above_ma50", "vol_spike", "asia", "europe", "us"
        ]
    else:  # SHORT
        relevant_conditions = [
            "downtrend", "strong_downtrend", "rsi_overbought", "good_hour", "no_bad_hour",
            "med_vol", "bearish", "consec_down_3", "strong_down_mom", "breakout_down",
            "price_below_ma20", "price_below_ma50", "vol_spike", "asia", "europe", "us"
        ]
    
    found_patterns = []
    
    # Single conditions
    progress(f"Testing single conditions for {direction}...")
    for cond_name in relevant_conditions:
        if cond_name not in conditions:
            continue
        try:
            subset = df_valid.query(conditions[cond_name])
            if len(subset) >= min_samples:
                wr = subset[target_col].mean()
                if wr > BREAKEVEN_WR:
                    found_patterns.append({
                        "pattern": cond_name,
                        "conditions": [cond_name],
                        "samples": len(subset),
                        "win_rate": wr,
                        "edge": wr - BREAKEVEN_WR
                    })
        except:
            pass
    
    # Two-condition combinations
    progress(f"Testing 2-condition combos for {direction}...")
    for c1, c2 in combinations(relevant_conditions, 2):
        if c1 not in conditions or c2 not in conditions:
            continue
        try:
            query = f"({conditions[c1]}) and ({conditions[c2]})"
            subset = df_valid.query(query)
            if len(subset) >= min_samples:
                wr = subset[target_col].mean()
                if wr > BREAKEVEN_WR + 0.05:  # Need higher threshold for combos
                    found_patterns.append({
                        "pattern": f"{c1} + {c2}",
                        "conditions": [c1, c2],
                        "samples": len(subset),
                        "win_rate": wr,
                        "edge": wr - BREAKEVEN_WR
                    })
        except:
            pass
    
    # Three-condition combinations (top performers only)
    progress(f"Testing 3-condition combos for {direction}...")
    top_singles = [p["conditions"][0] for p in found_patterns if len(p["conditions"]) == 1][:10]
    
    for c1, c2, c3 in combinations(top_singles, 3):
        try:
            query = f"({conditions[c1]}) and ({conditions[c2]}) and ({conditions[c3]})"
            subset = df_valid.query(query)
            if len(subset) >= min_samples // 2:  # Lower threshold
                wr = subset[target_col].mean()
                if wr > BREAKEVEN_WR + 0.08:
                    found_patterns.append({
                        "pattern": f"{c1} + {c2} + {c3}",
                        "conditions": [c1, c2, c3],
                        "samples": len(subset),
                        "win_rate": wr,
                        "edge": wr - BREAKEVEN_WR
                    })
        except:
            pass
    
    # Sort by edge * sqrt(samples) (significance)
    for p in found_patterns:
        p["score"] = p["edge"] * np.sqrt(p["samples"])
    
    found_patterns.sort(key=lambda x: x["score"], reverse=True)
    
    return found_patterns


def backtest_pattern(
    df: pd.DataFrame,
    pattern: Dict,
    direction: str,
    conditions_dict: Dict[str, str]
) -> Dict:
    """Backtest a specific pattern."""
    
    # Build query
    query_parts = []
    for cond_name in pattern["conditions"]:
        if cond_name in conditions_dict:
            query_parts.append(f"({conditions_dict[cond_name]})")
    
    if not query_parts:
        return None
    
    query = " and ".join(query_parts)
    
    df = df.copy().reset_index(drop=True)
    
    # Mark signals
    try:
        signal_mask = df.eval(query).fillna(False)
    except:
        return None
    
    df["_signal"] = signal_mask.astype(int)
    
    dir_enum = Direction.LONG if direction == "LONG" else Direction.SHORT
    
    def signal_gen(data, idx):
        if idx >= len(df):
            return None
        if df.iloc[idx]["_signal"] == 1:
            ts = int(df.iloc[idx]["open_time"])
            return Signal(timestamp=ts, direction=dir_enum, sl_distance_pct=SL_PCT)
        return None
    
    config = BacktestConfig(
        initial_capital=DEPOSIT,
        margin_per_trade_pct=MARGIN_PCT,
        leverage=LEVERAGE,
        taker_fee_pct=TAKER_FEE,
        slippage_bps=SLIPPAGE_BPS
    )
    
    engine = BacktestEngine(config)
    result = engine.run(df, signal_gen)
    
    return {
        "pattern": pattern["pattern"],
        "direction": direction,
        "pnl": result.total_pnl,
        "return_pct": result.return_pct * 100,
        "win_rate": result.win_rate,
        "trades": result.total_trades,
        "profit_factor": result.profit_factor,
        "max_dd": result.max_drawdown_pct * 100,
        "final_equity": result.final_equity,
        "trades_list": result.trades
    }


def main():
    """Main pattern finding pipeline."""
    
    run_id = f"patterns_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = Path("runs") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    
    progress("=" * 60)
    progress("PATTERN FINDER - Finding repeating patterns")
    progress("=" * 60)
    progress(f"Deposit: ${DEPOSIT}, Position: ${POSITION_SIZE}, Leverage: {LEVERAGE}x")
    progress(f"SL: {SL_PCT}%, TP: {TP_PCT}%, Breakeven WR: {BREAKEVEN_WR*100}%")
    progress("=" * 60)
    
    # Load data
    progress("Loading data...")
    import glob
    files = glob.glob("dataset/ETHUSDT_1m_*.parquet")
    if not files:
        progress("ERROR: No data!")
        return
    
    df = pd.read_parquet(files[0])
    progress(f"Loaded {len(df):,} bars")
    
    # Use 3 months for pattern finding, 1 month for validation
    # ~44640 bars per month
    train_bars = 3 * 44640
    test_bars = 1 * 44640
    
    if len(df) < train_bars + test_bars:
        train_bars = int(len(df) * 0.75)
        test_bars = len(df) - train_bars
    
    df_train = df.iloc[:train_bars].copy()
    df_test = df.iloc[train_bars:train_bars + test_bars].copy()
    
    progress(f"Train: {len(df_train):,} bars, Test: {len(df_test):,} bars")
    
    # Generate features
    progress("Generating features...")
    df_train = generate_features(df_train)
    df_test = generate_features(df_test)
    
    # Create labels
    progress("Creating labels (LONG)...")
    df_train = create_labels(df_train, "LONG")
    df_test = create_labels(df_test, "LONG")
    
    progress("Creating labels (SHORT)...")
    df_train = create_labels(df_train, "SHORT")
    df_test = create_labels(df_test, "SHORT")
    
    # Statistics
    for direction in ["LONG", "SHORT"]:
        col = f"target_{direction.lower()}"
        valid = df_train[col].notna().sum()
        wins = (df_train[col] == 1).sum()
        progress(f"Train {direction}: {wins}/{valid} ({wins/valid*100:.1f}% WR)")
    
    # Find patterns
    all_patterns = []
    
    for direction in ["LONG", "SHORT"]:
        progress(f"\n{'='*40}")
        progress(f"Finding patterns for {direction}...")
        progress(f"{'='*40}")
        
        patterns = find_patterns(df_train, direction, min_samples=30)
        
        progress(f"Found {len(patterns)} patterns with WR > {BREAKEVEN_WR*100}%")
        
        # Show top 10
        for i, p in enumerate(patterns[:10]):
            progress(f"  {i+1}. {p['pattern']}: WR={p['win_rate']*100:.1f}%, samples={p['samples']}, edge={p['edge']*100:+.1f}%")
        
        for p in patterns:
            p["direction"] = direction
        all_patterns.extend(patterns)
    
    # Validate top patterns on test set
    progress(f"\n{'='*60}")
    progress("VALIDATION on test period")
    progress(f"{'='*60}")
    
    conditions_dict = {
        "uptrend": "uptrend == 1",
        "downtrend": "downtrend == 1",
        "strong_uptrend": "strong_uptrend == 1",
        "strong_downtrend": "strong_downtrend == 1",
        "low_vol": "low_vol == 1",
        "med_vol": "med_vol == 1",
        "high_vol": "high_vol == 1",
        "rsi_oversold": "rsi_oversold == 1",
        "rsi_overbought": "rsi_overbought == 1",
        "vol_spike": "vol_spike == 1",
        "asia": "asia == 1",
        "europe": "europe == 1",
        "us": "us == 1",
        "good_hour": "good_hour == 1",
        "no_bad_hour": "bad_hour == 0",
        "bullish": "bullish_candle == 1",
        "bearish": "bearish_candle == 1",
        "large_candle": "large_candle == 1",
        "consec_up_3": "consec_up >= 3",
        "consec_down_3": "consec_down >= 3",
        "strong_up_mom": "strong_up_mom == 1",
        "strong_down_mom": "strong_down_mom == 1",
        "breakout_up": "breakout_up == 1",
        "breakout_down": "breakout_down == 1",
        "price_above_ma20": "price_vs_ma20 > 0",
        "price_below_ma20": "price_vs_ma20 < 0",
        "price_above_ma50": "price_vs_ma50 > 0",
        "price_below_ma50": "price_vs_ma50 < 0",
    }
    
    validated_results = []
    
    # Test top 20 patterns
    top_patterns = sorted(all_patterns, key=lambda x: x["score"], reverse=True)[:20]
    
    for i, pattern in enumerate(top_patterns):
        direction = pattern["direction"]
        
        # Check WR on test set first
        target_col = f"target_{direction.lower()}"
        df_test_valid = df_test[df_test[target_col].notna()].copy()
        
        query_parts = [f"({conditions_dict[c]})" for c in pattern["conditions"] if c in conditions_dict]
        if not query_parts:
            continue
        query = " and ".join(query_parts)
        
        try:
            test_subset = df_test_valid.query(query)
            if len(test_subset) < 10:
                continue
            test_wr = test_subset[target_col].mean()
        except:
            continue
        
        # Backtest
        bt_result = backtest_pattern(df_test, pattern, direction, conditions_dict)
        if bt_result is None:
            continue
        
        bt_result["train_wr"] = pattern["win_rate"]
        bt_result["test_wr"] = test_wr
        bt_result["train_samples"] = pattern["samples"]
        bt_result["test_samples"] = len(test_subset)
        
        validated_results.append(bt_result)
        
        status = "[OK]" if bt_result["pnl"] > 0 else "[X]"
        progress(f"{status} {pattern['pattern']} ({direction}): Train WR={pattern['win_rate']*100:.1f}%, Test WR={test_wr*100:.1f}%, PnL=${bt_result['pnl']:.2f}")
    
    # Sort by PnL
    validated_results.sort(key=lambda x: x["pnl"], reverse=True)
    
    # === FINAL RESULTS ===
    progress(f"\n{'='*60}")
    progress("FINAL RESULTS")
    progress(f"{'='*60}")
    
    profitable = [r for r in validated_results if r["pnl"] > 0]
    
    if profitable:
        progress(f"\n[OK] FOUND {len(profitable)} PROFITABLE PATTERNS!\n")
        
        for i, r in enumerate(profitable[:5]):
            progress(f"\n--- Pattern #{i+1}: {r['pattern']} ({r['direction']}) ---")
            progress(f"  Train WR: {r['train_wr']*100:.1f}% ({r['train_samples']} samples)")
            progress(f"  Test WR:  {r['test_wr']*100:.1f}% ({r['test_samples']} samples)")
            progress(f"  Trades:   {r['trades']}")
            progress(f"  Win Rate: {r['win_rate']*100:.1f}%")
            progress(f"  PnL:      ${r['pnl']:+.2f}")
            progress(f"  Return:   {r['return_pct']:+.2f}%")
            progress(f"  Max DD:   {r['max_dd']:.2f}%")
            progress(f"  Final:    ${r['final_equity']:.2f}")
    else:
        progress("\n[X] No profitable patterns found")
        progress("\nBest patterns (by minimum loss):")
        for i, r in enumerate(validated_results[:5]):
            progress(f"  {i+1}. {r['pattern']} ({r['direction']}): PnL=${r['pnl']:.2f}, WR={r['win_rate']*100:.1f}%")
    
    # Save results
    results_data = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": {
            "deposit": DEPOSIT,
            "position_size": POSITION_SIZE,
            "leverage": LEVERAGE,
            "sl_pct": SL_PCT,
            "tp_pct": TP_PCT,
            "train_bars": len(df_train),
            "test_bars": len(df_test)
        },
        "patterns_found": len(all_patterns),
        "profitable_patterns": len(profitable),
        "results": [{k: v for k, v in r.items() if k != "trades_list"} for r in validated_results]
    }
    
    with open(run_dir / "results.json", "w") as f:
        json.dump(results_data, f, indent=2, default=str)
    
    # Save best pattern trades
    if profitable:
        best = profitable[0]
        if best.get("trades_list"):
            trades_df = pd.DataFrame([t.to_dict() for t in best["trades_list"]])
            trades_df.to_csv(run_dir / "best_pattern_trades.csv", index=False)
    
    progress(f"\nResults saved to: {run_dir}")
    progress("=" * 60)
    
    return results_data


if __name__ == "__main__":
    import logging
    for h in logging.root.handlers[:]:
        logging.root.removeHandler(h)
    setup_logger("crypto_ml", level="WARNING", log_format="text")
    
    main()
