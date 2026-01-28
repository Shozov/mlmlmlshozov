"""
Fast Pattern Search - optimized version.
Deposit: $100, Position: $5, Leverage: 30x
"""

import json
import time
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from src.backtest import BacktestEngine, BacktestConfig, Signal, Direction

DEPOSIT = 100.0
POSITION_SIZE = 5.0
LEVERAGE = 30
SL_PCT = 0.5
TP_PCT = 1.5

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")
    sys.stdout.flush()


def features(df):
    df = df.copy()
    df["datetime"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    
    # Trend
    df["ma20"] = df["close"].rolling(20).mean()
    df["ma50"] = df["close"].rolling(50).mean()
    df["ma100"] = df["close"].rolling(100).mean()
    df["downtrend"] = ((df["ma20"] < df["ma50"]) & (df["ma50"] < df["ma100"])).astype(int)
    df["uptrend"] = ((df["ma20"] > df["ma50"]) & (df["ma50"] > df["ma100"])).astype(int)
    
    # RSI
    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta).where(delta < 0, 0).rolling(14).mean()
    df["rsi"] = 100 - (100 / (1 + gain / (loss + 1e-10)))
    df["rsi_oversold"] = (df["rsi"] < 30).astype(int)
    df["rsi_overbought"] = (df["rsi"] > 70).astype(int)
    
    # Vol
    df["vol_ma"] = df["volume"].rolling(20).mean()
    df["vol_spike"] = (df["volume"] > df["vol_ma"] * 1.5).astype(int)
    
    # Time
    df["hour"] = df["datetime"].dt.hour
    df["asia"] = ((df["hour"] >= 0) & (df["hour"] < 8)).astype(int)
    df["europe"] = ((df["hour"] >= 8) & (df["hour"] < 16)).astype(int)
    
    # Candle
    df["bearish"] = (df["close"] < df["open"]).astype(int)
    df["bullish"] = (df["close"] > df["open"]).astype(int)
    
    # Momentum
    df["ret5"] = df["close"].pct_change(5)
    df["strong_down"] = (df["ret5"] < -0.005).astype(int)
    df["strong_up"] = (df["ret5"] > 0.005).astype(int)
    
    return df


def labels(df, direction):
    n = len(df)
    closes = df["close"].values
    highs = df["high"].values
    lows = df["low"].values
    target = np.full(n, np.nan)
    
    is_long = direction == "LONG"
    max_bars = 300
    
    for i in range(100, n - max_bars):
        entry = closes[i]
        if is_long:
            sl, tp = entry * 0.995, entry * 1.015
            for j in range(1, max_bars):
                if lows[i+j] <= sl:
                    target[i] = 0
                    break
                if highs[i+j] >= tp:
                    target[i] = 1
                    break
        else:
            sl, tp = entry * 1.005, entry * 0.985
            for j in range(1, max_bars):
                if highs[i+j] >= sl:
                    target[i] = 0
                    break
                if lows[i+j] <= tp:
                    target[i] = 1
                    break
        
        if i % 20000 == 0:
            log(f"Labeling {direction}: {i}/{n}")
    
    df[f"target_{direction.lower()}"] = target
    return df


def find_best_patterns(df, direction):
    """Find patterns with highest win rate."""
    target_col = f"target_{direction.lower()}"
    df_valid = df[df[target_col].notna()].copy()
    
    # Pattern definitions
    patterns = []
    
    # Test single conditions
    conds = {
        "downtrend": df_valid["downtrend"] == 1,
        "uptrend": df_valid["uptrend"] == 1,
        "rsi_oversold": df_valid["rsi_oversold"] == 1,
        "rsi_overbought": df_valid["rsi_overbought"] == 1,
        "vol_spike": df_valid["vol_spike"] == 1,
        "asia": df_valid["asia"] == 1,
        "europe": df_valid["europe"] == 1,
        "bearish": df_valid["bearish"] == 1,
        "bullish": df_valid["bullish"] == 1,
        "strong_down": df_valid["strong_down"] == 1,
        "strong_up": df_valid["strong_up"] == 1,
    }
    
    for name, mask in conds.items():
        subset = df_valid[mask]
        if len(subset) >= 30:
            wr = subset[target_col].mean()
            patterns.append({
                "name": name,
                "mask_func": lambda d, n=name: d[n] == 1,
                "samples": len(subset),
                "wr": wr
            })
    
    # Test combinations
    combo_list = [
        ("downtrend", "asia"),
        ("downtrend", "rsi_overbought"),
        ("downtrend", "bearish"),
        ("downtrend", "strong_down"),
        ("downtrend", "vol_spike"),
        ("uptrend", "rsi_oversold"),
        ("uptrend", "bullish"),
        ("uptrend", "asia"),
        ("asia", "vol_spike"),
        ("europe", "vol_spike"),
    ]
    
    for c1, c2 in combo_list:
        if c1 in conds and c2 in conds:
            mask = conds[c1] & conds[c2]
            subset = df_valid[mask]
            if len(subset) >= 20:
                wr = subset[target_col].mean()
                patterns.append({
                    "name": f"{c1}+{c2}",
                    "mask_func": lambda d, a=c1, b=c2: (d[a] == 1) & (d[b] == 1),
                    "samples": len(subset),
                    "wr": wr
                })
    
    # Sort by WR
    patterns.sort(key=lambda x: x["wr"], reverse=True)
    return patterns


def backtest_pattern(df, pattern_name, direction):
    """Run backtest for a pattern."""
    df = df.copy().reset_index(drop=True)
    
    # Create signal mask
    if "+" in pattern_name:
        parts = pattern_name.split("+")
        mask = (df[parts[0]] == 1)
        for p in parts[1:]:
            mask = mask & (df[p] == 1)
    else:
        mask = df[pattern_name] == 1
    
    df["_signal"] = mask.astype(int)
    
    dir_enum = Direction.LONG if direction == "LONG" else Direction.SHORT
    
    def signal_gen(data, idx):
        if idx >= len(df) or df.iloc[idx]["_signal"] != 1:
            return None
        ts = int(df.iloc[idx]["open_time"])
        return Signal(timestamp=ts, direction=dir_enum, sl_distance_pct=SL_PCT)
    
    config = BacktestConfig(
        initial_capital=DEPOSIT,
        margin_per_trade_pct=(POSITION_SIZE/DEPOSIT)*100,
        leverage=LEVERAGE,
        taker_fee_pct=0.04,
        slippage_bps=5
    )
    
    engine = BacktestEngine(config)
    result = engine.run(df, signal_gen)
    
    return {
        "pnl": result.total_pnl,
        "return": result.return_pct * 100,
        "wr": result.win_rate,
        "trades": result.total_trades,
        "pf": result.profit_factor,
        "dd": result.max_drawdown_pct * 100,
        "final": result.final_equity
    }


def main():
    log("=" * 60)
    log("FAST PATTERN SEARCH")
    log(f"Deposit: ${DEPOSIT}, Position: ${POSITION_SIZE}, Leverage: {LEVERAGE}x")
    log("=" * 60)
    
    # Load data
    import glob
    files = glob.glob("dataset/ETHUSDT_1m_*.parquet")
    if not files:
        log("ERROR: No data!")
        return
    
    df = pd.read_parquet(files[0])
    log(f"Loaded {len(df):,} bars")
    
    # Use 2 months train, 1 month test
    train_size = 2 * 44640
    test_size = 44640
    
    df_train = df.iloc[:train_size].copy()
    df_test = df.iloc[train_size:train_size+test_size].copy()
    
    log(f"Train: {len(df_train):,}, Test: {len(df_test):,}")
    
    # Features
    log("Generating features...")
    df_train = features(df_train)
    df_test = features(df_test)
    
    # Labels
    log("Creating labels...")
    df_train = labels(df_train, "LONG")
    df_train = labels(df_train, "SHORT")
    df_test = labels(df_test, "LONG")
    df_test = labels(df_test, "SHORT")
    
    # Stats
    for d in ["LONG", "SHORT"]:
        col = f"target_{d.lower()}"
        v = df_train[col].notna().sum()
        w = (df_train[col] == 1).sum()
        log(f"Train {d}: {w}/{v} ({w/v*100:.1f}% baseline WR)")
    
    # Find patterns
    all_results = []
    
    for direction in ["LONG", "SHORT"]:
        log(f"\n{'='*40}")
        log(f"Finding patterns for {direction}...")
        
        patterns = find_best_patterns(df_train, direction)
        
        log(f"Top patterns on TRAIN:")
        for p in patterns[:5]:
            log(f"  {p['name']}: WR={p['wr']*100:.1f}%, n={p['samples']}")
        
        # Validate on test
        log(f"\nValidating on TEST...")
        
        for p in patterns[:10]:
            if p["wr"] < 0.25:  # Skip if below breakeven
                continue
            
            # Check WR on test
            target_col = f"target_{direction.lower()}"
            df_test_valid = df_test[df_test[target_col].notna()].copy()
            
            if "+" in p["name"]:
                parts = p["name"].split("+")
                mask = (df_test_valid[parts[0]] == 1)
                for pt in parts[1:]:
                    mask = mask & (df_test_valid[pt] == 1)
            else:
                mask = df_test_valid[p["name"]] == 1
            
            test_subset = df_test_valid[mask]
            if len(test_subset) < 10:
                continue
            
            test_wr = test_subset[target_col].mean()
            
            # Backtest
            bt = backtest_pattern(df_test, p["name"], direction)
            
            status = "[OK]" if bt["pnl"] > 0 else "[X]"
            log(f"{status} {p['name']}: Train={p['wr']*100:.1f}%, Test={test_wr*100:.1f}%, PnL=${bt['pnl']:.2f}, Trades={bt['trades']}")
            
            all_results.append({
                "pattern": p["name"],
                "direction": direction,
                "train_wr": p["wr"],
                "test_wr": test_wr,
                "train_samples": p["samples"],
                "test_samples": len(test_subset),
                **bt
            })
    
    # Sort by PnL
    all_results.sort(key=lambda x: x["pnl"], reverse=True)
    
    # Final results
    log("\n" + "=" * 60)
    log("FINAL RESULTS")
    log("=" * 60)
    
    profitable = [r for r in all_results if r["pnl"] > 0]
    
    if profitable:
        log(f"\n[OK] FOUND {len(profitable)} PROFITABLE PATTERNS!\n")
        
        for i, r in enumerate(profitable[:5]):
            log(f"\n--- #{i+1}: {r['pattern']} ({r['direction']}) ---")
            log(f"  Train WR: {r['train_wr']*100:.1f}% ({r['train_samples']} samples)")
            log(f"  Test WR:  {r['test_wr']*100:.1f}% ({r['test_samples']} samples)")
            log(f"  Trades:   {r['trades']}")
            log(f"  Backtest WR: {r['wr']*100:.1f}%")
            log(f"  PnL:      ${r['pnl']:+.2f}")
            log(f"  Return:   {r['return']:+.2f}%")
            log(f"  Max DD:   {r['dd']:.1f}%")
            log(f"  Final:    ${r['final']:.2f}")
    else:
        log("\n[X] No profitable patterns found")
        log("\nBest patterns by minimum loss:")
        for r in all_results[:5]:
            log(f"  {r['pattern']} ({r['direction']}): PnL=${r['pnl']:.2f}, WR={r['wr']*100:.1f}%")
    
    # Save
    run_dir = Path("runs/fast_patterns")
    run_dir.mkdir(parents=True, exist_ok=True)
    
    with open(run_dir / "results.json", "w") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "profitable_count": len(profitable),
            "results": all_results
        }, f, indent=2, default=str)
    
    log(f"\nSaved to {run_dir}")
    log("=" * 60)


if __name__ == "__main__":
    from src.logger import setup_logger
    import logging
    for h in logging.root.handlers[:]:
        logging.root.removeHandler(h)
    setup_logger("crypto_ml", level="WARNING", log_format="text")
    main()
