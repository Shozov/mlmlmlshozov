"""
SHORT Pattern Finder - simplified.
Train: 1 month, Test: random days
"""

import json
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import random

# Parameters
DEPOSIT = 100.0
POSITION = 5.0
LEVERAGE = 30
SL_PCT = 0.5
TP_PCT = 1.5  # RR=1:3, breakeven=25%


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")
    sys.stdout.flush()


def add_features(df):
    df = df.copy()
    df["datetime"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    
    # Trend
    df["ma20"] = df["close"].rolling(20).mean()
    df["ma50"] = df["close"].rolling(50).mean()
    df["downtrend"] = (df["ma20"] < df["ma50"]).astype(int)
    
    # RSI
    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta).where(delta < 0, 0).rolling(14).mean()
    df["rsi"] = 100 - (100 / (1 + gain / (loss + 1e-10)))
    df["rsi_high"] = (df["rsi"] > 70).astype(int)
    df["rsi_mid"] = ((df["rsi"] >= 40) & (df["rsi"] <= 60)).astype(int)
    
    # Volume
    df["vol_ma"] = df["volume"].rolling(20).mean()
    df["vol_high"] = (df["volume"] > df["vol_ma"] * 1.5).astype(int)
    
    # Time
    df["hour"] = df["datetime"].dt.hour
    df["asia"] = ((df["hour"] >= 0) & (df["hour"] < 8)).astype(int)
    df["europe"] = ((df["hour"] >= 8) & (df["hour"] < 16)).astype(int)
    df["us"] = ((df["hour"] >= 16) & (df["hour"] < 24)).astype(int)
    
    # Candle
    df["bearish"] = (df["close"] < df["open"]).astype(int)
    df["big_bear"] = ((df["close"] < df["open"]) & 
                      ((df["open"] - df["close"]) > df["close"].rolling(20).std())).astype(int)
    
    # Momentum
    df["ret5"] = df["close"].pct_change(5) * 100
    df["falling"] = (df["ret5"] < -0.3).astype(int)
    df["rising"] = (df["ret5"] > 0.3).astype(int)
    
    # Price position
    df["below_ma20"] = (df["close"] < df["ma20"]).astype(int)
    df["below_ma50"] = (df["close"] < df["ma50"]).astype(int)
    
    return df


def label_short(df, sl=0.5, tp=1.5, max_bars=300):
    """Label SHORT trades: 1=TP hit, 0=SL hit"""
    n = len(df)
    closes = df["close"].values
    highs = df["high"].values
    lows = df["low"].values
    
    target = np.full(n, np.nan)
    
    for i in range(50, n - max_bars):
        entry = closes[i]
        sl_price = entry * (1 + sl / 100)
        tp_price = entry * (1 - tp / 100)
        
        for j in range(1, max_bars):
            if highs[i + j] >= sl_price:
                target[i] = 0
                break
            if lows[i + j] <= tp_price:
                target[i] = 1
                break
    
    df["target"] = target
    return df


def find_patterns(df):
    """Find SHORT patterns with high win rate."""
    dv = df[df["target"].notna()].copy()
    baseline_wr = dv["target"].mean()
    
    results = []
    
    # Single conditions
    conds = {
        "downtrend": dv["downtrend"] == 1,
        "rsi_high": dv["rsi_high"] == 1,
        "rsi_mid": dv["rsi_mid"] == 1,
        "vol_high": dv["vol_high"] == 1,
        "asia": dv["asia"] == 1,
        "europe": dv["europe"] == 1,
        "us": dv["us"] == 1,
        "bearish": dv["bearish"] == 1,
        "big_bear": dv["big_bear"] == 1,
        "falling": dv["falling"] == 1,
        "rising": dv["rising"] == 1,
        "below_ma20": dv["below_ma20"] == 1,
        "below_ma50": dv["below_ma50"] == 1,
    }
    
    for name, mask in conds.items():
        sub = dv[mask]
        if len(sub) >= 100:
            wr = sub["target"].mean()
            edge = wr - baseline_wr
            if edge > 0.02:  # At least 2% edge
                results.append({
                    "pattern": name,
                    "wr": wr,
                    "n": len(sub),
                    "edge": edge
                })
    
    # Combinations
    combos = [
        ("downtrend", "asia"),
        ("downtrend", "europe"),
        ("downtrend", "bearish"),
        ("downtrend", "vol_high"),
        ("downtrend", "falling"),
        ("downtrend", "below_ma50"),
        ("below_ma20", "bearish"),
        ("below_ma20", "asia"),
        ("below_ma50", "bearish"),
        ("rsi_high", "bearish"),
        ("falling", "bearish"),
        ("falling", "vol_high"),
        ("rising", "rsi_high"),  # Reversal after rise
        ("big_bear", "downtrend"),
        ("big_bear", "vol_high"),
    ]
    
    for c1, c2 in combos:
        mask = conds[c1] & conds[c2]
        sub = dv[mask]
        if len(sub) >= 50:
            wr = sub["target"].mean()
            edge = wr - baseline_wr
            if edge > 0.03:  # Higher threshold for combos
                results.append({
                    "pattern": f"{c1}+{c2}",
                    "wr": wr,
                    "n": len(sub),
                    "edge": edge
                })
    
    results.sort(key=lambda x: x["wr"], reverse=True)
    return results, baseline_wr


def test_on_days(df, pattern, num_days=5):
    """Test pattern on random days."""
    # Get unique days
    df["date"] = df["datetime"].dt.date
    unique_days = df["date"].unique()
    
    if len(unique_days) < num_days + 5:
        test_days = unique_days[-num_days:]
    else:
        # Random sample from second half
        half = len(unique_days) // 2
        test_days = random.sample(list(unique_days[half:]), num_days)
    
    results = []
    
    for day in test_days:
        day_df = df[df["date"] == day].copy()
        if len(day_df) < 100:
            continue
        
        # Apply pattern mask
        if "+" in pattern:
            parts = pattern.split("+")
            mask = (day_df[parts[0]] == 1)
            for p in parts[1:]:
                mask = mask & (day_df[p] == 1)
        else:
            mask = day_df[pattern] == 1
        
        signals = mask.sum()
        if signals == 0:
            continue
        
        # Check outcomes
        day_valid = day_df[day_df["target"].notna() & mask]
        if len(day_valid) == 0:
            continue
        
        wins = (day_valid["target"] == 1).sum()
        total = len(day_valid)
        wr = wins / total if total > 0 else 0
        
        results.append({
            "day": str(day),
            "signals": signals,
            "trades": total,
            "wins": wins,
            "wr": wr
        })
    
    return results


def main():
    log("=" * 50)
    log("SHORT PATTERN FINDER")
    log(f"SL={SL_PCT}%, TP={TP_PCT}% (RR=1:3)")
    log("=" * 50)
    
    # Load data
    import glob
    files = glob.glob("dataset/ETHUSDT_1m_*.parquet")
    if not files:
        log("No data!")
        return
    
    df = pd.read_parquet(files[0])
    log(f"Total: {len(df):,} bars")
    
    # 1 month = ~44640 bars
    train_df = df.iloc[:44640].copy()
    test_df = df.iloc[44640:].copy()
    
    log(f"Train: {len(train_df):,} bars (1 month)")
    log(f"Test pool: {len(test_df):,} bars")
    
    # Add features
    log("Adding features...")
    train_df = add_features(train_df)
    test_df = add_features(test_df)
    
    # Label
    log("Creating labels...")
    train_df = label_short(train_df, SL_PCT, TP_PCT)
    test_df = label_short(test_df, SL_PCT, TP_PCT)
    
    valid = train_df["target"].notna().sum()
    wins = (train_df["target"] == 1).sum()
    log(f"Train baseline: {wins}/{valid} = {wins/valid*100:.1f}% WR")
    
    # Find patterns
    log("\nFinding patterns...")
    patterns, baseline = find_patterns(train_df)
    
    log(f"\nFound {len(patterns)} patterns with edge > baseline")
    log(f"Baseline WR: {baseline*100:.1f}%")
    log("\nTop patterns on TRAIN:")
    
    for i, p in enumerate(patterns[:10]):
        log(f"  {i+1}. {p['pattern']}: WR={p['wr']*100:.1f}% (n={p['n']}, edge=+{p['edge']*100:.1f}%)")
    
    # Test on random days
    log("\n" + "=" * 50)
    log("TESTING ON RANDOM DAYS")
    log("=" * 50)
    
    final_results = []
    
    for p in patterns[:5]:
        pattern = p["pattern"]
        log(f"\n--- {pattern} ---")
        
        day_results = test_on_days(test_df, pattern, num_days=7)
        
        if not day_results:
            log("  No trades on test days")
            continue
        
        total_wins = sum(r["wins"] for r in day_results)
        total_trades = sum(r["trades"] for r in day_results)
        avg_wr = total_wins / total_trades if total_trades > 0 else 0
        
        log(f"  Days tested: {len(day_results)}")
        for r in day_results:
            status = "+" if r["wr"] >= 0.25 else "-"
            log(f"    {status} {r['day']}: {r['wins']}/{r['trades']} = {r['wr']*100:.0f}%")
        
        log(f"  TOTAL: {total_wins}/{total_trades} = {avg_wr*100:.1f}% WR")
        
        # Calculate approximate PnL
        # Win: +$5 * 30 * 1.5% - fees = ~$2.25 - $0.12 = $2.13
        # Loss: -$5 * 30 * 0.5% - fees = -$0.75 - $0.12 = -$0.87
        win_pnl = POSITION * LEVERAGE * (TP_PCT / 100) - POSITION * LEVERAGE * 0.0008
        loss_pnl = -POSITION * LEVERAGE * (SL_PCT / 100) - POSITION * LEVERAGE * 0.0008
        
        expected_pnl = total_wins * win_pnl + (total_trades - total_wins) * loss_pnl
        
        log(f"  Estimated PnL: ${expected_pnl:.2f}")
        
        final_results.append({
            "pattern": pattern,
            "train_wr": p["wr"],
            "test_wr": avg_wr,
            "test_trades": total_trades,
            "test_wins": total_wins,
            "estimated_pnl": expected_pnl,
            "days": day_results
        })
    
    # Summary
    log("\n" + "=" * 50)
    log("SUMMARY")
    log("=" * 50)
    
    profitable = [r for r in final_results if r["estimated_pnl"] > 0]
    
    if profitable:
        log(f"\n*** {len(profitable)} PROFITABLE PATTERNS ***\n")
        for r in profitable:
            log(f"  {r['pattern']}:")
            log(f"    Train WR: {r['train_wr']*100:.1f}%")
            log(f"    Test WR:  {r['test_wr']*100:.1f}%")
            log(f"    Trades:   {r['test_trades']}")
            log(f"    Est. PnL: ${r['estimated_pnl']:.2f}")
    else:
        log("\nNo profitable patterns found.")
        if final_results:
            best = max(final_results, key=lambda x: x["test_wr"])
            log(f"Best: {best['pattern']} with {best['test_wr']*100:.1f}% WR")
    
    # Save
    run_dir = Path("runs/short_patterns")
    run_dir.mkdir(parents=True, exist_ok=True)
    
    with open(run_dir / "results.json", "w") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "baseline_wr": baseline,
            "patterns": final_results
        }, f, indent=2, default=str)
    
    log(f"\nSaved to {run_dir}")


if __name__ == "__main__":
    random.seed(42)
    main()
