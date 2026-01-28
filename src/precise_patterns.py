"""
Search for PRECISE patterns with WR > 30%.
Focus on rare but accurate signals.
"""
import json
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from src.backtest import BacktestEngine, BacktestConfig, Signal, Direction

DEPOSIT = 100.0
POSITION = 5.0
LEVERAGE = 30
SL_PCT = 0.5
TP_PCT = 1.5


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")
    sys.stdout.flush()


def add_features(df):
    df = df.copy()
    df["datetime"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    
    # Trend
    df["ma10"] = df["close"].rolling(10).mean()
    df["ma20"] = df["close"].rolling(20).mean()
    df["ma50"] = df["close"].rolling(50).mean()
    df["strong_downtrend"] = ((df["ma10"] < df["ma20"]) & (df["ma20"] < df["ma50"])).astype(int)
    df["strong_uptrend"] = ((df["ma10"] > df["ma20"]) & (df["ma20"] > df["ma50"])).astype(int)
    
    # RSI extremes
    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta).where(delta < 0, 0).rolling(14).mean()
    df["rsi"] = 100 - (100 / (1 + gain / (loss + 1e-10)))
    df["rsi_extreme_high"] = (df["rsi"] > 75).astype(int)
    df["rsi_extreme_low"] = (df["rsi"] < 25).astype(int)
    
    # Strong momentum
    df["ret3"] = df["close"].pct_change(3) * 100
    df["ret10"] = df["close"].pct_change(10) * 100
    df["sharp_drop"] = (df["ret3"] < -0.5).astype(int)  # 0.5%+ drop in 3 bars
    df["sharp_rise"] = (df["ret3"] > 0.5).astype(int)
    df["momentum_down"] = (df["ret10"] < -1.0).astype(int)  # 1%+ down in 10 bars
    df["momentum_up"] = (df["ret10"] > 1.0).astype(int)
    
    # Big candles
    body = abs(df["close"] - df["open"])
    avg_body = body.rolling(20).mean()
    df["big_red"] = ((df["close"] < df["open"]) & (body > avg_body * 2)).astype(int)
    df["big_green"] = ((df["close"] > df["open"]) & (body > avg_body * 2)).astype(int)
    
    # Volume spike
    vol_avg = df["volume"].rolling(20).mean()
    df["vol_spike"] = (df["volume"] > vol_avg * 2.5).astype(int)
    
    # Hour
    df["hour"] = df["datetime"].dt.hour
    df["late_asia"] = ((df["hour"] >= 5) & (df["hour"] < 8)).astype(int)
    df["early_europe"] = ((df["hour"] >= 8) & (df["hour"] < 11)).astype(int)
    
    # Price at extremes
    df["high5"] = df["high"].rolling(5).max()
    df["low5"] = df["low"].rolling(5).min()
    df["at_local_high"] = (df["close"] >= df["high5"] * 0.999).astype(int)
    df["at_local_low"] = (df["close"] <= df["low5"] * 1.001).astype(int)
    
    # Consecutive reds/greens
    reds = (df["close"] < df["open"]).astype(int)
    greens = (df["close"] > df["open"]).astype(int)
    df["red_streak_3"] = (reds.rolling(3).sum() == 3).astype(int)
    df["green_streak_3"] = (greens.rolling(3).sum() == 3).astype(int)
    
    return df


def label_short(df, sl=0.5, tp=1.5, max_bars=200):
    n = len(df)
    closes = df["close"].values
    highs = df["high"].values
    lows = df["low"].values
    target = np.full(n, np.nan)
    
    for i in range(50, n - max_bars):
        entry = closes[i]
        sl_p = entry * (1 + sl / 100)
        tp_p = entry * (1 - tp / 100)
        
        for j in range(1, max_bars):
            if highs[i + j] >= sl_p:
                target[i] = 0
                break
            if lows[i + j] <= tp_p:
                target[i] = 1
                break
        
        if i % 20000 == 0:
            log(f"  Labeling: {i}/{n}")
    
    df["target"] = target
    return df


def search_patterns(df):
    """Search for precise patterns."""
    dv = df[df["target"].notna()].copy()
    baseline = dv["target"].mean()
    
    results = []
    
    # Define pattern conditions
    conds = {
        "strong_downtrend": dv["strong_downtrend"] == 1,
        "sharp_drop": dv["sharp_drop"] == 1,
        "momentum_down": dv["momentum_down"] == 1,
        "big_red": dv["big_red"] == 1,
        "vol_spike": dv["vol_spike"] == 1,
        "rsi_extreme_high": dv["rsi_extreme_high"] == 1,
        "at_local_high": dv["at_local_high"] == 1,
        "red_streak_3": dv["red_streak_3"] == 1,
        "late_asia": dv["late_asia"] == 1,
        "early_europe": dv["early_europe"] == 1,
    }
    
    # Single
    for name, mask in conds.items():
        sub = dv[mask]
        if len(sub) >= 30:
            wr = sub["target"].mean()
            if wr > baseline + 0.03:
                results.append({"p": name, "wr": wr, "n": len(sub)})
    
    # Double combos
    keys = list(conds.keys())
    for i, k1 in enumerate(keys):
        for k2 in keys[i+1:]:
            mask = conds[k1] & conds[k2]
            sub = dv[mask]
            if len(sub) >= 20:
                wr = sub["target"].mean()
                if wr > baseline + 0.05:
                    results.append({"p": f"{k1}+{k2}", "wr": wr, "n": len(sub)})
    
    # Triple combos (only if good doubles)
    good_keys = [r["p"] for r in results if "+" not in r["p"]][:5]
    for i, k1 in enumerate(good_keys):
        for j, k2 in enumerate(good_keys[i+1:]):
            for k3 in good_keys[i+j+2:]:
                mask = conds[k1] & conds[k2] & conds[k3]
                sub = dv[mask]
                if len(sub) >= 10:
                    wr = sub["target"].mean()
                    if wr > baseline + 0.08:
                        results.append({"p": f"{k1}+{k2}+{k3}", "wr": wr, "n": len(sub)})
    
    results.sort(key=lambda x: x["wr"], reverse=True)
    return results, baseline


def backtest(df, pattern):
    """Backtest a pattern."""
    df = df.copy().reset_index(drop=True)
    
    parts = pattern.split("+")
    mask = (df[parts[0]] == 1)
    for p in parts[1:]:
        mask = mask & (df[p] == 1)
    df["sig"] = mask.astype(int)
    
    def sig_gen(data, idx):
        if idx < 50 or idx >= len(df):
            return None
        if df.iloc[idx]["sig"] == 1:
            return Signal(
                timestamp=int(df.iloc[idx]["open_time"]),
                direction=Direction.SHORT,
                sl_distance_pct=SL_PCT
            )
        return None
    
    config = BacktestConfig(
        initial_capital=DEPOSIT,
        margin_per_trade_pct=(POSITION / DEPOSIT) * 100,
        leverage=LEVERAGE,
        taker_fee_pct=0.04,
        slippage_bps=5
    )
    
    engine = BacktestEngine(config)
    result = engine.run(df, sig_gen)
    return result


def main():
    log("=" * 50)
    log("PRECISE PATTERN SEARCH")
    log("Target: WR > 30%")
    log("=" * 50)
    
    import glob
    files = glob.glob("dataset/ETHUSDT_1m_*.parquet")
    df = pd.read_parquet(files[0])
    
    # Split: 1 month train, 2 months test
    train_df = df.iloc[:44640].copy()
    test_df = df.iloc[44640:44640*3].copy()
    
    log(f"Train: {len(train_df):,} bars")
    log(f"Test: {len(test_df):,} bars")
    
    # Features
    log("Adding features...")
    train_df = add_features(train_df)
    test_df = add_features(test_df)
    
    # Labels
    log("Creating labels...")
    train_df = label_short(train_df, SL_PCT, TP_PCT)
    test_df = label_short(test_df, SL_PCT, TP_PCT)
    
    valid = train_df["target"].notna().sum()
    wins = (train_df["target"] == 1).sum()
    log(f"Train baseline: {wins}/{valid} = {wins/valid*100:.1f}%")
    
    # Search
    log("\nSearching patterns...")
    patterns, baseline = search_patterns(train_df)
    
    log(f"\nFound {len(patterns)} patterns with edge")
    log(f"Baseline: {baseline*100:.1f}%")
    log("\nTop 10 on TRAIN:")
    for p in patterns[:10]:
        log(f"  {p['p']}: WR={p['wr']*100:.1f}%, n={p['n']}")
    
    # Validate on test
    log("\n" + "=" * 50)
    log("VALIDATION ON TEST")
    log("=" * 50)
    
    final = []
    
    for p in patterns[:10]:
        pattern = p["p"]
        
        # Check test WR
        parts = pattern.split("+")
        mask = (test_df[parts[0]] == 1)
        for pt in parts[1:]:
            mask = mask & (test_df[pt] == 1)
        
        test_sub = test_df[test_df["target"].notna() & mask]
        if len(test_sub) < 10:
            log(f"  {pattern}: not enough test samples")
            continue
        
        test_wr = test_sub["target"].mean()
        
        # Backtest
        result = backtest(test_df, pattern)
        
        status = "[+]" if result.total_pnl > 0 else "[-]"
        log(f"{status} {pattern}:")
        log(f"    Train WR: {p['wr']*100:.1f}% (n={p['n']})")
        log(f"    Test WR:  {test_wr*100:.1f}% (n={len(test_sub)})")
        log(f"    Backtest: {result.win_rate*100:.1f}% WR, {result.total_trades} trades")
        log(f"    PnL: ${result.total_pnl:+.2f}, Final: ${result.final_equity:.2f}")
        
        final.append({
            "pattern": pattern,
            "train_wr": p["wr"],
            "test_wr": test_wr,
            "bt_wr": result.win_rate,
            "trades": result.total_trades,
            "pnl": result.total_pnl,
            "final": result.final_equity
        })
    
    # Summary
    log("\n" + "=" * 50)
    log("SUMMARY")
    log("=" * 50)
    
    profitable = [f for f in final if f["pnl"] > 0]
    
    if profitable:
        log(f"\n*** {len(profitable)} PROFITABLE PATTERNS! ***")
        for f in profitable:
            log(f"\n  {f['pattern']}:")
            log(f"    Train WR: {f['train_wr']*100:.1f}%")
            log(f"    Test WR:  {f['test_wr']*100:.1f}%")
            log(f"    Backtest WR: {f['bt_wr']*100:.1f}%")
            log(f"    Trades: {f['trades']}")
            log(f"    PnL: ${f['pnl']:+.2f}")
            log(f"    Final: ${f['final']:.2f}")
    else:
        log("\nNo profitable patterns found.")
        if final:
            best = max(final, key=lambda x: x["pnl"])
            log(f"Best: {best['pattern']} with PnL=${best['pnl']:.2f}")
    
    # Save
    run_dir = Path("runs/precise_patterns")
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "results.json", "w") as f:
        json.dump(final, f, indent=2, default=str)
    log(f"\nSaved to {run_dir}")


if __name__ == "__main__":
    from src.logger import setup_logger
    import logging
    for h in logging.root.handlers[:]:
        logging.root.removeHandler(h)
    setup_logger("crypto_ml", level="WARNING", log_format="text")
    main()
