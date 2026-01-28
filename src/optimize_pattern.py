"""
Optimize the winning pattern: strong_downtrend + late_asia
Try different RR ratios and additional filters.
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
    
    # Hour
    df["hour"] = df["datetime"].dt.hour
    df["late_asia"] = ((df["hour"] >= 5) & (df["hour"] < 8)).astype(int)
    
    # Additional filters
    df["ret5"] = df["close"].pct_change(5) * 100
    df["momentum_down"] = (df["ret5"] < -0.2).astype(int)
    
    body = abs(df["close"] - df["open"])
    avg_body = body.rolling(20).mean()
    df["red_candle"] = (df["close"] < df["open"]).astype(int)
    df["big_red"] = ((df["close"] < df["open"]) & (body > avg_body * 1.5)).astype(int)
    
    return df


def backtest_pattern(df, pattern_mask, sl_pct, tp_pct):
    """Run backtest with given parameters."""
    df = df.copy().reset_index(drop=True)
    df["sig"] = pattern_mask.values
    
    # Calculate effective SL for RR=3 engine
    effective_sl = tp_pct / 3.0
    
    def sig_gen(data, idx):
        if idx < 50 or idx >= len(df):
            return None
        if df.iloc[idx]["sig"] == 1:
            return Signal(
                timestamp=int(df.iloc[idx]["open_time"]),
                direction=Direction.SHORT,
                sl_distance_pct=effective_sl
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
    log("=" * 60)
    log("OPTIMIZE PATTERN: strong_downtrend + late_asia")
    log("=" * 60)
    
    import glob
    files = glob.glob("dataset/ETHUSDT_1m_*.parquet")
    df = pd.read_parquet(files[0])
    
    # Use 6 months for robust test (skip first month for training)
    df = df.iloc[44640:44640*7].copy()
    log(f"Test period: {len(df):,} bars (6 months)")
    
    log("Adding features...")
    df = add_features(df)
    
    # Base pattern
    base_mask = (df["strong_downtrend"] == 1) & (df["late_asia"] == 1)
    log(f"Base pattern signals: {base_mask.sum():,}")
    
    results = []
    
    # Test different RR ratios
    log("\n" + "=" * 60)
    log("TESTING DIFFERENT RR RATIOS")
    log("=" * 60)
    
    rr_configs = [
        (0.5, 1.0, "1:2"),   # SL=0.5%, TP=1%
        (0.5, 1.5, "1:3"),   # SL=0.5%, TP=1.5%
        (0.5, 2.0, "1:4"),   # SL=0.5%, TP=2%
        (0.67, 2.0, "1:3b"), # SL=0.67%, TP=2%
        (0.4, 1.2, "1:3c"),  # SL=0.4%, TP=1.2%
    ]
    
    for sl, tp, name in rr_configs:
        result = backtest_pattern(df, base_mask, sl, tp)
        status = "[+]" if result.total_pnl > 0 else "[-]"
        log(f"{status} RR {name} (SL={sl}%, TP={tp}%): WR={result.win_rate*100:.1f}%, Trades={result.total_trades}, PnL=${result.total_pnl:+.2f}")
        results.append({
            "config": f"base_RR{name}",
            "sl": sl, "tp": tp,
            "wr": result.win_rate,
            "trades": result.total_trades,
            "pnl": result.total_pnl,
            "final": result.final_equity
        })
    
    # Test with additional filters
    log("\n" + "=" * 60)
    log("TESTING ADDITIONAL FILTERS (RR 1:3)")
    log("=" * 60)
    
    sl, tp = 0.5, 1.5
    
    filters = [
        ("+ momentum_down", base_mask & (df["momentum_down"] == 1)),
        ("+ red_candle", base_mask & (df["red_candle"] == 1)),
        ("+ big_red", base_mask & (df["big_red"] == 1)),
        ("+ momentum_down + red", base_mask & (df["momentum_down"] == 1) & (df["red_candle"] == 1)),
    ]
    
    for name, mask in filters:
        if mask.sum() < 50:
            log(f"  {name}: too few signals ({mask.sum()})")
            continue
        
        result = backtest_pattern(df, mask, sl, tp)
        status = "[+]" if result.total_pnl > 0 else "[-]"
        log(f"{status} {name}: Signals={mask.sum()}, WR={result.win_rate*100:.1f}%, Trades={result.total_trades}, PnL=${result.total_pnl:+.2f}")
        results.append({
            "config": name,
            "sl": sl, "tp": tp,
            "wr": result.win_rate,
            "trades": result.total_trades,
            "pnl": result.total_pnl,
            "final": result.final_equity,
            "signals": int(mask.sum())
        })
    
    # Best result
    log("\n" + "=" * 60)
    log("BEST RESULTS")
    log("=" * 60)
    
    profitable = [r for r in results if r["pnl"] > 0]
    
    if profitable:
        profitable.sort(key=lambda x: x["pnl"], reverse=True)
        log(f"\n*** {len(profitable)} PROFITABLE CONFIGS! ***\n")
        
        for i, r in enumerate(profitable[:5]):
            log(f"#{i+1} {r['config']}:")
            log(f"    SL={r['sl']}%, TP={r['tp']}%")
            log(f"    WR: {r['wr']*100:.1f}%")
            log(f"    Trades: {r['trades']}")
            log(f"    PnL: ${r['pnl']:+.2f}")
            log(f"    Final: ${r['final']:.2f}")
            log("")
    else:
        log("\nNo profitable configs found")
        best = max(results, key=lambda x: x["pnl"])
        log(f"Best: {best['config']} with PnL=${best['pnl']:.2f}")
    
    # Save
    run_dir = Path("runs/optimize_pattern")
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    log(f"\nSaved to {run_dir}")


if __name__ == "__main__":
    from src.logger import setup_logger
    import logging
    for h in logging.root.handlers[:]:
        logging.root.removeHandler(h)
    setup_logger("crypto_ml", level="WARNING", log_format="text")
    main()
