"""
Backtest with filtered pattern: falling + downtrend + asia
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


def main():
    log("=" * 50)
    log("BACKTEST: falling + downtrend + asia")
    log("=" * 50)
    
    import glob
    files = glob.glob("dataset/ETHUSDT_1m_*.parquet")
    df = pd.read_parquet(files[0])
    
    # Use 3 months for robust test
    df = df.iloc[44640:44640*4].copy().reset_index(drop=True)
    log(f"Test bars: {len(df):,} (3 months)")
    
    # Features
    df["datetime"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["ma20"] = df["close"].rolling(20).mean()
    df["ma50"] = df["close"].rolling(50).mean()
    df["downtrend"] = (df["ma20"] < df["ma50"]).astype(int)
    
    df["ret5"] = df["close"].pct_change(5) * 100
    df["falling"] = (df["ret5"] < -0.3).astype(int)
    
    df["hour"] = df["datetime"].dt.hour
    df["asia"] = ((df["hour"] >= 0) & (df["hour"] < 8)).astype(int)
    
    # Pattern: falling + downtrend + asia
    df["signal"] = ((df["falling"] == 1) & (df["downtrend"] == 1) & (df["asia"] == 1)).astype(int)
    
    log(f"Signals: {df['signal'].sum():,}")
    
    def signal_gen(data, idx):
        if idx < 50 or idx >= len(df):
            return None
        if df.iloc[idx]["signal"] == 1:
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
    
    log("Running backtest...")
    engine = BacktestEngine(config)
    result = engine.run(df, signal_gen)
    
    log("\n" + "=" * 50)
    log("RESULTS: falling + downtrend + asia")
    log("=" * 50)
    log(f"Trades:       {result.total_trades}")
    log(f"Wins:         {result.winning_trades}")
    log(f"Win Rate:     {result.win_rate*100:.1f}%")
    log(f"PnL:          ${result.total_pnl:+.2f}")
    log(f"Return:       {result.return_pct*100:+.1f}%")
    log(f"Final:        ${result.final_equity:.2f}")
    log(f"Profit Factor: {result.profit_factor:.2f}")
    log(f"Max DD:        {result.max_drawdown_pct*100:.1f}%")
    
    status = "PROFIT" if result.total_pnl > 0 else "LOSS"
    log(f"\n*** {status} ***")
    
    # Try other combos
    log("\n" + "=" * 50)
    log("TRYING OTHER COMBINATIONS...")
    log("=" * 50)
    
    combos = [
        ("falling", "falling == 1"),
        ("falling+downtrend", "(falling == 1) & (downtrend == 1)"),
        ("downtrend+asia", "(downtrend == 1) & (asia == 1)"),
        ("falling+asia", "(falling == 1) & (asia == 1)"),
    ]
    
    for name, query in combos:
        df["sig"] = df.eval(query).astype(int)
        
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
        
        eng = BacktestEngine(config)
        res = eng.run(df.copy(), sig_gen)
        
        st = "+" if res.total_pnl > 0 else "-"
        log(f"{st} {name}: Trades={res.total_trades}, WR={res.win_rate*100:.1f}%, PnL=${res.total_pnl:+.2f}")
    
    # Save best
    run_dir = Path("runs/backtest_filtered")
    run_dir.mkdir(parents=True, exist_ok=True)
    
    with open(run_dir / "results.json", "w") as f:
        json.dump({
            "main_pattern": "falling+downtrend+asia",
            "trades": result.total_trades,
            "win_rate": result.win_rate,
            "pnl": result.total_pnl,
            "final_equity": result.final_equity
        }, f, indent=2)
    
    log(f"\nSaved to {run_dir}")


if __name__ == "__main__":
    from src.logger import setup_logger
    import logging
    for h in logging.root.handlers[:]:
        logging.root.removeHandler(h)
    setup_logger("crypto_ml", level="WARNING", log_format="text")
    main()
