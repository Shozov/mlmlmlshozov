"""
Full backtest of "falling" SHORT pattern.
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
    log("BACKTEST: falling SHORT pattern")
    log(f"Deposit=${DEPOSIT}, Position=${POSITION}, Leverage={LEVERAGE}x")
    log("=" * 50)
    
    # Load data
    import glob
    files = glob.glob("dataset/ETHUSDT_1m_*.parquet")
    df = pd.read_parquet(files[0])
    log(f"Total bars: {len(df):,}")
    
    # Skip first month (training), use rest for test
    df = df.iloc[44640:].copy().reset_index(drop=True)
    log(f"Test bars: {len(df):,}")
    
    # Add features
    df["datetime"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["ret5"] = df["close"].pct_change(5) * 100
    df["falling"] = (df["ret5"] < -0.3).astype(int)
    
    log(f"Signals: {df['falling'].sum():,}")
    
    # Backtest
    def signal_gen(data, idx):
        if idx < 50 or idx >= len(df):
            return None
        if df.iloc[idx]["falling"] == 1:
            ts = int(df.iloc[idx]["open_time"])
            return Signal(timestamp=ts, direction=Direction.SHORT, sl_distance_pct=SL_PCT)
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
    
    # Results
    log("\n" + "=" * 50)
    log("RESULTS")
    log("=" * 50)
    log(f"Trades:       {result.total_trades}")
    log(f"Wins:         {result.winning_trades}")
    log(f"Losses:       {result.losing_trades}")
    log(f"Win Rate:     {result.win_rate*100:.1f}%")
    log(f"")
    log(f"PnL:          ${result.total_pnl:+.2f}")
    log(f"Return:       {result.return_pct*100:+.1f}%")
    log(f"Final Equity: ${result.final_equity:.2f}")
    log(f"")
    log(f"Profit Factor: {result.profit_factor:.2f}")
    log(f"Max Drawdown:  {result.max_drawdown_pct*100:.1f}%")
    log(f"Sharpe Ratio:  {result.sharpe_ratio:.2f}")
    log(f"")
    log(f"Trades/Day:   {result.trades_per_day:.1f}")
    log(f"Avg Hold:     {result.avg_bars_held:.0f} bars")
    
    if result.total_pnl > 0:
        log("\n*** PROFITABLE! ***")
    else:
        log("\n*** NOT PROFITABLE ***")
    
    # Save
    run_dir = Path("runs/backtest_falling")
    run_dir.mkdir(parents=True, exist_ok=True)
    
    with open(run_dir / "metrics.json", "w") as f:
        json.dump(result.to_dict(), f, indent=2, default=str)
    
    if result.trades:
        trades_df = pd.DataFrame([t.to_dict() for t in result.trades])
        trades_df.to_csv(run_dir / "trades.csv", index=False)
    
    log(f"\nSaved to {run_dir}")


if __name__ == "__main__":
    from src.logger import setup_logger
    import logging
    for h in logging.root.handlers[:]:
        logging.root.removeHandler(h)
    setup_logger("crypto_ml", level="WARNING", log_format="text")
    main()
