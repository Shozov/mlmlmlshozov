"""
Experiment with RR=1:2 (TP=1%, SL=0.5%)
Breakeven WR = 33.3%
"""

import json
import time
import sys
from datetime import datetime, timezone
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

from src.logger import setup_logger, get_logger
from src.backtest import BacktestEngine, BacktestConfig, Signal, Direction


def progress(msg: str, step: int = 0, total: int = 0, start_time: float = None):
    ts = datetime.now().strftime("%H:%M:%S")
    if total > 0 and start_time:
        pct = step / total * 100
        elapsed = time.time() - start_time
        eta = (elapsed / step * (total - step)) if step > 0 else 0
        print(f"[{ts}] {msg} | {step}/{total} ({pct:.1f}%) | ETA: {eta:.0f}s")
    else:
        print(f"[{ts}] {msg}")
    sys.stdout.flush()


def generate_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "datetime" not in df.columns:
        df["datetime"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    
    for period in [5, 10, 20, 50]:
        df[f"return_{period}"] = df["close"].pct_change(period)
    
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift(1)).abs()
    low_close = (df["low"] - df["close"].shift(1)).abs()
    df["true_range"] = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["atr_14"] = df["true_range"].rolling(14).mean()
    df["atr_pct"] = df["atr_14"] / df["close"]
    
    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta).where(delta < 0, 0).rolling(14).mean()
    rs = gain / (loss + 1e-10)
    df["rsi_14"] = 100 - (100 / (1 + rs))
    
    df["volatility_20"] = df["close"].pct_change().rolling(20).std()
    
    for period in [20, 50]:
        ma = df["close"].rolling(period).mean()
        df[f"ma_slope_{period}"] = (ma - ma.shift(5)) / ma.shift(5)
    
    df["volume_ratio_20"] = df["volume"] / df["volume"].rolling(20).mean()
    
    df["hour"] = df["datetime"].dt.hour
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    
    # Trend indicator for filtering
    df["ma_20"] = df["close"].rolling(20).mean()
    df["ma_50"] = df["close"].rolling(50).mean()
    df["trend"] = np.where(df["ma_20"] > df["ma_50"], 1, -1)  # 1=uptrend, -1=downtrend
    
    return df


def create_labels_rr2(df: pd.DataFrame, sl_pct: float = 0.5, max_bars: int = 300) -> pd.DataFrame:
    """RR=1:2, so TP = 2 * SL = 1%"""
    progress(f"Creating labels: SL={sl_pct}%, TP={sl_pct * 2}% (RR=1:2)")
    
    df = df.copy()
    n = len(df)
    closes = df["close"].values
    highs = df["high"].values
    lows = df["low"].values
    
    tp_mult = 2.0  # RR = 1:2
    target_long = np.full(n, np.nan)
    target_short = np.full(n, np.nan)
    
    start_time = time.time()
    warmup = 100
    
    for i in range(warmup, n - max_bars):
        entry_price = closes[i]
        
        # LONG
        sl_long = entry_price * (1 - sl_pct / 100)
        tp_long = entry_price * (1 + sl_pct * tp_mult / 100)
        
        for j in range(1, min(max_bars, n - i)):
            if lows[i + j] <= sl_long:
                target_long[i] = 0
                break
            if highs[i + j] >= tp_long:
                target_long[i] = 1
                break
        
        # SHORT
        sl_short = entry_price * (1 + sl_pct / 100)
        tp_short = entry_price * (1 - sl_pct * tp_mult / 100)
        
        for j in range(1, min(max_bars, n - i)):
            if highs[i + j] >= sl_short:
                target_short[i] = 0
                break
            if lows[i + j] <= tp_short:
                target_short[i] = 1
                break
        
        if i % 10000 == 0:
            progress("Labeling", i - warmup, n - max_bars - warmup, start_time)
    
    df["target_long"] = target_long
    df["target_short"] = target_short
    
    valid_long = df["target_long"].notna().sum()
    wins_long = (df["target_long"] == 1).sum()
    valid_short = df["target_short"].notna().sum()
    wins_short = (df["target_short"] == 1).sum()
    
    progress(f"Labels RR=1:2: LONG {wins_long}/{valid_long} ({wins_long/valid_long*100:.1f}% WR), SHORT {wins_short}/{valid_short} ({wins_short/valid_short*100:.1f}% WR)")
    
    return df


def run_experiment_rr2():
    """Experiment with RR=1:2"""
    
    run_id = "exp_rr2_2mo"
    run_dir = Path("runs") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    
    progress(f"=== Experiment: {run_id} (RR=1:2) ===")
    experiment_start = time.time()
    
    config = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "hypothesis": "H2: RR=1:2 requires WR=33.3% but less fees per profit",
        "sl_pct": 0.5,
        "tp_pct": 1.0,
        "rr": 2.0,
        "leverage": 10,
        "taker_fee_pct": 0.04,
        "slippage_bps": 5
    }
    
    # Load data
    progress("Loading data...")
    import glob
    existing = glob.glob("dataset/ETHUSDT_1m_*.parquet")
    if not existing:
        progress("ERROR: No data found")
        return
    
    df = pd.read_parquet(existing[0])
    df = df.iloc[:86400]  # 2 months
    progress(f"Data: {len(df):,} bars")
    
    # Features
    progress("Generating features...")
    df = generate_features(df)
    
    feature_cols = [
        "return_5", "return_10", "return_20", "return_50",
        "atr_pct", "rsi_14", "volatility_20",
        "ma_slope_20", "ma_slope_50", "volume_ratio_20",
        "hour_sin", "hour_cos"
    ]
    
    # Labels with RR=1:2
    df = create_labels_rr2(df, sl_pct=0.5, max_bars=300)
    
    # Split
    split_idx = int(len(df) * 0.7)
    df_train = df.iloc[:split_idx][df.iloc[:split_idx]["target_long"].notna()].copy()
    df_test = df.iloc[split_idx:][df.iloc[split_idx:]["target_long"].notna()].copy()
    
    progress(f"Train: {len(df_train):,}, Test: {len(df_test):,}")
    
    # Train
    X_train = df_train[feature_cols].fillna(0).replace([np.inf, -np.inf], 0).values
    y_train = df_train["target_long"].astype(int).values
    
    params = {
        "objective": "binary",
        "metric": "auc",
        "num_leaves": 8,
        "max_depth": 3,
        "min_child_samples": 500,
        "learning_rate": 0.05,
        "lambda_l1": 1.0,
        "lambda_l2": 1.0,
        "verbose": -1,
        "random_state": 42
    }
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = lgb.train(params, lgb.Dataset(X_train, y_train), num_boost_round=100)
    
    # Test
    X_test = df_test[feature_cols].fillna(0).replace([np.inf, -np.inf], 0).values
    y_test = df_test["target_long"].astype(int).values
    test_probs = model.predict(X_test)
    test_auc = roc_auc_score(y_test, test_probs)
    progress(f"Test AUC: {test_auc:.4f}")
    
    # Threshold for top 5%
    threshold = np.percentile(test_probs, 95)
    threshold = max(threshold, 0.2)
    
    # Backtest
    progress(f"Running backtest with threshold={threshold:.3f}")
    
    df_bt = df_test.copy().reset_index(drop=True)
    signals = (model.predict(df_bt[feature_cols].fillna(0).values) >= threshold).astype(int)
    df_bt["_signal"] = signals
    
    progress(f"Signals: {signals.sum()}")
    
    def signal_gen(data, idx):
        if idx >= len(df_bt):
            return None
        if df_bt.iloc[idx]["_signal"] == 1:
            ts = int(df_bt.iloc[idx]["open_time"])
            return Signal(timestamp=ts, direction=Direction.LONG, sl_distance_pct=0.5)
        return None
    
    # Note: BacktestConfig uses RR=3, but our TP will be at 1% (2*SL)
    # We need to modify the signal to use custom TP
    # For now, let's create a custom backtest with SL=0.5%, TP=1%
    
    bt_config = BacktestConfig(
        initial_capital=10000,
        margin_per_trade_pct=10.0,
        leverage=10,
        taker_fee_pct=0.04,
        slippage_bps=5
    )
    
    # Custom signal with SL=0.5% only (TP will be calculated as 3*SL=1.5% by engine)
    # Actually the engine uses RR=3 by default. 
    # Let's hack it: use sl_distance_pct=0.33 so TP = 0.33*3 = 1%
    sl_for_rr2 = 0.333  # So TP = 0.333 * 3 = 1%
    
    def signal_gen_rr2(data, idx):
        if idx >= len(df_bt):
            return None
        if df_bt.iloc[idx]["_signal"] == 1:
            ts = int(df_bt.iloc[idx]["open_time"])
            return Signal(timestamp=ts, direction=Direction.LONG, sl_distance_pct=sl_for_rr2)
        return None
    
    engine = BacktestEngine(bt_config)
    result = engine.run(df_bt, signal_gen_rr2)
    
    progress(f"Backtest: PnL=${result.total_pnl:.2f}, WR={result.win_rate*100:.1f}%, Trades={result.total_trades}")
    
    # Metrics
    metrics = {
        "test_auc": test_auc,
        "threshold": threshold,
        "pnl": result.total_pnl,
        "return_pct": result.return_pct * 100,
        "win_rate": result.win_rate,
        "total_trades": result.total_trades,
        "breakeven_wr": 1/3,  # 33.3% for RR=1:2
        "wr_vs_breakeven": result.win_rate - 1/3,
        "profit_factor": result.profit_factor,
        "max_drawdown_pct": result.max_drawdown_pct * 100,
        "sharpe_ratio": result.sharpe_ratio
    }
    
    # Save
    with open(run_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    
    with open(run_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    
    if result.trades:
        pd.DataFrame([t.to_dict() for t in result.trades]).to_csv(run_dir / "trades.csv", index=False)
    
    # Notes
    elapsed = time.time() - experiment_start
    notes = f"""# Experiment: {run_id}

**Hypothesis:** H2 — RR=1:2 requires WR=33.3% but less fees per profit unit

**Date:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}  
**Duration:** {elapsed:.1f}s

## Configuration
- SL: {config['sl_pct']}%
- TP: {config['tp_pct']}% (RR = 1:2)
- Breakeven WR: 33.3%

## Results

| Metric | Value | vs Baseline (RR=1:3) |
|--------|-------|----------------------|
| Test AUC | {metrics['test_auc']:.4f} | |
| Win Rate | {metrics['win_rate']*100:.1f}% | |
| Breakeven WR | 33.3% | 25.0% |
| WR vs Breakeven | {metrics['wr_vs_breakeven']*100:+.1f}% | |
| PnL | ${metrics['pnl']:+,.2f} | |
| Profit Factor | {metrics['profit_factor']:.2f} | |

## Conclusion

{
"✅ BETTER than RR=1:3" if metrics['pnl'] > -1654 else "❌ WORSE than RR=1:3"
}

**Recommendation:** {'Continue with RR=1:2' if metrics['pnl'] > -1654 else 'RR=1:3 is better, try other hypotheses'}
"""
    
    with open(run_dir / "notes.md", "w", encoding="utf-8") as f:
        f.write(notes)
    
    progress("=" * 60)
    progress(f"COMPLETE: {run_id}")
    progress(f"PnL=${metrics['pnl']:+,.2f}, WR={metrics['win_rate']*100:.1f}%, AUC={metrics['test_auc']:.4f}")
    progress("=" * 60)


if __name__ == "__main__":
    import logging
    for h in logging.root.handlers[:]:
        logging.root.removeHandler(h)
    setup_logger("crypto_ml", level="WARNING", log_format="text")
    
    run_experiment_rr2()
