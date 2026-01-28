"""
Quick Experiment Runner — первый эксперимент на 1-2 месяцах.

Запуск: python -m src.run_experiment [--months 2] [--run-id exp001]

Сохраняет все артефакты в runs/<run_id>/:
- config.json
- metrics.json  
- trades.csv
- equity.csv
- notes.md
"""

import argparse
import json
import time
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Dict, Any, List
import warnings

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, precision_score, recall_score

# Local imports
from src.logger import setup_logger, get_logger
from src.backtest import BacktestEngine, BacktestConfig, Signal, Direction


def progress(msg: str, step: int = 0, total: int = 0, start_time: float = None):
    """Print progress line with ETA."""
    ts = datetime.now().strftime("%H:%M:%S")
    if total > 0 and start_time:
        pct = step / total * 100
        elapsed = time.time() - start_time
        eta = (elapsed / step * (total - step)) if step > 0 else 0
        print(f"[{ts}] {msg} | {step}/{total} ({pct:.1f}%) | ETA: {eta:.0f}s")
    else:
        print(f"[{ts}] {msg}")
    sys.stdout.flush()


def download_data(months: int, output_dir: str) -> str:
    """Download data for specified months."""
    from src.downloader import BinanceFuturesDownloader
    from src.config import load_config
    
    progress(f"Downloading {months} month(s) of ETHUSDT 1m data...")
    
    config = load_config()
    downloader = BinanceFuturesDownloader(config)
    
    result = downloader.download_klines(
        symbol="ETHUSDT",
        interval="1m",
        months=months,
        output_dir=output_dir
    )
    
    progress(f"Downloaded {result.total_candles:,} candles to {result.output_file}")
    return result.output_file


def generate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Generate minimal feature set for quick experiment."""
    progress("Generating features...")
    
    df = df.copy()
    
    # Ensure datetime
    if "datetime" not in df.columns:
        df["datetime"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    
    start_time = time.time()
    total_steps = 10
    step = 0
    
    # Returns
    for period in [5, 10, 20, 50]:
        df[f"return_{period}"] = df["close"].pct_change(period)
        step += 1
        if step % 2 == 0:
            progress("Features: returns", step, total_steps, start_time)
    
    # ATR
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift(1)).abs()
    low_close = (df["low"] - df["close"].shift(1)).abs()
    df["true_range"] = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["atr_14"] = df["true_range"].rolling(14).mean()
    df["atr_pct"] = df["atr_14"] / df["close"]
    step += 1
    progress("Features: ATR", step, total_steps, start_time)
    
    # RSI
    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta).where(delta < 0, 0).rolling(14).mean()
    rs = gain / (loss + 1e-10)
    df["rsi_14"] = 100 - (100 / (1 + rs))
    step += 1
    progress("Features: RSI", step, total_steps, start_time)
    
    # Volatility
    df["volatility_20"] = df["close"].pct_change().rolling(20).std()
    step += 1
    progress("Features: volatility", step, total_steps, start_time)
    
    # MA slopes
    for period in [20, 50]:
        ma = df["close"].rolling(period).mean()
        df[f"ma_slope_{period}"] = (ma - ma.shift(5)) / ma.shift(5)
    step += 1
    progress("Features: MA slopes", step, total_steps, start_time)
    
    # Volume ratio
    df["volume_ratio_20"] = df["volume"] / df["volume"].rolling(20).mean()
    step += 1
    progress("Features: volume", step, total_steps, start_time)
    
    # Time features
    df["hour"] = df["datetime"].dt.hour
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    step += 1
    progress("Features: time", step, total_steps, start_time)
    
    progress(f"Generated {len([c for c in df.columns if c not in ['open_time', 'open', 'high', 'low', 'close', 'volume', 'datetime', 'hour']])} features")
    
    return df


def create_labels(df: pd.DataFrame, sl_pct: float = 0.5, rr: float = 3.0, max_bars: int = 500) -> pd.DataFrame:
    """Create target labels (TP/SL outcomes)."""
    progress(f"Creating labels: SL={sl_pct}%, TP={sl_pct * rr}%, max_bars={max_bars}")
    
    df = df.copy()
    n = len(df)
    closes = df["close"].values
    highs = df["high"].values
    lows = df["low"].values
    
    target_long = np.full(n, np.nan)
    target_short = np.full(n, np.nan)
    
    start_time = time.time()
    warmup = 100
    
    for i in range(warmup, n - max_bars):
        entry_price = closes[i]
        
        # LONG
        sl_long = entry_price * (1 - sl_pct / 100)
        tp_long = entry_price * (1 + sl_pct * rr / 100)
        
        for j in range(1, min(max_bars, n - i)):
            if lows[i + j] <= sl_long:
                target_long[i] = 0
                break
            if highs[i + j] >= tp_long:
                target_long[i] = 1
                break
        
        # SHORT
        sl_short = entry_price * (1 + sl_pct / 100)
        tp_short = entry_price * (1 - sl_pct * rr / 100)
        
        for j in range(1, min(max_bars, n - i)):
            if highs[i + j] >= sl_short:
                target_short[i] = 0
                break
            if lows[i + j] <= tp_short:
                target_short[i] = 1
                break
        
        # Progress every 5 seconds
        if i % 10000 == 0:
            progress("Labeling", i - warmup, n - max_bars - warmup, start_time)
    
    df["target_long"] = target_long
    df["target_short"] = target_short
    
    valid_long = df["target_long"].notna().sum()
    wins_long = (df["target_long"] == 1).sum()
    valid_short = df["target_short"].notna().sum()
    wins_short = (df["target_short"] == 1).sum()
    
    progress(f"Labels: LONG {wins_long}/{valid_long} ({wins_long/valid_long*100:.1f}% WR), SHORT {wins_short}/{valid_short} ({wins_short/valid_short*100:.1f}% WR)")
    
    return df


def train_model(df_train: pd.DataFrame, feature_cols: List[str], target: str = "target_long") -> lgb.Booster:
    """Train a simple LightGBM model."""
    progress(f"Training model on {len(df_train):,} samples, {len(feature_cols)} features...")
    
    X = df_train[feature_cols].fillna(0).replace([np.inf, -np.inf], 0).values
    y = df_train[target].fillna(0).astype(int).values
    
    params = {
        "objective": "binary",
        "metric": "auc",
        "num_leaves": 8,
        "max_depth": 3,
        "min_child_samples": 500,
        "learning_rate": 0.05,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "lambda_l1": 1.0,
        "lambda_l2": 1.0,
        "verbose": -1,
        "n_jobs": -1,
        "random_state": 42
    }
    
    train_data = lgb.Dataset(X, label=y)
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = lgb.train(params, train_data, num_boost_round=100)
    
    train_probs = model.predict(X)
    train_auc = roc_auc_score(y, train_probs)
    progress(f"Model trained: Train AUC = {train_auc:.4f}")
    
    return model


def run_backtest(
    df: pd.DataFrame,
    model: lgb.Booster,
    feature_cols: List[str],
    threshold: float = 0.2,
    direction: str = "LONG"
) -> Dict[str, Any]:
    """Run backtest with ML signals."""
    progress(f"Running backtest: {direction}, threshold={threshold:.3f}")
    
    df = df.copy().reset_index(drop=True)
    
    X = df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0).values
    probs = model.predict(X)
    
    signals = (probs >= threshold).astype(int)
    df["_signal"] = signals
    df["_proba"] = probs
    
    progress(f"Generated {signals.sum()} signals ({signals.sum() / len(df) * 100:.2f}%)")
    
    def signal_gen(data, idx):
        if idx >= len(df):
            return None
        row = df.iloc[idx]
        if row["_signal"] == 1:
            ts = int(row["open_time"]) if "open_time" in row else idx
            dir_enum = Direction.LONG if direction == "LONG" else Direction.SHORT
            return Signal(timestamp=ts, direction=dir_enum, sl_distance_pct=0.5)
        return None
    
    config = BacktestConfig(
        initial_capital=10000,
        margin_per_trade_pct=10.0,
        leverage=10,
        taker_fee_pct=0.04,
        slippage_bps=5
    )
    
    engine = BacktestEngine(config)
    result = engine.run(df, signal_gen)
    
    progress(f"Backtest done: PnL=${result.total_pnl:.2f}, WR={result.win_rate*100:.1f}%, Trades={result.total_trades}")
    
    return {
        "pnl": result.total_pnl,
        "return_pct": result.return_pct * 100,
        "win_rate": result.win_rate,
        "total_trades": result.total_trades,
        "winning_trades": result.winning_trades,
        "losing_trades": result.losing_trades,
        "liquidations": result.liquidations,
        "profit_factor": result.profit_factor,
        "max_drawdown_pct": result.max_drawdown_pct * 100,
        "sharpe_ratio": result.sharpe_ratio,
        "trades_per_day": result.trades_per_day,
        "avg_bars_held": result.avg_bars_held,
        "final_equity": result.final_equity,
        "total_fees": result.total_fees,
        "trades": [t.to_dict() for t in result.trades],
        "equity_curve": result.equity_curve
    }


def run_experiment(
    months: int = 2,
    run_id: Optional[str] = None,
    skip_download: bool = False
):
    """Run complete experiment pipeline."""
    
    # Setup
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = run_id or f"exp_{ts}"
    run_dir = Path("runs") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    
    progress(f"=== Starting experiment: {run_id} ===")
    progress(f"Output directory: {run_dir}")
    
    experiment_start = time.time()
    
    # Config
    config = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "months": months,
        "sl_pct": 0.5,
        "tp_pct": 1.5,
        "rr": 3.0,
        "leverage": 10,
        "margin_per_trade_pct": 10.0,
        "taker_fee_pct": 0.04,
        "slippage_bps": 5,
        "model_params": {
            "num_leaves": 8,
            "max_depth": 3,
            "min_child_samples": 500,
            "learning_rate": 0.05
        }
    }
    
    # Step 1: Data
    progress("Step 1/5: Loading data...")
    
    # Check existing data
    import glob
    existing = glob.glob("dataset/ETHUSDT_1m_*.parquet")
    
    if existing and not skip_download:
        data_path = existing[0]
        progress(f"Using existing data: {data_path}")
        df = pd.read_parquet(data_path)
    else:
        if skip_download:
            progress("ERROR: No data found and --skip-download specified")
            return None
        data_path = download_data(months, "dataset")
        df = pd.read_parquet(data_path)
    
    # Use only requested months
    total_bars = months * 30 * 24 * 60  # approx bars
    if len(df) > total_bars:
        df = df.iloc[:total_bars]
    
    progress(f"Data: {len(df):,} bars")
    config["total_bars"] = len(df)
    config["date_range"] = {
        "start": pd.to_datetime(df["open_time"].min(), unit="ms").isoformat(),
        "end": pd.to_datetime(df["open_time"].max(), unit="ms").isoformat()
    }
    
    # Step 2: Features
    progress("Step 2/5: Generating features...")
    df = generate_features(df)
    
    feature_cols = [
        "return_5", "return_10", "return_20", "return_50",
        "atr_pct", "rsi_14", "volatility_20",
        "ma_slope_20", "ma_slope_50", "volume_ratio_20",
        "hour_sin", "hour_cos"
    ]
    feature_cols = [c for c in feature_cols if c in df.columns]
    config["feature_cols"] = feature_cols
    
    # Step 3: Labeling
    progress("Step 3/5: Creating labels...")
    df = create_labels(df, sl_pct=config["sl_pct"], rr=config["rr"])
    
    # Step 4: Train/Test split (70/30)
    progress("Step 4/5: Training model...")
    split_idx = int(len(df) * 0.7)
    df_train = df.iloc[:split_idx].copy()
    df_test = df.iloc[split_idx:].copy()
    
    # Filter valid labels
    df_train = df_train[df_train["target_long"].notna()].copy()
    df_test = df_test[df_test["target_long"].notna()].copy()
    
    progress(f"Train: {len(df_train):,}, Test: {len(df_test):,}")
    
    # Train model
    model = train_model(df_train, feature_cols, "target_long")
    
    # Predict on test
    X_test = df_test[feature_cols].fillna(0).replace([np.inf, -np.inf], 0).values
    y_test = df_test["target_long"].fillna(0).astype(int).values
    test_probs = model.predict(X_test)
    
    test_auc = roc_auc_score(y_test, test_probs)
    progress(f"Test AUC: {test_auc:.4f}")
    
    # Find threshold (top 5% signals)
    target_pct = 0.05
    threshold = np.percentile(test_probs, (1 - target_pct) * 100)
    threshold = max(threshold, 0.15)
    
    # Step 5: Backtest
    progress("Step 5/5: Running backtest...")
    bt_result = run_backtest(df_test, model, feature_cols, threshold, "LONG")
    
    # Metrics
    metrics = {
        "train_samples": len(df_train),
        "test_samples": len(df_test),
        "test_auc": test_auc,
        "threshold": threshold,
        **{k: v for k, v in bt_result.items() if k not in ["trades", "equity_curve"]}
    }
    
    # Calculate expected WR for breakeven
    metrics["breakeven_wr"] = 1 / (1 + config["rr"])  # 25% for RR=3
    metrics["wr_vs_breakeven"] = metrics["win_rate"] - metrics["breakeven_wr"]
    
    # Save artifacts
    progress("Saving artifacts...")
    
    # Config
    with open(run_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2, default=str)
    
    # Metrics
    with open(run_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    
    # Trades
    if bt_result["trades"]:
        trades_df = pd.DataFrame(bt_result["trades"])
        trades_df.to_csv(run_dir / "trades.csv", index=False)
    
    # Equity curve
    if bt_result["equity_curve"]:
        eq_df = pd.DataFrame(bt_result["equity_curve"], columns=["timestamp", "equity"])
        eq_df["datetime"] = pd.to_datetime(eq_df["timestamp"], unit="ms")
        eq_df.to_csv(run_dir / "equity.csv", index=False)
    
    # Notes
    elapsed = time.time() - experiment_start
    notes = f"""# Experiment Notes: {run_id}

**Date:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}  
**Duration:** {elapsed:.1f} seconds  
**Data:** {months} month(s), {len(df):,} bars

---

## Configuration
- SL: {config['sl_pct']}%
- TP: {config['tp_pct']}% (RR = 1:{config['rr']:.0f})
- Leverage: {config['leverage']}x
- Fees: {config['taker_fee_pct']}% + {config['slippage_bps']} bps slippage

## Results

| Metric | Value |
|--------|-------|
| Test AUC | {metrics['test_auc']:.4f} |
| Threshold | {metrics['threshold']:.3f} |
| Total Trades | {metrics['total_trades']} |
| Win Rate | {metrics['win_rate']*100:.1f}% |
| Breakeven WR | {metrics['breakeven_wr']*100:.1f}% |
| WR vs Breakeven | {metrics['wr_vs_breakeven']*100:+.1f}% |
| PnL | ${metrics['pnl']:+,.2f} |
| Return | {metrics['return_pct']:+.2f}% |
| Max Drawdown | {metrics['max_drawdown_pct']:.2f}% |
| Profit Factor | {metrics['profit_factor']:.2f} |
| Sharpe Ratio | {metrics['sharpe_ratio']:.2f} |

## Observations

{
"✅ PROFITABLE" if metrics['pnl'] > 0 else "❌ LOSS" 
}: PnL = ${metrics['pnl']:+,.2f}

{
"✅ Above breakeven" if metrics['win_rate'] > metrics['breakeven_wr'] else "❌ Below breakeven"
}: WR {metrics['win_rate']*100:.1f}% vs {metrics['breakeven_wr']*100:.1f}% required

## Next Steps

1. {"Promising! Test on random months" if metrics['pnl'] > 0 else "Try: higher RR (1:2), different features, 5m timeframe"}
2. {"Investigate best trades" if metrics['winning_trades'] > 0 else "Analyze why signals fail"}
3. Check hour-by-hour performance

---

*Generated automatically by run_experiment.py*
"""
    
    with open(run_dir / "notes.md", "w", encoding="utf-8") as f:
        f.write(notes)
    
    # Final summary
    progress("=" * 60)
    progress(f"EXPERIMENT COMPLETE: {run_id}")
    progress(f"Results: PnL=${metrics['pnl']:+,.2f}, WR={metrics['win_rate']*100:.1f}%, AUC={metrics['test_auc']:.4f}")
    progress(f"Artifacts saved to: {run_dir}")
    progress("=" * 60)
    
    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "config": config,
        "metrics": metrics
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run quick ML experiment")
    parser.add_argument("--months", type=int, default=2, help="Months of data to use")
    parser.add_argument("--run-id", type=str, default=None, help="Run ID (auto-generated if not specified)")
    parser.add_argument("--skip-download", action="store_true", help="Skip data download, use existing")
    
    args = parser.parse_args()
    
    # Setup logging
    import logging
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    setup_logger("crypto_ml", level="WARNING", log_format="text")
    
    result = run_experiment(
        months=args.months,
        run_id=args.run_id,
        skip_download=args.skip_download
    )
