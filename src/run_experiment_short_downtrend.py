"""
Experiment H3: SHORT only in downtrend
Based on research notes: downtrend+SHORT showed 38.5% WR (profitable!)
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
    
    # Trend indicators
    df["ma_20"] = df["close"].rolling(20).mean()
    df["ma_50"] = df["close"].rolling(50).mean()
    df["ma_100"] = df["close"].rolling(100).mean()
    
    # Downtrend: price below MA50 and MA50 below MA100
    df["in_downtrend"] = ((df["close"] < df["ma_50"]) & (df["ma_50"] < df["ma_100"])).astype(int)
    
    # Momentum features for SHORT
    df["price_vs_ma50"] = (df["close"] - df["ma_50"]) / df["ma_50"]
    df["ma50_slope"] = (df["ma_50"] - df["ma_50"].shift(10)) / df["ma_50"].shift(10)
    
    return df


def create_labels_short(df: pd.DataFrame, sl_pct: float = 0.5, rr: float = 3.0, max_bars: int = 500) -> pd.DataFrame:
    """Create SHORT labels only"""
    progress(f"Creating SHORT labels: SL={sl_pct}%, TP={sl_pct * rr}%")
    
    df = df.copy()
    n = len(df)
    closes = df["close"].values
    highs = df["high"].values
    lows = df["low"].values
    
    target_short = np.full(n, np.nan)
    
    start_time = time.time()
    warmup = 100
    
    for i in range(warmup, n - max_bars):
        entry_price = closes[i]
        
        # SHORT only
        sl_short = entry_price * (1 + sl_pct / 100)
        tp_short = entry_price * (1 - sl_pct * rr / 100)
        
        for j in range(1, min(max_bars, n - i)):
            if highs[i + j] >= sl_short:
                target_short[i] = 0
                break
            if lows[i + j] <= tp_short:
                target_short[i] = 1
                break
        
        if i % 10000 == 0:
            progress("Labeling SHORT", i - warmup, n - max_bars - warmup, start_time)
    
    df["target_short"] = target_short
    
    valid = df["target_short"].notna().sum()
    wins = (df["target_short"] == 1).sum()
    
    # Stats for downtrend only
    downtrend_mask = df["in_downtrend"] == 1
    valid_dt = df.loc[downtrend_mask, "target_short"].notna().sum()
    wins_dt = (df.loc[downtrend_mask, "target_short"] == 1).sum()
    
    progress(f"Labels SHORT: All {wins}/{valid} ({wins/valid*100:.1f}% WR)")
    progress(f"Labels SHORT in Downtrend: {wins_dt}/{valid_dt} ({wins_dt/valid_dt*100:.1f}% WR)" if valid_dt > 0 else "No downtrend samples")
    
    return df


def run_experiment_short_downtrend():
    """Experiment: SHORT only in downtrend"""
    
    run_id = "exp_short_downtrend"
    run_dir = Path("runs") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    
    progress(f"=== Experiment: {run_id} ===")
    progress("Hypothesis H3: SHORT in downtrend showed 38.5% WR in research")
    experiment_start = time.time()
    
    config = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "hypothesis": "H3: SHORT only in downtrend (38.5% WR in research)",
        "sl_pct": 0.5,
        "tp_pct": 1.5,
        "rr": 3.0,
        "direction": "SHORT",
        "filter": "downtrend only (MA20 < MA50 < MA100)",
        "leverage": 10
    }
    
    # Load data
    progress("Loading data...")
    import glob
    existing = glob.glob("dataset/ETHUSDT_1m_*.parquet")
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
        "hour_sin", "hour_cos",
        "price_vs_ma50", "ma50_slope"
    ]
    
    # Labels
    df = create_labels_short(df)
    
    # Split
    split_idx = int(len(df) * 0.7)
    df_train_raw = df.iloc[:split_idx].copy()
    df_test_raw = df.iloc[split_idx:].copy()
    
    # Filter to downtrend only for training
    df_train = df_train_raw[
        (df_train_raw["target_short"].notna()) & 
        (df_train_raw["in_downtrend"] == 1)
    ].copy()
    
    df_test = df_test_raw[df_test_raw["target_short"].notna()].copy()
    
    progress(f"Train (downtrend only): {len(df_train):,}")
    progress(f"Test (all): {len(df_test):,}")
    progress(f"Test downtrend samples: {(df_test['in_downtrend'] == 1).sum():,}")
    
    if len(df_train) < 1000:
        progress("WARNING: Not enough downtrend samples for training!")
        # Use all samples but add downtrend as feature
        df_train = df_train_raw[df_train_raw["target_short"].notna()].copy()
    
    # Train on SHORT labels
    X_train = df_train[feature_cols].fillna(0).replace([np.inf, -np.inf], 0).values
    y_train = df_train["target_short"].astype(int).values
    
    params = {
        "objective": "binary",
        "metric": "auc",
        "num_leaves": 8,
        "max_depth": 3,
        "min_child_samples": 300,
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
    y_test = df_test["target_short"].astype(int).values
    test_probs = model.predict(X_test)
    test_auc = roc_auc_score(y_test, test_probs)
    
    # AUC for downtrend subset
    dt_mask = df_test["in_downtrend"] == 1
    if dt_mask.sum() > 0:
        dt_auc = roc_auc_score(y_test[dt_mask], test_probs[dt_mask])
        progress(f"Test AUC (all): {test_auc:.4f}, Test AUC (downtrend): {dt_auc:.4f}")
    else:
        dt_auc = None
        progress(f"Test AUC: {test_auc:.4f}")
    
    # Backtest: only trade in downtrend
    progress("Running backtest (SHORT in downtrend only)...")
    
    df_bt = df_test.copy().reset_index(drop=True)
    probs = model.predict(df_bt[feature_cols].fillna(0).values)
    
    # Threshold for top 10% of downtrend signals
    dt_probs = probs[df_bt["in_downtrend"] == 1]
    if len(dt_probs) > 0:
        threshold = np.percentile(dt_probs, 90)
    else:
        threshold = np.percentile(probs, 95)
    threshold = max(threshold, 0.2)
    
    # Generate signals only in downtrend
    signals = ((probs >= threshold) & (df_bt["in_downtrend"] == 1)).astype(int)
    df_bt["_signal"] = signals
    
    progress(f"Signals: {signals.sum()} (threshold={threshold:.3f})")
    
    def signal_gen(data, idx):
        if idx >= len(df_bt):
            return None
        if df_bt.iloc[idx]["_signal"] == 1:
            ts = int(df_bt.iloc[idx]["open_time"])
            return Signal(timestamp=ts, direction=Direction.SHORT, sl_distance_pct=0.5)
        return None
    
    bt_config = BacktestConfig(
        initial_capital=10000,
        margin_per_trade_pct=10.0,
        leverage=10,
        taker_fee_pct=0.04,
        slippage_bps=5
    )
    
    engine = BacktestEngine(bt_config)
    result = engine.run(df_bt, signal_gen)
    
    progress(f"Backtest: PnL=${result.total_pnl:.2f}, WR={result.win_rate*100:.1f}%, Trades={result.total_trades}")
    
    # Also run without downtrend filter for comparison
    progress("Running comparison backtest (SHORT all)...")
    signals_all = (probs >= np.percentile(probs, 95)).astype(int)
    df_bt["_signal_all"] = signals_all
    
    def signal_gen_all(data, idx):
        if idx >= len(df_bt):
            return None
        if df_bt.iloc[idx]["_signal_all"] == 1:
            ts = int(df_bt.iloc[idx]["open_time"])
            return Signal(timestamp=ts, direction=Direction.SHORT, sl_distance_pct=0.5)
        return None
    
    engine2 = BacktestEngine(bt_config)
    result_all = engine2.run(df_bt, signal_gen_all)
    progress(f"Backtest (all SHORT): PnL=${result_all.total_pnl:.2f}, WR={result_all.win_rate*100:.1f}%, Trades={result_all.total_trades}")
    
    # Metrics
    metrics = {
        "test_auc": test_auc,
        "test_auc_downtrend": dt_auc,
        "threshold": threshold,
        "downtrend_filter": {
            "pnl": result.total_pnl,
            "return_pct": result.return_pct * 100,
            "win_rate": result.win_rate,
            "total_trades": result.total_trades,
            "profit_factor": result.profit_factor,
            "max_drawdown_pct": result.max_drawdown_pct * 100
        },
        "no_filter": {
            "pnl": result_all.total_pnl,
            "return_pct": result_all.return_pct * 100,
            "win_rate": result_all.win_rate,
            "total_trades": result_all.total_trades
        },
        "breakeven_wr": 0.25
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
    dt_res = metrics["downtrend_filter"]
    notes = f"""# Experiment: {run_id}

**Hypothesis:** H3 — SHORT only in downtrend showed 38.5% WR in initial research

**Date:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}  
**Duration:** {elapsed:.1f}s

## Configuration
- Direction: SHORT only
- Filter: Downtrend (price < MA50 < MA100)
- SL: 0.5%, TP: 1.5% (RR=1:3)

## Results

### With Downtrend Filter
| Metric | Value |
|--------|-------|
| Test AUC | {test_auc:.4f} |
| Trades | {dt_res['total_trades']} |
| Win Rate | {dt_res['win_rate']*100:.1f}% |
| PnL | ${dt_res['pnl']:+,.2f} |
| Return | {dt_res['return_pct']:+.2f}% |
| Profit Factor | {dt_res['profit_factor']:.2f} |

### Without Filter (all SHORT)
| Metric | Value |
|--------|-------|
| Trades | {metrics['no_filter']['total_trades']} |
| Win Rate | {metrics['no_filter']['win_rate']*100:.1f}% |
| PnL | ${metrics['no_filter']['pnl']:+,.2f} |

## Comparison with Baseline

| Experiment | PnL | Win Rate |
|------------|-----|----------|
| Baseline (LONG, RR=1:3) | -$1,655 | 23.0% |
| RR=1:2 (LONG) | -$2,418 | 18.8% |
| **SHORT + Downtrend** | ${dt_res['pnl']:+,.0f} | {dt_res['win_rate']*100:.1f}% |

## Conclusion

{
"✅ HYPOTHESIS CONFIRMED" if dt_res['pnl'] > 0 else "❌ Hypothesis not confirmed on this sample"
}

{
"Downtrend filter improves results" if dt_res['pnl'] > metrics['no_filter']['pnl'] else "Downtrend filter does not help"
}

## Next Steps

1. {'Extend to more months' if dt_res['pnl'] > 0 else 'Try other filters (time-based, volatility)'}
2. {'Test on random months for robustness' if dt_res['pnl'] > 0 else 'Analyze failed trades'}
"""
    
    with open(run_dir / "notes.md", "w", encoding="utf-8") as f:
        f.write(notes)
    
    progress("=" * 60)
    progress(f"COMPLETE: {run_id}")
    progress(f"SHORT+Downtrend: PnL=${dt_res['pnl']:+,.2f}, WR={dt_res['win_rate']*100:.1f}%")
    progress(f"SHORT (all): PnL=${metrics['no_filter']['pnl']:+,.2f}")
    progress("=" * 60)


if __name__ == "__main__":
    import logging
    for h in logging.root.handlers[:]:
        logging.root.removeHandler(h)
    setup_logger("crypto_ml", level="WARNING", log_format="text")
    
    run_experiment_short_downtrend()
