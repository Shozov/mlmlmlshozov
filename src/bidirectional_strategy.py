"""
Bidirectional ML Strategy - LONG and SHORT with strict filters.

Key changes:
1. Test both LONG and SHORT directions
2. Higher threshold for fewer, better signals
3. Trend-aligned trading only
"""

import sys
import warnings
from pathlib import Path
from typing import List, Optional
import json

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

from src.logger import get_logger, setup_logger
from src.splits import MonthlyDataSplitter
from src.backtest import BacktestEngine, BacktestConfig, BacktestResult, Signal


def run_bidirectional_test(
    data_path: str,
    splits_path: str,
    num_splits: int = 3
):
    """Run bidirectional ML test with LONG and SHORT."""
    import logging
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    setup_logger("crypto_ml", level="INFO", log_format="text")
    
    logger = get_logger("crypto_ml.bidir")
    
    # Load data
    logger.info(f"Loading {data_path}...")
    df = pd.read_parquet(data_path)
    logger.info(f"Loaded {len(df):,} rows")
    
    # Load splits
    splitter = MonthlyDataSplitter()
    splits, _ = splitter.load_splits(splits_path)
    
    # Features to use
    simple_features = [
        'return_5', 'return_10', 'return_20', 'return_50',
        'atr_14', 'atr_pct_14',
        'rsi_14', 'rsi_7',
        'bb_position_20', 'bb_width_20',
        'volume_ratio_20',
        'ma_slope_20', 'ma_slope_50',
        'adx_14', 'momentum_10'
    ]
    
    results = []
    
    for split_idx, split in enumerate(splits[:num_splits]):
        logger.info(f"\n{'='*70}")
        logger.info(f"Split {split_idx}: {[m.label for m in split.train_months]} -> {[m.label for m in split.test_months]}")
        
        train_df = splitter.filter_data_by_months(df, split.train_months)
        test_df = splitter.filter_data_by_months(df, split.test_months)
        
        feature_cols = [f for f in simple_features if f in train_df.columns]
        logger.info(f"Train: {len(train_df):,}, Test: {len(test_df):,}, Features: {len(feature_cols)}")
        
        # Prepare data
        X_train = train_df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0).values
        X_test = test_df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0).values
        
        y_train_long = train_df['target_long'].fillna(0).astype(int).values
        y_train_short = train_df['target_short'].fillna(0).astype(int).values
        y_test_long = test_df['target_long'].fillna(0).astype(int).values
        y_test_short = test_df['target_short'].fillna(0).astype(int).values
        
        logger.info(f"LONG positive rate: train={y_train_long.mean()*100:.1f}%, test={y_test_long.mean()*100:.1f}%")
        logger.info(f"SHORT positive rate: train={y_train_short.mean()*100:.1f}%, test={y_test_short.mean()*100:.1f}%")
        
        # Model parameters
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
        
        # Train LONG model
        logger.info("Training LONG model...")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model_long = lgb.train(
                params,
                lgb.Dataset(X_train, label=y_train_long),
                num_boost_round=100,
                callbacks=[lgb.log_evaluation(50)]
            )
        
        # Train SHORT model
        logger.info("Training SHORT model...")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model_short = lgb.train(
                params,
                lgb.Dataset(X_train, label=y_train_short),
                num_boost_round=100,
                callbacks=[lgb.log_evaluation(50)]
            )
        
        # Get predictions
        prob_long = model_long.predict(X_test)
        prob_short = model_short.predict(X_test)
        
        auc_long = roc_auc_score(y_test_long, prob_long)
        auc_short = roc_auc_score(y_test_short, prob_short)
        
        logger.info(f"LONG Test AUC: {auc_long:.4f}")
        logger.info(f"SHORT Test AUC: {auc_short:.4f}")
        
        # Strategy: pick direction based on higher probability
        # Only trade when probability exceeds threshold
        
        # Use top 1% of signals only (very selective)
        total_hours = len(X_test) / 60
        target_signals = int(total_hours * 1)  # Only 1 signal per hour
        
        # Find threshold for each direction
        sorted_long = np.sort(prob_long)[::-1]
        sorted_short = np.sort(prob_short)[::-1]
        
        thresh_long = sorted_long[min(target_signals, len(sorted_long)-1)]
        thresh_short = sorted_short[min(target_signals, len(sorted_short)-1)]
        
        # Ensure minimum threshold
        thresh_long = max(thresh_long, 0.25)
        thresh_short = max(thresh_short, 0.25)
        
        logger.info(f"LONG threshold: {thresh_long:.3f}, SHORT threshold: {thresh_short:.3f}")
        
        # Generate signals with trend alignment
        test_df_bt = test_df.copy().reset_index(drop=True)
        
        signals = np.zeros(len(test_df_bt), dtype=int)  # 0=none, 1=LONG, -1=SHORT
        
        # Get trend from MA slope
        if 'ma_slope_50' in test_df_bt.columns:
            ma_slope = test_df_bt['ma_slope_50'].values
            uptrend = ma_slope > 0.0005
            downtrend = ma_slope < -0.0005
        else:
            uptrend = np.ones(len(test_df_bt), dtype=bool)
            downtrend = np.ones(len(test_df_bt), dtype=bool)
        
        # LONG signals: high prob + uptrend
        long_mask = (prob_long >= thresh_long) & uptrend
        signals[long_mask] = 1
        
        # SHORT signals: high prob + downtrend
        short_mask = (prob_short >= thresh_short) & downtrend
        signals[short_mask] = -1
        
        # Filter bad hours
        bad_hours = [2, 7, 12, 17]
        if 'hour' in test_df_bt.columns:
            hour_mask = test_df_bt['hour'].isin(bad_hours).values
            signals[hour_mask] = 0
        
        num_long = (signals == 1).sum()
        num_short = (signals == -1).sum()
        total_signals = num_long + num_short
        
        logger.info(f"Signals: {num_long} LONG, {num_short} SHORT = {total_signals} total ({total_signals/total_hours:.1f}/hr)")
        
        if total_signals < 10:
            logger.warning("Not enough signals")
            continue
        
        # Run backtest
        test_df_bt['_signal'] = signals
        
        def signal_gen(data, idx):
            if idx >= len(test_df_bt):
                return None
            row = test_df_bt.iloc[idx]
            sig = row['_signal']
            if sig == 1:
                ts = int(row['open_time']) if 'open_time' in row else idx
                return Signal(timestamp=ts, direction="LONG", sl_distance_pct=0.5)
            elif sig == -1:
                ts = int(row['open_time']) if 'open_time' in row else idx
                return Signal(timestamp=ts, direction="SHORT", sl_distance_pct=0.5)
            return None
        
        config = BacktestConfig(
            initial_capital=10000,
            margin_per_trade_pct=10.0,
            leverage=10
        )
        engine = BacktestEngine(config)
        
        try:
            bt = engine.run(test_df_bt, signal_gen)
            
            logger.info(f"Backtest: PnL=${bt.total_pnl:.2f}, WR={bt.win_rate*100:.1f}%, Trades={bt.total_trades}")
            
            # Analyze by direction
            long_trades = [t for t in bt.trades if t.direction == "LONG"]
            short_trades = [t for t in bt.trades if t.direction == "SHORT"]
            
            long_pnl = sum(t.pnl for t in long_trades)
            short_pnl = sum(t.pnl for t in short_trades)
            long_wr = sum(1 for t in long_trades if t.pnl > 0) / len(long_trades) if long_trades else 0
            short_wr = sum(1 for t in short_trades if t.pnl > 0) / len(short_trades) if short_trades else 0
            
            logger.info(f"  LONG: {len(long_trades)} trades, PnL=${long_pnl:.0f}, WR={long_wr*100:.0f}%")
            logger.info(f"  SHORT: {len(short_trades)} trades, PnL=${short_pnl:.0f}, WR={short_wr*100:.0f}%")
            
            results.append({
                "split": split_idx,
                "auc_long": auc_long,
                "auc_short": auc_short,
                "total_pnl": bt.total_pnl,
                "return_pct": (bt.final_equity - 10000) / 100,
                "win_rate": bt.win_rate,
                "total_trades": bt.total_trades,
                "long_trades": len(long_trades),
                "long_pnl": long_pnl,
                "long_wr": long_wr,
                "short_trades": len(short_trades),
                "short_pnl": short_pnl,
                "short_wr": short_wr,
                "sharpe": bt.sharpe_ratio
            })
            
        except Exception as e:
            logger.error(f"Backtest failed: {e}")
    
    # Summary
    print("\n" + "="*80)
    print("BIDIRECTIONAL STRATEGY RESULTS")
    print("="*80)
    
    if results:
        print("\nPer-Split Results:")
        print("-"*80)
        for r in results:
            print(f"Split {r['split']}: Total PnL=${r['total_pnl']:.0f} ({r['return_pct']:.1f}%), WR={r['win_rate']*100:.0f}%")
            print(f"    LONG: {r['long_trades']} trades, ${r['long_pnl']:.0f}, WR={r['long_wr']*100:.0f}%")
            print(f"    SHORT: {r['short_trades']} trades, ${r['short_pnl']:.0f}, WR={r['short_wr']*100:.0f}%")
        
        avg_pnl = np.mean([r['total_pnl'] for r in results])
        avg_return = np.mean([r['return_pct'] for r in results])
        avg_wr = np.mean([r['win_rate'] for r in results])
        avg_long_pnl = np.mean([r['long_pnl'] for r in results])
        avg_short_pnl = np.mean([r['short_pnl'] for r in results])
        
        print(f"\nAverages:")
        print(f"  Total: PnL=${avg_pnl:.0f} ({avg_return:.1f}%), WR={avg_wr*100:.0f}%")
        print(f"  LONG contribution: ${avg_long_pnl:.0f}")
        print(f"  SHORT contribution: ${avg_short_pnl:.0f}")
    else:
        print("No results")
    
    print("="*80)
    
    # Save
    Path("models").mkdir(exist_ok=True)
    with open("models/bidirectional_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    
    return results


if __name__ == "__main__":
    import glob
    
    labeled = glob.glob("dataset/ETHUSDT_1m_labeled.parquet")
    splits = glob.glob("configs/splits.json")
    
    if not labeled or not splits:
        print("Missing data files")
        sys.exit(1)
    
    num_splits = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    
    run_bidirectional_test(labeled[0], splits[0], num_splits)
