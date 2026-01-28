"""
Simple ML Strategy - minimal complexity for debugging.
"""

import sys
import warnings
from pathlib import Path
from typing import List, Optional
import json

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, precision_score

from src.logger import get_logger, setup_logger
from src.splits import MonthlyDataSplitter, Split
from src.backtest import BacktestEngine, BacktestConfig, BacktestResult, Signal


def get_feature_cols(df: pd.DataFrame) -> List[str]:
    """Get feature columns."""
    exclude = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades_count",
        "taker_buy_base_volume", "taker_buy_quote_volume",
        "symbol", "datetime", "hour", "day_of_week",
        "target_long", "target_short", "target_best"
    ]
    return [c for c in df.columns if c not in exclude]


def run_simple_test(
    data_path: str,
    splits_path: str,
    num_splits: int = 3
):
    """Run simple ML test."""
    import logging
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    setup_logger("crypto_ml", level="INFO", log_format="text")
    
    logger = get_logger("crypto_ml.simple_ml")
    
    # Load data
    logger.info(f"Loading {data_path}...")
    df = pd.read_parquet(data_path)
    logger.info(f"Loaded {len(df):,} rows")
    
    # Load splits
    splitter = MonthlyDataSplitter()
    splits, _ = splitter.load_splits(splits_path)
    
    results = []
    
    for split_idx, split in enumerate(splits[:num_splits]):
        logger.info(f"\n{'='*60}")
        logger.info(f"Split {split_idx}")
        
        train_df = splitter.filter_data_by_months(df, split.train_months)
        test_df = splitter.filter_data_by_months(df, split.test_months)
        
        logger.info(f"Train: {len(train_df):,}, Test: {len(test_df):,}")
        
        # Features
        feature_cols = get_feature_cols(train_df)
        # Use only top 15 simple features
        simple_features = [
            'return_5', 'return_10', 'return_20',
            'atr_14', 'atr_pct_14',
            'rsi_14', 'rsi_7',
            'bb_position_20', 'bb_width_20',
            'volume_ratio_20',
            'ma_slope_20', 'ma_slope_50',
            'hour_sin', 'hour_cos',
            'volatility_20'
        ]
        feature_cols = [f for f in simple_features if f in feature_cols]
        logger.info(f"Using {len(feature_cols)} features: {feature_cols[:5]}...")
        
        # Prepare data
        X_train = train_df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0).values
        y_train = train_df['target_long'].fillna(0).astype(int).values
        
        X_test = test_df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0).values
        y_test = test_df['target_long'].fillna(0).astype(int).values
        
        logger.info(f"Train positive rate: {y_train.mean()*100:.1f}%")
        logger.info(f"Test positive rate: {y_test.mean()*100:.1f}%")
        
        # Very simple model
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
        
        train_data = lgb.Dataset(X_train, label=y_train)
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = lgb.train(
                params,
                train_data,
                num_boost_round=100,
                valid_sets=[train_data],
                callbacks=[lgb.log_evaluation(20)]
            )
        
        # Predictions
        train_probs = model.predict(X_train)
        test_probs = model.predict(X_test)
        
        logger.info(f"Train probs: min={train_probs.min():.3f}, max={train_probs.max():.3f}, mean={train_probs.mean():.3f}")
        logger.info(f"Test probs: min={test_probs.min():.3f}, max={test_probs.max():.3f}, mean={test_probs.mean():.3f}")
        
        # AUC
        train_auc = roc_auc_score(y_train, train_probs)
        test_auc = roc_auc_score(y_test, test_probs)
        logger.info(f"Train AUC: {train_auc:.4f}, Test AUC: {test_auc:.4f}")
        
        # Find threshold for ~5 signals per hour
        total_hours = len(test_probs) / 60
        target_signals = int(total_hours * 3)  # 3 signals per hour
        
        sorted_probs = np.sort(test_probs)[::-1]
        threshold = sorted_probs[min(target_signals, len(sorted_probs)-1)]
        threshold = max(threshold, 0.15)  # At least 15%
        
        logger.info(f"Using threshold: {threshold:.3f} (target {target_signals} signals)")
        
        # Generate signals
        signals = (test_probs >= threshold).astype(int)
        
        # Apply time filter (exclude bad hours)
        bad_hours = [2, 7, 12, 17]
        if 'hour' in test_df.columns:
            hour_mask = test_df['hour'].isin(bad_hours).values
            signals[hour_mask] = 0
        
        num_signals = signals.sum()
        logger.info(f"Generated {num_signals} signals ({num_signals/total_hours:.1f} per hour)")
        
        if num_signals < 10:
            logger.warning("Not enough signals for backtest")
            continue
        
        # Precision at threshold
        test_pred = (test_probs >= threshold).astype(int)
        test_precision = precision_score(y_test, test_pred, zero_division=0)
        logger.info(f"Test precision at threshold: {test_precision:.4f}")
        
        # Run backtest
        test_df_bt = test_df.copy().reset_index(drop=True)
        test_df_bt['_signal'] = signals
        
        def signal_gen(data, idx):
            if idx >= len(test_df_bt):
                return None
            row = test_df_bt.iloc[idx]
            if row['_signal'] == 1:
                ts = int(row['open_time']) if 'open_time' in row else idx
                return Signal(timestamp=ts, direction="LONG", sl_distance_pct=0.5)
            return None
        
        config = BacktestConfig(
            initial_capital=10000,
            margin_per_trade_pct=10.0,
            leverage=10
        )
        engine = BacktestEngine(config)
        
        try:
            bt_result = engine.run(test_df_bt, signal_gen)
            
            logger.info(f"Backtest: PnL=${bt_result.total_pnl:.2f}, WR={bt_result.win_rate*100:.1f}%, Trades={bt_result.total_trades}")
            
            result = {
                "split": split_idx,
                "train_auc": train_auc,
                "test_auc": test_auc,
                "test_precision": test_precision,
                "threshold": threshold,
                "num_signals": num_signals,
                "pnl": bt_result.total_pnl,
                "return_pct": (bt_result.final_equity - 10000) / 100,
                "win_rate": bt_result.win_rate,
                "trades": bt_result.total_trades,
                "sharpe": bt_result.sharpe_ratio
            }
            results.append(result)
            
        except Exception as e:
            logger.error(f"Backtest failed: {e}")
    
    # Summary
    print("\n" + "="*70)
    print("SIMPLE ML STRATEGY RESULTS")
    print("="*70)
    
    if results:
        for r in results:
            print(f"Split {r['split']}: PnL=${r['pnl']:.0f} ({r['return_pct']:.1f}%), WR={r['win_rate']*100:.0f}%, AUC={r['test_auc']:.3f}")
        
        avg_pnl = np.mean([r['pnl'] for r in results])
        avg_return = np.mean([r['return_pct'] for r in results])
        avg_wr = np.mean([r['win_rate'] for r in results])
        
        print(f"\nAverage: PnL=${avg_pnl:.0f} ({avg_return:.1f}%), WR={avg_wr*100:.0f}%")
    else:
        print("No results")
    
    print("="*70)
    
    # Save results
    Path("models").mkdir(exist_ok=True)
    with open("models/simple_ml_results.json", "w") as f:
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
    
    results = run_simple_test(labeled[0], splits[0], num_splits)
