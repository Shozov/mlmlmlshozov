"""
Optimized ML Strategy with Trade Filters.

Based on diagnostic analysis:
- Filter bad hours (2, 7, 12, 17 UTC)
- Trade only in medium volatility
- Trade with the trend
- Higher threshold for signals
"""

import sys
import pickle
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

from sklearn.metrics import precision_score, roc_auc_score
from sklearn.feature_selection import mutual_info_classif

from src.logger import get_logger, setup_logger
from src.splits import MonthlyDataSplitter, Split
from src.backtest import BacktestEngine, BacktestConfig, BacktestResult, Signal


@dataclass
class OptimizedStrategyConfig:
    """Configuration for optimized strategy."""
    # Trade filters
    exclude_hours: List[int] = field(default_factory=lambda: [2, 7, 12, 17])
    min_volatility_pct: float = 20.0
    max_volatility_pct: float = 90.0
    trade_with_trend: bool = False  # Disabled - too aggressive
    
    # Model settings - very conservative
    num_features: int = 25
    num_leaves: int = 7
    max_depth: int = 4
    min_child_samples: int = 1000
    lambda_l1: float = 5.0
    lambda_l2: float = 5.0
    learning_rate: float = 0.02
    num_boost_round: int = 100
    
    # Signal threshold - adaptive based on model output
    signal_threshold: float = 0.50  # Lower threshold
    
    # Backtest
    initial_capital: float = 10000.0
    sl_distance_pct: float = 0.5


class OptimizedMLStrategy:
    """
    ML strategy with embedded trade filters.
    
    Key improvements over baseline:
    1. Feature selection using mutual information
    2. Simplified model with strong regularization
    3. Time-based trade filters
    4. Volatility regime filtering
    5. Trend alignment
    """
    
    def __init__(self, config: Optional[OptimizedStrategyConfig] = None):
        self.config = config or OptimizedStrategyConfig()
        self.logger = get_logger("crypto_ml.optimized_strategy")
        
        self.model = None
        self.feature_names: List[str] = []
        self.threshold = self.config.signal_threshold
        self._fitted = False
    
    def _get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """Get list of feature columns."""
        exclude_cols = [
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades_count",
            "taker_buy_base_volume", "taker_buy_quote_volume",
            "symbol", "datetime", "hour", "day_of_week",
            "target_long", "target_short", "target_best", "signal"
        ]
        return [c for c in df.columns if c not in exclude_cols]
    
    def _select_features(
        self,
        df: pd.DataFrame,
        target_col: str = "target_long"
    ) -> List[str]:
        """Select top features using mutual information."""
        feature_cols = self._get_feature_columns(df)
        
        X = df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0)
        y = df[target_col].fillna(0).astype(int)
        
        # Calculate mutual information
        mi_scores = mutual_info_classif(X, y, random_state=42, n_neighbors=5)
        
        # Sort and select top features
        sorted_idx = np.argsort(mi_scores)[::-1]
        selected = [feature_cols[i] for i in sorted_idx[:self.config.num_features]]
        
        self.logger.info(f"Selected features: {selected[:5]}...")
        
        return selected
    
    def _apply_filters(self, df: pd.DataFrame, probs: np.ndarray) -> np.ndarray:
        """Apply trade filters with adaptive threshold."""
        # Adaptive threshold: use top percentile of predictions
        # Target ~5 signals per hour = 5 * total_hours
        total_hours = len(probs) / 60
        target_signals = int(total_hours * 5)  # 5 signals per hour
        
        # Find threshold that gives target number of signals
        sorted_probs = np.sort(probs)[::-1]
        if len(sorted_probs) > target_signals:
            adaptive_threshold = sorted_probs[target_signals]
        else:
            adaptive_threshold = sorted_probs[-1]
        
        # Use the higher of adaptive or configured threshold
        effective_threshold = max(adaptive_threshold, 0.3)  # At least 0.3
        
        self.logger.info(f"Adaptive threshold: {effective_threshold:.3f} (target {target_signals} signals)")
        
        signals = (probs >= effective_threshold).astype(int)
        original_signals = signals.sum()
        
        # Time filter
        filtered_by_hour = 0
        if "hour" in df.columns:
            hour_mask = df["hour"].isin(self.config.exclude_hours)
            signals[hour_mask.values] = 0
            filtered_by_hour = (hour_mask & (probs >= effective_threshold)).sum()
        
        # Volatility filter
        filtered_by_vol = 0
        if "atr_14" in df.columns:
            atr = df["atr_14"].values
            low_pct = np.nanpercentile(atr, self.config.min_volatility_pct)
            high_pct = np.nanpercentile(atr, self.config.max_volatility_pct)
            
            vol_mask = (atr < low_pct) | (atr > high_pct)
            before_vol = signals.sum()
            signals[vol_mask] = 0
            filtered_by_vol = before_vol - signals.sum()
        
        # Trend filter (disabled by default)
        filtered_by_trend = 0
        if self.config.trade_with_trend and "ma_slope_50" in df.columns:
            ma_slope = df["ma_slope_50"].values
            before_trend = signals.sum()
            counter_trend = ma_slope < 0
            signals[counter_trend] = 0
            filtered_by_trend = before_trend - signals.sum()
        
        final_signals = signals.sum()
        
        self.logger.info(
            f"Signals: {original_signals} -> {final_signals} "
            f"(hour:-{filtered_by_hour}, vol:-{filtered_by_vol}, trend:-{filtered_by_trend})"
        )
        
        return signals
    
    def train(
        self,
        train_df: pd.DataFrame,
        target_col: str = "target_long"
    ) -> Dict[str, float]:
        """Train the model."""
        # Select features
        self.feature_names = self._select_features(train_df, target_col)
        
        # Prepare data
        X = train_df[self.feature_names].fillna(0).replace([np.inf, -np.inf], 0)
        y = train_df[target_col].fillna(0).astype(int)
        
        self.logger.info(f"Training on {len(X):,} samples, {len(self.feature_names)} features")
        self.logger.info(f"Positive rate: {y.mean()*100:.1f}%")
        
        # Split for validation
        val_size = int(len(X) * 0.2)
        X_train = X.iloc[:-val_size]
        y_train = y.iloc[:-val_size]
        X_val = X.iloc[-val_size:]
        y_val = y.iloc[-val_size:]
        
        # Build LGB params
        lgb_params = {
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",
            "num_leaves": self.config.num_leaves,
            "max_depth": self.config.max_depth,
            "min_child_samples": self.config.min_child_samples,
            "lambda_l1": self.config.lambda_l1,
            "lambda_l2": self.config.lambda_l2,
            "learning_rate": self.config.learning_rate,
            "feature_fraction": 0.6,
            "bagging_fraction": 0.6,
            "bagging_freq": 5,
            "verbose": -1,
            "n_jobs": -1,
            "random_state": 42
        }
        
        # Train
        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        
        callbacks = [
            lgb.early_stopping(30),
            lgb.log_evaluation(period=20)
        ]
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = lgb.train(
                lgb_params,
                train_data,
                num_boost_round=self.config.num_boost_round,
                valid_sets=[train_data, val_data],
                valid_names=["train", "valid"],
                callbacks=callbacks
            )
        
        self._fitted = True
        
        # Evaluate on validation
        y_val_prob = self.model.predict(X_val)
        val_auc = roc_auc_score(y_val, y_val_prob)
        
        return {"val_auc": val_auc}
    
    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Get probability predictions."""
        X = df[self.feature_names].fillna(0).replace([np.inf, -np.inf], 0)
        return self.model.predict(X)
    
    def generate_signals(self, df: pd.DataFrame) -> np.ndarray:
        """Generate filtered signals."""
        probs = self.predict_proba(df)
        signals = self._apply_filters(df, probs)
        return signals
    
    def backtest(
        self,
        df: pd.DataFrame,
        direction: str = "LONG"
    ) -> Optional[BacktestResult]:
        """Run backtest with filtered signals."""
        df = df.copy().reset_index(drop=True)
        
        # Generate signals
        signals = self.generate_signals(df)
        
        if signals.sum() < 10:
            self.logger.warning(f"Only {signals.sum()} signals generated")
            return None
        
        df["_signal"] = signals
        
        def signal_generator(data, bar_idx):
            if bar_idx >= len(df):
                return None
            row = df.iloc[bar_idx]
            if row["_signal"] == 1:
                timestamp = int(row["open_time"]) if "open_time" in row else bar_idx
                return Signal(
                    timestamp=timestamp,
                    direction=direction,
                    sl_distance_pct=self.config.sl_distance_pct
                )
            return None
        
        config = BacktestConfig(
            initial_capital=self.config.initial_capital,
            margin_per_trade_pct=10.0,
            leverage=10
        )
        engine = BacktestEngine(config)
        
        result = engine.run(df, signal_generator)
        return result
    
    def save(self, path: str) -> str:
        """Save model to file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        save_data = {
            "model": self.model,
            "feature_names": self.feature_names,
            "threshold": self.threshold,
            "config": self.config
        }
        
        with open(path, "wb") as f:
            pickle.dump(save_data, f)
        
        return path
    
    def load(self, path: str) -> None:
        """Load model from file."""
        with open(path, "rb") as f:
            save_data = pickle.load(f)
        
        self.model = save_data["model"]
        self.feature_names = save_data["feature_names"]
        self.threshold = save_data["threshold"]
        self.config = save_data["config"]
        self._fitted = True


def run_optimized_strategy(
    data_path: str,
    splits_path: str,
    num_splits: int = 5,
    output_dir: str = "models"
) -> List[Dict]:
    """Run optimized strategy on multiple splits."""
    import logging
    
    # Setup logging
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    setup_logger("crypto_ml", level="INFO", log_format="text")
    setup_logger("crypto_ml.optimized_strategy", level="INFO", log_format="text")
    setup_logger("crypto_ml.backtest", level="WARNING", log_format="text")
    
    logger = get_logger("crypto_ml.optimized_strategy")
    
    # Load data
    logger.info(f"Loading data from {data_path}...")
    df = pd.read_parquet(data_path)
    logger.info(f"Loaded {len(df):,} bars")
    
    # Load splits
    splitter = MonthlyDataSplitter()
    splits, metadata = splitter.load_splits(splits_path)
    logger.info(f"Using {min(num_splits, len(splits))} splits")
    
    results = []
    
    for split_idx, split in enumerate(splits[:num_splits]):
        logger.info(f"\n{'='*60}")
        logger.info(f"Split {split_idx}: {[m.label for m in split.train_months]} -> {[m.label for m in split.test_months]}")
        
        train_df = splitter.filter_data_by_months(df, split.train_months)
        test_df = splitter.filter_data_by_months(df, split.test_months)
        
        logger.info(f"Train: {len(train_df):,}, Test: {len(test_df):,}")
        
        # Create and train strategy
        strategy = OptimizedMLStrategy()
        train_metrics = strategy.train(train_df, "target_long")
        
        logger.info(f"Val AUC: {train_metrics['val_auc']:.4f}")
        
        # Backtest on test set
        bt_result = strategy.backtest(test_df, "LONG")
        
        if bt_result:
            result = {
                "split_idx": split_idx,
                "train_months": [m.label for m in split.train_months],
                "test_months": [m.label for m in split.test_months],
                "val_auc": train_metrics["val_auc"],
                "backtest_pnl": bt_result.total_pnl,
                "backtest_return": (bt_result.final_equity - 10000) / 10000 * 100,
                "backtest_win_rate": bt_result.win_rate,
                "backtest_trades": bt_result.total_trades,
                "backtest_sharpe": bt_result.sharpe_ratio,
                "backtest_max_dd": bt_result.max_drawdown_pct,
            }
            results.append(result)
            
            logger.info(
                f"Backtest: PnL=${bt_result.total_pnl:.2f} ({result['backtest_return']:.1f}%), "
                f"WR={bt_result.win_rate*100:.1f}%, "
                f"Trades={bt_result.total_trades}, "
                f"Sharpe={bt_result.sharpe_ratio:.2f}"
            )
        else:
            logger.warning("Backtest failed or insufficient signals")
    
    # Print summary
    print("\n" + "=" * 80)
    print("OPTIMIZED STRATEGY RESULTS")
    print("=" * 80)
    
    if results:
        avg_pnl = np.mean([r["backtest_pnl"] for r in results])
        avg_return = np.mean([r["backtest_return"] for r in results])
        avg_wr = np.mean([r["backtest_win_rate"] for r in results])
        avg_trades = np.mean([r["backtest_trades"] for r in results])
        
        print(f"\nAverages across {len(results)} splits:")
        print(f"  PnL: ${avg_pnl:.2f} ({avg_return:.1f}%)")
        print(f"  Win Rate: {avg_wr*100:.1f}%")
        print(f"  Trades: {avg_trades:.0f}")
        
        print("\n" + "-" * 80)
        print("Per-Split Results:")
        print("-" * 80)
        
        for r in results:
            print(
                f"Split {r['split_idx']}: "
                f"PnL=${r['backtest_pnl']:.0f} ({r['backtest_return']:.1f}%), "
                f"WR={r['backtest_win_rate']*100:.1f}%, "
                f"Trades={r['backtest_trades']}"
            )
        
        # Save best model
        if results:
            best_idx = np.argmax([r["backtest_pnl"] for r in results])
            logger.info(f"\nBest split: {best_idx} with PnL=${results[best_idx]['backtest_pnl']:.2f}")
    else:
        print("No successful results")
    
    print("=" * 80)
    
    # Export results
    import json
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    with open(f"{output_dir}/optimized_strategy_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    
    return results


if __name__ == "__main__":
    import glob
    
    # Find labeled data file
    labeled_files = glob.glob("dataset/ETHUSDT_1m_labeled.parquet")
    if not labeled_files:
        print("ERROR: No labeled file found. Run: python -m src.labeling")
        sys.exit(1)
    
    # Find splits file
    splits_files = glob.glob("configs/splits.json")
    if not splits_files:
        print("ERROR: No splits file found. Run: python -m src.splits")
        sys.exit(1)
    
    data_path = labeled_files[0]
    splits_path = splits_files[0]
    
    # Number of splits
    num_splits = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    
    # Run strategy
    results = run_optimized_strategy(
        data_path, splits_path,
        num_splits=num_splits,
        output_dir="models"
    )
    
    print(f"\nResults saved to: models/optimized_strategy_results.json")
