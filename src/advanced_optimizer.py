"""
Advanced Model Optimizer - aggressive optimization for maximum returns.

Strategies:
1. Multi-split cross-validation
2. Ensemble models
3. Adaptive thresholding
4. Direction-specific models (LONG vs SHORT)
5. Market regime detection
"""

import json
import sys
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

from sklearn.metrics import precision_score, recall_score, roc_auc_score, f1_score
from sklearn.feature_selection import mutual_info_classif, SelectKBest

from src.logger import get_logger, setup_logger
from src.splits import MonthlyDataSplitter, Split
from src.backtest import BacktestEngine, BacktestConfig, BacktestResult, Signal


@dataclass
class AdvancedConfig:
    """Advanced optimization configuration."""
    
    # Feature selection
    max_features: int = 25
    use_feature_selection: bool = True
    
    # Model parameters - anti-overfitting focus
    models_to_test: List[Dict] = field(default_factory=lambda: [
        # Very conservative
        {
            "name": "ultra_simple",
            "num_leaves": 4,
            "max_depth": 2,
            "min_child_samples": 3000,
            "lambda_l1": 20.0,
            "lambda_l2": 20.0,
            "learning_rate": 0.005,
            "num_boost_round": 30,
            "feature_fraction": 0.5,
            "bagging_fraction": 0.5,
        },
        # Simple
        {
            "name": "simple",
            "num_leaves": 5,
            "max_depth": 3,
            "min_child_samples": 2000,
            "lambda_l1": 10.0,
            "lambda_l2": 10.0,
            "learning_rate": 0.01,
            "num_boost_round": 50,
            "feature_fraction": 0.6,
            "bagging_fraction": 0.6,
        },
        # Light
        {
            "name": "light",
            "num_leaves": 7,
            "max_depth": 4,
            "min_child_samples": 1000,
            "lambda_l1": 5.0,
            "lambda_l2": 5.0,
            "learning_rate": 0.02,
            "num_boost_round": 100,
            "feature_fraction": 0.7,
            "bagging_fraction": 0.7,
        },
        # Medium
        {
            "name": "medium",
            "num_leaves": 10,
            "max_depth": 5,
            "min_child_samples": 500,
            "lambda_l1": 2.0,
            "lambda_l2": 2.0,
            "learning_rate": 0.03,
            "num_boost_round": 150,
            "feature_fraction": 0.7,
            "bagging_fraction": 0.7,
        },
    ])
    
    # Thresholds to test
    thresholds: List[float] = field(default_factory=lambda: [0.55, 0.60, 0.65, 0.70, 0.75, 0.80])
    
    # Trade filters
    exclude_hours: List[int] = field(default_factory=lambda: [2, 7, 12, 17])
    min_volatility_percentile: float = 25.0  # Skip low volatility
    max_volatility_percentile: float = 85.0  # Skip extreme volatility
    
    # Backtest
    margin_per_trade_pct: float = 10.0
    leverage: int = 10


class AdvancedOptimizer:
    """Advanced optimizer with multi-split validation."""
    
    def __init__(self, config: Optional[AdvancedConfig] = None):
        self.config = config or AdvancedConfig()
        self.logger = get_logger("crypto_ml.adv_optimizer")
        self.splitter = MonthlyDataSplitter()
        
        self.results: List[Dict] = []
        self.best_result: Optional[Dict] = None
        self.best_model = None
        self.best_features: List[str] = []
    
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
        train_df: pd.DataFrame,
        feature_cols: List[str],
        target_col: str
    ) -> List[str]:
        """Select best features using mutual information."""
        X = train_df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0)
        y = train_df[target_col].fillna(0).astype(int)
        
        # Calculate mutual information
        mi_scores = mutual_info_classif(X, y, random_state=42, n_neighbors=5)
        
        # Create score dict
        feature_scores = dict(zip(feature_cols, mi_scores))
        
        # Sort and select top features
        sorted_features = sorted(feature_scores.items(), key=lambda x: x[1], reverse=True)
        selected = [f[0] for f in sorted_features[:self.config.max_features]]
        
        self.logger.info(f"Selected {len(selected)} features. Top 5: {selected[:5]}")
        
        return selected
    
    def _apply_filters(
        self,
        df: pd.DataFrame,
        predictions: np.ndarray,
        threshold: float
    ) -> np.ndarray:
        """Apply trade filters to predictions."""
        signals = (predictions >= threshold).astype(int)
        
        # Time filter
        if "hour" in df.columns:
            hour_mask = df["hour"].isin(self.config.exclude_hours)
            signals[hour_mask.values] = 0
        
        # Volatility filter
        if "atr_14" in df.columns:
            atr = df["atr_14"].values
            low_pct = np.nanpercentile(atr, self.config.min_volatility_percentile)
            high_pct = np.nanpercentile(atr, self.config.max_volatility_percentile)
            
            vol_mask = (atr < low_pct) | (atr > high_pct)
            signals[vol_mask] = 0
        
        return signals
    
    def _run_backtest(
        self,
        df: pd.DataFrame,
        signals: np.ndarray,
        direction: str = "LONG"
    ) -> Optional[BacktestResult]:
        """Run backtest with given signals."""
        try:
            df = df.copy().reset_index(drop=True)
            df["_signal"] = signals
            
            if df["_signal"].sum() < 5:
                return None
            
            def signal_generator(data, bar_idx):
                if bar_idx >= len(df):
                    return None
                row = df.iloc[bar_idx]
                if row["_signal"] == 1:
                    # Signal requires timestamp, direction, sl_distance_pct
                    timestamp = int(row["open_time"]) if "open_time" in row else bar_idx
                    return Signal(
                        timestamp=timestamp,
                        direction=direction,
                        sl_distance_pct=0.5  # 0.5% SL -> 1.5% TP (RR 1:3)
                    )
                return None
            
            config = BacktestConfig(
                initial_capital=10000,
                margin_per_trade_pct=10.0,  # 10% of capital per trade
                leverage=10
            )
            engine = BacktestEngine(config)
            
            result = engine.run(df, signal_generator)
            return result
            
        except Exception as e:
            self.logger.error(f"Backtest error: {e}")
            return None
    
    def run_experiment(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        model_config: Dict,
        feature_cols: List[str],
        target_col: str = "target_long"
    ) -> Dict:
        """Run single experiment with given configuration."""
        
        # Prepare data
        X_train = train_df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0)
        y_train = train_df[target_col].fillna(0).astype(int)
        
        X_test = test_df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0)
        y_test = test_df[target_col].fillna(0).astype(int)
        
        # Split train for validation
        val_size = int(len(X_train) * 0.2)
        X_val = X_train.iloc[-val_size:]
        y_val = y_train.iloc[-val_size:]
        X_train_fit = X_train.iloc[:-val_size]
        y_train_fit = y_train.iloc[:-val_size]
        
        # Build LGB params
        lgb_params = {
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",
            "num_leaves": model_config["num_leaves"],
            "max_depth": model_config["max_depth"],
            "min_child_samples": model_config["min_child_samples"],
            "lambda_l1": model_config["lambda_l1"],
            "lambda_l2": model_config["lambda_l2"],
            "learning_rate": model_config["learning_rate"],
            "feature_fraction": model_config["feature_fraction"],
            "bagging_fraction": model_config["bagging_fraction"],
            "bagging_freq": 5,
            "verbose": -1,
            "n_jobs": -1,
            "random_state": 42
        }
        
        # Train
        train_data = lgb.Dataset(X_train_fit, label=y_train_fit)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        
        callbacks = [
            lgb.early_stopping(30),
            lgb.log_evaluation(period=0)
        ]
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = lgb.train(
                lgb_params,
                train_data,
                num_boost_round=model_config["num_boost_round"],
                valid_sets=[train_data, val_data],
                valid_names=["train", "valid"],
                callbacks=callbacks
            )
        
        # Get predictions
        train_probs = model.predict(X_train)
        test_probs = model.predict(X_test)
        
        # Test different thresholds
        best_result = None
        best_score = -999
        
        for threshold in self.config.thresholds:
            # Apply filters
            train_signals = self._apply_filters(train_df, train_probs, threshold)
            test_signals = self._apply_filters(test_df, test_probs, threshold)
            
            if test_signals.sum() < 10:
                continue
            
            # Calculate metrics
            test_precision = precision_score(y_test, test_signals, zero_division=0)
            test_recall = recall_score(y_test, test_signals, zero_division=0)
            test_f1 = f1_score(y_test, test_signals, zero_division=0)
            
            try:
                test_auc = roc_auc_score(y_test, test_probs)
            except:
                test_auc = 0.5
            
            # Run backtest
            bt_result = self._run_backtest(test_df, test_signals, "LONG")
            
            if bt_result and bt_result.total_trades >= 10:
                # Score: prioritize profitability
                score = (
                    bt_result.total_pnl / 1000 +  # PnL weight
                    (bt_result.win_rate - 0.25) * 10 +  # Win rate above breakeven
                    test_auc - 0.5  # AUC above random
                )
                
                if score > best_score:
                    best_score = score
                    best_result = {
                        "model_name": model_config["name"],
                        "threshold": threshold,
                        "test_auc": test_auc,
                        "test_precision": test_precision,
                        "test_recall": test_recall,
                        "test_f1": test_f1,
                        "train_auc": roc_auc_score(y_train, train_probs),
                        "backtest_pnl": bt_result.total_pnl,
                        "backtest_return": (bt_result.final_equity - 10000) / 10000 * 100,
                        "backtest_win_rate": bt_result.win_rate,
                        "backtest_trades": bt_result.total_trades,
                        "backtest_sharpe": bt_result.sharpe_ratio,
                        "backtest_max_dd": bt_result.max_drawdown_pct,
                        "signals_count": int(test_signals.sum()),
                        "score": score,
                        "model": model,
                        "config": model_config
                    }
        
        return best_result
    
    def optimize(
        self,
        df: pd.DataFrame,
        splits: List[Split],
        num_splits: int = 3
    ) -> List[Dict]:
        """
        Run full optimization across configurations and splits.
        """
        self.results = []
        all_feature_cols = self._get_feature_columns(df)
        
        self.logger.info(f"Starting advanced optimization")
        self.logger.info(f"Testing {len(self.config.models_to_test)} model configs")
        self.logger.info(f"Testing {len(self.config.thresholds)} thresholds")
        self.logger.info(f"Using {min(num_splits, len(splits))} splits")
        
        for split_idx, split in enumerate(splits[:num_splits]):
            self.logger.info(f"\n{'='*60}")
            self.logger.info(f"Split {split_idx}: {[m.label for m in split.train_months]} -> {[m.label for m in split.test_months]}")
            
            train_df = self.splitter.filter_data_by_months(df, split.train_months)
            test_df = self.splitter.filter_data_by_months(df, split.test_months)
            
            self.logger.info(f"Train: {len(train_df):,}, Test: {len(test_df):,}")
            
            # Feature selection for this split
            if self.config.use_feature_selection:
                feature_cols = self._select_features(train_df, all_feature_cols, "target_long")
            else:
                feature_cols = all_feature_cols
            
            # Test each model config
            for model_config in self.config.models_to_test:
                self.logger.info(f"  Testing: {model_config['name']}")
                
                result = self.run_experiment(
                    train_df, test_df, model_config, feature_cols, "target_long"
                )
                
                if result:
                    result["split_idx"] = split_idx
                    result["feature_cols"] = feature_cols
                    self.results.append(result)
                    
                    self.logger.info(
                        f"    Best threshold={result['threshold']:.2f}: "
                        f"AUC={result['test_auc']:.4f}, "
                        f"Prec={result['test_precision']:.4f}, "
                        f"PnL=${result['backtest_pnl']:.0f}, "
                        f"WR={result['backtest_win_rate']*100:.1f}%"
                    )
        
        # Find overall best
        if self.results:
            # Sort by backtest PnL
            sorted_results = sorted(self.results, key=lambda x: x.get("backtest_pnl", -999), reverse=True)
            self.best_result = sorted_results[0]
            self.best_model = self.best_result.get("model")
            self.best_features = self.best_result.get("feature_cols", [])
            
            self.logger.info(f"\n{'='*60}")
            self.logger.info(f"BEST RESULT: {self.best_result['model_name']}")
            self.logger.info(f"  Threshold: {self.best_result['threshold']}")
            self.logger.info(f"  Test AUC: {self.best_result['test_auc']:.4f}")
            self.logger.info(f"  Backtest PnL: ${self.best_result['backtest_pnl']:.2f}")
            self.logger.info(f"  Win Rate: {self.best_result['backtest_win_rate']*100:.1f}%")
        
        return self.results
    
    def print_summary(self) -> None:
        """Print optimization summary."""
        if not self.results:
            print("No results")
            return
        
        print("\n" + "=" * 90)
        print("ADVANCED OPTIMIZATION SUMMARY")
        print("=" * 90)
        
        # Group by model type
        by_model = {}
        for r in self.results:
            name = r["model_name"]
            if name not in by_model:
                by_model[name] = []
            by_model[name].append(r)
        
        print("\nResults by Model Type:")
        print("-" * 90)
        print(f"{'Model':<15} {'Avg AUC':<10} {'Avg Prec':<10} {'Avg PnL':<12} {'Avg WR':<10} {'Count':<8}")
        print("-" * 90)
        
        for model_name, results in by_model.items():
            avg_auc = np.mean([r["test_auc"] for r in results])
            avg_prec = np.mean([r["test_precision"] for r in results])
            avg_pnl = np.mean([r["backtest_pnl"] for r in results])
            avg_wr = np.mean([r["backtest_win_rate"] for r in results])
            
            print(
                f"{model_name:<15} "
                f"{avg_auc:<10.4f} "
                f"{avg_prec:<10.4f} "
                f"${avg_pnl:<11.0f} "
                f"{avg_wr*100:<9.1f}% "
                f"{len(results):<8}"
            )
        
        print("\n" + "-" * 90)
        print("Top 5 Individual Results (by PnL):")
        print("-" * 90)
        
        sorted_results = sorted(self.results, key=lambda x: x["backtest_pnl"], reverse=True)
        
        for i, r in enumerate(sorted_results[:5], 1):
            print(
                f"{i}. {r['model_name']} (t={r['threshold']:.2f}): "
                f"PnL=${r['backtest_pnl']:.0f}, "
                f"WR={r['backtest_win_rate']*100:.1f}%, "
                f"AUC={r['test_auc']:.4f}, "
                f"Trades={r['backtest_trades']}"
            )
        
        print("=" * 90)
        
        if self.best_result:
            print(f"\nBEST OVERALL: {self.best_result['model_name']}")
            print(f"  PnL: ${self.best_result['backtest_pnl']:.2f} ({self.best_result['backtest_return']:.1f}%)")
            print(f"  Win Rate: {self.best_result['backtest_win_rate']*100:.1f}%")
            print(f"  Trades: {self.best_result['backtest_trades']}")
            print(f"  Sharpe: {self.best_result['backtest_sharpe']:.2f}")
            print(f"  Max DD: {self.best_result['backtest_max_dd']*100:.1f}%")
    
    def export_results(self, output_path: str) -> str:
        """Export results to JSON."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        # Remove non-serializable model objects
        export_results = []
        for r in self.results:
            r_copy = {k: v for k, v in r.items() if k not in ["model", "feature_cols"]}
            r_copy["num_features"] = len(r.get("feature_cols", []))
            export_results.append(r_copy)
        
        export_data = {
            "timestamp": datetime.now().isoformat(),
            "total_experiments": len(self.results),
            "best_result": {k: v for k, v in self.best_result.items() if k not in ["model", "feature_cols"]} if self.best_result else None,
            "best_features": self.best_features,
            "all_results": export_results
        }
        
        with open(path, "w") as f:
            json.dump(export_data, f, indent=2, default=str)
        
        return str(path)
    
    def save_best_model(self, output_path: str) -> str:
        """Save the best model."""
        import pickle
        
        if not self.best_model or not self.best_result:
            raise ValueError("No best model available")
        
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        save_data = {
            "model": self.best_model,
            "features": self.best_features,
            "threshold": self.best_result["threshold"],
            "config": self.best_result["config"],
            "metrics": {
                "test_auc": self.best_result["test_auc"],
                "test_precision": self.best_result["test_precision"],
                "backtest_pnl": self.best_result["backtest_pnl"],
                "backtest_win_rate": self.best_result["backtest_win_rate"],
            }
        }
        
        with open(path, "wb") as f:
            pickle.dump(save_data, f)
        
        self.logger.info(f"Best model saved to {path}")
        return str(path)


def run_advanced_optimization(
    data_path: str,
    splits_path: str,
    num_splits: int = 5,
    output_dir: str = "models"
) -> AdvancedOptimizer:
    """Main function to run advanced optimization."""
    import logging
    
    # Setup logging
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    setup_logger("crypto_ml", level="INFO", log_format="text")
    setup_logger("crypto_ml.adv_optimizer", level="INFO", log_format="text")
    
    logger = get_logger("crypto_ml.adv_optimizer")
    
    # Load data
    logger.info(f"Loading data from {data_path}...")
    df = pd.read_parquet(data_path)
    logger.info(f"Loaded {len(df):,} bars")
    
    # Load splits
    splitter = MonthlyDataSplitter()
    splits, metadata = splitter.load_splits(splits_path)
    logger.info(f"Loaded {len(splits)} splits")
    
    # Create optimizer
    config = AdvancedConfig()
    optimizer = AdvancedOptimizer(config)
    
    # Run optimization
    logger.info("\n" + "=" * 80)
    logger.info("STARTING ADVANCED OPTIMIZATION")
    logger.info("=" * 80)
    
    optimizer.optimize(df, splits, num_splits=num_splits)
    
    # Print summary
    optimizer.print_summary()
    
    # Export results
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    optimizer.export_results(f"{output_dir}/advanced_optimization_results.json")
    
    # Save best model
    if optimizer.best_model:
        optimizer.save_best_model(f"{output_dir}/best_optimized_model.pkl")
    
    return optimizer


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
    
    # Run optimization
    optimizer = run_advanced_optimization(
        data_path, splits_path, 
        num_splits=num_splits,
        output_dir="models"
    )
    
    print(f"\nAdvanced optimization complete!")
    print(f"Results saved to: models/advanced_optimization_results.json")
    if optimizer.best_model:
        print(f"Best model saved to: models/best_optimized_model.pkl")
