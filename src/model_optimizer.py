"""
Model Optimizer for Crypto ML Futures Trading.

Systematic hyperparameter tuning and anti-overfitting techniques:
- Regularization (L1, L2)
- Early stopping with validation
- Feature selection
- Trade filters (time, volatility, trend)
- Experiment tracking
"""

import json
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.feature_selection import mutual_info_classif

from src.logger import get_logger, setup_logger
from src.splits import MonthlyDataSplitter, Split
from src.backtest import BacktestEngine, BacktestConfig, BacktestResult


@dataclass
class OptimizationConfig:
    """Configuration for model optimization."""
    # Regularization levels to test
    regularization_configs: List[Dict] = field(default_factory=lambda: [
        # Baseline (current)
        {"name": "baseline", "lambda_l1": 0, "lambda_l2": 0, "min_child_samples": 100, "num_leaves": 31},
        # Light regularization
        {"name": "light_reg", "lambda_l1": 0.1, "lambda_l2": 0.1, "min_child_samples": 200, "num_leaves": 15},
        # Medium regularization
        {"name": "medium_reg", "lambda_l1": 1.0, "lambda_l2": 1.0, "min_child_samples": 500, "num_leaves": 10},
        # Strong regularization  
        {"name": "strong_reg", "lambda_l1": 5.0, "lambda_l2": 5.0, "min_child_samples": 1000, "num_leaves": 7},
        # Very simple model
        {"name": "simple", "lambda_l1": 10.0, "lambda_l2": 10.0, "min_child_samples": 2000, "num_leaves": 5},
    ])
    
    # Boosting rounds to test
    num_boost_rounds: List[int] = field(default_factory=lambda: [50, 100, 200])
    
    # Learning rates to test
    learning_rates: List[float] = field(default_factory=lambda: [0.01, 0.05, 0.1])
    
    # Feature selection
    max_features: Optional[int] = 30  # Keep top N features
    min_importance_pct: float = 0.5  # Drop features below this percentile
    
    # Early stopping
    early_stopping_rounds: int = 30
    
    # Target metrics
    min_test_auc: float = 0.52  # Must be better than random
    min_test_precision: float = 0.25  # Breakeven for RR=1:3
    
    # Trade filters
    exclude_hours: List[int] = field(default_factory=lambda: [2, 7, 12, 17])  # Poor hours from analysis
    volatility_filter: str = "medium_only"  # "none", "medium_only", "no_extremes"
    trend_filter: str = "with_trend"  # "none", "with_trend", "no_sideways"


@dataclass
class ExperimentResult:
    """Result of a single optimization experiment."""
    experiment_id: str
    config_name: str
    config: Dict[str, Any]
    
    # Metrics
    train_auc: float
    test_auc: float
    train_precision: float
    test_precision: float
    train_recall: float
    test_recall: float
    
    # Backtest results (if run)
    backtest_pnl: Optional[float] = None
    backtest_win_rate: Optional[float] = None
    backtest_sharpe: Optional[float] = None
    backtest_trades: Optional[int] = None
    
    # Meta
    num_features: int = 0
    training_time: float = 0.0
    timestamp: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "config_name": self.config_name,
            "config": self.config,
            "train_auc": float(self.train_auc),
            "test_auc": float(self.test_auc),
            "train_precision": float(self.train_precision),
            "test_precision": float(self.test_precision),
            "train_recall": float(self.train_recall),
            "test_recall": float(self.test_recall),
            "backtest_pnl": float(self.backtest_pnl) if self.backtest_pnl else None,
            "backtest_win_rate": float(self.backtest_win_rate) if self.backtest_win_rate else None,
            "backtest_sharpe": float(self.backtest_sharpe) if self.backtest_sharpe else None,
            "backtest_trades": int(self.backtest_trades) if self.backtest_trades else None,
            "num_features": int(self.num_features),
            "training_time": float(self.training_time),
            "timestamp": self.timestamp
        }


class FeatureSelector:
    """Feature selection using importance and mutual information."""
    
    def __init__(self, logger=None):
        self.logger = logger or get_logger("crypto_ml.feature_selector")
        self.selected_features: List[str] = []
        self.feature_scores: Dict[str, float] = {}
    
    def select_by_importance(
        self,
        df: pd.DataFrame,
        target_col: str,
        feature_cols: List[str],
        max_features: int = 30,
        method: str = "mutual_info"
    ) -> List[str]:
        """
        Select top features by importance score.
        
        Args:
            df: Data with features
            target_col: Target column name
            feature_cols: List of feature column names
            max_features: Maximum number of features to keep
            method: "mutual_info" or "correlation"
            
        Returns:
            List of selected feature names
        """
        X = df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0)
        y = df[target_col].fillna(0).astype(int)
        
        if method == "mutual_info":
            # Mutual information (captures non-linear relationships)
            scores = mutual_info_classif(X, y, random_state=42, n_neighbors=5)
            self.feature_scores = dict(zip(feature_cols, scores))
        else:
            # Absolute correlation
            correlations = X.corrwith(y).abs()
            self.feature_scores = correlations.to_dict()
        
        # Sort by score and select top features
        sorted_features = sorted(
            self.feature_scores.items(),
            key=lambda x: x[1] if not np.isnan(x[1]) else 0,
            reverse=True
        )
        
        self.selected_features = [f[0] for f in sorted_features[:max_features]]
        
        self.logger.info(f"Selected {len(self.selected_features)} features from {len(feature_cols)}")
        self.logger.info(f"Top 5: {[f[0] for f in sorted_features[:5]]}")
        
        return self.selected_features


class TradeFilter:
    """Apply filters to trade signals based on market conditions."""
    
    def __init__(
        self,
        exclude_hours: Optional[List[int]] = None,
        volatility_filter: str = "none",
        trend_filter: str = "none",
        logger=None
    ):
        self.exclude_hours = exclude_hours or []
        self.volatility_filter = volatility_filter
        self.trend_filter = trend_filter
        self.logger = logger or get_logger("crypto_ml.trade_filter")
    
    def apply_filters(
        self,
        df: pd.DataFrame,
        signal_col: str = "signal"
    ) -> pd.DataFrame:
        """
        Apply all filters to signals.
        
        Args:
            df: DataFrame with signal column
            signal_col: Name of signal column
            
        Returns:
            DataFrame with filtered signals
        """
        df = df.copy()
        original_signals = (df[signal_col] != 0).sum()
        
        # Time filter
        if self.exclude_hours and "hour" in df.columns:
            mask = df["hour"].isin(self.exclude_hours)
            df.loc[mask, signal_col] = 0
        elif self.exclude_hours and "datetime" in df.columns:
            df["_hour"] = pd.to_datetime(df["datetime"]).dt.hour
            mask = df["_hour"].isin(self.exclude_hours)
            df.loc[mask, signal_col] = 0
            df.drop("_hour", axis=1, inplace=True)
        
        # Volatility filter
        if self.volatility_filter != "none" and "atr_14" in df.columns:
            atr = df["atr_14"]
            atr_percentiles = atr.quantile([0.25, 0.75])
            low_vol = atr < atr_percentiles[0.25]
            high_vol = atr > atr_percentiles[0.75]
            
            if self.volatility_filter == "medium_only":
                # Only trade in medium volatility
                mask = low_vol | high_vol
                df.loc[mask, signal_col] = 0
            elif self.volatility_filter == "no_extremes":
                # Avoid extreme volatility
                df.loc[high_vol, signal_col] = 0
        
        # Trend filter
        if self.trend_filter != "none":
            # Calculate trend using MA
            if "ma_slope_50" in df.columns:
                ma_slope = df["ma_slope_50"]
                uptrend = ma_slope > 0.001
                downtrend = ma_slope < -0.001
                sideways = ~uptrend & ~downtrend
                
                if self.trend_filter == "with_trend":
                    # LONG only in uptrend, SHORT only in downtrend
                    long_mask = (df[signal_col] == 1) & ~uptrend
                    short_mask = (df[signal_col] == -1) & ~downtrend
                    df.loc[long_mask | short_mask, signal_col] = 0
                elif self.trend_filter == "no_sideways":
                    # Don't trade in sideways
                    df.loc[sideways, signal_col] = 0
        
        filtered_signals = (df[signal_col] != 0).sum()
        
        if original_signals > 0:
            self.logger.info(
                f"Filtered signals: {original_signals} -> {filtered_signals} "
                f"({100*filtered_signals/original_signals:.1f}% kept)"
            )
        
        return df


class ModelOptimizer:
    """
    Systematic model optimization with experiment tracking.
    
    Runs multiple experiments with different:
    - Regularization levels
    - Number of boosting rounds
    - Feature selections
    - Trade filters
    """
    
    def __init__(self, config: Optional[OptimizationConfig] = None):
        self.config = config or OptimizationConfig()
        self.logger = get_logger("crypto_ml.optimizer")
        
        self.splitter = MonthlyDataSplitter()
        self.feature_selector = FeatureSelector(self.logger)
        
        self.experiments: List[ExperimentResult] = []
        self.best_experiment: Optional[ExperimentResult] = None
    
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
    
    def run_single_experiment(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        lgb_params: Dict[str, Any],
        num_boost_round: int,
        feature_cols: List[str],
        target_col: str = "target_long",
        experiment_name: str = "exp"
    ) -> ExperimentResult:
        """Run a single training experiment."""
        import time
        start_time = time.time()
        
        # Prepare data
        X_train = train_df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0)
        y_train = train_df[target_col].fillna(0).astype(int)
        
        X_test = test_df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0)
        y_test = test_df[target_col].fillna(0).astype(int)
        
        # Create datasets with validation split from train for early stopping
        val_size = int(len(X_train) * 0.2)
        X_val = X_train.iloc[-val_size:]
        y_val = y_train.iloc[-val_size:]
        X_train_fit = X_train.iloc[:-val_size]
        y_train_fit = y_train.iloc[:-val_size]
        
        train_data = lgb.Dataset(X_train_fit, label=y_train_fit)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        
        # Train with early stopping
        callbacks = [
            lgb.early_stopping(self.config.early_stopping_rounds),
            lgb.log_evaluation(period=0)  # Suppress output
        ]
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = lgb.train(
                lgb_params,
                train_data,
                num_boost_round=num_boost_round,
                valid_sets=[train_data, val_data],
                valid_names=["train", "valid"],
                callbacks=callbacks
            )
        
        # Evaluate
        y_train_prob = model.predict(X_train)
        y_test_prob = model.predict(X_test)
        
        # Use threshold from validation
        best_threshold = 0.5
        best_f1 = 0
        for t in np.arange(0.3, 0.8, 0.05):
            y_pred = (y_val.values > 0) & (model.predict(X_val) >= t)
            if y_pred.sum() > 0:
                prec = precision_score(y_val, y_pred, zero_division=0)
                rec = recall_score(y_val, y_pred, zero_division=0)
                f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
                if f1 > best_f1:
                    best_f1 = f1
                    best_threshold = t
        
        y_train_pred = (y_train_prob >= best_threshold).astype(int)
        y_test_pred = (y_test_prob >= best_threshold).astype(int)
        
        # Calculate metrics
        train_auc = roc_auc_score(y_train, y_train_prob) if len(np.unique(y_train)) > 1 else 0.5
        test_auc = roc_auc_score(y_test, y_test_prob) if len(np.unique(y_test)) > 1 else 0.5
        
        train_precision = precision_score(y_train, y_train_pred, zero_division=0)
        test_precision = precision_score(y_test, y_test_pred, zero_division=0)
        
        train_recall = recall_score(y_train, y_train_pred, zero_division=0)
        test_recall = recall_score(y_test, y_test_pred, zero_division=0)
        
        training_time = time.time() - start_time
        
        result = ExperimentResult(
            experiment_id=f"{experiment_name}_{datetime.now().strftime('%H%M%S')}",
            config_name=experiment_name,
            config={**lgb_params, "num_boost_round": num_boost_round, "threshold": best_threshold},
            train_auc=train_auc,
            test_auc=test_auc,
            train_precision=train_precision,
            test_precision=test_precision,
            train_recall=train_recall,
            test_recall=test_recall,
            num_features=len(feature_cols),
            training_time=training_time,
            timestamp=datetime.now().isoformat()
        )
        
        return result, model, best_threshold
    
    def run_optimization(
        self,
        df: pd.DataFrame,
        splits: List[Split],
        target_col: str = "target_long",
        run_backtest: bool = True
    ) -> List[ExperimentResult]:
        """
        Run full optimization across all configurations.
        
        Args:
            df: Full labeled dataset
            splits: Train/test splits
            target_col: Target column
            run_backtest: Whether to run backtest on promising models
            
        Returns:
            List of experiment results
        """
        self.experiments = []
        feature_cols = self._get_feature_columns(df)
        
        self.logger.info(f"Starting optimization with {len(feature_cols)} features")
        self.logger.info(f"Testing {len(self.config.regularization_configs)} regularization configs")
        
        # Use first split for quick iteration
        split = splits[0]
        train_df = self.splitter.filter_data_by_months(df, split.train_months)
        test_df = self.splitter.filter_data_by_months(df, split.test_months)
        
        self.logger.info(f"Train: {len(train_df):,}, Test: {len(test_df):,}")
        
        # Feature selection
        if self.config.max_features and self.config.max_features < len(feature_cols):
            selected_features = self.feature_selector.select_by_importance(
                train_df, target_col, feature_cols,
                max_features=self.config.max_features
            )
        else:
            selected_features = feature_cols
        
        # Test different configurations
        for reg_config in self.config.regularization_configs:
            for num_rounds in self.config.num_boost_rounds:
                for lr in self.config.learning_rates:
                    # Build params
                    lgb_params = {
                        "objective": "binary",
                        "metric": "auc",
                        "boosting_type": "gbdt",
                        "num_leaves": reg_config["num_leaves"],
                        "learning_rate": lr,
                        "feature_fraction": 0.7,
                        "bagging_fraction": 0.7,
                        "bagging_freq": 5,
                        "min_child_samples": reg_config["min_child_samples"],
                        "lambda_l1": reg_config["lambda_l1"],
                        "lambda_l2": reg_config["lambda_l2"],
                        "verbose": -1,
                        "n_jobs": -1,
                        "random_state": 42
                    }
                    
                    exp_name = f"{reg_config['name']}_r{num_rounds}_lr{lr}"
                    
                    try:
                        result, model, threshold = self.run_single_experiment(
                            train_df, test_df,
                            lgb_params, num_rounds,
                            selected_features, target_col,
                            exp_name
                        )
                        
                        # Log result
                        overfitting = result.train_auc - result.test_auc
                        self.logger.info(
                            f"{exp_name}: Test AUC={result.test_auc:.4f}, "
                            f"Prec={result.test_precision:.4f}, "
                            f"Overfit={overfitting:.4f}"
                        )
                        
                        # Run backtest if promising
                        if (run_backtest and 
                            result.test_auc >= self.config.min_test_auc and
                            result.test_precision >= 0.20):
                            
                            bt_result = self._run_backtest_evaluation(
                                test_df, model, threshold, selected_features, target_col
                            )
                            if bt_result:
                                result.backtest_pnl = bt_result.total_pnl
                                result.backtest_win_rate = bt_result.win_rate
                                result.backtest_sharpe = bt_result.sharpe_ratio
                                result.backtest_trades = bt_result.total_trades
                                
                                self.logger.info(
                                    f"  Backtest: PnL=${bt_result.total_pnl:.2f}, "
                                    f"WR={bt_result.win_rate*100:.1f}%, "
                                    f"Trades={bt_result.total_trades}"
                                )
                        
                        self.experiments.append(result)
                        
                    except Exception as e:
                        self.logger.error(f"Experiment {exp_name} failed: {e}")
        
        # Find best experiment
        self._select_best_experiment()
        
        return self.experiments
    
    def _run_backtest_evaluation(
        self,
        test_df: pd.DataFrame,
        model,
        threshold: float,
        feature_cols: List[str],
        target_col: str
    ) -> Optional[BacktestResult]:
        """Run backtest with model predictions."""
        try:
            df = test_df.copy()
            
            # Generate predictions
            X = df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0)
            probs = model.predict(X)
            
            # Create signals (simplified: predict only LONG for now)
            df["signal"] = 0
            df.loc[probs >= threshold, "signal"] = 1
            
            # Apply trade filters
            trade_filter = TradeFilter(
                exclude_hours=self.config.exclude_hours,
                volatility_filter=self.config.volatility_filter,
                trend_filter=self.config.trend_filter,
                logger=self.logger
            )
            df = trade_filter.apply_filters(df, "signal")
            
            if df["signal"].sum() < 10:
                return None
            
            # Run backtest
            def signal_generator(data, bar_idx):
                if bar_idx >= len(df):
                    return None
                row = df.iloc[bar_idx]
                signal = row["signal"]
                if signal == 1:
                    from src.backtest import Signal
                    timestamp = int(row["open_time"]) if "open_time" in row else bar_idx
                    return Signal(
                        timestamp=timestamp,
                        direction="LONG",
                        sl_distance_pct=0.5  # 0.5% SL -> 1.5% TP (RR 1:3)
                    )
                return None
            
            config = BacktestConfig(
                initial_capital=10000,
                margin_per_trade_pct=10.0,
                leverage=10
            )
            engine = BacktestEngine(config)
            
            # Ensure required columns
            backtest_df = df.reset_index(drop=True)
            result = engine.run(backtest_df, signal_generator)
            
            return result
            
        except Exception as e:
            self.logger.error(f"Backtest failed: {e}")
            return None
    
    def _select_best_experiment(self) -> None:
        """Select the best experiment based on test metrics."""
        if not self.experiments:
            return
        
        # Score experiments
        def score_experiment(exp: ExperimentResult) -> float:
            # Primary: test AUC (must be > 0.5)
            if exp.test_auc < 0.5:
                return -1
            
            # Secondary: test precision (for profitability)
            score = exp.test_auc * 2 + exp.test_precision * 3
            
            # Bonus for low overfitting
            overfitting = exp.train_auc - exp.test_auc
            if overfitting < 0.2:
                score += 0.5
            
            # Bonus for profitable backtest
            if exp.backtest_pnl and exp.backtest_pnl > 0:
                score += 2.0
            
            return score
        
        scored = [(score_experiment(e), e) for e in self.experiments]
        scored.sort(key=lambda x: x[0], reverse=True)
        
        self.best_experiment = scored[0][1]
        
        self.logger.info(f"\nBest experiment: {self.best_experiment.config_name}")
        self.logger.info(f"  Test AUC: {self.best_experiment.test_auc:.4f}")
        self.logger.info(f"  Test Precision: {self.best_experiment.test_precision:.4f}")
        if self.best_experiment.backtest_pnl:
            self.logger.info(f"  Backtest PnL: ${self.best_experiment.backtest_pnl:.2f}")
    
    def print_summary(self) -> None:
        """Print optimization summary."""
        if not self.experiments:
            print("No experiments to summarize")
            return
        
        print("\n" + "=" * 80)
        print("OPTIMIZATION SUMMARY")
        print("=" * 80)
        
        print(f"\nTotal experiments: {len(self.experiments)}")
        
        # Sort by test AUC
        sorted_exps = sorted(self.experiments, key=lambda x: x.test_auc, reverse=True)
        
        print("\nTop 10 Experiments by Test AUC:")
        print("-" * 80)
        print(f"{'Name':<30} {'Test AUC':<10} {'Test Prec':<10} {'Overfit':<10} {'BT PnL':<12}")
        print("-" * 80)
        
        for exp in sorted_exps[:10]:
            overfit = exp.train_auc - exp.test_auc
            bt_pnl = f"${exp.backtest_pnl:.0f}" if exp.backtest_pnl else "N/A"
            print(
                f"{exp.config_name:<30} "
                f"{exp.test_auc:<10.4f} "
                f"{exp.test_precision:<10.4f} "
                f"{overfit:<10.4f} "
                f"{bt_pnl:<12}"
            )
        
        print("=" * 80)
        
        if self.best_experiment:
            print(f"\nBEST: {self.best_experiment.config_name}")
            print(f"  Config: {self.best_experiment.config}")
    
    def export_results(self, output_path: str) -> str:
        """Export all results to JSON."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        export_data = {
            "timestamp": datetime.now().isoformat(),
            "total_experiments": len(self.experiments),
            "best_experiment": self.best_experiment.to_dict() if self.best_experiment else None,
            "all_experiments": [e.to_dict() for e in self.experiments]
        }
        
        with open(path, "w") as f:
            json.dump(export_data, f, indent=2)
        
        self.logger.info(f"Results exported to {path}")
        return str(path)


def run_optimization(
    data_path: str,
    splits_path: str,
    output_dir: str = "models"
) -> ModelOptimizer:
    """
    Main function to run model optimization.
    """
    import logging
    
    # Setup logging
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    setup_logger("crypto_ml", level="INFO", log_format="text")
    setup_logger("crypto_ml.optimizer", level="INFO", log_format="text")
    setup_logger("crypto_ml.feature_selector", level="INFO", log_format="text")
    setup_logger("crypto_ml.trade_filter", level="INFO", log_format="text")
    
    logger = get_logger("crypto_ml.optimizer")
    
    # Load data
    logger.info(f"Loading data from {data_path}...")
    df = pd.read_parquet(data_path)
    logger.info(f"Loaded {len(df):,} bars")
    
    # Load splits
    splitter = MonthlyDataSplitter()
    splits, metadata = splitter.load_splits(splits_path)
    logger.info(f"Loaded {len(splits)} splits")
    
    # Create optimizer with custom config
    config = OptimizationConfig(
        exclude_hours=[2, 7, 12, 17],  # Hours with 0% win rate from analysis
        volatility_filter="medium_only",
        trend_filter="with_trend"
    )
    
    optimizer = ModelOptimizer(config)
    
    # Run optimization
    logger.info("\n" + "=" * 80)
    logger.info("STARTING MODEL OPTIMIZATION")
    logger.info("=" * 80)
    
    optimizer.run_optimization(df, splits, run_backtest=True)
    
    # Print summary
    optimizer.print_summary()
    
    # Export results
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    optimizer.export_results(f"{output_dir}/optimization_results.json")
    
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
    
    # Run optimization
    optimizer = run_optimization(data_path, splits_path, output_dir="models")
    
    print(f"\nOptimization complete!")
    print(f"Results saved to: models/optimization_results.json")
