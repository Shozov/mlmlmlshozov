"""
ML Model for Crypto Futures Trading.

Features:
- LightGBM classifier for signal prediction
- Walk-forward validation on monthly splits
- Threshold calibration for signal frequency control
- Feature importance analysis
- Model persistence
"""

import json
import pickle
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Callable
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False
    warnings.warn("LightGBM not installed. Run: pip install lightgbm")

from src.logger import get_logger
from src.splits import MonthlyDataSplitter, Split, MonthPeriod
from src.features import FeatureGenerator, FeatureConfig
from src.labeling import LabelConfig


@dataclass
class MLConfig:
    """ML model configuration."""
    # Model type
    model_type: str = "lightgbm"  # "lightgbm" or "xgboost"
    
    # Target
    target_column: str = "target_long"  # "target_long", "target_short", or "target_best"
    
    # LightGBM parameters
    lgb_params: Dict[str, Any] = field(default_factory=lambda: {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "min_child_samples": 100,
        "verbose": -1,
        "n_jobs": -1,
        "random_state": 42
    })
    
    # Training
    num_boost_round: int = 500
    early_stopping_rounds: int = 50
    
    # Threshold calibration
    default_threshold: float = 0.5
    target_trades_per_hour: float = 5.0  # Target signal frequency
    
    # Feature selection
    min_feature_importance: float = 0.0  # Drop features with lower importance


@dataclass
class ModelMetrics:
    """Metrics for a trained model."""
    accuracy: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    auc: float = 0.0
    
    # Confusion matrix
    true_positives: int = 0
    true_negatives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    
    # Calibrated threshold
    threshold: float = 0.5
    signals_per_hour: float = 0.0
    
    # Feature importance
    top_features: List[Tuple[str, float]] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        # Convert numpy types to Python native types for JSON serialization
        return {
            "accuracy": float(self.accuracy),
            "precision": float(self.precision),
            "recall": float(self.recall),
            "f1": float(self.f1),
            "auc": float(self.auc),
            "true_positives": int(self.true_positives),
            "true_negatives": int(self.true_negatives),
            "false_positives": int(self.false_positives),
            "false_negatives": int(self.false_negatives),
            "threshold": float(self.threshold),
            "signals_per_hour": float(self.signals_per_hour),
            "top_features": [(str(name), float(imp)) for name, imp in self.top_features[:20]]
        }


@dataclass
class SplitResult:
    """Result of training/testing on a single split."""
    split_id: int
    train_metrics: ModelMetrics
    test_metrics: ModelMetrics
    train_months: List[str]
    test_months: List[str]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "split_id": self.split_id,
            "train_months": self.train_months,
            "test_months": self.test_months,
            "train_metrics": self.train_metrics.to_dict(),
            "test_metrics": self.test_metrics.to_dict()
        }


class CryptoMLModel:
    """
    Machine Learning model for crypto futures trading.
    
    Handles:
    - Training with LightGBM
    - Walk-forward validation
    - Threshold calibration
    - Signal generation
    """
    
    def __init__(self, config: Optional[MLConfig] = None):
        self.config = config or MLConfig()
        self.logger = get_logger("crypto_ml.model")
        
        self.model = None
        self.feature_names: List[str] = []
        self.feature_importance: Dict[str, float] = {}
        self.threshold: float = self.config.default_threshold
        self._fitted = False
    
    def _get_features_and_target(
        self,
        df: pd.DataFrame,
        fit_feature_names: bool = False
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Extract features and target from dataframe."""
        # Get target
        target_col = self.config.target_column
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in data")
        
        # Filter rows with valid target
        valid_mask = df[target_col].notna()
        df_valid = df[valid_mask].copy()
        
        # Get feature columns (exclude metadata and target)
        exclude_cols = [
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades_count",
            "taker_buy_base_volume", "taker_buy_quote_volume",
            "symbol", "datetime",
            "target_long", "target_short", "target_best"
        ]
        
        if fit_feature_names or not self.feature_names:
            self.feature_names = [c for c in df_valid.columns if c not in exclude_cols]
        
        X = df_valid[self.feature_names].copy()
        y = df_valid[target_col].astype(int)
        
        # Replace inf with nan, then fill with 0
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(0)
        
        return X, y
    
    def train(
        self,
        train_df: pd.DataFrame,
        val_df: Optional[pd.DataFrame] = None
    ) -> ModelMetrics:
        """
        Train the model on training data.
        
        Args:
            train_df: Training data with features and target
            val_df: Optional validation data for early stopping
            
        Returns:
            Training metrics
        """
        if not HAS_LIGHTGBM:
            raise ImportError("LightGBM not installed. Run: pip install lightgbm")
        
        # Get features and target
        X_train, y_train = self._get_features_and_target(train_df, fit_feature_names=True)
        
        self.logger.info(f"Training on {len(X_train):,} samples, {len(self.feature_names)} features")
        self.logger.info(f"Target distribution: {y_train.mean()*100:.1f}% positive")
        
        # Create datasets
        train_data = lgb.Dataset(X_train, label=y_train)
        
        callbacks = [lgb.log_evaluation(period=100)]
        
        if val_df is not None:
            X_val, y_val = self._get_features_and_target(val_df)
            val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
            callbacks.append(lgb.early_stopping(self.config.early_stopping_rounds))
            valid_sets = [train_data, val_data]
            valid_names = ["train", "valid"]
        else:
            valid_sets = [train_data]
            valid_names = ["train"]
        
        # Train model
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = lgb.train(
                self.config.lgb_params,
                train_data,
                num_boost_round=self.config.num_boost_round,
                valid_sets=valid_sets,
                valid_names=valid_names,
                callbacks=callbacks
            )
        
        # Feature importance
        importance = self.model.feature_importance(importance_type="gain")
        self.feature_importance = dict(zip(self.feature_names, importance))
        
        self._fitted = True
        
        # Calculate metrics on training data
        metrics = self._evaluate(X_train, y_train)
        
        return metrics
    
    def _evaluate(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        threshold: Optional[float] = None
    ) -> ModelMetrics:
        """Evaluate model on data."""
        if not self._fitted:
            raise RuntimeError("Model not trained. Call train() first.")
        
        threshold = threshold or self.threshold
        
        # Get predictions
        y_prob = self.model.predict(X)
        y_pred = (y_prob >= threshold).astype(int)
        
        # Calculate metrics
        metrics = ModelMetrics()
        
        metrics.accuracy = accuracy_score(y, y_pred)
        metrics.precision = precision_score(y, y_pred, zero_division=0)
        metrics.recall = recall_score(y, y_pred, zero_division=0)
        metrics.f1 = f1_score(y, y_pred, zero_division=0)
        
        try:
            metrics.auc = roc_auc_score(y, y_prob)
        except ValueError:
            metrics.auc = 0.5
        
        # Confusion matrix
        cm = confusion_matrix(y, y_pred)
        if cm.shape == (2, 2):
            metrics.true_negatives = cm[0, 0]
            metrics.false_positives = cm[0, 1]
            metrics.false_negatives = cm[1, 0]
            metrics.true_positives = cm[1, 1]
        
        metrics.threshold = threshold
        
        # Signals per hour (assuming 1-minute bars)
        total_hours = len(X) / 60
        total_signals = y_pred.sum()
        metrics.signals_per_hour = total_signals / total_hours if total_hours > 0 else 0
        
        # Top features
        sorted_features = sorted(
            self.feature_importance.items(),
            key=lambda x: x[1],
            reverse=True
        )
        metrics.top_features = sorted_features[:20]
        
        return metrics
    
    def evaluate(
        self,
        test_df: pd.DataFrame,
        threshold: Optional[float] = None
    ) -> ModelMetrics:
        """
        Evaluate model on test data.
        
        Args:
            test_df: Test data with features and target
            threshold: Classification threshold (default: self.threshold)
            
        Returns:
            Test metrics
        """
        X_test, y_test = self._get_features_and_target(test_df)
        self.logger.info(f"Evaluating on {len(X_test):,} samples")
        
        return self._evaluate(X_test, y_test, threshold)
    
    def calibrate_threshold(
        self,
        df: pd.DataFrame,
        target_signals_per_hour: Optional[float] = None
    ) -> float:
        """
        Calibrate threshold to achieve target signal frequency.
        
        Args:
            df: Data to calibrate on
            target_signals_per_hour: Target frequency
            
        Returns:
            Calibrated threshold
        """
        target_freq = target_signals_per_hour or self.config.target_trades_per_hour
        
        X, y = self._get_features_and_target(df)
        y_prob = self.model.predict(X)
        
        total_hours = len(X) / 60
        
        # Binary search for threshold
        best_threshold = 0.5
        best_diff = float('inf')
        
        for threshold in np.arange(0.1, 0.95, 0.01):
            signals = (y_prob >= threshold).sum()
            signals_per_hour = signals / total_hours
            
            diff = abs(signals_per_hour - target_freq)
            if diff < best_diff:
                best_diff = diff
                best_threshold = threshold
        
        self.threshold = best_threshold
        
        # Log result
        final_signals = (y_prob >= best_threshold).sum()
        final_freq = final_signals / total_hours
        self.logger.info(
            f"Calibrated threshold: {best_threshold:.3f} "
            f"({final_freq:.1f} signals/hour)"
        )
        
        return best_threshold
    
    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Get probability predictions."""
        X, _ = self._get_features_and_target(df)
        return self.model.predict(X)
    
    def predict(
        self,
        df: pd.DataFrame,
        threshold: Optional[float] = None
    ) -> np.ndarray:
        """Get binary predictions."""
        threshold = threshold or self.threshold
        proba = self.predict_proba(df)
        return (proba >= threshold).astype(int)
    
    def save(self, path: str) -> str:
        """Save model to file."""
        if not self._fitted:
            raise RuntimeError("Model not trained. Call train() first.")
        
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save model and metadata
        save_data = {
            "model": self.model,
            "feature_names": self.feature_names,
            "feature_importance": self.feature_importance,
            "threshold": self.threshold,
            "config": self.config
        }
        
        with open(path, "wb") as f:
            pickle.dump(save_data, f)
        
        self.logger.info(f"Model saved to {path}")
        return str(path)
    
    def load(self, path: str) -> None:
        """Load model from file."""
        with open(path, "rb") as f:
            save_data = pickle.load(f)
        
        self.model = save_data["model"]
        self.feature_names = save_data["feature_names"]
        self.feature_importance = save_data["feature_importance"]
        self.threshold = save_data["threshold"]
        self.config = save_data.get("config", self.config)
        self._fitted = True
        
        self.logger.info(f"Model loaded from {path}")


class WalkForwardValidator:
    """
    Walk-forward validation for time series ML.
    
    Trains on train_months, evaluates on test_months for each split.
    Aggregates results across multiple splits.
    """
    
    def __init__(
        self,
        model_config: Optional[MLConfig] = None,
        label_config: Optional[LabelConfig] = None
    ):
        self.model_config = model_config or MLConfig()
        self.label_config = label_config or LabelConfig()
        self.logger = get_logger("crypto_ml.validator")
        
        self.splitter = MonthlyDataSplitter()
        self.results: List[SplitResult] = []
    
    def run_validation(
        self,
        df: pd.DataFrame,
        splits: List[Split],
        calibrate_on_train: bool = True
    ) -> List[SplitResult]:
        """
        Run walk-forward validation on all splits.
        
        Args:
            df: Full dataset with features and labels
            splits: List of train/test splits
            calibrate_on_train: Whether to calibrate threshold on train data
            
        Returns:
            List of results for each split
        """
        self.results = []
        
        self.logger.info(f"Running walk-forward validation on {len(splits)} splits")
        
        for split in splits:
            self.logger.info(f"\n{'='*60}")
            self.logger.info(f"Split {split.split_id}: Train {[m.label for m in split.train_months]} -> Test {[m.label for m in split.test_months]}")
            
            # Filter data for train/test
            train_df = self.splitter.filter_data_by_months(df, split.train_months)
            test_df = self.splitter.filter_data_by_months(df, split.test_months)
            
            if len(train_df) < 1000 or len(test_df) < 1000:
                self.logger.warning(f"Split {split.split_id}: Insufficient data, skipping")
                continue
            
            # Create and train model
            model = CryptoMLModel(self.model_config)
            train_metrics = model.train(train_df)
            
            # Calibrate threshold on train data
            if calibrate_on_train:
                model.calibrate_threshold(train_df)
            
            # Evaluate on test
            test_metrics = model.evaluate(test_df)
            
            # Store result
            result = SplitResult(
                split_id=split.split_id,
                train_metrics=train_metrics,
                test_metrics=test_metrics,
                train_months=[m.label for m in split.train_months],
                test_months=[m.label for m in split.test_months]
            )
            self.results.append(result)
            
            self.logger.info(f"Train AUC: {train_metrics.auc:.4f}, Test AUC: {test_metrics.auc:.4f}")
            self.logger.info(f"Test Precision: {test_metrics.precision:.4f}, Recall: {test_metrics.recall:.4f}")
        
        return self.results
    
    def get_aggregated_metrics(self) -> Dict[str, Any]:
        """Get aggregated metrics across all splits."""
        if not self.results:
            return {}
        
        # Collect test metrics
        test_aucs = [r.test_metrics.auc for r in self.results]
        test_precisions = [r.test_metrics.precision for r in self.results]
        test_recalls = [r.test_metrics.recall for r in self.results]
        test_f1s = [r.test_metrics.f1 for r in self.results]
        
        # Convert numpy types to Python native for JSON serialization
        return {
            "num_splits": int(len(self.results)),
            "test_auc_mean": float(np.mean(test_aucs)),
            "test_auc_std": float(np.std(test_aucs)),
            "test_precision_mean": float(np.mean(test_precisions)),
            "test_precision_std": float(np.std(test_precisions)),
            "test_recall_mean": float(np.mean(test_recalls)),
            "test_recall_std": float(np.std(test_recalls)),
            "test_f1_mean": float(np.mean(test_f1s)),
            "test_f1_std": float(np.std(test_f1s)),
        }
    
    def print_summary(self) -> None:
        """Print validation summary."""
        if not self.results:
            print("No results to summarize")
            return
        
        print("\n" + "=" * 70)
        print("WALK-FORWARD VALIDATION SUMMARY")
        print("=" * 70)
        
        agg = self.get_aggregated_metrics()
        
        print(f"\nSplits evaluated: {agg['num_splits']}")
        print(f"\nTest Metrics (mean ± std):")
        print(f"  AUC:       {agg['test_auc_mean']:.4f} ± {agg['test_auc_std']:.4f}")
        print(f"  Precision: {agg['test_precision_mean']:.4f} ± {agg['test_precision_std']:.4f}")
        print(f"  Recall:    {agg['test_recall_mean']:.4f} ± {agg['test_recall_std']:.4f}")
        print(f"  F1:        {agg['test_f1_mean']:.4f} ± {agg['test_f1_std']:.4f}")
        
        print("\n" + "-" * 70)
        print("Per-Split Results:")
        print("-" * 70)
        print(f"{'Split':<8} {'Train→Test':<25} {'AUC':<10} {'Prec':<10} {'Recall':<10}")
        print("-" * 70)
        
        for r in self.results:
            months = f"{r.train_months[0][:7]}→{r.test_months[0][:7]}"
            print(
                f"{r.split_id:<8} {months:<25} "
                f"{r.test_metrics.auc:<10.4f} "
                f"{r.test_metrics.precision:<10.4f} "
                f"{r.test_metrics.recall:<10.4f}"
            )
        
        print("=" * 70)
    
    def export_results(self, output_path: str) -> str:
        """Export validation results to JSON."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        export_data = {
            "timestamp": datetime.now().isoformat(),
            "config": {
                "model_type": self.model_config.model_type,
                "target_column": self.model_config.target_column,
                "num_boost_round": self.model_config.num_boost_round,
            },
            "aggregated_metrics": self.get_aggregated_metrics(),
            "split_results": [r.to_dict() for r in self.results]
        }
        
        with open(path, "w") as f:
            json.dump(export_data, f, indent=2)
        
        self.logger.info(f"Results exported to {path}")
        return str(path)


def train_and_evaluate(
    data_path: str,
    splits_path: str,
    num_splits: int = 5,
    output_dir: str = "models"
) -> Tuple[CryptoMLModel, WalkForwardValidator]:
    """
    Main function to train and evaluate ML model.
    
    Args:
        data_path: Path to labeled dataset
        splits_path: Path to splits JSON
        num_splits: Number of splits to use
        output_dir: Output directory for model and results
        
    Returns:
        Trained model and validator
    """
    from src.logger import setup_logger
    import logging
    
    # Setup logging
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    setup_logger("crypto_ml", level="INFO", log_format="text")
    setup_logger("crypto_ml.model", level="INFO", log_format="text")
    setup_logger("crypto_ml.validator", level="INFO", log_format="text")
    
    logger = get_logger("crypto_ml.model")
    
    # Load data
    logger.info(f"Loading labeled data from {data_path}...")
    df = pd.read_parquet(data_path)
    logger.info(f"Loaded {len(df):,} bars")
    
    # Load splits
    splitter = MonthlyDataSplitter()
    splits, metadata = splitter.load_splits(splits_path)
    
    if len(splits) > num_splits:
        splits = splits[:num_splits]
    
    logger.info(f"Using {len(splits)} splits for validation")
    
    # Run walk-forward validation
    validator = WalkForwardValidator()
    validator.run_validation(df, splits)
    
    # Print summary
    validator.print_summary()
    
    # Export results
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    validator.export_results(f"{output_dir}/validation_results.json")
    
    # Train final model on all available data (for deployment)
    logger.info("\nTraining final model on full dataset...")
    final_model = CryptoMLModel()
    final_model.train(df)
    final_model.calibrate_threshold(df)
    
    # Save model
    model_path = final_model.save(f"{output_dir}/crypto_ml_model.pkl")
    
    # Print feature importance
    print("\n" + "=" * 70)
    print("TOP 20 FEATURES BY IMPORTANCE")
    print("=" * 70)
    sorted_features = sorted(
        final_model.feature_importance.items(),
        key=lambda x: x[1],
        reverse=True
    )
    for i, (name, importance) in enumerate(sorted_features[:20], 1):
        print(f"{i:2}. {name:<40} {importance:,.0f}")
    print("=" * 70)
    
    return final_model, validator


if __name__ == "__main__":
    import sys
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
    
    # Number of splits to use
    num_splits = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    
    # Train and evaluate
    model, validator = train_and_evaluate(
        data_path,
        splits_path,
        num_splits=num_splits,
        output_dir="models"
    )
    
    print(f"\nModel saved to: models/crypto_ml_model.pkl")
    print(f"Results saved to: models/validation_results.json")
