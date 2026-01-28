"""
ML-based Trading Strategy.

Integrates the trained ML model with the backtest engine
to generate trading signals based on model predictions.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any, List
import numpy as np
import pandas as pd

from src.backtest import Signal, Direction, BacktestEngine, BacktestConfig, BacktestResult, print_backtest_report
from src.strategies import BaseStrategy
from src.ml_model import CryptoMLModel, MLConfig
from src.features import FeatureGenerator, FeatureConfig
from src.splits import MonthlyDataSplitter, Split, MonthPeriod
from src.logger import get_logger


@dataclass
class MLStrategyConfig:
    """Configuration for ML strategy."""
    # Model settings
    model_path: str = "models/crypto_ml_model.pkl"
    
    # Signal generation
    threshold: Optional[float] = None  # Use model's calibrated threshold if None
    sl_distance_pct: float = 0.5  # Stop loss distance %
    
    # Direction
    direction: str = "long"  # "long", "short", or "both"
    
    # Filtering
    min_confidence: float = 0.0  # Minimum prediction probability
    
    # Cooldown
    min_bars_between_signals: int = 0


class MLStrategy(BaseStrategy):
    """
    ML-based trading strategy.
    
    Uses trained model to predict whether a trade would be profitable
    and generates signals accordingly.
    """
    
    def __init__(
        self,
        config: Optional[MLStrategyConfig] = None,
        model: Optional[CryptoMLModel] = None
    ):
        self.config = config or MLStrategyConfig()
        self.logger = get_logger("crypto_ml.ml_strategy")
        
        # Load or use provided model
        if model is not None:
            self.model = model
        else:
            self.model = CryptoMLModel()
            if Path(self.config.model_path).exists():
                self.model.load(self.config.model_path)
            else:
                raise ValueError(f"Model not found at {self.config.model_path}")
        
        # Feature generator
        self.feature_generator = FeatureGenerator()
        
        # State
        self.last_signal_bar = -self.config.min_bars_between_signals - 1
        self._precomputed = False
        self._predictions: Optional[np.ndarray] = None
        
    @property
    def name(self) -> str:
        return f"ML_{self.config.direction.upper()}"
    
    def precompute_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate features and predictions for all bars."""
        # Generate features
        df = self.feature_generator.generate_features(data.copy(), fit_scaler=True)
        
        # Get predictions
        try:
            self._predictions = self.model.predict_proba(df)
        except Exception as e:
            self.logger.warning(f"Prediction failed: {e}")
            self._predictions = np.zeros(len(df))
        
        self._precomputed = True
        
        return df
    
    def generate_signal(self, data: pd.DataFrame, bar_idx: int) -> Optional[Signal]:
        """Generate signal based on ML prediction."""
        # Skip if not precomputed
        if not self._precomputed or self._predictions is None:
            return None
        
        # Check cooldown
        if bar_idx - self.last_signal_bar < self.config.min_bars_between_signals:
            return None
        
        # Skip warmup period (need history for features)
        if bar_idx < 100:
            return None
        
        # Get prediction for this bar
        if bar_idx >= len(self._predictions):
            return None
        
        pred_prob = self._predictions[bar_idx]
        
        # Determine threshold
        threshold = self.config.threshold or self.model.threshold
        
        # Check confidence
        if pred_prob < self.config.min_confidence:
            return None
        
        # Generate signal based on direction config
        direction = None
        
        if self.config.direction == "long" and pred_prob >= threshold:
            direction = Direction.LONG
        elif self.config.direction == "short" and pred_prob >= threshold:
            direction = Direction.SHORT
        elif self.config.direction == "both":
            # For "both", we need separate models for long and short
            # For now, just use long if above threshold
            if pred_prob >= threshold:
                direction = Direction.LONG
        
        if direction is None:
            return None
        
        # Create signal
        self.last_signal_bar = bar_idx
        
        return Signal(
            timestamp=int(data.iloc[bar_idx]["open_time"]),
            direction=direction,
            sl_distance_pct=self.config.sl_distance_pct
        )
    
    def reset(self):
        """Reset strategy state."""
        self.last_signal_bar = -self.config.min_bars_between_signals - 1
        self._precomputed = False
        self._predictions = None


class MLStrategyRunner:
    """
    Runs ML strategy backtests on monthly splits.
    
    Trains model on train months, tests on test months.
    """
    
    def __init__(
        self,
        ml_config: Optional[MLConfig] = None,
        backtest_config: Optional[BacktestConfig] = None
    ):
        self.ml_config = ml_config or MLConfig()
        self.bt_config = backtest_config or BacktestConfig()
        self.logger = get_logger("crypto_ml.ml_strategy_runner")
        
        self.splitter = MonthlyDataSplitter()
        self.feature_generator = FeatureGenerator()
    
    def run_on_split(
        self,
        df: pd.DataFrame,
        split: Split,
        calibrate_on_train: bool = True
    ) -> Dict[str, Any]:
        """
        Run ML strategy backtest on a single split.
        
        Trains on train_months, tests on test_months.
        """
        self.logger.info(f"Split {split.split_id}: Train {[m.label for m in split.train_months]} -> Test {[m.label for m in split.test_months]}")
        
        # Filter data
        train_df = self.splitter.filter_data_by_months(df, split.train_months)
        test_df = self.splitter.filter_data_by_months(df, split.test_months)
        
        if len(train_df) < 1000 or len(test_df) < 1000:
            self.logger.warning(f"Insufficient data for split {split.split_id}")
            return {"split_id": split.split_id, "status": "skipped", "reason": "insufficient_data"}
        
        # Generate features for train
        self.logger.info("Generating features for train set...")
        train_features = self.feature_generator.generate_features(train_df.copy(), fit_scaler=True)
        
        # Import labeling
        from src.labeling import TargetLabeler, LabelConfig
        
        # Create labels for train
        self.logger.info("Creating labels for train set...")
        labeler = TargetLabeler(LabelConfig())
        train_labeled = labeler.create_labels(train_features)
        
        # Train model
        self.logger.info("Training model...")
        model = CryptoMLModel(self.ml_config)
        train_metrics = model.train(train_labeled)
        
        # Calibrate threshold
        if calibrate_on_train:
            model.calibrate_threshold(train_labeled)
        
        # Generate features for test
        self.logger.info("Generating features for test set...")
        test_features = self.feature_generator.generate_features(test_df.copy(), fit_scaler=False)
        
        # Create ML strategy with trained model
        strategy = MLStrategy(
            config=MLStrategyConfig(
                threshold=model.threshold,
                sl_distance_pct=0.5,
                direction="long"
            ),
            model=model
        )
        
        # Precompute predictions
        test_with_preds = strategy.precompute_indicators(test_features)
        
        # Run backtest
        self.logger.info("Running backtest...")
        engine = BacktestEngine(self.bt_config)
        
        result = engine.run(
            test_with_preds,
            lambda data, idx: strategy.generate_signal(data, idx)
        )
        
        return {
            "split_id": split.split_id,
            "status": "success",
            "train_months": [m.label for m in split.train_months],
            "test_months": [m.label for m in split.test_months],
            "train_auc": train_metrics.auc,
            "threshold": model.threshold,
            "backtest_result": result.to_dict()
        }
    
    def run_all_splits(
        self,
        df: pd.DataFrame,
        splits: List[Split],
        max_splits: int = 5
    ) -> List[Dict[str, Any]]:
        """Run ML strategy on multiple splits."""
        results = []
        
        for i, split in enumerate(splits[:max_splits]):
            self.logger.info(f"\n{'='*60}")
            self.logger.info(f"Processing split {i+1}/{min(len(splits), max_splits)}")
            
            result = self.run_on_split(df, split)
            results.append(result)
            
            # Print summary
            if result["status"] == "success":
                bt = result["backtest_result"]
                self.logger.info(
                    f"Trades: {bt['total_trades']}, "
                    f"PnL: ${bt['total_pnl']:,.2f}, "
                    f"WinRate: {bt['win_rate']*100:.1f}%"
                )
        
        return results
    
    def print_summary(self, results: List[Dict[str, Any]]) -> None:
        """Print summary of all split results."""
        print("\n" + "=" * 70)
        print("ML STRATEGY BACKTEST SUMMARY")
        print("=" * 70)
        
        successful = [r for r in results if r["status"] == "success"]
        
        if not successful:
            print("No successful runs")
            return
        
        print(f"\nSuccessful runs: {len(successful)}/{len(results)}")
        
        # Aggregate metrics
        total_pnls = [r["backtest_result"]["total_pnl"] for r in successful]
        win_rates = [r["backtest_result"]["win_rate"] for r in successful]
        total_trades = [r["backtest_result"]["total_trades"] for r in successful]
        train_aucs = [r["train_auc"] for r in successful]
        
        print(f"\nAggregated Metrics:")
        print(f"  Avg Train AUC:     {np.mean(train_aucs):.4f}")
        print(f"  Avg Total PnL:     ${np.mean(total_pnls):,.2f}")
        print(f"  Avg Win Rate:      {np.mean(win_rates)*100:.1f}%")
        print(f"  Avg Trades:        {np.mean(total_trades):.0f}")
        
        print("\n" + "-" * 70)
        print("Per-Split Results:")
        print("-" * 70)
        print(f"{'Split':<8} {'Test Period':<15} {'Trades':<10} {'PnL':<15} {'WinRate':<10}")
        print("-" * 70)
        
        for r in successful:
            bt = r["backtest_result"]
            test_period = r["test_months"][0][:7] if r["test_months"] else "N/A"
            print(
                f"{r['split_id']:<8} {test_period:<15} "
                f"{bt['total_trades']:<10} "
                f"${bt['total_pnl']:>12,.2f}  "
                f"{bt['win_rate']*100:>6.1f}%"
            )
        
        print("=" * 70)


def run_ml_backtest(
    data_path: str,
    splits_path: str,
    num_splits: int = 3
) -> List[Dict[str, Any]]:
    """
    Run ML strategy backtest.
    
    Args:
        data_path: Path to raw OHLCV data
        splits_path: Path to splits JSON
        num_splits: Number of splits to process
        
    Returns:
        List of backtest results
    """
    from src.logger import setup_logger
    import logging
    
    # Setup logging
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    setup_logger("crypto_ml", level="INFO", log_format="text")
    
    logger = get_logger("crypto_ml")
    
    # Load data
    logger.info(f"Loading data from {data_path}...")
    df = pd.read_parquet(data_path)
    logger.info(f"Loaded {len(df):,} bars")
    
    # Load splits
    splitter = MonthlyDataSplitter()
    splits, _ = splitter.load_splits(splits_path)
    logger.info(f"Loaded {len(splits)} splits")
    
    # Run backtests
    runner = MLStrategyRunner()
    results = runner.run_all_splits(df, splits, max_splits=num_splits)
    
    # Print summary
    runner.print_summary(results)
    
    return results


if __name__ == "__main__":
    import sys
    import glob
    
    # Find data file (raw OHLCV, not features)
    data_files = glob.glob("dataset/ETHUSDT_1m_2*.parquet")
    if not data_files:
        print("ERROR: No data file found. Run: python -m src.downloader")
        sys.exit(1)
    
    # Find splits file
    splits_files = glob.glob("configs/splits.json")
    if not splits_files:
        print("ERROR: No splits file found. Run: python -m src.splits")
        sys.exit(1)
    
    data_path = data_files[0]
    splits_path = splits_files[0]
    
    # Number of splits
    num_splits = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    
    # Run backtest
    results = run_ml_backtest(data_path, splits_path, num_splits)
