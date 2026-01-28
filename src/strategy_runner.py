"""
Strategy Runner for Crypto ML Futures Bot.

Runs backtests with different strategies on train/test splits.
Compares performance across strategies and provides summary reports.
"""

import json
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

import pandas as pd
import numpy as np

from src.logger import setup_logger, get_logger
from src.config import load_config
from src.backtest import BacktestEngine, BacktestConfig, BacktestResult, print_backtest_report
from src.strategies import (
    BaseStrategy, 
    BreakoutStrategy, BreakoutConfig,
    MeanReversionStrategy, MeanReversionConfig,
    TrendFollowingStrategy,
    RandomStrategy, RandomConfig,
    get_strategy
)
from src.splits import MonthlyDataSplitter, MonthPeriod, Split


@dataclass
class StrategyTestResult:
    """Result of testing a strategy on one split."""
    strategy_name: str
    split_id: int
    train_result: Optional[BacktestResult]
    test_result: Optional[BacktestResult]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "strategy_name": self.strategy_name,
            "split_id": self.split_id,
            "train": self.train_result.to_dict() if self.train_result else None,
            "test": self.test_result.to_dict() if self.test_result else None
        }


@dataclass
class StrategyComparison:
    """Comparison of strategies across all splits."""
    strategies: List[str]
    num_splits: int
    results: Dict[str, List[StrategyTestResult]]  # strategy_name -> results
    
    def get_summary(self) -> pd.DataFrame:
        """Get summary DataFrame comparing all strategies."""
        rows = []
        
        for strategy_name, strategy_results in self.results.items():
            # Aggregate test results
            test_results = [r.test_result for r in strategy_results if r.test_result]
            
            if not test_results:
                continue
            
            row = {
                "strategy": strategy_name,
                "num_splits": len(test_results),
                "avg_return_pct": np.mean([r.return_pct for r in test_results]) * 100,
                "std_return_pct": np.std([r.return_pct for r in test_results]) * 100,
                "avg_win_rate": np.mean([r.win_rate for r in test_results]) * 100,
                "avg_trades": np.mean([r.total_trades for r in test_results]),
                "avg_profit_factor": np.mean([r.profit_factor for r in test_results if r.profit_factor < float('inf')]),
                "avg_max_dd_pct": np.mean([r.max_drawdown_pct for r in test_results]) * 100,
                "avg_sharpe": np.mean([r.sharpe_ratio for r in test_results]),
                "total_pnl": sum([r.total_pnl for r in test_results]),
                "profitable_splits": sum([1 for r in test_results if r.return_pct > 0]),
            }
            rows.append(row)
        
        df = pd.DataFrame(rows)
        if len(df) > 0:
            df = df.sort_values("avg_return_pct", ascending=False)
        
        return df


class StrategyRunner:
    """
    Runs strategies on train/test splits and compares results.
    """
    
    def __init__(
        self,
        backtest_config: Optional[BacktestConfig] = None,
        parallel: bool = True,
        max_workers: int = 4
    ):
        self.backtest_config = backtest_config or BacktestConfig()
        self.parallel = parallel
        self.max_workers = min(max_workers, multiprocessing.cpu_count())
        self.logger = get_logger("crypto_ml.runner")
        
        self.splitter = MonthlyDataSplitter()
    
    def run_single_backtest(
        self,
        data: pd.DataFrame,
        strategy: BaseStrategy,
        months: List[MonthPeriod]
    ) -> Optional[BacktestResult]:
        """Run backtest on filtered data for specific months."""
        # Filter data by months
        filtered_data = self.splitter.filter_data_by_months(data, months)
        
        if len(filtered_data) < 1000:  # Minimum data requirement
            self.logger.warning(f"Not enough data for months: {[m.label for m in months]}")
            return None
        
        # Precompute indicators
        filtered_data = strategy.precompute_indicators(filtered_data)
        
        # Run backtest
        engine = BacktestEngine(self.backtest_config)
        result = engine.run(filtered_data, strategy.get_signal_generator())
        
        return result
    
    def test_strategy_on_split(
        self,
        data: pd.DataFrame,
        strategy: BaseStrategy,
        split: Split,
        run_train: bool = True,
        run_test: bool = True
    ) -> StrategyTestResult:
        """Test strategy on a single train/test split."""
        train_result = None
        test_result = None
        
        if run_train:
            train_result = self.run_single_backtest(
                data, strategy, split.train_months
            )
        
        if run_test:
            test_result = self.run_single_backtest(
                data, strategy, split.test_months
            )
        
        return StrategyTestResult(
            strategy_name=strategy.name,
            split_id=split.split_id,
            train_result=train_result,
            test_result=test_result
        )
    
    def run_strategy_on_all_splits(
        self,
        data: pd.DataFrame,
        strategy: BaseStrategy,
        splits: List[Split],
        run_train: bool = False,  # Usually skip train for speed
        run_test: bool = True
    ) -> List[StrategyTestResult]:
        """Run strategy on all splits."""
        results = []
        
        self.logger.info(f"Testing {strategy.name} on {len(splits)} splits...")
        
        for split in splits:
            result = self.test_strategy_on_split(
                data, strategy, split, run_train, run_test
            )
            results.append(result)
            
            if result.test_result:
                self.logger.debug(
                    f"  Split {split.split_id}: "
                    f"Return={result.test_result.return_pct:.2%}, "
                    f"WR={result.test_result.win_rate:.1%}, "
                    f"Trades={result.test_result.total_trades}"
                )
        
        return results
    
    def compare_strategies(
        self,
        data: pd.DataFrame,
        strategies: List[BaseStrategy],
        splits: List[Split],
        run_train: bool = False,
        run_test: bool = True
    ) -> StrategyComparison:
        """
        Compare multiple strategies across all splits.
        
        Returns StrategyComparison with summary statistics.
        """
        all_results: Dict[str, List[StrategyTestResult]] = {}
        
        for strategy in strategies:
            results = self.run_strategy_on_all_splits(
                data, strategy, splits, run_train, run_test
            )
            all_results[strategy.name] = results
        
        return StrategyComparison(
            strategies=[s.name for s in strategies],
            num_splits=len(splits),
            results=all_results
        )
    
    def print_comparison(self, comparison: StrategyComparison) -> None:
        """Print strategy comparison summary."""
        df = comparison.get_summary()
        
        print("\n" + "=" * 90)
        print("STRATEGY COMPARISON (Test Set Results)")
        print("=" * 90)
        print(f"Splits tested: {comparison.num_splits}")
        print("-" * 90)
        
        if len(df) == 0:
            print("No results to display")
            return
        
        # Format output
        print(f"{'Strategy':<20} {'Avg Ret%':>10} {'Std%':>8} {'Win%':>8} "
              f"{'Trades':>8} {'PF':>8} {'MaxDD%':>8} {'Sharpe':>8} {'Prof':>6}")
        print("-" * 90)
        
        for _, row in df.iterrows():
            print(f"{row['strategy']:<20} "
                  f"{row['avg_return_pct']:>+10.2f} "
                  f"{row['std_return_pct']:>8.2f} "
                  f"{row['avg_win_rate']:>8.1f} "
                  f"{row['avg_trades']:>8.1f} "
                  f"{row['avg_profit_factor']:>8.2f} "
                  f"{row['avg_max_dd_pct']:>8.1f} "
                  f"{row['avg_sharpe']:>8.2f} "
                  f"{row['profitable_splits']:>3}/{comparison.num_splits}")
        
        print("=" * 90)
        print("\nLegend: Ret%=Return, PF=Profit Factor, MaxDD%=Max Drawdown, Prof=Profitable splits")
    
    def export_results(
        self,
        comparison: StrategyComparison,
        output_dir: str = "reports"
    ) -> str:
        """Export comparison results to JSON and CSV."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Export summary CSV
        summary_df = comparison.get_summary()
        csv_path = output_path / f"strategy_comparison_{timestamp}.csv"
        summary_df.to_csv(csv_path, index=False)
        
        # Export full results JSON
        json_data = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "strategies": comparison.strategies,
            "num_splits": comparison.num_splits,
            "summary": summary_df.to_dict(orient="records"),
            "detailed_results": {
                name: [r.to_dict() for r in results]
                for name, results in comparison.results.items()
            }
        }
        
        json_path = output_path / f"strategy_comparison_{timestamp}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(json_data, f, indent=2, default=str)
        
        self.logger.info(f"Exported results to {csv_path} and {json_path}")
        
        return str(csv_path)


def run_baseline_comparison(
    data_path: str,
    splits_path: str = "configs/splits.json",
    num_splits: int = 5,  # Use subset for speed
    output_dir: str = "reports"
) -> StrategyComparison:
    """
    Run baseline strategy comparison.
    
    Tests: Breakout, Mean Reversion, Trend Following, Random
    """
    # Setup logging (fix double logging)
    import logging
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    
    setup_logger("crypto_ml", level="INFO", log_format="text")
    setup_logger("crypto_ml.runner", level="INFO", log_format="text")
    setup_logger("crypto_ml.backtest", level="WARNING", log_format="text")  # Reduce noise
    
    logger = get_logger("crypto_ml.runner")
    
    # Load data
    logger.info(f"Loading data from {data_path}...")
    df = pd.read_parquet(data_path)
    logger.info(f"Loaded {len(df):,} bars")
    
    # Load splits
    logger.info(f"Loading splits from {splits_path}...")
    splitter = MonthlyDataSplitter()
    splits, metadata = splitter.load_splits(splits_path)
    
    # Use subset of splits
    splits = splits[:num_splits]
    logger.info(f"Using {len(splits)} splits for testing")
    
    # Define strategies with different parameters
    strategies = [
        # Breakout variants
        BreakoutStrategy(BreakoutConfig(
            lookback_period=20,
            sl_distance_pct=0.5,
            volume_filter=True
        )),
        BreakoutStrategy(BreakoutConfig(
            lookback_period=50,
            sl_distance_pct=0.3,
            volume_filter=False
        )),
        
        # Mean reversion variants
        MeanReversionStrategy(MeanReversionConfig(
            ma_period=20,
            entry_std_mult=2.0,
            sl_distance_pct=0.5
        )),
        MeanReversionStrategy(MeanReversionConfig(
            ma_period=50,
            entry_std_mult=2.5,
            sl_distance_pct=0.3
        )),
        
        # Trend following
        TrendFollowingStrategy(TrendFollowingStrategy.Config(
            fast_ma_period=10,
            slow_ma_period=30,
            sl_distance_pct=0.5
        )),
        
        # Random baseline
        RandomStrategy(RandomConfig(
            trade_probability=0.005,
            sl_distance_pct=0.5,
            seed=42
        )),
    ]
    
    # Give unique names
    strategies[0].name = "Breakout_20_vol"
    strategies[1].name = "Breakout_50"
    strategies[2].name = "MeanRev_BB20"
    strategies[3].name = "MeanRev_BB50"
    strategies[4].name = "TrendFollow"
    strategies[5].name = "Random"
    
    # Create backtest config
    bt_config = BacktestConfig(
        initial_capital=10000.0,
        leverage=10,
        margin_per_trade_pct=10.0,
        taker_fee_pct=0.04,
        slippage_bps=5,
        intrabar_priority="conservative"
    )
    
    # Run comparison
    runner = StrategyRunner(bt_config, parallel=False)
    comparison = runner.compare_strategies(
        data=df,
        strategies=strategies,
        splits=splits,
        run_train=False,
        run_test=True
    )
    
    # Print and export results
    runner.print_comparison(comparison)
    runner.export_results(comparison, output_dir)
    
    return comparison


if __name__ == "__main__":
    import sys
    import glob
    
    # Find data file
    data_files = glob.glob("dataset/ETHUSDT_1m_*.parquet")
    if not data_files:
        print("ERROR: No data file found. Run: python -m src.downloader")
        sys.exit(1)
    
    # Check for splits
    splits_path = "configs/splits.json"
    if not Path(splits_path).exists():
        print("ERROR: No splits file found. Run: python -m src.splits")
        sys.exit(1)
    
    # Number of splits to test (default 5 for speed)
    num_splits = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    
    print(f"\nRunning baseline strategy comparison on {num_splits} splits...\n")
    
    comparison = run_baseline_comparison(
        data_path=data_files[0],
        splits_path=splits_path,
        num_splits=num_splits
    )
    
    print(f"\nComparison complete. Check reports/ folder for detailed results.")
