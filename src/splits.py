"""
Monthly splits generator for Crypto ML Futures Bot.
Generates non-overlapping train/test splits by calendar months.

Features:
- Auto-detect available months in dataset
- Random 3m train / 3m test splits without overlap
- Reproducible via seed
- Parallel split generation
- Export to JSON for reproducibility
"""

import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Set
import itertools

import pandas as pd

from src.logger import setup_logger, get_logger
from src.config import load_config


@dataclass
class MonthPeriod:
    """Represents a calendar month."""
    year: int
    month: int
    
    @property
    def label(self) -> str:
        """String representation: YYYY-MM"""
        return f"{self.year:04d}-{self.month:02d}"
    
    def __hash__(self):
        return hash((self.year, self.month))
    
    def __eq__(self, other):
        return self.year == other.year and self.month == other.month
    
    def __lt__(self, other):
        return (self.year, self.month) < (other.year, other.month)
    
    def to_dict(self) -> Dict[str, int]:
        return {"year": self.year, "month": self.month}


@dataclass
class Split:
    """A single train/test split."""
    split_id: int
    seed: int
    train_months: List[MonthPeriod]
    test_months: List[MonthPeriod]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "split_id": self.split_id,
            "seed": self.seed,
            "train_months": [m.label for m in self.train_months],
            "test_months": [m.label for m in self.test_months]
        }


@dataclass 
class SplitsConfig:
    """Configuration for splits generation."""
    train_months_count: int = 3
    test_months_count: int = 3
    num_splits: int = 20
    base_seed: int = 42
    allow_overlap_between_splits: bool = True  # Different splits can reuse months
    

class MonthlyDataSplitter:
    """
    Generates train/test splits by calendar months.
    
    Key features:
    - No overlap between train and test within a split
    - Reproducible via seed
    - Supports parallel generation
    """
    
    def __init__(self, config: Optional[SplitsConfig] = None):
        self.config = config or SplitsConfig()
        self.logger = get_logger("crypto_ml.splits")
        
    def detect_months(self, df: pd.DataFrame) -> List[MonthPeriod]:
        """
        Detect all complete calendar months in the dataset.
        
        Args:
            df: DataFrame with 'open_time' column (ms timestamp)
            
        Returns:
            Sorted list of MonthPeriod objects
        """
        # Convert timestamps to datetime
        df = df.copy()
        df["datetime"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        df["year_month"] = df["datetime"].dt.to_period("M")
        
        # Count candles per month
        month_counts = df.groupby("year_month").size()
        
        # Expected candles per month (approx: 30 days * 24h * 60min = 43200)
        # We consider a month "complete" if it has at least 95% of expected candles
        min_candles = int(28 * 24 * 60 * 0.95)  # ~38304 (using 28 days as minimum)
        
        complete_months = []
        for period, count in month_counts.items():
            if count >= min_candles:
                complete_months.append(MonthPeriod(period.year, period.month))
                self.logger.debug(f"Month {period}: {count} candles (complete)")
            else:
                self.logger.warning(f"Month {period}: {count} candles (incomplete, skipped)")
        
        complete_months.sort()
        return complete_months
    
    def generate_split(
        self,
        available_months: List[MonthPeriod],
        split_id: int,
        seed: int,
        train_count: int = 3,
        test_count: int = 3
    ) -> Optional[Split]:
        """
        Generate a single train/test split.
        
        Args:
            available_months: List of available months
            split_id: Split identifier
            seed: Random seed for reproducibility
            train_count: Number of months for training
            test_count: Number of months for testing
            
        Returns:
            Split object or None if not enough months
        """
        total_needed = train_count + test_count
        
        if len(available_months) < total_needed:
            self.logger.error(
                f"Not enough months: need {total_needed}, have {len(available_months)}"
            )
            return None
        
        # Set seed for reproducibility
        rng = random.Random(seed)
        
        # Randomly select months without replacement
        selected = rng.sample(available_months, total_needed)
        
        # Sort selected months chronologically
        selected.sort()
        
        # Split into train and test
        # Strategy: randomly assign to train or test, maintaining chronological order
        indices = list(range(total_needed))
        train_indices = set(rng.sample(indices, train_count))
        
        train_months = [selected[i] for i in range(total_needed) if i in train_indices]
        test_months = [selected[i] for i in range(total_needed) if i not in train_indices]
        
        return Split(
            split_id=split_id,
            seed=seed,
            train_months=sorted(train_months),
            test_months=sorted(test_months)
        )
    
    def generate_multiple_splits(
        self,
        available_months: List[MonthPeriod],
        num_splits: int = 20,
        base_seed: int = 42,
        train_count: int = 3,
        test_count: int = 3,
        parallel: bool = True,
        max_workers: int = 4
    ) -> List[Split]:
        """
        Generate multiple train/test splits.
        
        Args:
            available_months: List of available months
            num_splits: Number of splits to generate
            base_seed: Base seed (each split uses base_seed + split_id)
            train_count: Months per train set
            test_count: Months per test set
            parallel: Use parallel generation
            max_workers: Max parallel workers
            
        Returns:
            List of Split objects
        """
        self.logger.info(
            f"Generating {num_splits} splits "
            f"({train_count}m train / {test_count}m test) "
            f"from {len(available_months)} available months"
        )
        
        splits = []
        
        if parallel and num_splits > 1:
            # Parallel generation
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {
                    executor.submit(
                        self.generate_split,
                        available_months,
                        i,
                        base_seed + i,
                        train_count,
                        test_count
                    ): i
                    for i in range(num_splits)
                }
                
                for future in as_completed(futures):
                    split = future.result()
                    if split:
                        splits.append(split)
        else:
            # Sequential generation
            for i in range(num_splits):
                split = self.generate_split(
                    available_months,
                    i,
                    base_seed + i,
                    train_count,
                    test_count
                )
                if split:
                    splits.append(split)
        
        # Sort by split_id
        splits.sort(key=lambda s: s.split_id)
        
        self.logger.info(f"Generated {len(splits)} splits successfully")
        return splits
    
    def save_splits(
        self,
        splits: List[Split],
        output_path: str,
        available_months: List[MonthPeriod],
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Save splits to JSON file.
        
        Args:
            splits: List of Split objects
            output_path: Path to output JSON file
            available_months: List of available months (for metadata)
            metadata: Additional metadata to include
            
        Returns:
            Path to saved file
        """
        output = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "available_months": [m.label for m in available_months],
            "total_available_months": len(available_months),
            "num_splits": len(splits),
            "config": {
                "train_months_count": self.config.train_months_count,
                "test_months_count": self.config.test_months_count,
                "base_seed": self.config.base_seed
            },
            "splits": [s.to_dict() for s in splits]
        }
        
        if metadata:
            output["metadata"] = metadata
        
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"Saved {len(splits)} splits to {output_path}")
        return str(path)
    
    def load_splits(self, input_path: str) -> Tuple[List[Split], Dict[str, Any]]:
        """
        Load splits from JSON file.
        
        Args:
            input_path: Path to JSON file
            
        Returns:
            Tuple of (splits list, metadata dict)
        """
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        splits = []
        for s in data["splits"]:
            train_months = [
                MonthPeriod(int(m.split("-")[0]), int(m.split("-")[1]))
                for m in s["train_months"]
            ]
            test_months = [
                MonthPeriod(int(m.split("-")[0]), int(m.split("-")[1]))
                for m in s["test_months"]
            ]
            splits.append(Split(
                split_id=s["split_id"],
                seed=s["seed"],
                train_months=train_months,
                test_months=test_months
            ))
        
        metadata = {
            "generated_at": data.get("generated_at"),
            "available_months": data.get("available_months", []),
            "config": data.get("config", {})
        }
        
        return splits, metadata
    
    def filter_data_by_months(
        self,
        df: pd.DataFrame,
        months: List[MonthPeriod]
    ) -> pd.DataFrame:
        """
        Filter DataFrame to include only specified months.
        
        Args:
            df: DataFrame with 'open_time' column
            months: List of MonthPeriod to include
            
        Returns:
            Filtered DataFrame
        """
        df = df.copy()
        df["datetime"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        df["year"] = df["datetime"].dt.year
        df["month"] = df["datetime"].dt.month
        
        # Create filter mask
        mask = pd.Series(False, index=df.index)
        for m in months:
            mask |= ((df["year"] == m.year) & (df["month"] == m.month))
        
        result = df[mask].drop(columns=["datetime", "year", "month"])
        return result.reset_index(drop=True)


def generate_splits_from_file(
    data_path: str,
    output_path: str = "configs/splits.json",
    num_splits: int = 20,
    train_months: int = 3,
    test_months: int = 3,
    seed: int = 42,
    parallel: bool = True
) -> List[Split]:
    """
    Convenience function to generate splits from a data file.
    
    Args:
        data_path: Path to parquet/csv file
        output_path: Path for output JSON
        num_splits: Number of splits to generate
        train_months: Months per train set
        test_months: Months per test set
        seed: Base random seed
        parallel: Use parallel generation
        
    Returns:
        List of generated splits
    """
    # Setup logging
    config = load_config()
    setup_logger(
        name="crypto_ml",
        level=config.logging.level,
        log_format=config.logging.format
    )
    setup_logger(
        name="crypto_ml.splits",
        level=config.logging.level,
        log_format=config.logging.format
    )
    
    logger = get_logger("crypto_ml.splits")
    
    # Load data
    logger.info(f"Loading data from {data_path}")
    path = Path(data_path)
    
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
    
    logger.info(f"Loaded {len(df):,} rows")
    
    # Create splitter
    splitter_config = SplitsConfig(
        train_months_count=train_months,
        test_months_count=test_months,
        num_splits=num_splits,
        base_seed=seed
    )
    splitter = MonthlyDataSplitter(splitter_config)
    
    # Detect available months
    available_months = splitter.detect_months(df)
    logger.info(f"Found {len(available_months)} complete months: "
                f"{available_months[0].label} to {available_months[-1].label}")
    
    # Generate splits
    splits = splitter.generate_multiple_splits(
        available_months=available_months,
        num_splits=num_splits,
        base_seed=seed,
        train_count=train_months,
        test_count=test_months,
        parallel=parallel
    )
    
    # Save to JSON
    splitter.save_splits(
        splits=splits,
        output_path=output_path,
        available_months=available_months,
        metadata={"source_file": str(data_path)}
    )
    
    return splits


def print_splits_summary(splits: List[Split]) -> None:
    """Print a summary of generated splits."""
    print("\n" + "=" * 70)
    print("SPLITS SUMMARY")
    print("=" * 70)
    print(f"Total splits: {len(splits)}")
    print("-" * 70)
    print(f"{'ID':<4} {'Seed':<8} {'Train Months':<30} {'Test Months':<30}")
    print("-" * 70)
    
    for split in splits:
        train_str = ", ".join(m.label for m in split.train_months)
        test_str = ", ".join(m.label for m in split.test_months)
        print(f"{split.split_id:<4} {split.seed:<8} {train_str:<30} {test_str:<30}")
    
    print("=" * 70)


if __name__ == "__main__":
    import sys
    import glob
    
    # Find data file
    data_files = glob.glob("dataset/ETHUSDT_1m_*.parquet")
    
    if not data_files:
        print("ERROR: No data file found in dataset/")
        print("Run: python -m src.downloader first")
        sys.exit(1)
    
    data_path = data_files[0]
    print(f"Using data file: {data_path}")
    
    # Parse arguments
    num_splits = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42
    
    # Generate splits
    splits = generate_splits_from_file(
        data_path=data_path,
        output_path="configs/splits.json",
        num_splits=num_splits,
        train_months=3,
        test_months=3,
        seed=seed,
        parallel=True
    )
    
    # Print summary
    print_splits_summary(splits)
    
    print(f"\nSplits saved to: configs/splits.json")
    print(f"Use: python -m src.splits [num_splits] [seed]")
