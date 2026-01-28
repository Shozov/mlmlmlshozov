"""
Target Labeling for ML Model.

Creates binary labels for each bar:
- 1: TP would be reached before SL (profitable trade)
- 0: SL would be reached before TP (losing trade)
- NaN: Neither reached within lookforward window

This is the ground truth for supervised learning.
"""

from dataclasses import dataclass
from typing import Optional, Tuple, List
import numpy as np
import pandas as pd
from numba import jit

from src.logger import get_logger


@dataclass
class LabelConfig:
    """Configuration for labeling."""
    # SL/TP distances in percent
    sl_distance_pct: float = 0.5  # 0.5% SL
    
    # Risk:Reward ratio (TP = SL * RR)
    risk_reward: float = 3.0  # 1:3
    
    # Maximum bars to look forward for TP/SL
    max_lookforward_bars: int = 500  # ~8 hours at 1m
    
    # Minimum bars after entry (warmup)
    min_bars_for_label: int = 100
    
    @property
    def tp_distance_pct(self) -> float:
        return self.sl_distance_pct * self.risk_reward


@jit(nopython=True)
def _check_tp_sl_numba(
    highs: np.ndarray,
    lows: np.ndarray,
    entry_price: float,
    sl_price: float,
    tp_price: float,
    is_long: bool,
    max_bars: int
) -> int:
    """
    Check if TP or SL is reached first (optimized with numba).
    
    Returns:
        1: TP reached first (win)
        0: SL reached first (loss)
        -1: Neither reached within max_bars
    """
    for i in range(max_bars):
        high = highs[i]
        low = lows[i]
        
        if is_long:
            # LONG: SL triggered by low, TP triggered by high
            sl_hit = low <= sl_price
            tp_hit = high >= tp_price
        else:
            # SHORT: SL triggered by high, TP triggered by low
            sl_hit = high >= sl_price
            tp_hit = low <= tp_price
        
        # Conservative: if both hit in same bar, SL wins
        if sl_hit and tp_hit:
            return 0  # Loss (conservative)
        elif sl_hit:
            return 0  # Loss
        elif tp_hit:
            return 1  # Win
    
    return -1  # Neither reached


class TargetLabeler:
    """
    Creates target labels for ML model.
    
    For each bar, determines if entering a LONG or SHORT trade would be profitable
    (TP reached before SL) given the RR=1:3 constraint.
    """
    
    def __init__(self, config: Optional[LabelConfig] = None):
        self.config = config or LabelConfig()
        self.logger = get_logger("crypto_ml.labeling")
    
    def _calculate_sl_tp(
        self,
        entry_price: float,
        is_long: bool
    ) -> Tuple[float, float]:
        """Calculate SL and TP prices for a given entry."""
        sl_mult = 1 - self.config.sl_distance_pct / 100 if is_long else 1 + self.config.sl_distance_pct / 100
        tp_mult = 1 + self.config.tp_distance_pct / 100 if is_long else 1 - self.config.tp_distance_pct / 100
        
        sl_price = entry_price * sl_mult
        tp_price = entry_price * tp_mult
        
        return sl_price, tp_price
    
    def create_labels(
        self,
        df: pd.DataFrame,
        create_both_directions: bool = True
    ) -> pd.DataFrame:
        """
        Create target labels for the dataset.
        
        Args:
            df: DataFrame with OHLCV data
            create_both_directions: If True, create labels for both LONG and SHORT
            
        Returns:
            DataFrame with added label columns:
            - target_long: 1 if LONG would win, 0 if lose, NaN if unknown
            - target_short: 1 if SHORT would win, 0 if lose, NaN if unknown
            - target_best: 1 if LONG better, -1 if SHORT better, 0 if neither/both lose
        """
        df = df.copy()
        
        n = len(df)
        closes = df["close"].values
        highs = df["high"].values
        lows = df["low"].values
        
        # Initialize labels
        target_long = np.full(n, np.nan)
        target_short = np.full(n, np.nan)
        
        self.logger.info(f"Creating labels for {n:,} bars...")
        self.logger.info(f"SL: {self.config.sl_distance_pct}%, TP: {self.config.tp_distance_pct}%")
        
        # Process each bar
        for i in range(self.config.min_bars_for_label, n - self.config.max_lookforward_bars):
            entry_price = closes[i]
            
            # Get future bars
            future_highs = highs[i+1:i+1+self.config.max_lookforward_bars]
            future_lows = lows[i+1:i+1+self.config.max_lookforward_bars]
            
            if len(future_highs) < 10:
                continue
            
            # Check LONG
            sl_long, tp_long = self._calculate_sl_tp(entry_price, is_long=True)
            result_long = _check_tp_sl_numba(
                future_highs, future_lows,
                entry_price, sl_long, tp_long,
                is_long=True,
                max_bars=len(future_highs)
            )
            if result_long >= 0:
                target_long[i] = result_long
            
            # Check SHORT
            if create_both_directions:
                sl_short, tp_short = self._calculate_sl_tp(entry_price, is_long=False)
                result_short = _check_tp_sl_numba(
                    future_highs, future_lows,
                    entry_price, sl_short, tp_short,
                    is_long=False,
                    max_bars=len(future_highs)
                )
                if result_short >= 0:
                    target_short[i] = result_short
        
        # Add to DataFrame
        df["target_long"] = target_long
        df["target_short"] = target_short
        
        # Create best target (which direction is better)
        df["target_best"] = 0  # Default: no clear winner
        df.loc[(df["target_long"] == 1) & (df["target_short"] != 1), "target_best"] = 1   # LONG better
        df.loc[(df["target_short"] == 1) & (df["target_long"] != 1), "target_best"] = -1  # SHORT better
        
        # Statistics
        valid_long = df["target_long"].notna().sum()
        valid_short = df["target_short"].notna().sum()
        wins_long = (df["target_long"] == 1).sum()
        wins_short = (df["target_short"] == 1).sum()
        
        self.logger.info(f"Labels created:")
        self.logger.info(f"  LONG:  {valid_long:,} valid, {wins_long:,} wins ({wins_long/valid_long*100:.1f}%)")
        self.logger.info(f"  SHORT: {valid_short:,} valid, {wins_short:,} wins ({wins_short/valid_short*100:.1f}%)")
        
        return df
    
    def get_label_stats(self, df: pd.DataFrame) -> dict:
        """Get statistics about labels."""
        stats = {}
        
        for direction in ["long", "short"]:
            col = f"target_{direction}"
            if col in df.columns:
                valid = df[col].notna()
                wins = df[col] == 1
                losses = df[col] == 0
                
                stats[direction] = {
                    "total": valid.sum(),
                    "wins": wins.sum(),
                    "losses": losses.sum(),
                    "win_rate": wins.sum() / valid.sum() if valid.sum() > 0 else 0,
                    "null_rate": (~valid).sum() / len(df)
                }
        
        return stats


def create_labeled_dataset(
    input_path: str,
    output_path: Optional[str] = None,
    config: Optional[LabelConfig] = None
) -> pd.DataFrame:
    """
    Create labeled dataset from feature dataset.
    
    Args:
        input_path: Path to feature parquet file
        output_path: Optional output path for labeled dataset
        config: Label configuration
        
    Returns:
        DataFrame with labels added
    """
    from src.logger import setup_logger
    import logging
    
    # Setup logging
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    setup_logger("crypto_ml", level="INFO", log_format="text")
    setup_logger("crypto_ml.labeling", level="INFO", log_format="text")
    
    logger = get_logger("crypto_ml.labeling")
    
    # Load data
    logger.info(f"Loading data from {input_path}...")
    df = pd.read_parquet(input_path)
    logger.info(f"Loaded {len(df):,} bars")
    
    # Create labels
    labeler = TargetLabeler(config)
    df = labeler.create_labels(df)
    
    # Print stats
    stats = labeler.get_label_stats(df)
    print("\n" + "=" * 60)
    print("LABEL STATISTICS")
    print("=" * 60)
    for direction, s in stats.items():
        print(f"\n{direction.upper()}:")
        print(f"  Total labeled:  {s['total']:,}")
        print(f"  Wins:           {s['wins']:,} ({s['win_rate']*100:.1f}%)")
        print(f"  Losses:         {s['losses']:,} ({(1-s['win_rate'])*100:.1f}%)")
        print(f"  Null rate:      {s['null_rate']*100:.1f}%")
    print("=" * 60)
    
    # Save if output path provided
    if output_path:
        df.to_parquet(output_path, index=False)
        logger.info(f"Saved labeled dataset to {output_path}")
    
    return df


if __name__ == "__main__":
    import sys
    import glob
    
    # Find feature file
    feature_files = glob.glob("dataset/ETHUSDT_1m_features.parquet")
    if not feature_files:
        print("ERROR: No feature file found. Run: python -m src.features")
        sys.exit(1)
    
    input_path = feature_files[0]
    output_path = "dataset/ETHUSDT_1m_labeled.parquet"
    
    # Create labeled dataset
    df = create_labeled_dataset(input_path, output_path)
    
    print(f"\nLabeled dataset saved to: {output_path}")
    print(f"Size: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
