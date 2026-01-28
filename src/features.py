"""
Feature Engineering for Crypto ML Futures Bot.

Features:
1. Price-based: returns, OHLC ratios, price position
2. Volatility: ATR, Bollinger width, range, std
3. Trend/Momentum: MA slopes, RSI, MACD, ADX
4. Volume: relative volume, OBV, VWAP deviation
5. Time: hour, session, day of week (cyclical encoding)

All features are computed WITHOUT lookahead bias.
Normalization fits on train, transforms on test.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
import warnings

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler

from src.logger import get_logger


@dataclass
class FeatureConfig:
    """Feature generation configuration."""
    # Lookback periods for multi-timeframe features
    periods: List[int] = field(default_factory=lambda: [5, 10, 20, 50, 100])
    
    # Which feature groups to compute
    compute_price: bool = True
    compute_volatility: bool = True
    compute_trend: bool = True
    compute_volume: bool = True
    compute_time: bool = True
    
    # RSI period
    rsi_period: int = 14
    
    # MACD parameters
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    
    # ATR period
    atr_period: int = 14
    
    # Normalization
    normalize: bool = True
    scaler_type: str = "robust"  # "standard" or "robust"


class FeatureGenerator:
    """
    Generates features for ML models.
    
    Features are computed bar-by-bar without lookahead bias.
    Supports fitting scaler on train and transforming test.
    """
    
    def __init__(self, config: Optional[FeatureConfig] = None):
        self.config = config or FeatureConfig()
        self.logger = get_logger("crypto_ml.features")
        self.scaler: Optional[StandardScaler] = None
        self.feature_names: List[str] = []
        self._fitted = False
    
    def generate_features(
        self,
        df: pd.DataFrame,
        fit_scaler: bool = False
    ) -> pd.DataFrame:
        """
        Generate all features for the dataset.
        
        Args:
            df: OHLCV DataFrame
            fit_scaler: If True, fit scaler on this data (for train set)
            
        Returns:
            DataFrame with original columns + features
        """
        df = df.copy()
        
        # Ensure datetime column
        if "datetime" not in df.columns:
            df["datetime"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        
        # Generate feature groups
        if self.config.compute_price:
            df = self._add_price_features(df)
        
        if self.config.compute_volatility:
            df = self._add_volatility_features(df)
        
        if self.config.compute_trend:
            df = self._add_trend_features(df)
        
        if self.config.compute_volume:
            df = self._add_volume_features(df)
        
        if self.config.compute_time:
            df = self._add_time_features(df)
        
        # Get feature column names (excluding original OHLCV and metadata)
        original_cols = ["open_time", "open", "high", "low", "close", "volume",
                        "close_time", "quote_volume", "trades_count",
                        "taker_buy_base_volume", "taker_buy_quote_volume",
                        "symbol", "datetime"]
        self.feature_names = [c for c in df.columns if c not in original_cols]
        
        # Normalize features
        if self.config.normalize:
            df = self._normalize_features(df, fit_scaler)
        
        self.logger.info(f"Generated {len(self.feature_names)} features")
        
        return df
    
    def _add_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add price-based features."""
        
        # Returns at different horizons
        for period in self.config.periods:
            df[f"return_{period}"] = df["close"].pct_change(period)
            df[f"log_return_{period}"] = np.log(df["close"] / df["close"].shift(period))
        
        # OHLC ratios (current bar shape)
        df["body_ratio"] = (df["close"] - df["open"]) / (df["high"] - df["low"] + 1e-10)
        df["upper_shadow"] = (df["high"] - df[["open", "close"]].max(axis=1)) / (df["high"] - df["low"] + 1e-10)
        df["lower_shadow"] = (df[["open", "close"]].min(axis=1) - df["low"]) / (df["high"] - df["low"] + 1e-10)
        df["bar_range_pct"] = (df["high"] - df["low"]) / df["close"]
        
        # Price position relative to recent range
        for period in self.config.periods:
            rolling_high = df["high"].rolling(period).max()
            rolling_low = df["low"].rolling(period).min()
            df[f"price_position_{period}"] = (df["close"] - rolling_low) / (rolling_high - rolling_low + 1e-10)
        
        # Gap (current open vs previous close)
        df["gap_pct"] = (df["open"] - df["close"].shift(1)) / df["close"].shift(1)
        
        # Close vs open
        df["close_vs_open"] = (df["close"] - df["open"]) / df["open"]
        
        # Distance from moving averages
        for period in self.config.periods:
            ma = df["close"].rolling(period).mean()
            df[f"dist_ma_{period}"] = (df["close"] - ma) / ma
        
        return df
    
    def _add_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add volatility-based features."""
        
        # True Range and ATR
        high_low = df["high"] - df["low"]
        high_close = (df["high"] - df["close"].shift(1)).abs()
        low_close = (df["low"] - df["close"].shift(1)).abs()
        df["true_range"] = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        
        for period in self.config.periods:
            df[f"atr_{period}"] = df["true_range"].rolling(period).mean()
            df[f"atr_pct_{period}"] = df[f"atr_{period}"] / df["close"]
        
        # Realized volatility (std of returns)
        for period in self.config.periods:
            returns = df["close"].pct_change()
            df[f"volatility_{period}"] = returns.rolling(period).std()
        
        # Bollinger Band width
        for period in [20, 50]:
            ma = df["close"].rolling(period).mean()
            std = df["close"].rolling(period).std()
            df[f"bb_width_{period}"] = (2 * std) / ma
            df[f"bb_position_{period}"] = (df["close"] - (ma - 2*std)) / (4*std + 1e-10)
        
        # Range expansion/contraction
        for period in self.config.periods:
            df[f"range_vs_avg_{period}"] = (df["high"] - df["low"]) / df[f"atr_{period}"].replace(0, np.nan)
        
        # Volatility change
        df["volatility_change"] = df["volatility_20"] / df["volatility_20"].shift(20).replace(0, np.nan)
        
        return df
    
    def _add_trend_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add trend and momentum features."""
        
        # Moving average slopes (trend direction)
        for period in self.config.periods:
            ma = df["close"].rolling(period).mean()
            df[f"ma_slope_{period}"] = (ma - ma.shift(5)) / ma.shift(5)
        
        # MA crossovers
        df["ma_10_50_diff"] = (df["close"].rolling(10).mean() - df["close"].rolling(50).mean()) / df["close"]
        df["ma_20_100_diff"] = (df["close"].rolling(20).mean() - df["close"].rolling(100).mean()) / df["close"]
        
        # RSI
        delta = df["close"].diff()
        gain = delta.where(delta > 0, 0)
        loss = (-delta).where(delta < 0, 0)
        
        avg_gain = gain.rolling(window=self.config.rsi_period).mean()
        avg_loss = loss.rolling(window=self.config.rsi_period).mean()
        
        rs = avg_gain / (avg_loss + 1e-10)
        df["rsi"] = 100 - (100 / (1 + rs))
        df["rsi_normalized"] = (df["rsi"] - 50) / 50  # Scale to [-1, 1]
        
        # MACD
        ema_fast = df["close"].ewm(span=self.config.macd_fast, adjust=False).mean()
        ema_slow = df["close"].ewm(span=self.config.macd_slow, adjust=False).mean()
        df["macd"] = ema_fast - ema_slow
        df["macd_signal"] = df["macd"].ewm(span=self.config.macd_signal, adjust=False).mean()
        df["macd_hist"] = df["macd"] - df["macd_signal"]
        df["macd_hist_normalized"] = df["macd_hist"] / df["close"]
        
        # Momentum (rate of change)
        for period in self.config.periods:
            df[f"momentum_{period}"] = df["close"] / df["close"].shift(period) - 1
        
        # Higher highs / lower lows (trend strength)
        for period in [10, 20]:
            df[f"higher_highs_{period}"] = (
                df["high"].rolling(period).apply(lambda x: (np.diff(x) > 0).sum() / (len(x) - 1), raw=True)
            )
            df[f"lower_lows_{period}"] = (
                df["low"].rolling(period).apply(lambda x: (np.diff(x) < 0).sum() / (len(x) - 1), raw=True)
            )
        
        # ADX (simplified)
        plus_dm = df["high"].diff()
        minus_dm = -df["low"].diff()
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
        
        atr_14 = df["true_range"].rolling(14).mean()
        plus_di = 100 * (plus_dm.rolling(14).mean() / (atr_14 + 1e-10))
        minus_di = 100 * (minus_dm.rolling(14).mean() / (atr_14 + 1e-10))
        
        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
        df["adx"] = dx.rolling(14).mean()
        df["adx_normalized"] = df["adx"] / 100
        
        # Trend consistency (how often price is above/below MA)
        for period in [20, 50]:
            ma = df["close"].rolling(period).mean()
            df[f"above_ma_{period}_pct"] = (df["close"] > ma).rolling(period).mean()
        
        return df
    
    def _add_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add volume-based features."""
        
        # Relative volume
        for period in self.config.periods:
            vol_ma = df["volume"].rolling(period).mean()
            df[f"rel_volume_{period}"] = df["volume"] / (vol_ma + 1e-10)
        
        # Volume trend
        df["volume_ma_10"] = df["volume"].rolling(10).mean()
        df["volume_ma_50"] = df["volume"].rolling(50).mean()
        df["volume_trend"] = df["volume_ma_10"] / (df["volume_ma_50"] + 1e-10)
        
        # On-Balance Volume (normalized)
        df["obv"] = (np.sign(df["close"].diff()) * df["volume"]).cumsum()
        df["obv_ma"] = df["obv"].rolling(20).mean()
        df["obv_normalized"] = (df["obv"] - df["obv_ma"]) / (df["obv"].rolling(20).std() + 1e-10)
        
        # Volume-price relationship
        df["volume_price_corr_20"] = df["close"].pct_change().rolling(20).corr(df["volume"].pct_change())
        
        # Taker buy ratio (if available)
        if "taker_buy_base_volume" in df.columns:
            df["taker_buy_ratio"] = df["taker_buy_base_volume"] / (df["volume"] + 1e-10)
            df["taker_buy_ratio_ma"] = df["taker_buy_ratio"].rolling(20).mean()
            df["taker_imbalance"] = df["taker_buy_ratio"] - 0.5
        
        # Volume at price levels (proxy: volume on up vs down bars)
        up_bars = df["close"] > df["open"]
        df["up_volume_ratio_20"] = (
            (df["volume"] * up_bars).rolling(20).sum() / 
            (df["volume"].rolling(20).sum() + 1e-10)
        )
        
        return df
    
    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-based features with cyclical encoding."""
        
        # Extract time components
        df["hour"] = df["datetime"].dt.hour
        df["minute"] = df["datetime"].dt.minute
        df["day_of_week"] = df["datetime"].dt.dayofweek
        df["day_of_month"] = df["datetime"].dt.day
        
        # Cyclical encoding for hour (24-hour cycle)
        df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
        
        # Cyclical encoding for day of week (7-day cycle)
        df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
        df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
        
        # Trading sessions (UTC)
        # Asia: 0-8, Europe: 7-16, US: 13-22
        df["session_asia"] = ((df["hour"] >= 0) & (df["hour"] < 8)).astype(float)
        df["session_europe"] = ((df["hour"] >= 7) & (df["hour"] < 16)).astype(float)
        df["session_us"] = ((df["hour"] >= 13) & (df["hour"] < 22)).astype(float)
        df["session_overlap"] = (
            ((df["hour"] >= 7) & (df["hour"] < 8)) |  # Asia-Europe
            ((df["hour"] >= 13) & (df["hour"] < 16))   # Europe-US
        ).astype(float)
        
        # Weekend flag
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(float)
        
        # Remove raw time columns (keep encoded)
        df = df.drop(columns=["hour", "minute", "day_of_week", "day_of_month"], errors="ignore")
        
        return df
    
    def _normalize_features(
        self,
        df: pd.DataFrame,
        fit_scaler: bool = False
    ) -> pd.DataFrame:
        """Normalize feature columns."""
        
        # Get feature columns to normalize
        feature_cols = self.feature_names.copy()
        
        # Exclude binary/cyclical features from normalization
        exclude_patterns = ["session_", "is_", "_sin", "_cos"]
        cols_to_normalize = [
            c for c in feature_cols 
            if not any(p in c for p in exclude_patterns)
        ]
        
        if fit_scaler or self.scaler is None:
            if self.config.scaler_type == "robust":
                self.scaler = RobustScaler()
            else:
                self.scaler = StandardScaler()
            
            # Fit on non-NaN rows
            valid_mask = df[cols_to_normalize].notna().all(axis=1)
            if valid_mask.sum() > 100:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self.scaler.fit(df.loc[valid_mask, cols_to_normalize])
                self._fitted = True
        
        if self._fitted:
            # Transform
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                df[cols_to_normalize] = self.scaler.transform(df[cols_to_normalize])
        
        return df
    
    def get_feature_names(self) -> List[str]:
        """Get list of feature column names."""
        return self.feature_names.copy()
    
    def get_feature_importance_ready_data(
        self,
        df: pd.DataFrame,
        dropna: bool = True
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        Get features ready for ML model.
        
        Args:
            df: DataFrame with features
            dropna: Drop rows with NaN features
            
        Returns:
            Tuple of (features DataFrame, feature names list)
        """
        feature_cols = self.get_feature_names()
        features_df = df[feature_cols].copy()
        
        if dropna:
            valid_mask = features_df.notna().all(axis=1)
            features_df = features_df[valid_mask]
            self.logger.info(f"Dropped {(~valid_mask).sum()} rows with NaN features")
        
        return features_df, feature_cols


def create_feature_dataset(
    data_path: str,
    output_path: Optional[str] = None,
    config: Optional[FeatureConfig] = None
) -> pd.DataFrame:
    """
    Create feature dataset from raw OHLCV data.
    
    Args:
        data_path: Path to parquet file
        output_path: Optional output path for feature dataset
        config: Feature configuration
        
    Returns:
        DataFrame with features
    """
    from src.logger import setup_logger
    import logging
    
    # Setup logging
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    setup_logger("crypto_ml", level="INFO", log_format="text")
    setup_logger("crypto_ml.features", level="INFO", log_format="text")
    
    logger = get_logger("crypto_ml.features")
    
    # Load data
    logger.info(f"Loading data from {data_path}...")
    df = pd.read_parquet(data_path)
    logger.info(f"Loaded {len(df):,} bars")
    
    # Generate features
    generator = FeatureGenerator(config)
    df_features = generator.generate_features(df, fit_scaler=True)
    
    # Summary
    feature_names = generator.get_feature_names()
    logger.info(f"Generated {len(feature_names)} features")
    
    # Count NaN
    nan_counts = df_features[feature_names].isna().sum()
    max_nan = nan_counts.max()
    logger.info(f"Max NaN count in features: {max_nan} (warmup period)")
    
    # Save if output path provided
    if output_path:
        df_features.to_parquet(output_path, index=False)
        logger.info(f"Saved features to {output_path}")
    
    return df_features


def print_feature_summary(df: pd.DataFrame, feature_names: List[str]) -> None:
    """Print summary of feature statistics."""
    print("\n" + "=" * 70)
    print("FEATURE SUMMARY")
    print("=" * 70)
    print(f"Total features: {len(feature_names)}")
    print(f"Total rows: {len(df):,}")
    
    # Group features
    groups = {
        "Price": [f for f in feature_names if any(x in f for x in ["return", "dist_ma", "position", "gap", "body", "shadow"])],
        "Volatility": [f for f in feature_names if any(x in f for x in ["atr", "volatility", "bb_", "range"])],
        "Trend": [f for f in feature_names if any(x in f for x in ["ma_slope", "rsi", "macd", "momentum", "adx", "higher", "lower", "above_ma"])],
        "Volume": [f for f in feature_names if any(x in f for x in ["volume", "obv", "taker"])],
        "Time": [f for f in feature_names if any(x in f for x in ["hour", "dow", "session", "weekend"])],
    }
    
    print("\nFeature groups:")
    for group, features in groups.items():
        print(f"  {group}: {len(features)} features")
    
    # Statistics
    print("\n" + "-" * 70)
    print("Feature statistics (sample):")
    print("-" * 70)
    
    sample_features = feature_names[:10]
    stats = df[sample_features].describe().T[["mean", "std", "min", "max"]]
    print(stats.to_string())
    
    print("\n" + "=" * 70)


if __name__ == "__main__":
    import sys
    import glob
    from pathlib import Path
    
    # Find data file
    data_files = glob.glob("dataset/ETHUSDT_1m_*.parquet")
    if not data_files:
        print("ERROR: No data file found. Run: python -m src.downloader")
        sys.exit(1)
    
    data_path = data_files[0]
    output_path = "dataset/ETHUSDT_1m_features.parquet"
    
    # Generate features
    df = create_feature_dataset(data_path, output_path)
    
    # Print summary
    generator = FeatureGenerator()
    df = generator.generate_features(pd.read_parquet(data_path), fit_scaler=True)
    print_feature_summary(df, generator.get_feature_names())
    
    print(f"\nFeature dataset saved to: {output_path}")
