"""
Overbought Features for ETH Asia Session Research.

Features:
1. RSI thresholds (>70, >75)
2. RSI divergence (price HH + RSI LH)
3. MACD divergence (price HH + MACD LH)
4. Price position in range (top 20%)
5. Volume declining
6. Body shrinking / Shadow growing
7. Flat/Range detector
8. BTC context (momentum, ETH/BTC)

All features computed WITHOUT lookahead bias.
"""

import numpy as np
import pandas as pd
from typing import Optional, Tuple, List, Dict
from dataclasses import dataclass, field


@dataclass
class OverboughtConfig:
    """Configuration for overbought features."""
    # RSI thresholds
    rsi_period: int = 14
    rsi_overbought: float = 70.0
    rsi_extreme: float = 75.0
    rsi_oversold: float = 30.0
    
    # Divergence detection
    divergence_lookback: int = 20  # bars to look for divergence
    divergence_min_bars: int = 5   # min bars between pivots
    
    # Range detection
    range_atr_threshold: float = 0.85  # ATR < 85% of avg = range (was 0.5)
    range_lookback: int = 100
    
    # Volume decline
    volume_decline_periods: int = 5
    
    # Body/Shadow patterns
    body_shrink_lookback: int = 10
    shadow_grow_lookback: int = 10
    
    # Price position
    price_position_top_pct: float = 0.8  # top 20% of range
    
    # MACD
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9


class OverboughtFeatureGenerator:
    """
    Generator for overbought-specific features.
    
    Designed for SHORT signals during Asia session.
    """
    
    def __init__(self, config: Optional[OverboughtConfig] = None):
        self.config = config or OverboughtConfig()
        self.feature_names: List[str] = []
    
    def generate(self, df: pd.DataFrame, btc_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Generate all overbought features.
        
        Args:
            df: ETH OHLCV DataFrame
            btc_df: Optional BTC OHLCV DataFrame for context
            
        Returns:
            DataFrame with overbought features added
        """
        df = df.copy()
        
        # Ensure datetime
        if "datetime" not in df.columns:
            df["datetime"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        
        # 1. RSI features
        df = self._add_rsi_features(df)
        
        # 2. Price position in range
        df = self._add_price_position_features(df)
        
        # 3. Divergence features
        df = self._add_divergence_features(df)
        
        # 4. Momentum slowdown features
        df = self._add_momentum_slowdown_features(df)
        
        # 5. Range/Flat detection
        df = self._add_range_features(df)
        
        # 6. Session filter
        df = self._add_session_features(df)
        
        # 7. BTC context (if provided)
        if btc_df is not None:
            df = self._add_btc_context(df, btc_df)
        
        # 8. Composite signals
        df = self._add_composite_signals(df)
        
        # Collect feature names
        self._collect_feature_names(df)
        
        return df
    
    def _add_rsi_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add RSI-based overbought features."""
        # Calculate RSI if not present
        if "rsi" not in df.columns:
            delta = df["close"].diff()
            gain = delta.where(delta > 0, 0)
            loss = (-delta).where(delta < 0, 0)
            
            avg_gain = gain.rolling(window=self.config.rsi_period).mean()
            avg_loss = loss.rolling(window=self.config.rsi_period).mean()
            
            rs = avg_gain / (avg_loss + 1e-10)
            df["rsi"] = 100 - (100 / (1 + rs))
        
        # RSI thresholds
        df["rsi_overbought"] = (df["rsi"] > self.config.rsi_overbought).astype(float)
        df["rsi_extreme"] = (df["rsi"] > self.config.rsi_extreme).astype(float)
        df["rsi_oversold"] = (df["rsi"] < self.config.rsi_oversold).astype(float)
        
        # RSI normalized to [-1, 1]
        df["rsi_normalized"] = (df["rsi"] - 50) / 50
        
        # RSI change (momentum of RSI)
        df["rsi_change"] = df["rsi"].diff(3)
        df["rsi_falling"] = (df["rsi_change"] < -5).astype(float)  # RSI dropping
        
        return df
    
    def _add_price_position_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add price position within range features."""
        for period in [20, 50, 100]:
            rolling_high = df["high"].rolling(period).max()
            rolling_low = df["low"].rolling(period).min()
            range_size = rolling_high - rolling_low + 1e-10
            
            # Position in range [0, 1]
            df[f"price_pos_{period}"] = (df["close"] - rolling_low) / range_size
            
            # Is in top part of range
            df[f"price_top_{period}"] = (
                df[f"price_pos_{period}"] > self.config.price_position_top_pct
            ).astype(float)
            
            # Distance from high (normalized)
            df[f"dist_from_high_{period}"] = (rolling_high - df["close"]) / range_size
        
        return df
    
    def _add_divergence_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add divergence detection features.
        
        Bearish divergence: Price makes higher high, RSI/MACD makes lower high
        """
        lookback = self.config.divergence_lookback
        min_bars = self.config.divergence_min_bars
        
        # MACD if not present
        if "macd" not in df.columns:
            ema_fast = df["close"].ewm(span=self.config.macd_fast, adjust=False).mean()
            ema_slow = df["close"].ewm(span=self.config.macd_slow, adjust=False).mean()
            df["macd"] = ema_fast - ema_slow
            df["macd_signal"] = df["macd"].ewm(span=self.config.macd_signal, adjust=False).mean()
            df["macd_hist"] = df["macd"] - df["macd_signal"]
        
        # Initialize divergence columns
        df["rsi_bearish_div"] = 0.0
        df["macd_bearish_div"] = 0.0
        df["rsi_bullish_div"] = 0.0
        df["macd_bullish_div"] = 0.0
        
        # Find local highs and lows for divergence detection
        # Using simple rolling max/min comparison
        
        # Price higher high
        df["price_hh"] = (
            (df["high"] == df["high"].rolling(lookback, center=False).max()) &
            (df["high"] > df["high"].shift(min_bars))
        ).astype(float)
        
        # Price lower low
        df["price_ll"] = (
            (df["low"] == df["low"].rolling(lookback, center=False).min()) &
            (df["low"] < df["low"].shift(min_bars))
        ).astype(float)
        
        # RSI lower high when price makes higher high (bearish divergence)
        rsi_prev_high = df["rsi"].rolling(lookback).max().shift(min_bars)
        df["rsi_bearish_div"] = (
            (df["price_hh"] == 1) &
            (df["rsi"] < rsi_prev_high) &
            (df["rsi"] > 50)  # RSI still elevated
        ).astype(float)
        
        # RSI higher low when price makes lower low (bullish divergence)
        rsi_prev_low = df["rsi"].rolling(lookback).min().shift(min_bars)
        df["rsi_bullish_div"] = (
            (df["price_ll"] == 1) &
            (df["rsi"] > rsi_prev_low) &
            (df["rsi"] < 50)  # RSI still depressed
        ).astype(float)
        
        # MACD divergences (same logic)
        macd_prev_high = df["macd_hist"].rolling(lookback).max().shift(min_bars)
        df["macd_bearish_div"] = (
            (df["price_hh"] == 1) &
            (df["macd_hist"] < macd_prev_high) &
            (df["macd_hist"] > 0)
        ).astype(float)
        
        macd_prev_low = df["macd_hist"].rolling(lookback).min().shift(min_bars)
        df["macd_bullish_div"] = (
            (df["price_ll"] == 1) &
            (df["macd_hist"] > macd_prev_low) &
            (df["macd_hist"] < 0)
        ).astype(float)
        
        # Combined divergence score
        df["bearish_divergence"] = df["rsi_bearish_div"] + df["macd_bearish_div"]
        df["bullish_divergence"] = df["rsi_bullish_div"] + df["macd_bullish_div"]
        
        # Clean up temp columns
        df = df.drop(columns=["price_hh", "price_ll"], errors="ignore")
        
        return df
    
    def _add_momentum_slowdown_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add momentum slowdown features.
        
        Indicators of exhaustion:
        - Volume declining
        - Body size shrinking
        - Shadows growing
        """
        # Body size
        df["body_size"] = (df["close"] - df["open"]).abs()
        df["body_size_pct"] = df["body_size"] / df["close"]
        
        # Body shrinking (current vs average)
        body_avg = df["body_size"].rolling(self.config.body_shrink_lookback).mean()
        df["body_shrinking"] = (df["body_size"] < body_avg * 0.7).astype(float)
        df["body_ratio"] = df["body_size"] / (body_avg + 1e-10)
        
        # Shadow sizes
        df["upper_shadow"] = df["high"] - df[["open", "close"]].max(axis=1)
        df["lower_shadow"] = df[["open", "close"]].min(axis=1) - df["low"]
        df["total_shadow"] = df["upper_shadow"] + df["lower_shadow"]
        
        # Shadows growing
        shadow_avg = df["total_shadow"].rolling(self.config.shadow_grow_lookback).mean()
        df["shadows_growing"] = (df["total_shadow"] > shadow_avg * 1.3).astype(float)
        df["shadow_ratio"] = df["total_shadow"] / (shadow_avg + 1e-10)
        
        # Volume declining
        vol_ma = df["volume"].rolling(self.config.volume_decline_periods).mean()
        vol_ma_prev = vol_ma.shift(self.config.volume_decline_periods)
        df["volume_declining"] = (vol_ma < vol_ma_prev * 0.8).astype(float)
        df["volume_ratio"] = vol_ma / (vol_ma_prev + 1e-10)
        
        # Relative volume (vs 50-bar average)
        vol_ma_50 = df["volume"].rolling(50).mean()
        df["rel_volume"] = df["volume"] / (vol_ma_50 + 1e-10)
        df["low_volume"] = (df["rel_volume"] < 0.7).astype(float)
        
        # Momentum slowdown composite
        df["momentum_slowdown"] = (
            df["body_shrinking"] + 
            df["shadows_growing"] + 
            df["volume_declining"]
        ) / 3
        
        return df
    
    def _add_range_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add range/flat market detection."""
        # ATR
        high_low = df["high"] - df["low"]
        high_close = (df["high"] - df["close"].shift(1)).abs()
        low_close = (df["low"] - df["close"].shift(1)).abs()
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        
        df["atr_14"] = true_range.rolling(14).mean()
        df["atr_50"] = true_range.rolling(50).mean()
        
        # ATR ratio (current vs long-term)
        df["atr_ratio"] = df["atr_14"] / (df["atr_50"] + 1e-10)
        
        # Is in range/flat market
        df["is_range"] = (df["atr_ratio"] < self.config.range_atr_threshold).astype(float)
        
        # Price volatility (std of returns)
        returns = df["close"].pct_change()
        df["volatility_20"] = returns.rolling(20).std()
        df["volatility_100"] = returns.rolling(100).std()
        df["low_volatility"] = (
            df["volatility_20"] < df["volatility_100"] * 0.7
        ).astype(float)
        
        # Bollinger Band width
        ma_20 = df["close"].rolling(20).mean()
        std_20 = df["close"].rolling(20).std()
        df["bb_width"] = (2 * std_20) / (ma_20 + 1e-10)
        df["bb_width_avg"] = df["bb_width"].rolling(50).mean()
        df["bb_squeeze"] = (df["bb_width"] < df["bb_width_avg"] * 0.8).astype(float)
        
        return df
    
    def _add_session_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add trading session features."""
        df["hour"] = df["datetime"].dt.hour
        
        # Asia session: UTC 00:00–08:00
        df["is_asia"] = ((df["hour"] >= 0) & (df["hour"] < 8)).astype(float)
        
        # Europe session: UTC 07:00–16:00
        df["is_europe"] = ((df["hour"] >= 7) & (df["hour"] < 16)).astype(float)
        
        # US session: UTC 13:00–22:00
        df["is_us"] = ((df["hour"] >= 13) & (df["hour"] < 22)).astype(float)
        
        # Overlap periods
        df["asia_europe_overlap"] = ((df["hour"] >= 7) & (df["hour"] < 8)).astype(float)
        
        return df
    
    def _add_btc_context(self, df: pd.DataFrame, btc_df: pd.DataFrame) -> pd.DataFrame:
        """
        Add BTC context features.
        
        Args:
            df: ETH DataFrame
            btc_df: BTC DataFrame (must have open_time aligned)
        """
        btc_df = btc_df.copy()
        
        # Ensure open_time column exists
        if "datetime" not in btc_df.columns:
            btc_df["datetime"] = pd.to_datetime(btc_df["open_time"], unit="ms", utc=True)
        
        # BTC momentum
        btc_df["btc_return_5"] = btc_df["close"].pct_change(5)
        btc_df["btc_return_20"] = btc_df["close"].pct_change(20)
        btc_df["btc_momentum"] = btc_df["btc_return_5"]
        
        # BTC RSI
        delta = btc_df["close"].diff()
        gain = delta.where(delta > 0, 0)
        loss = (-delta).where(delta < 0, 0)
        avg_gain = gain.rolling(14).mean()
        avg_loss = loss.rolling(14).mean()
        rs = avg_gain / (avg_loss + 1e-10)
        btc_df["btc_rsi"] = 100 - (100 / (1 + rs))
        
        # BTC trend
        btc_ma_50 = btc_df["close"].rolling(50).mean()
        btc_ma_200 = btc_df["close"].rolling(200).mean()
        btc_df["btc_above_ma50"] = (btc_df["close"] > btc_ma_50).astype(float)
        btc_df["btc_trend"] = (btc_ma_50 > btc_ma_200).astype(float)
        
        # BTC weakening
        btc_df["btc_weakening"] = (
            (btc_df["btc_return_5"] < 0) | 
            (btc_df["btc_rsi"].diff(5) < -5)
        ).astype(float)
        
        # Merge with ETH data
        btc_features = btc_df[["open_time", "btc_return_5", "btc_return_20", 
                               "btc_momentum", "btc_rsi", "btc_above_ma50",
                               "btc_trend", "btc_weakening"]].copy()
        
        df = df.merge(btc_features, on="open_time", how="left")
        
        # ETH/BTC relative strength
        # Calculate ETH return and compare with BTC
        df["eth_return_5"] = df["close"].pct_change(5)
        df["eth_return_20"] = df["close"].pct_change(20)
        
        df["eth_vs_btc_5"] = df["eth_return_5"] - df["btc_return_5"]
        df["eth_vs_btc_20"] = df["eth_return_20"] - df["btc_return_20"]
        
        # ETH outperforming BTC (potential reversal signal for short)
        df["eth_outperforming"] = (df["eth_vs_btc_5"] > 0.005).astype(float)
        
        # ETH overbought + BTC weak = short opportunity
        df["eth_ob_btc_weak"] = (
            (df["rsi_overbought"] == 1) & 
            (df["btc_weakening"] == 1)
        ).astype(float)
        
        return df
    
    def _add_composite_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add composite overbought signals."""
        
        # Pattern 1: Overbought in range
        # RSI > 70 + price in top of range + low volatility
        df["pattern_ob_range"] = (
            (df["rsi_overbought"] == 1) &
            (df["price_top_50"] == 1) &
            (df["is_range"] == 1)
        ).astype(float)
        
        # Pattern 2: Divergence
        # Price HH + RSI/MACD LH
        df["pattern_divergence"] = (
            df["bearish_divergence"] >= 1
        ).astype(float)
        
        # Pattern 3: Momentum exhaustion
        # RSI > 75 + volume declining + body shrinking
        df["pattern_exhaustion"] = (
            (df["rsi_extreme"] == 1) &
            (df["momentum_slowdown"] >= 0.5)
        ).astype(float)
        
        # Pattern 4: BTC context (if available)
        if "btc_weakening" in df.columns:
            df["pattern_btc_context"] = (
                (df["rsi_overbought"] == 1) &
                (df["btc_weakening"] == 1)
            ).astype(float)
        else:
            df["pattern_btc_context"] = 0.0
        
        # Combined overbought score (0-4)
        df["overbought_score"] = (
            df["pattern_ob_range"] +
            df["pattern_divergence"] +
            df["pattern_exhaustion"] +
            df["pattern_btc_context"]
        )
        
        # Asia-specific signals
        df["asia_ob_signal"] = (
            (df["is_asia"] == 1) &
            (df["overbought_score"] >= 2)
        ).astype(float)
        
        return df
    
    def _collect_feature_names(self, df: pd.DataFrame) -> None:
        """Collect feature names for reference."""
        exclude_cols = [
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades_count",
            "taker_buy_base_volume", "taker_buy_quote_volume",
            "symbol", "datetime", "hour"
        ]
        self.feature_names = [c for c in df.columns if c not in exclude_cols]
    
    def get_feature_names(self) -> List[str]:
        """Get list of feature names."""
        return self.feature_names.copy()
    
    def get_overbought_features(self) -> List[str]:
        """Get list of overbought-specific features."""
        return [
            "rsi_overbought", "rsi_extreme", "rsi_falling",
            "price_top_20", "price_top_50", "price_top_100",
            "rsi_bearish_div", "macd_bearish_div", "bearish_divergence",
            "body_shrinking", "shadows_growing", "volume_declining",
            "momentum_slowdown", "is_range", "low_volatility", "bb_squeeze",
            "pattern_ob_range", "pattern_divergence", "pattern_exhaustion",
            "pattern_btc_context", "overbought_score", "asia_ob_signal"
        ]


def print_feature_stats(df: pd.DataFrame, features: List[str]) -> None:
    """Print statistics for overbought features."""
    print("\n" + "=" * 60)
    print("OVERBOUGHT FEATURES STATISTICS")
    print("=" * 60)
    
    for f in features:
        if f in df.columns:
            if df[f].dtype in ['float64', 'int64']:
                mean_val = df[f].mean()
                sum_val = df[f].sum()
                pct = mean_val * 100 if mean_val <= 1 else mean_val
                print(f"{f:30s}: mean={mean_val:.4f}, count={int(sum_val):,}, {pct:.2f}%")
            else:
                print(f"{f:30s}: non-numeric")
    
    print("=" * 60)


if __name__ == "__main__":
    # Test with sample data
    import sys
    import glob
    
    data_files = glob.glob("dataset/ETHUSDT_1m_*.parquet")
    if not data_files:
        print("No data file found. Run: python -m src.downloader")
        sys.exit(1)
    
    print(f"Loading data from {data_files[0]}...")
    df = pd.read_parquet(data_files[0])
    print(f"Loaded {len(df):,} bars")
    
    # Generate overbought features
    gen = OverboughtFeatureGenerator()
    df = gen.generate(df)
    
    # Print stats
    print_feature_stats(df, gen.get_overbought_features())
    
    # Filter for Asia session
    asia_df = df[df["is_asia"] == 1]
    print(f"\nAsia session bars: {len(asia_df):,} ({len(asia_df)/len(df)*100:.1f}%)")
    
    # Overbought signals in Asia
    asia_ob = asia_df[asia_df["overbought_score"] >= 2]
    print(f"Overbought signals (score >= 2): {len(asia_ob):,}")
