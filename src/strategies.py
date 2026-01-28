"""
Baseline Trading Strategies for Crypto ML Futures Bot.

Strategies:
1. Breakout - trade breakouts of recent high/low
2. Mean Reversion - trade returns to moving average
3. Random - random entries for baseline comparison

All strategies output signals compatible with BacktestEngine.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Dict, Any, List
import random

import pandas as pd
import numpy as np

from src.backtest import Signal, Direction


@dataclass
class StrategyConfig:
    """Base configuration for strategies."""
    sl_distance_pct: float = 0.5  # SL distance in % (TP = 3x = 1.5%)
    min_bars_warmup: int = 100    # Minimum bars before trading


@dataclass
class BreakoutConfig(StrategyConfig):
    """Breakout strategy configuration."""
    lookback_period: int = 20     # Bars to look back for high/low
    breakout_threshold: float = 0.0  # Additional % above/below level to confirm
    volume_filter: bool = True    # Require above-average volume
    volume_ma_period: int = 20    # Period for volume MA


@dataclass
class MeanReversionConfig(StrategyConfig):
    """Mean reversion strategy configuration."""
    ma_period: int = 20           # Moving average period
    std_period: int = 20          # Std deviation period
    entry_std_mult: float = 2.0   # Entry at MA ± N*std
    use_bollinger: bool = True    # Use Bollinger Bands style


@dataclass
class RandomConfig(StrategyConfig):
    """Random strategy configuration."""
    trade_probability: float = 0.005  # Probability of trade per bar
    seed: int = 42


class BaseStrategy(ABC):
    """Abstract base class for trading strategies."""
    
    def __init__(self, config: StrategyConfig):
        self.config = config
        self.name = self.__class__.__name__
    
    @abstractmethod
    def generate_signal(
        self,
        data: pd.DataFrame,
        bar_idx: int
    ) -> Optional[Signal]:
        """
        Generate trading signal for given bar.
        
        Args:
            data: Full OHLCV DataFrame
            bar_idx: Current bar index
            
        Returns:
            Signal or None
        """
        pass
    
    def get_signal_generator(self):
        """Return a callable signal generator for BacktestEngine."""
        def generator(data: pd.DataFrame, bar_idx: int) -> Optional[Signal]:
            return self.generate_signal(data, bar_idx)
        return generator
    
    def precompute_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Precompute indicators for the entire dataset.
        Override in subclasses for efficiency.
        """
        return data


class BreakoutStrategy(BaseStrategy):
    """
    Breakout Strategy.
    
    LONG: Price breaks above recent N-bar high
    SHORT: Price breaks below recent N-bar low
    
    Optional volume filter: only trade if volume > average.
    """
    
    def __init__(self, config: Optional[BreakoutConfig] = None):
        super().__init__(config or BreakoutConfig())
        self.config: BreakoutConfig = self.config
        self._indicators_computed = False
        self._data_id = None
    
    def precompute_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Precompute rolling high/low and volume MA."""
        df = data.copy()
        
        period = self.config.lookback_period
        
        # Rolling high/low (excluding current bar)
        df["rolling_high"] = df["high"].shift(1).rolling(window=period).max()
        df["rolling_low"] = df["low"].shift(1).rolling(window=period).min()
        
        # Volume MA for filter
        if self.config.volume_filter:
            df["volume_ma"] = df["volume"].rolling(window=self.config.volume_ma_period).mean()
        
        return df
    
    def generate_signal(
        self,
        data: pd.DataFrame,
        bar_idx: int
    ) -> Optional[Signal]:
        """Generate breakout signal."""
        # Warmup period
        if bar_idx < self.config.min_bars_warmup:
            return None
        
        # Check if indicators are precomputed
        if "rolling_high" not in data.columns:
            # Compute on-the-fly (less efficient)
            period = self.config.lookback_period
            if bar_idx < period + 1:
                return None
            
            window = data.iloc[bar_idx - period:bar_idx]
            rolling_high = window["high"].max()
            rolling_low = window["low"].min()
            
            if self.config.volume_filter:
                vol_window = data.iloc[max(0, bar_idx - self.config.volume_ma_period):bar_idx]
                volume_ma = vol_window["volume"].mean()
            else:
                volume_ma = 0
        else:
            rolling_high = data.iloc[bar_idx]["rolling_high"]
            rolling_low = data.iloc[bar_idx]["rolling_low"]
            volume_ma = data.iloc[bar_idx].get("volume_ma", 0)
        
        if pd.isna(rolling_high) or pd.isna(rolling_low):
            return None
        
        bar = data.iloc[bar_idx]
        close = bar["close"]
        volume = bar["volume"]
        timestamp = int(bar["open_time"])
        
        # Volume filter
        if self.config.volume_filter and volume_ma > 0:
            if volume < volume_ma:
                return None
        
        # Breakout threshold
        threshold_pct = self.config.breakout_threshold / 100
        
        # Check for breakout
        high_level = rolling_high * (1 + threshold_pct)
        low_level = rolling_low * (1 - threshold_pct)
        
        if close > high_level:
            # Bullish breakout -> LONG
            return Signal(
                timestamp=timestamp,
                direction=Direction.LONG,
                sl_distance_pct=self.config.sl_distance_pct
            )
        elif close < low_level:
            # Bearish breakout -> SHORT
            return Signal(
                timestamp=timestamp,
                direction=Direction.SHORT,
                sl_distance_pct=self.config.sl_distance_pct
            )
        
        return None


class MeanReversionStrategy(BaseStrategy):
    """
    Mean Reversion Strategy.
    
    Uses Bollinger Bands or simple MA deviation.
    
    LONG: Price touches/crosses below lower band (oversold)
    SHORT: Price touches/crosses above upper band (overbought)
    """
    
    def __init__(self, config: Optional[MeanReversionConfig] = None):
        super().__init__(config or MeanReversionConfig())
        self.config: MeanReversionConfig = self.config
    
    def precompute_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Precompute MA and bands."""
        df = data.copy()
        
        # Moving average
        df["ma"] = df["close"].rolling(window=self.config.ma_period).mean()
        
        # Standard deviation
        df["std"] = df["close"].rolling(window=self.config.std_period).std()
        
        # Bollinger Bands
        mult = self.config.entry_std_mult
        df["upper_band"] = df["ma"] + mult * df["std"]
        df["lower_band"] = df["ma"] - mult * df["std"]
        
        return df
    
    def generate_signal(
        self,
        data: pd.DataFrame,
        bar_idx: int
    ) -> Optional[Signal]:
        """Generate mean reversion signal."""
        # Warmup period
        if bar_idx < self.config.min_bars_warmup:
            return None
        
        # Check if indicators are precomputed
        if "ma" not in data.columns:
            # Compute on-the-fly
            period = max(self.config.ma_period, self.config.std_period)
            if bar_idx < period:
                return None
            
            window = data.iloc[bar_idx - period:bar_idx + 1]
            ma = window["close"].iloc[:-1].tail(self.config.ma_period).mean()
            std = window["close"].iloc[:-1].tail(self.config.std_period).std()
            
            mult = self.config.entry_std_mult
            upper_band = ma + mult * std
            lower_band = ma - mult * std
        else:
            ma = data.iloc[bar_idx]["ma"]
            upper_band = data.iloc[bar_idx]["upper_band"]
            lower_band = data.iloc[bar_idx]["lower_band"]
        
        if pd.isna(ma) or pd.isna(upper_band) or pd.isna(lower_band):
            return None
        
        bar = data.iloc[bar_idx]
        close = bar["close"]
        low = bar["low"]
        high = bar["high"]
        timestamp = int(bar["open_time"])
        
        # Check for mean reversion signals
        if low <= lower_band:
            # Price touched lower band -> expect reversion up -> LONG
            return Signal(
                timestamp=timestamp,
                direction=Direction.LONG,
                sl_distance_pct=self.config.sl_distance_pct
            )
        elif high >= upper_band:
            # Price touched upper band -> expect reversion down -> SHORT
            return Signal(
                timestamp=timestamp,
                direction=Direction.SHORT,
                sl_distance_pct=self.config.sl_distance_pct
            )
        
        return None


class RandomStrategy(BaseStrategy):
    """
    Random Strategy for baseline comparison.
    
    Randomly generates LONG/SHORT signals with configurable probability.
    """
    
    def __init__(self, config: Optional[RandomConfig] = None):
        super().__init__(config or RandomConfig())
        self.config: RandomConfig = self.config
        self.rng = random.Random(self.config.seed)
    
    def generate_signal(
        self,
        data: pd.DataFrame,
        bar_idx: int
    ) -> Optional[Signal]:
        """Generate random signal."""
        # Warmup period
        if bar_idx < self.config.min_bars_warmup:
            return None
        
        # Reset RNG for reproducibility based on bar index
        self.rng.seed(self.config.seed + bar_idx)
        
        r = self.rng.random()
        prob = self.config.trade_probability
        
        bar = data.iloc[bar_idx]
        timestamp = int(bar["open_time"])
        
        if r < prob / 2:
            return Signal(
                timestamp=timestamp,
                direction=Direction.LONG,
                sl_distance_pct=self.config.sl_distance_pct
            )
        elif r < prob:
            return Signal(
                timestamp=timestamp,
                direction=Direction.SHORT,
                sl_distance_pct=self.config.sl_distance_pct
            )
        
        return None


class TrendFollowingStrategy(BaseStrategy):
    """
    Simple Trend Following Strategy.
    
    Uses two MAs (fast and slow) for trend detection.
    
    LONG: Fast MA crosses above Slow MA
    SHORT: Fast MA crosses below Slow MA
    """
    
    @dataclass
    class Config(StrategyConfig):
        fast_ma_period: int = 10
        slow_ma_period: int = 30
        require_trend_strength: bool = True
        min_trend_strength_pct: float = 0.1  # Min % difference between MAs
    
    def __init__(self, config: Optional['TrendFollowingStrategy.Config'] = None):
        super().__init__(config or self.Config())
        self.config: TrendFollowingStrategy.Config = self.config
    
    def precompute_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Precompute MAs."""
        df = data.copy()
        
        df["fast_ma"] = df["close"].rolling(window=self.config.fast_ma_period).mean()
        df["slow_ma"] = df["close"].rolling(window=self.config.slow_ma_period).mean()
        
        # Previous values for crossover detection
        df["fast_ma_prev"] = df["fast_ma"].shift(1)
        df["slow_ma_prev"] = df["slow_ma"].shift(1)
        
        return df
    
    def generate_signal(
        self,
        data: pd.DataFrame,
        bar_idx: int
    ) -> Optional[Signal]:
        """Generate trend following signal."""
        if bar_idx < self.config.min_bars_warmup:
            return None
        
        # Check if indicators are precomputed
        if "fast_ma" not in data.columns:
            if bar_idx < self.config.slow_ma_period + 1:
                return None
            
            fast_ma = data["close"].iloc[bar_idx - self.config.fast_ma_period:bar_idx].mean()
            slow_ma = data["close"].iloc[bar_idx - self.config.slow_ma_period:bar_idx].mean()
            fast_ma_prev = data["close"].iloc[bar_idx - self.config.fast_ma_period - 1:bar_idx - 1].mean()
            slow_ma_prev = data["close"].iloc[bar_idx - self.config.slow_ma_period - 1:bar_idx - 1].mean()
        else:
            bar = data.iloc[bar_idx]
            fast_ma = bar["fast_ma"]
            slow_ma = bar["slow_ma"]
            fast_ma_prev = bar["fast_ma_prev"]
            slow_ma_prev = bar["slow_ma_prev"]
        
        if pd.isna(fast_ma) or pd.isna(slow_ma) or pd.isna(fast_ma_prev) or pd.isna(slow_ma_prev):
            return None
        
        bar = data.iloc[bar_idx]
        timestamp = int(bar["open_time"])
        
        # Check for crossover
        bullish_cross = fast_ma_prev <= slow_ma_prev and fast_ma > slow_ma
        bearish_cross = fast_ma_prev >= slow_ma_prev and fast_ma < slow_ma
        
        # Trend strength filter
        if self.config.require_trend_strength:
            strength = abs(fast_ma - slow_ma) / slow_ma * 100
            if strength < self.config.min_trend_strength_pct:
                return None
        
        if bullish_cross:
            return Signal(
                timestamp=timestamp,
                direction=Direction.LONG,
                sl_distance_pct=self.config.sl_distance_pct
            )
        elif bearish_cross:
            return Signal(
                timestamp=timestamp,
                direction=Direction.SHORT,
                sl_distance_pct=self.config.sl_distance_pct
            )
        
        return None


# Strategy registry
STRATEGIES = {
    "breakout": BreakoutStrategy,
    "mean_reversion": MeanReversionStrategy,
    "trend_following": TrendFollowingStrategy,
    "random": RandomStrategy,
}


def get_strategy(name: str, **config_kwargs) -> BaseStrategy:
    """
    Get strategy by name.
    
    Args:
        name: Strategy name (breakout, mean_reversion, trend_following, random)
        **config_kwargs: Configuration parameters
        
    Returns:
        Strategy instance
    """
    if name not in STRATEGIES:
        raise ValueError(f"Unknown strategy: {name}. Available: {list(STRATEGIES.keys())}")
    
    strategy_class = STRATEGIES[name]
    
    # Create config based on strategy type
    if name == "breakout":
        config = BreakoutConfig(**config_kwargs) if config_kwargs else None
    elif name == "mean_reversion":
        config = MeanReversionConfig(**config_kwargs) if config_kwargs else None
    elif name == "random":
        config = RandomConfig(**config_kwargs) if config_kwargs else None
    elif name == "trend_following":
        config = TrendFollowingStrategy.Config(**config_kwargs) if config_kwargs else None
    else:
        config = None
    
    return strategy_class(config)


if __name__ == "__main__":
    # Quick test of strategies
    import glob
    
    # Load sample data
    data_files = glob.glob("dataset/ETHUSDT_1m_*.parquet")
    if not data_files:
        print("No data file found. Run: python -m src.downloader")
        exit(1)
    
    df = pd.read_parquet(data_files[0])
    df = df.head(10000)  # Quick test
    
    print(f"Testing strategies on {len(df)} bars\n")
    
    strategies = [
        ("breakout", BreakoutStrategy()),
        ("mean_reversion", MeanReversionStrategy()),
        ("trend_following", TrendFollowingStrategy()),
        ("random", RandomStrategy(RandomConfig(trade_probability=0.01))),
    ]
    
    for name, strategy in strategies:
        # Precompute indicators
        df_with_indicators = strategy.precompute_indicators(df)
        
        # Count signals
        long_count = 0
        short_count = 0
        
        for i in range(len(df_with_indicators)):
            signal = strategy.generate_signal(df_with_indicators, i)
            if signal:
                if signal.direction == Direction.LONG:
                    long_count += 1
                elif signal.direction == Direction.SHORT:
                    short_count += 1
        
        total = long_count + short_count
        print(f"{name:20s}: {total:4d} signals (LONG: {long_count}, SHORT: {short_count})")
