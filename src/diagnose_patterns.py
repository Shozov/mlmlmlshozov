"""
Diagnostic script to check why OB_Range pattern produces 0 signals.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.overbought_features import OverboughtFeatureGenerator


def diagnose_ob_range(df: pd.DataFrame):
    """Diagnose why OB_Range pattern has 0 signals."""
    
    print("\n" + "=" * 60)
    print("DIAGNOSING OB_RANGE PATTERN")
    print("=" * 60)
    
    n = len(df)
    print(f"Total bars: {n:,}")
    
    # Check each condition separately
    print("\n--- Individual Conditions ---")
    
    # Condition 1: RSI > 70
    rsi_ob = (df["rsi_overbought"] == 1).sum()
    print(f"RSI > 70:              {rsi_ob:,} bars ({rsi_ob/n*100:.2f}%)")
    
    # Condition 2: Price in top of range
    price_top = (df["price_top_50"] == 1).sum()
    print(f"Price top 20% of 50:   {price_top:,} bars ({price_top/n*100:.2f}%)")
    
    # Condition 3: Is range (low volatility)
    is_range = (df["is_range"] == 1).sum()
    print(f"Is Range (ATR low):    {is_range:,} bars ({is_range/n*100:.2f}%)")
    
    # Condition 4: Asia session
    is_asia = (df["is_asia"] == 1).sum()
    print(f"Asia session:          {is_asia:,} bars ({is_asia/n*100:.2f}%)")
    
    # Combined conditions step by step
    print("\n--- Combined Conditions (cumulative) ---")
    
    c1 = df["rsi_overbought"] == 1
    print(f"RSI > 70:                          {c1.sum():,}")
    
    c2 = c1 & (df["price_top_50"] == 1)
    print(f"+ Price top 20%:                   {c2.sum():,}")
    
    c3 = c2 & (df["is_range"] == 1)
    print(f"+ Is Range:                        {c3.sum():,}")
    
    c4 = c3 & (df["is_asia"] == 1)
    print(f"+ Asia session:                    {c4.sum():,}")
    
    # The problem
    print("\n--- Analysis ---")
    
    if is_range == 0:
        print("PROBLEM: is_range is always 0!")
        print("\nChecking ATR ratio values:")
        print(f"  atr_ratio mean: {df['atr_ratio'].mean():.4f}")
        print(f"  atr_ratio min:  {df['atr_ratio'].min():.4f}")
        print(f"  atr_ratio max:  {df['atr_ratio'].max():.4f}")
        print(f"  Threshold for range: < 0.5")
        print(f"  Bars with atr_ratio < 0.5: {(df['atr_ratio'] < 0.5).sum():,}")
        print(f"  Bars with atr_ratio < 0.7: {(df['atr_ratio'] < 0.7).sum():,}")
        print(f"  Bars with atr_ratio < 0.9: {(df['atr_ratio'] < 0.9).sum():,}")
    
    # Check alternative: relax conditions
    print("\n--- Testing Relaxed Conditions ---")
    
    # More relaxed: RSI > 65 + Top 30% + ATR ratio < 0.8 + Asia
    relaxed = (
        (df["rsi"] > 65) &
        (df["price_pos_50"] > 0.7) &
        (df["atr_ratio"] < 0.8) &
        (df["is_asia"] == 1)
    )
    print(f"Relaxed OB_Range (RSI>65, top 30%, ATR<0.8): {relaxed.sum():,}")
    
    # Super relaxed: Just RSI > 70 + Asia
    super_relaxed = (
        (df["rsi_overbought"] == 1) &
        (df["is_asia"] == 1)
    )
    print(f"RSI > 70 + Asia only:                        {super_relaxed.sum():,}")
    
    return {
        "rsi_overbought": rsi_ob,
        "price_top": price_top,
        "is_range": is_range,
        "is_asia": is_asia,
        "combined": c4.sum()
    }


def main():
    # Load cached data
    data_dir = Path("dataset")
    
    # Find train data
    train_file = list(data_dir.glob("ETHUSDT_1m_2025-12-01*.parquet"))
    if not train_file:
        print("No train data found!")
        return
    
    print(f"Loading {train_file[0]}...")
    eth_df = pd.read_parquet(train_file[0])
    
    # Load BTC
    btc_file = list(data_dir.glob("BTCUSDT_1m_2025-12-01*.parquet"))
    btc_df = pd.read_parquet(btc_file[0]) if btc_file else None
    
    # Generate features
    print("Generating features...")
    gen = OverboughtFeatureGenerator()
    df = gen.generate(eth_df, btc_df)
    
    # Diagnose
    results = diagnose_ob_range(df)
    
    # Suggest fix
    print("\n" + "=" * 60)
    print("RECOMMENDATION")
    print("=" * 60)
    
    if results["is_range"] == 0:
        print("""
The is_range condition is too strict. ATR ratio rarely drops below 0.5.

Options:
1. Increase ATR threshold from 0.5 to 0.8 or 0.9
2. Use different range detection (Bollinger squeeze, ADX < 25)
3. Remove range condition entirely for first iteration
""")


if __name__ == "__main__":
    main()
