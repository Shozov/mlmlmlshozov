"""
Final Strategy Test: SHORT ETH + LONG BTC
==========================================
Combined strategy validated on new period: Nov-Dec 2022

Strategy:
- SHORT ETH: RSI > 75, momentum slowdown, price < SMA50
- LONG BTC: RSI < 25, momentum slowdown, price > SMA50
"""

import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import time
import requests
from typing import List, Optional
from dataclasses import dataclass
from enum import Enum
import json


class Direction(Enum):
    LONG = "LONG"
    SHORT = "SHORT"


@dataclass
class TradeConfig:
    margin: float = 10.0
    leverage: int = 50
    notional: float = 500.0
    sl_pct: float = 1.0
    tp_pct: float = 3.0
    taker_fee: float = 0.0004
    slippage_bps: float = 5
    
    @property
    def total_fee_pct(self) -> float:
        return (self.taker_fee * 2 + self.slippage_bps / 10000) * 100


@dataclass
class Trade:
    symbol: str
    direction: str
    entry_time: str
    entry_price: float
    exit_time: str
    exit_price: float
    pnl_usd: float
    exit_reason: str
    rsi: float


class DataLoader:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def load(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        cache_file = self.data_dir / f"{symbol}_1m_{start}_{end}.parquet"
        
        if cache_file.exists():
            print(f"  [cache] {symbol}")
            df = pd.read_parquet(cache_file)
            if 'timestamp' not in df.columns and isinstance(df.index, pd.DatetimeIndex):
                df = df.reset_index()
                df.rename(columns={'index': 'timestamp'}, inplace=True)
            if 'open_time' not in df.columns and 'timestamp' in df.columns:
                df['open_time'] = (df['timestamp'].astype('int64') // 10**6)
            return df
        
        print(f"  [download] {symbol}...", end=" ", flush=True)
        df = self._download(symbol, pd.Timestamp(start), pd.Timestamp(end))
        if len(df) > 0:
            df.to_parquet(cache_file)
            print(f"{len(df)} bars")
        return df
    
    def _download(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        all_data = []
        current = start
        
        while current < end:
            url = "https://fapi.binance.com/fapi/v1/klines"
            params = {
                "symbol": symbol, "interval": "1m",
                "startTime": int(current.timestamp() * 1000),
                "endTime": int(end.timestamp() * 1000),
                "limit": 1000
            }
            try:
                response = requests.get(url, params=params, timeout=30)
                data = response.json()
                if not data:
                    break
                all_data.extend(data)
                current = pd.Timestamp(data[-1][0], unit='ms') + pd.Timedelta(minutes=1)
                time.sleep(0.05)
            except:
                break
        
        if not all_data:
            return pd.DataFrame()
        
        df = pd.DataFrame(all_data, columns=[
            'timestamp', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_volume', 'trades', 'taker_buy_base',
            'taker_buy_quote', 'ignore'
        ])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df['open_time'] = (df['timestamp'].astype('int64') // 10**6)
        for col in ['open', 'high', 'low', 'close', 'volume']:
            df[col] = df[col].astype(float)
        return df[['timestamp', 'open_time', 'open', 'high', 'low', 'close', 'volume']]


class FeatureGenerator:
    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        if 'timestamp' in df.columns:
            df['datetime'] = pd.to_datetime(df['timestamp'], utc=True)
        else:
            df['datetime'] = pd.to_datetime(df['open_time'], unit='ms', utc=True)
        
        df['hour'] = df['datetime'].dt.hour
        df['date'] = df['datetime'].dt.date.astype(str)
        
        # Session filter (skip USA: 16-24 UTC)
        df['valid_session'] = df['hour'].apply(lambda h: 0 <= h < 16)
        
        # RSI
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # SMA50
        df['sma50'] = df['close'].rolling(50).mean()
        
        # Momentum score
        df['body'] = (df['close'] - df['open']).abs()
        df['shadow'] = (df['high'] - df['low']) - df['body']
        df['body_ma'] = df['body'].rolling(20).mean()
        df['shadow_ma'] = df['shadow'].rolling(20).mean()
        df['volume_ma'] = df['volume'].rolling(20).mean()
        
        df['momentum_score'] = (
            (df['body'] < df['body_ma'] * 0.7).astype(float) * 0.4 +
            (df['shadow'] > df['shadow_ma'] * 1.3).astype(float) * 0.3 +
            (df['volume'] < df['volume_ma'] * 0.8).astype(float) * 0.3
        )
        
        return df


class CombinedStrategy:
    """SHORT ETH + LONG BTC combined strategy"""
    
    def __init__(self, config: TradeConfig):
        self.config = config
    
    def run(self, eth_df: pd.DataFrame, btc_df: pd.DataFrame) -> List[Trade]:
        """Run both strategies independently"""
        trades = []
        
        # SHORT ETH
        eth_trades = self._run_single(
            eth_df, "ETHUSDT", Direction.SHORT,
            signal_condition=lambda r: (
                r['rsi'] > 75 and 
                r['momentum_score'] >= 0.5 and 
                r['close'] < r['sma50'] and 
                r['valid_session']
            )
        )
        trades.extend(eth_trades)
        
        # LONG BTC  
        btc_trades = self._run_single(
            btc_df, "BTCUSDT", Direction.LONG,
            signal_condition=lambda r: (
                r['rsi'] < 25 and 
                r['momentum_score'] >= 0.5 and 
                r['close'] > r['sma50'] and 
                r['valid_session']
            )
        )
        trades.extend(btc_trades)
        
        return trades
    
    def _run_single(self, df: pd.DataFrame, symbol: str, direction: Direction,
                    signal_condition) -> List[Trade]:
        trades = []
        in_position = False
        entry_price = 0
        entry_time = ""
        entry_rsi = 0
        
        for i in range(len(df) - 1):
            row = df.iloc[i]
            next_row = df.iloc[i + 1]
            
            # Check exit
            if in_position:
                if direction == Direction.SHORT:
                    sl_price = entry_price * (1 + self.config.sl_pct / 100)
                    tp_price = entry_price * (1 - self.config.tp_pct / 100)
                    
                    if next_row['high'] >= sl_price:
                        pnl = -self.config.sl_pct - self.config.total_fee_pct
                        trades.append(Trade(symbol, direction.value, entry_time, entry_price,
                                          str(next_row['datetime'])[:19], sl_price,
                                          pnl / 100 * self.config.notional, "SL", entry_rsi))
                        in_position = False
                    elif next_row['low'] <= tp_price:
                        pnl = self.config.tp_pct - self.config.total_fee_pct
                        trades.append(Trade(symbol, direction.value, entry_time, entry_price,
                                          str(next_row['datetime'])[:19], tp_price,
                                          pnl / 100 * self.config.notional, "TP", entry_rsi))
                        in_position = False
                else:  # LONG
                    sl_price = entry_price * (1 - self.config.sl_pct / 100)
                    tp_price = entry_price * (1 + self.config.tp_pct / 100)
                    
                    if next_row['low'] <= sl_price:
                        pnl = -self.config.sl_pct - self.config.total_fee_pct
                        trades.append(Trade(symbol, direction.value, entry_time, entry_price,
                                          str(next_row['datetime'])[:19], sl_price,
                                          pnl / 100 * self.config.notional, "SL", entry_rsi))
                        in_position = False
                    elif next_row['high'] >= tp_price:
                        pnl = self.config.tp_pct - self.config.total_fee_pct
                        trades.append(Trade(symbol, direction.value, entry_time, entry_price,
                                          str(next_row['datetime'])[:19], tp_price,
                                          pnl / 100 * self.config.notional, "TP", entry_rsi))
                        in_position = False
            
            # Check entry
            if not in_position:
                try:
                    if signal_condition(row):
                        entry_price = next_row['open']
                        entry_time = str(next_row['datetime'])[:19]
                        entry_rsi = row['rsi']
                        in_position = True
                except:
                    pass
        
        return trades


def main():
    print("=" * 70)
    print("FINAL STRATEGY VALIDATION TEST")
    print("SHORT ETH + LONG BTC | Nov-Dec 2022")
    print("=" * 70)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    config = TradeConfig()
    data_dir = Path("c:/crypto_ml_cursor_pack/dataset")
    loader = DataLoader(data_dir)
    feature_gen = FeatureGenerator()
    strategy = CombinedStrategy(config)
    
    periods = [
        ("2022-11", "2022-11-01", "2022-11-30"),
        ("2022-12", "2022-12-01", "2022-12-31"),
    ]
    
    all_trades = []
    results_by_month = []
    
    print("\n" + "=" * 70)
    print("Loading Data & Running Strategy")
    print("=" * 70)
    
    for period_id, start, end in periods:
        print(f"\n[{period_id}]")
        
        # Load data
        eth_df = loader.load("ETHUSDT", start, end)
        btc_df = loader.load("BTCUSDT", start, end)
        
        if len(eth_df) == 0 or len(btc_df) == 0:
            print("  ERROR: No data")
            continue
        
        # Generate features
        eth_df = feature_gen.generate(eth_df)
        btc_df = feature_gen.generate(btc_df)
        
        # Remove duplicates
        if 'open_time' in eth_df.columns:
            eth_df = eth_df.drop_duplicates(subset=['open_time'], keep='first')
        if 'open_time' in btc_df.columns:
            btc_df = btc_df.drop_duplicates(subset=['open_time'], keep='first')
        
        # Count signals
        eth_signals = ((eth_df['rsi'] > 75) & (eth_df['momentum_score'] >= 0.5) & 
                      (eth_df['close'] < eth_df['sma50']) & eth_df['valid_session']).sum()
        btc_signals = ((btc_df['rsi'] < 25) & (btc_df['momentum_score'] >= 0.5) & 
                      (btc_df['close'] > btc_df['sma50']) & btc_df['valid_session']).sum()
        
        print(f"  ETH bars: {len(eth_df)}, SHORT signals: {eth_signals}")
        print(f"  BTC bars: {len(btc_df)}, LONG signals: {btc_signals}")
        
        # Run strategy
        trades = strategy.run(eth_df, btc_df)
        all_trades.extend(trades)
        
        # Month summary
        eth_trades = [t for t in trades if t.symbol == "ETHUSDT"]
        btc_trades = [t for t in trades if t.symbol == "BTCUSDT"]
        
        eth_pnl = sum(t.pnl_usd for t in eth_trades)
        btc_pnl = sum(t.pnl_usd for t in btc_trades)
        total_pnl = eth_pnl + btc_pnl
        
        results_by_month.append({
            "month": period_id,
            "eth_trades": len(eth_trades),
            "eth_pnl": eth_pnl,
            "btc_trades": len(btc_trades),
            "btc_pnl": btc_pnl,
            "total_trades": len(trades),
            "total_pnl": total_pnl
        })
        
        print(f"  SHORT ETH: {len(eth_trades)} trades, PnL ${eth_pnl:+.2f}")
        print(f"  LONG BTC:  {len(btc_trades)} trades, PnL ${btc_pnl:+.2f}")
        print(f"  TOTAL:     {len(trades)} trades, PnL ${total_pnl:+.2f}")
    
    # Final Summary
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    
    total_trades = len(all_trades)
    wins = len([t for t in all_trades if t.pnl_usd > 0])
    total_pnl = sum(t.pnl_usd for t in all_trades)
    
    eth_trades = [t for t in all_trades if t.symbol == "ETHUSDT"]
    btc_trades = [t for t in all_trades if t.symbol == "BTCUSDT"]
    
    eth_wins = len([t for t in eth_trades if t.pnl_usd > 0])
    btc_wins = len([t for t in btc_trades if t.pnl_usd > 0])
    
    eth_pnl = sum(t.pnl_usd for t in eth_trades)
    btc_pnl = sum(t.pnl_usd for t in btc_trades)
    
    print(f"""
+------------------+----------+--------+----------+------------+
| Component        | Trades   | Wins   | Win Rate | PnL        |
+------------------+----------+--------+----------+------------+
| SHORT ETH        | {len(eth_trades):>8} | {eth_wins:>6} | {eth_wins/len(eth_trades)*100 if eth_trades else 0:>7.1f}% | ${eth_pnl:>+9.2f} |
| LONG BTC         | {len(btc_trades):>8} | {btc_wins:>6} | {btc_wins/len(btc_trades)*100 if btc_trades else 0:>7.1f}% | ${btc_pnl:>+9.2f} |
+------------------+----------+--------+----------+------------+
| TOTAL            | {total_trades:>8} | {wins:>6} | {wins/total_trades*100 if total_trades else 0:>7.1f}% | ${total_pnl:>+9.2f} |
+------------------+----------+--------+----------+------------+
""")
    
    # Monthly breakdown
    print("\nMonthly Breakdown:")
    print("-" * 60)
    print(f"{'Month':<10} {'ETH Tr':>8} {'ETH PnL':>10} {'BTC Tr':>8} {'BTC PnL':>10} {'Total':>10}")
    print("-" * 60)
    
    for r in results_by_month:
        print(f"{r['month']:<10} {r['eth_trades']:>8} ${r['eth_pnl']:>+8.2f} {r['btc_trades']:>8} ${r['btc_pnl']:>+8.2f} ${r['total_pnl']:>+8.2f}")
    
    print("-" * 60)
    print(f"{'TOTAL':<10} {len(eth_trades):>8} ${eth_pnl:>+8.2f} {len(btc_trades):>8} ${btc_pnl:>+8.2f} ${total_pnl:>+8.2f}")
    
    # Conclusion
    print("\n" + "=" * 70)
    print("CONCLUSION")
    print("=" * 70)
    
    if total_pnl > 0:
        print(f"""
STATUS: STRATEGY VALIDATED!

Total PnL: ${total_pnl:+.2f}
Win Rate: {wins/total_trades*100 if total_trades else 0:.1f}%
Trades: {total_trades} ({total_trades/2:.1f}/month)
Return on Margin: {total_pnl/config.margin*100:+.1f}%
""")
        success = True
    else:
        print(f"""
STATUS: STRATEGY FAILED ON THIS PERIOD

Total PnL: ${total_pnl:.2f}
Win Rate: {wins/total_trades*100 if total_trades else 0:.1f}%
""")
        success = False
    
    # Save results
    run_dir = Path("c:/crypto_ml_cursor_pack/runs") / f"final_validation_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    
    # Save trades
    trades_data = [{
        "symbol": t.symbol, "direction": t.direction,
        "entry_time": t.entry_time, "entry_price": t.entry_price,
        "exit_time": t.exit_time, "exit_price": t.exit_price,
        "pnl_usd": round(t.pnl_usd, 2), "exit_reason": t.exit_reason,
        "rsi": round(t.rsi, 1)
    } for t in all_trades]
    pd.DataFrame(trades_data).to_csv(run_dir / "trades.csv", index=False)
    
    # Save summary
    summary = {
        "period": "Nov-Dec 2022",
        "strategy": "SHORT ETH + LONG BTC",
        "total_trades": total_trades,
        "wins": wins,
        "win_rate": wins/total_trades*100 if total_trades else 0,
        "total_pnl": total_pnl,
        "eth_trades": len(eth_trades),
        "eth_pnl": eth_pnl,
        "btc_trades": len(btc_trades),
        "btc_pnl": btc_pnl,
        "success": success
    }
    
    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nResults saved to: {run_dir}")
    print(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    return success, total_pnl


if __name__ == "__main__":
    main()
