"""
Multi-Strategy Frequency Test
=============================
Tests 4 variants to increase trade frequency:
1. SHORT only (downtrend) - baseline winner
2. LONG only (uptrend) - new
3. Both SHORT + LONG by trend
4. Both on ETH + BTC

Period: Jul 2023 - Jun 2024
"""

import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import time
import requests
from typing import Dict, List, Optional
from dataclasses import dataclass
from enum import Enum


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
    exit_price: float
    pnl_usd: float
    exit_reason: str


class DataLoader:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.cache = {}
    
    def load(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        key = f"{symbol}_{start}_{end}"
        if key in self.cache:
            return self.cache[key].copy()
        
        cache_file = self.data_dir / f"{symbol}_1m_{start}_{end}.parquet"
        
        if cache_file.exists():
            df = pd.read_parquet(cache_file)
            if 'timestamp' not in df.columns and isinstance(df.index, pd.DatetimeIndex):
                df = df.reset_index()
                df.rename(columns={'index': 'timestamp'}, inplace=True)
            if 'open_time' not in df.columns and 'timestamp' in df.columns:
                df['open_time'] = (df['timestamp'].astype('int64') // 10**6)
            self.cache[key] = df
            return df.copy()
        
        print(f"      Downloading {symbol}...", end=" ", flush=True)
        df = self._download(symbol, pd.Timestamp(start), pd.Timestamp(end))
        if len(df) > 0:
            df.to_parquet(cache_file)
            print(f"{len(df)} bars")
        else:
            print("FAILED")
        self.cache[key] = df
        return df.copy()
    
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
        
        # Session (skip USA)
        df['valid_session'] = df['hour'].apply(lambda h: 0 <= h < 16)
        
        # RSI
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # SMA
        df['sma50'] = df['close'].rolling(50).mean()
        
        # Momentum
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
        
        # Signals
        df['short_signal'] = (
            (df['rsi'] > 75) & 
            (df['momentum_score'] >= 0.5) &
            (df['close'] < df['sma50']) &
            df['valid_session']
        )
        
        df['long_signal'] = (
            (df['rsi'] < 25) & 
            (df['momentum_score'] >= 0.5) &
            (df['close'] > df['sma50']) &
            df['valid_session']
        )
        
        return df


class Backtester:
    def __init__(self, config: TradeConfig):
        self.config = config
    
    def run(self, df: pd.DataFrame, symbol: str, 
            use_short: bool, use_long: bool) -> List[Trade]:
        trades = []
        in_position = False
        direction = None
        entry_price = 0
        entry_time = ""
        
        for i in range(len(df) - 1):
            row = df.iloc[i]
            next_row = df.iloc[i + 1]
            
            # Check exit
            if in_position:
                sl_mult = 1 + self.config.sl_pct / 100 if direction == Direction.SHORT else 1 - self.config.sl_pct / 100
                tp_mult = 1 - self.config.tp_pct / 100 if direction == Direction.SHORT else 1 + self.config.tp_pct / 100
                
                sl_price = entry_price * sl_mult
                tp_price = entry_price * tp_mult
                
                exit_price = None
                exit_reason = None
                
                if direction == Direction.SHORT:
                    if next_row['high'] >= sl_price:
                        exit_price, exit_reason = sl_price, "SL"
                    elif next_row['low'] <= tp_price:
                        exit_price, exit_reason = tp_price, "TP"
                else:  # LONG
                    if next_row['low'] <= sl_price:
                        exit_price, exit_reason = sl_price, "SL"
                    elif next_row['high'] >= tp_price:
                        exit_price, exit_reason = tp_price, "TP"
                
                if exit_price:
                    if direction == Direction.SHORT:
                        pnl_pct = (entry_price - exit_price) / entry_price * 100
                    else:
                        pnl_pct = (exit_price - entry_price) / entry_price * 100
                    pnl_pct -= self.config.total_fee_pct
                    pnl_usd = pnl_pct / 100 * self.config.notional
                    
                    trades.append(Trade(
                        symbol=symbol,
                        direction=direction.value,
                        entry_time=entry_time,
                        entry_price=entry_price,
                        exit_price=exit_price,
                        pnl_usd=pnl_usd,
                        exit_reason=exit_reason
                    ))
                    in_position = False
            
            # Check entry
            if not in_position:
                if use_short and row.get('short_signal', False):
                    direction = Direction.SHORT
                    entry_price = next_row['open']
                    entry_time = str(next_row['datetime'])[:19]
                    in_position = True
                elif use_long and row.get('long_signal', False):
                    direction = Direction.LONG
                    entry_price = next_row['open']
                    entry_time = str(next_row['datetime'])[:19]
                    in_position = True
        
        return trades


def main():
    print("=" * 80)
    print("MULTI-STRATEGY FREQUENCY TEST")
    print("=" * 80)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    config = TradeConfig()
    data_dir = Path("c:/crypto_ml_cursor_pack/dataset")
    loader = DataLoader(data_dir)
    feature_gen = FeatureGenerator()
    backtester = Backtester(config)
    
    periods = [
        ("2023-07", "2023-07-01", "2023-07-31"),
        ("2023-08", "2023-08-01", "2023-08-31"),
        ("2023-09", "2023-09-01", "2023-09-30"),
        ("2023-10", "2023-10-01", "2023-10-31"),
        ("2023-11", "2023-11-01", "2023-11-30"),
        ("2023-12", "2023-12-01", "2023-12-31"),
        ("2024-01", "2024-01-01", "2024-01-31"),
        ("2024-02", "2024-02-01", "2024-02-29"),
        ("2024-03", "2024-03-01", "2024-03-31"),
        ("2024-04", "2024-04-01", "2024-04-30"),
        ("2024-05", "2024-05-01", "2024-05-31"),
        ("2024-06", "2024-06-01", "2024-06-30"),
    ]
    
    symbols = ["ETHUSDT", "BTCUSDT"]
    
    # Strategies to test
    strategies = {
        "1_SHORT_only_ETH": {"symbols": ["ETHUSDT"], "short": True, "long": False},
        "2_LONG_only_ETH": {"symbols": ["ETHUSDT"], "short": False, "long": True},
        "3_BOTH_ETH": {"symbols": ["ETHUSDT"], "short": True, "long": True},
        "4_BOTH_ETH_BTC": {"symbols": ["ETHUSDT", "BTCUSDT"], "short": True, "long": True},
    }
    
    # Load all data
    print("\n" + "=" * 80)
    print("PHASE 1: Loading Data")
    print("=" * 80)
    
    all_data = {}  # {symbol: {period: df}}
    
    for symbol in symbols:
        all_data[symbol] = {}
        print(f"\n  {symbol}:")
        for period_id, start, end in periods:
            df = loader.load(symbol, start, end)
            if len(df) > 0:
                df = feature_gen.generate(df)
                if 'open_time' in df.columns:
                    df = df.drop_duplicates(subset=['open_time'], keep='first')
                all_data[symbol][period_id] = df
                short_signals = df['short_signal'].sum()
                long_signals = df['long_signal'].sum()
                print(f"    {period_id}: {len(df)} bars, SHORT:{short_signals}, LONG:{long_signals}")
    
    # Run tests
    print("\n" + "=" * 80)
    print("PHASE 2: Running Strategy Tests")
    print("=" * 80)
    
    results = {}
    
    for strat_name, strat_config in strategies.items():
        print(f"\n  Testing: {strat_name}")
        
        all_trades = []
        monthly_pnl = {}
        
        for period_id, start, end in periods:
            period_trades = []
            
            for symbol in strat_config["symbols"]:
                if symbol in all_data and period_id in all_data[symbol]:
                    df = all_data[symbol][period_id]
                    trades = backtester.run(
                        df, symbol,
                        use_short=strat_config["short"],
                        use_long=strat_config["long"]
                    )
                    period_trades.extend(trades)
                    all_trades.extend(trades)
            
            pnl = sum(t.pnl_usd for t in period_trades)
            monthly_pnl[period_id] = {
                "trades": len(period_trades),
                "pnl": pnl,
                "short": len([t for t in period_trades if t.direction == "SHORT"]),
                "long": len([t for t in period_trades if t.direction == "LONG"])
            }
        
        # Summary
        total_trades = len(all_trades)
        total_pnl = sum(t.pnl_usd for t in all_trades)
        wins = len([t for t in all_trades if t.pnl_usd > 0])
        wr = wins / total_trades * 100 if total_trades > 0 else 0
        short_trades = len([t for t in all_trades if t.direction == "SHORT"])
        long_trades = len([t for t in all_trades if t.direction == "LONG"])
        
        results[strat_name] = {
            "trades": total_trades,
            "wins": wins,
            "wr": wr,
            "pnl": total_pnl,
            "short_trades": short_trades,
            "long_trades": long_trades,
            "trades_per_month": total_trades / 12,
            "monthly": monthly_pnl,
            "all_trades": all_trades
        }
        
        print(f"    -> {total_trades} trades ({total_trades/12:.1f}/mo), WR {wr:.1f}%, PnL ${total_pnl:+.2f}")
        print(f"       SHORT: {short_trades}, LONG: {long_trades}")
    
    # Comparison
    print("\n" + "=" * 80)
    print("PHASE 3: Strategy Comparison")
    print("=" * 80)
    
    print("\n" + "-" * 100)
    print(f"{'Strategy':<25} {'Trades':>8} {'Tr/Mo':>8} {'SHORT':>8} {'LONG':>8} {'WR%':>8} {'PnL':>12}")
    print("-" * 100)
    
    for strat_name, r in sorted(results.items(), key=lambda x: -x[1]['pnl']):
        print(f"{strat_name:<25} {r['trades']:>8} {r['trades_per_month']:>7.1f} {r['short_trades']:>8} {r['long_trades']:>8} {r['wr']:>7.1f}% ${r['pnl']:>+10.2f}")
    
    print("-" * 100)
    
    # Detailed monthly breakdown for each strategy
    print("\n" + "=" * 80)
    print("MONTHLY BREAKDOWN")
    print("=" * 80)
    
    for strat_name, r in results.items():
        print(f"\n### {strat_name}")
        print(f"{'Month':<10} {'Trades':>8} {'SHORT':>8} {'LONG':>8} {'PnL':>12}")
        print("-" * 50)
        
        cumulative = 0
        for period_id, _, _ in periods:
            m = r['monthly'].get(period_id, {"trades": 0, "pnl": 0, "short": 0, "long": 0})
            cumulative += m['pnl']
            status = "[+]" if m['pnl'] > 0 else "[-]" if m['pnl'] < 0 else "[=]"
            print(f"{period_id:<10} {m['trades']:>8} {m['short']:>8} {m['long']:>8} ${m['pnl']:>+10.2f} {status}")
        
        print("-" * 50)
        print(f"{'TOTAL':<10} {r['trades']:>8} {r['short_trades']:>8} {r['long_trades']:>8} ${r['pnl']:>+10.2f}")
    
    # Winner analysis
    winner = max(results.items(), key=lambda x: x[1]['pnl'])
    most_trades = max(results.items(), key=lambda x: x[1]['trades'])
    
    print("\n" + "=" * 80)
    print("CONCLUSIONS")
    print("=" * 80)
    
    print(f"""
BEST PnL: {winner[0]}
  - Total PnL: ${winner[1]['pnl']:+.2f}
  - Trades: {winner[1]['trades']} ({winner[1]['trades_per_month']:.1f}/month)
  - Win Rate: {winner[1]['wr']:.1f}%

MOST TRADES: {most_trades[0]}
  - Trades: {most_trades[1]['trades']} ({most_trades[1]['trades_per_month']:.1f}/month)
  - Total PnL: ${most_trades[1]['pnl']:+.2f}
  - Win Rate: {most_trades[1]['wr']:.1f}%
""")
    
    # Trade frequency analysis
    print("\nTRADE FREQUENCY COMPARISON:")
    print(f"{'Strategy':<25} {'Trades/Month':>15} {'Improvement':>15}")
    print("-" * 60)
    
    baseline = results["1_SHORT_only_ETH"]['trades_per_month']
    for strat_name, r in results.items():
        tpm = r['trades_per_month']
        improvement = (tpm / baseline - 1) * 100 if baseline > 0 else 0
        print(f"{strat_name:<25} {tpm:>14.1f} {improvement:>+14.0f}%")
    
    # Save results
    run_dir = Path("c:/crypto_ml_cursor_pack/runs") / f"multi_strategy_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    
    # Save summary
    summary_rows = []
    for strat_name, r in results.items():
        summary_rows.append({
            "strategy": strat_name,
            "trades": r['trades'],
            "trades_per_month": r['trades_per_month'],
            "short_trades": r['short_trades'],
            "long_trades": r['long_trades'],
            "wins": r['wins'],
            "win_rate": r['wr'],
            "total_pnl": r['pnl']
        })
    pd.DataFrame(summary_rows).to_csv(run_dir / "strategy_comparison.csv", index=False)
    
    # Save all trades
    all_trades_rows = []
    for strat_name, r in results.items():
        for t in r['all_trades']:
            all_trades_rows.append({
                "strategy": strat_name,
                "symbol": t.symbol,
                "direction": t.direction,
                "entry_time": t.entry_time,
                "entry_price": t.entry_price,
                "exit_price": t.exit_price,
                "pnl_usd": t.pnl_usd,
                "exit_reason": t.exit_reason
            })
    pd.DataFrame(all_trades_rows).to_csv(run_dir / "all_trades.csv", index=False)
    
    print(f"\nResults saved to: {run_dir}")
    print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
