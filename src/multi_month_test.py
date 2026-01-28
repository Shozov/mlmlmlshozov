"""
Multi-Month Session Analysis
============================
Tests Exhaustion SHORT pattern across multiple months
to validate Asia vs Europe session performance.

Periods: January, February, March, April 2023
Sessions: Asia (00:00-08:00 UTC), Europe (08:00-16:00 UTC)
"""

import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import json
import time
import requests
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))


class Direction(Enum):
    LONG = "LONG"
    SHORT = "SHORT"


class Session(Enum):
    ASIA = "ASIA"
    EUROPE = "EUROPE"
    USA = "USA"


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
    id: int
    month: str
    date: str
    session: str
    direction: str
    pattern: str
    entry_time: str
    entry_price: float
    exit_time: Optional[str] = None
    exit_price: Optional[float] = None
    exit_reason: str = ""
    pnl_pct: float = 0.0
    pnl_usd: float = 0.0
    hold_bars: int = 0
    rsi_at_entry: float = 0.0


class DataLoader:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def load(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        cache_file = self.data_dir / f"{symbol}_1m_{start}_{end}.parquet"
        
        if cache_file.exists():
            print(f"    [cache] {symbol}")
            df = pd.read_parquet(cache_file)
            if 'timestamp' not in df.columns and isinstance(df.index, pd.DatetimeIndex):
                df = df.reset_index()
                df.rename(columns={'index': 'timestamp'}, inplace=True)
            if 'open_time' not in df.columns and 'timestamp' in df.columns:
                df['open_time'] = (df['timestamp'].astype('int64') // 10**6)
            return df
        
        print(f"    [download] {symbol}...")
        df = self._download(symbol, pd.Timestamp(start), pd.Timestamp(end))
        
        if len(df) > 0:
            df.to_parquet(cache_file)
        
        return df
    
    def _download(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        all_data = []
        current = start
        
        while current < end:
            url = "https://fapi.binance.com/fapi/v1/klines"
            params = {
                "symbol": symbol,
                "interval": "1m",
                "startTime": int(current.timestamp() * 1000),
                "endTime": int(end.timestamp() * 1000),
                "limit": 1000
            }
            
            try:
                response = requests.get(url, params=params, timeout=30)
                response.raise_for_status()
                data = response.json()
                
                if not data:
                    break
                
                all_data.extend(data)
                current = pd.Timestamp(data[-1][0], unit='ms') + pd.Timedelta(minutes=1)
                
                if len(all_data) % 10000 == 0:
                    print(f"      {len(all_data)} bars...")
                
                time.sleep(0.1)
                
            except Exception as e:
                print(f"      Error: {e}")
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
        
        df = df[['timestamp', 'open_time', 'open', 'high', 'low', 'close', 'volume']]
        return df


class FeatureGenerator:
    def __init__(self):
        self.rsi_period = 14
    
    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        if 'timestamp' in df.columns:
            df['datetime'] = pd.to_datetime(df['timestamp'], utc=True)
        else:
            df['datetime'] = pd.to_datetime(df['open_time'], unit='ms', utc=True)
        
        df['hour'] = df['datetime'].dt.hour
        df['date'] = df['datetime'].dt.date.astype(str)
        df['session'] = df['hour'].apply(self._get_session)
        
        # RSI
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(self.rsi_period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(self.rsi_period).mean()
        rs = gain / loss.replace(0, np.nan)
        df['rsi'] = 100 - (100 / (1 + rs))
        df['rsi_extreme_high'] = df['rsi'] > 75
        
        # Momentum slowdown
        df['body'] = (df['close'] - df['open']).abs()
        df['upper_shadow'] = df['high'] - df[['open', 'close']].max(axis=1)
        df['lower_shadow'] = df[['open', 'close']].min(axis=1) - df['low']
        df['total_shadow'] = df['upper_shadow'] + df['lower_shadow']
        
        df['body_ma'] = df['body'].rolling(20).mean()
        df['shadow_ma'] = df['total_shadow'].rolling(20).mean()
        df['volume_ma'] = df['volume'].rolling(20).mean()
        
        df['body_shrinking'] = df['body'] < df['body_ma'] * 0.7
        df['shadows_growing'] = df['total_shadow'] > df['shadow_ma'] * 1.3
        df['volume_declining'] = df['volume'] < df['volume_ma'] * 0.8
        
        df['momentum_slowdown'] = (
            df['body_shrinking'].astype(float) * 0.4 +
            df['shadows_growing'].astype(float) * 0.3 +
            df['volume_declining'].astype(float) * 0.3
        )
        
        # Exhaustion signal
        df['short_exhaustion'] = (
            df['rsi_extreme_high'] &
            (df['momentum_slowdown'] >= 0.5)
        )
        
        return df
    
    def _get_session(self, hour: int) -> str:
        if 0 <= hour < 8:
            return Session.ASIA.value
        elif 8 <= hour < 16:
            return Session.EUROPE.value
        else:
            return Session.USA.value


class MonthSimulator:
    def __init__(self, config: TradeConfig):
        self.config = config
        self.trades: List[Trade] = []
        self.trade_counter = 0
        self.in_position = False
        self.current_trade: Optional[Trade] = None
        self.entry_bar_idx: int = 0
    
    def run(self, df: pd.DataFrame, month_name: str, allowed_sessions: List[str]) -> List[Trade]:
        """Run simulation for one month"""
        self.trades = []
        self.in_position = False
        self.current_trade = None
        
        dates = df['date'].unique()
        
        for date in dates:
            day_df = df[df['date'] == date].copy()
            self._simulate_day(day_df, month_name, allowed_sessions)
        
        # Force close any open position
        if self.in_position and self.current_trade:
            last_row = df.iloc[-1]
            self._close_position(float(last_row['close']), last_row, len(df)-1, "EOD")
        
        return self.trades
    
    def _simulate_day(self, df: pd.DataFrame, month_name: str, allowed_sessions: List[str]):
        for i in range(len(df) - 1):
            row = df.iloc[i]
            next_row = df.iloc[i + 1]
            
            if self.in_position and self.current_trade:
                if self._check_exit(row, next_row, i):
                    continue
            
            if not self.in_position:
                session = row.get('session', '')
                if session in allowed_sessions and row.get('short_exhaustion', False):
                    self._enter_position(next_row, i, month_name)
    
    def _enter_position(self, entry_row: pd.Series, bar_idx: int, month_name: str):
        self.trade_counter += 1
        self.current_trade = Trade(
            id=self.trade_counter,
            month=month_name,
            date=str(entry_row.get('date', '')),
            session=str(entry_row.get('session', '')),
            direction=Direction.SHORT.value,
            pattern="Exhaustion",
            entry_time=str(entry_row.get('datetime', ''))[:19],
            entry_price=float(entry_row['open']),
            rsi_at_entry=float(entry_row.get('rsi', 0))
        )
        self.in_position = True
        self.entry_bar_idx = bar_idx
    
    def _check_exit(self, row: pd.Series, next_row: pd.Series, bar_idx: int) -> bool:
        if not self.current_trade:
            return False
        
        entry = self.current_trade.entry_price
        sl_price = entry * (1 + self.config.sl_pct / 100)
        tp_price = entry * (1 - self.config.tp_pct / 100)
        
        if next_row['high'] >= sl_price:
            self._close_position(sl_price, next_row, bar_idx, "SL")
            return True
        
        if next_row['low'] <= tp_price:
            self._close_position(tp_price, next_row, bar_idx, "TP")
            return True
        
        return False
    
    def _close_position(self, exit_price: float, exit_row: pd.Series, bar_idx: int, reason: str):
        if not self.current_trade:
            return
        
        self.current_trade.exit_price = exit_price
        self.current_trade.exit_time = str(exit_row.get('datetime', ''))[:19]
        self.current_trade.exit_reason = reason
        self.current_trade.hold_bars = bar_idx - self.entry_bar_idx
        
        entry = self.current_trade.entry_price
        pnl_pct = (entry - exit_price) / entry * 100 - self.config.total_fee_pct
        
        self.current_trade.pnl_pct = pnl_pct
        self.current_trade.pnl_usd = pnl_pct / 100 * self.config.notional
        
        self.trades.append(self.current_trade)
        self.in_position = False
        self.current_trade = None


def main():
    print("=" * 70)
    print("MULTI-MONTH SESSION ANALYSIS")
    print("Exhaustion SHORT | Asia vs Europe | Jan-Apr 2023")
    print("=" * 70)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    config = TradeConfig()
    data_dir = Path("c:/crypto_ml_cursor_pack/dataset")
    loader = DataLoader(data_dir)
    feature_gen = FeatureGenerator()
    
    # Months to test
    months = [
        ("2023-01", "2023-01-01", "2023-01-31", "January 2023"),
        ("2023-02", "2023-02-01", "2023-02-28", "February 2023"),
        ("2023-03", "2023-03-01", "2023-03-31", "March 2023"),
        ("2023-04", "2023-04-01", "2023-04-30", "April 2023"),
    ]
    
    all_trades: List[Trade] = []
    month_stats = []
    
    print("\n" + "=" * 70)
    print("LOADING DATA")
    print("=" * 70)
    
    for month_id, start, end, month_name in months:
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] {month_name}...")
        
        eth_df = loader.load("ETHUSDT", start, end)
        
        if len(eth_df) == 0:
            print(f"  ERROR: No data for {month_name}")
            continue
        
        print(f"    Bars: {len(eth_df)}")
        
        # Generate features
        df = feature_gen.generate(eth_df)
        
        # Remove duplicates if any
        if 'open_time' in df.columns:
            df = df.drop_duplicates(subset=['open_time'], keep='first')
        
        # Run simulation for both sessions
        simulator = MonthSimulator(config)
        trades = simulator.run(df, month_name, [Session.ASIA.value, Session.EUROPE.value])
        all_trades.extend(trades)
        
        # Calculate month stats
        asia_trades = [t for t in trades if t.session == Session.ASIA.value]
        europe_trades = [t for t in trades if t.session == Session.EUROPE.value]
        
        def calc_stats(tlist):
            if not tlist:
                return {"trades": 0, "wins": 0, "wr": 0, "pnl": 0}
            wins = len([t for t in tlist if t.pnl_usd > 0])
            pnl = sum(t.pnl_usd for t in tlist)
            return {
                "trades": len(tlist),
                "wins": wins,
                "wr": wins / len(tlist) * 100,
                "pnl": pnl
            }
        
        asia_stats = calc_stats(asia_trades)
        europe_stats = calc_stats(europe_trades)
        total_stats = calc_stats(trades)
        
        month_stats.append({
            "month": month_name,
            "asia": asia_stats,
            "europe": europe_stats,
            "total": total_stats
        })
        
        print(f"    ASIA:   {asia_stats['trades']:3d} trades, WR {asia_stats['wr']:5.1f}%, PnL ${asia_stats['pnl']:+8.2f}")
        print(f"    EUROPE: {europe_stats['trades']:3d} trades, WR {europe_stats['wr']:5.1f}%, PnL ${europe_stats['pnl']:+8.2f}")
        print(f"    TOTAL:  {total_stats['trades']:3d} trades, WR {total_stats['wr']:5.1f}%, PnL ${total_stats['pnl']:+8.2f}")
    
    # Summary statistics
    print("\n" + "=" * 70)
    print("DETAILED RESULTS BY MONTH")
    print("=" * 70)
    
    print("\n### ASIA Session (00:00-08:00 UTC)")
    print("-" * 60)
    print(f"{'Month':<15} {'Trades':>8} {'Wins':>6} {'WR':>8} {'PnL':>12}")
    print("-" * 60)
    
    asia_total_trades = 0
    asia_total_wins = 0
    asia_total_pnl = 0
    
    for ms in month_stats:
        s = ms['asia']
        print(f"{ms['month']:<15} {s['trades']:>8} {s['wins']:>6} {s['wr']:>7.1f}% ${s['pnl']:>+10.2f}")
        asia_total_trades += s['trades']
        asia_total_wins += s['wins']
        asia_total_pnl += s['pnl']
    
    print("-" * 60)
    asia_wr = asia_total_wins / asia_total_trades * 100 if asia_total_trades > 0 else 0
    print(f"{'TOTAL':<15} {asia_total_trades:>8} {asia_total_wins:>6} {asia_wr:>7.1f}% ${asia_total_pnl:>+10.2f}")
    
    print("\n### EUROPE Session (08:00-16:00 UTC)")
    print("-" * 60)
    print(f"{'Month':<15} {'Trades':>8} {'Wins':>6} {'WR':>8} {'PnL':>12}")
    print("-" * 60)
    
    europe_total_trades = 0
    europe_total_wins = 0
    europe_total_pnl = 0
    
    for ms in month_stats:
        s = ms['europe']
        print(f"{ms['month']:<15} {s['trades']:>8} {s['wins']:>6} {s['wr']:>7.1f}% ${s['pnl']:>+10.2f}")
        europe_total_trades += s['trades']
        europe_total_wins += s['wins']
        europe_total_pnl += s['pnl']
    
    print("-" * 60)
    europe_wr = europe_total_wins / europe_total_trades * 100 if europe_total_trades > 0 else 0
    print(f"{'TOTAL':<15} {europe_total_trades:>8} {europe_total_wins:>6} {europe_wr:>7.1f}% ${europe_total_pnl:>+10.2f}")
    
    # Comparison
    print("\n" + "=" * 70)
    print("SESSION COMPARISON SUMMARY")
    print("=" * 70)
    
    print(f"""
+------------------+----------+----------+----------+-------------+
| Session          | Trades   | Wins     | Win Rate | Total PnL   |
+------------------+----------+----------+----------+-------------+
| ASIA             | {asia_total_trades:>8} | {asia_total_wins:>8} | {asia_wr:>7.1f}% | ${asia_total_pnl:>+10.2f} |
| EUROPE           | {europe_total_trades:>8} | {europe_total_wins:>8} | {europe_wr:>7.1f}% | ${europe_total_pnl:>+10.2f} |
+------------------+----------+----------+----------+-------------+
| DIFFERENCE       |          |          | {europe_wr - asia_wr:>+7.1f}% | ${europe_total_pnl - asia_total_pnl:>+10.2f} |
+------------------+----------+----------+----------+-------------+
""")
    
    # Monthly breakdown table
    print("\n" + "=" * 70)
    print("MONTHLY PnL BREAKDOWN")
    print("=" * 70)
    print(f"\n{'Month':<15} {'ASIA PnL':>12} {'EUROPE PnL':>12} {'TOTAL':>12} {'Best':>10}")
    print("-" * 65)
    
    for ms in month_stats:
        asia_pnl = ms['asia']['pnl']
        europe_pnl = ms['europe']['pnl']
        total_pnl = asia_pnl + europe_pnl
        best = "EUROPE" if europe_pnl > asia_pnl else "ASIA"
        print(f"{ms['month']:<15} ${asia_pnl:>+10.2f} ${europe_pnl:>+10.2f} ${total_pnl:>+10.2f} {best:>10}")
    
    print("-" * 65)
    total_all = asia_total_pnl + europe_total_pnl
    overall_best = "EUROPE" if europe_total_pnl > asia_total_pnl else "ASIA"
    print(f"{'TOTAL':<15} ${asia_total_pnl:>+10.2f} ${europe_total_pnl:>+10.2f} ${total_all:>+10.2f} {overall_best:>10}")
    
    # Statistical test
    print("\n" + "=" * 70)
    print("STATISTICAL ANALYSIS")
    print("=" * 70)
    
    # Per-trade analysis
    asia_trades_all = [t for t in all_trades if t.session == Session.ASIA.value]
    europe_trades_all = [t for t in all_trades if t.session == Session.EUROPE.value]
    
    asia_pnls = [t.pnl_usd for t in asia_trades_all]
    europe_pnls = [t.pnl_usd for t in europe_trades_all]
    
    print(f"\nASIA ({len(asia_pnls)} trades):")
    print(f"  Mean PnL/trade:   ${np.mean(asia_pnls):>+8.2f}")
    print(f"  Median PnL/trade: ${np.median(asia_pnls):>+8.2f}")
    print(f"  Std Dev:          ${np.std(asia_pnls):>8.2f}")
    print(f"  Max Win:          ${max(asia_pnls):>+8.2f}")
    print(f"  Max Loss:         ${min(asia_pnls):>+8.2f}")
    
    print(f"\nEUROPE ({len(europe_pnls)} trades):")
    print(f"  Mean PnL/trade:   ${np.mean(europe_pnls):>+8.2f}")
    print(f"  Median PnL/trade: ${np.median(europe_pnls):>+8.2f}")
    print(f"  Std Dev:          ${np.std(europe_pnls):>8.2f}")
    print(f"  Max Win:          ${max(europe_pnls):>+8.2f}")
    print(f"  Max Loss:         ${min(europe_pnls):>+8.2f}")
    
    # Conclusion
    print("\n" + "=" * 70)
    print("CONCLUSION")
    print("=" * 70)
    
    if europe_total_pnl > asia_total_pnl:
        diff = europe_total_pnl - asia_total_pnl
        print(f"""
EUROPE SESSION IS SUPERIOR

- Europe PnL:     ${europe_total_pnl:>+10.2f}
- Asia PnL:       ${asia_total_pnl:>+10.2f}
- Difference:     ${diff:>+10.2f}

- Europe Win Rate: {europe_wr:.1f}%
- Asia Win Rate:   {asia_wr:.1f}%

RECOMMENDATION: Trade ONLY during EUROPE session (08:00-16:00 UTC)
""")
    else:
        diff = asia_total_pnl - europe_total_pnl
        print(f"""
ASIA SESSION IS SUPERIOR

- Asia PnL:       ${asia_total_pnl:>+10.2f}
- Europe PnL:     ${europe_total_pnl:>+10.2f}
- Difference:     ${diff:>+10.2f}

RECOMMENDATION: Trade ONLY during ASIA session (00:00-08:00 UTC)
""")
    
    # Save results
    run_dir = Path("c:/crypto_ml_cursor_pack/runs") / f"session_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    
    # Save trades CSV
    trades_data = []
    for t in all_trades:
        trades_data.append({
            "month": t.month,
            "date": t.date,
            "session": t.session,
            "entry_time": t.entry_time,
            "entry_price": t.entry_price,
            "exit_time": t.exit_time,
            "exit_price": t.exit_price,
            "exit_reason": t.exit_reason,
            "pnl_usd": round(t.pnl_usd, 2),
            "rsi": round(t.rsi_at_entry, 1)
        })
    
    pd.DataFrame(trades_data).to_csv(run_dir / "all_trades.csv", index=False)
    
    # Save summary
    summary = {
        "period": "January-April 2023",
        "asia": {
            "trades": asia_total_trades,
            "wins": asia_total_wins,
            "win_rate": round(asia_wr, 2),
            "total_pnl": round(asia_total_pnl, 2)
        },
        "europe": {
            "trades": europe_total_trades,
            "wins": europe_total_wins,
            "win_rate": round(europe_wr, 2),
            "total_pnl": round(europe_total_pnl, 2)
        },
        "monthly": month_stats
    }
    
    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    
    print(f"\nResults saved to: {run_dir}")
    print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
