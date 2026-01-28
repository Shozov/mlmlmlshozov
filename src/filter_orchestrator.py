"""
Filter Orchestrator
===================
Systematically tests multiple filter combinations to find optimal strategy.

Base: Exhaustion SHORT pattern
Periods: Jul 2023 - Jun 2024 (12 months)
Filters tested:
  1. Baseline (no filter)
  2. Trend: price < SMA50
  3. Trend: price < SMA20  
  4. Trend: SMA20 slope negative
  5. Volatility: ATR in normal range
  6. Signal: RSI > 80 (stricter)
  7. Signal: momentum >= 0.7
  8. Session: Europe only
  9. Combo: Best filters combined
"""

import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import json
import time
import requests
from typing import Dict, List, Any, Optional, Callable
from dataclasses import dataclass
from enum import Enum


class Direction(Enum):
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
class FilterConfig:
    name: str
    description: str
    # Filter functions will be applied dynamically


@dataclass 
class TestResult:
    filter_name: str
    trades: int
    wins: int
    losses: int
    win_rate: float
    total_pnl: float
    avg_pnl: float
    max_drawdown: float
    profit_factor: float
    sharpe: float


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
        
        print(f"      Downloading {symbol} {start}...", end=" ", flush=True)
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
                time.sleep(0.05)
                
            except Exception as e:
                print(f"Error: {e}")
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
        
        # DateTime
        if 'timestamp' in df.columns:
            df['datetime'] = pd.to_datetime(df['timestamp'], utc=True)
        else:
            df['datetime'] = pd.to_datetime(df['open_time'], unit='ms', utc=True)
        
        df['hour'] = df['datetime'].dt.hour
        df['date'] = df['datetime'].dt.date.astype(str)
        df['session'] = df['hour'].apply(self._get_session)
        
        # RSI
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # Moving Averages
        df['sma20'] = df['close'].rolling(20).mean()
        df['sma50'] = df['close'].rolling(50).mean()
        df['sma20_slope'] = df['sma20'].diff(5)  # 5-bar slope
        
        # ATR
        high_low = df['high'] - df['low']
        high_close = (df['high'] - df['close'].shift()).abs()
        low_close = (df['low'] - df['close'].shift()).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df['atr14'] = tr.rolling(14).mean()
        df['atr50'] = tr.rolling(50).mean()
        df['atr_ratio'] = df['atr14'] / df['atr50']
        
        # Momentum features
        df['body'] = (df['close'] - df['open']).abs()
        df['shadow'] = (df['high'] - df['low']) - df['body']
        df['body_ma'] = df['body'].rolling(20).mean()
        df['shadow_ma'] = df['shadow'].rolling(20).mean()
        df['volume_ma'] = df['volume'].rolling(20).mean()
        
        df['body_shrinking'] = df['body'] < df['body_ma'] * 0.7
        df['shadows_growing'] = df['shadow'] > df['shadow_ma'] * 1.3
        df['volume_declining'] = df['volume'] < df['volume_ma'] * 0.8
        
        df['momentum_score'] = (
            df['body_shrinking'].astype(float) * 0.4 +
            df['shadows_growing'].astype(float) * 0.3 +
            df['volume_declining'].astype(float) * 0.3
        )
        
        # Base exhaustion signal (RSI > 75)
        df['base_signal'] = (df['rsi'] > 75) & (df['momentum_score'] >= 0.5)
        
        # Stricter RSI signal (RSI > 80)
        df['strict_rsi_signal'] = (df['rsi'] > 80) & (df['momentum_score'] >= 0.5)
        
        # Stricter momentum signal
        df['strict_momentum_signal'] = (df['rsi'] > 75) & (df['momentum_score'] >= 0.7)
        
        # Trend filters
        df['below_sma50'] = df['close'] < df['sma50']
        df['below_sma20'] = df['close'] < df['sma20']
        df['sma20_falling'] = df['sma20_slope'] < 0
        
        # Volatility filter (normal range)
        df['atr_normal'] = (df['atr_ratio'] > 0.7) & (df['atr_ratio'] < 1.5)
        
        return df
    
    def _get_session(self, hour: int) -> str:
        if 0 <= hour < 8:
            return Session.ASIA.value
        elif 8 <= hour < 16:
            return Session.EUROPE.value
        return Session.USA.value


class BacktestEngine:
    def __init__(self, config: TradeConfig):
        self.config = config
    
    def run(self, df: pd.DataFrame, signal_filter: Callable[[pd.Series], bool]) -> TestResult:
        """Run backtest with given signal filter"""
        trades = []
        in_position = False
        entry_price = 0
        entry_idx = 0
        equity_curve = [0]
        
        for i in range(len(df) - 1):
            row = df.iloc[i]
            next_row = df.iloc[i + 1]
            
            # Check exit
            if in_position:
                sl_price = entry_price * (1 + self.config.sl_pct / 100)
                tp_price = entry_price * (1 - self.config.tp_pct / 100)
                
                if next_row['high'] >= sl_price:
                    pnl = -self.config.sl_pct - self.config.total_fee_pct
                    trades.append(pnl)
                    equity_curve.append(equity_curve[-1] + pnl / 100 * self.config.notional)
                    in_position = False
                elif next_row['low'] <= tp_price:
                    pnl = self.config.tp_pct - self.config.total_fee_pct
                    trades.append(pnl)
                    equity_curve.append(equity_curve[-1] + pnl / 100 * self.config.notional)
                    in_position = False
            
            # Check entry
            if not in_position and signal_filter(row):
                entry_price = next_row['open']
                entry_idx = i
                in_position = True
        
        return self._calculate_result(trades, equity_curve, "")
    
    def _calculate_result(self, trades: List[float], equity_curve: List[float], name: str) -> TestResult:
        if not trades:
            return TestResult(name, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        
        wins = [t for t in trades if t > 0]
        losses = [t for t in trades if t <= 0]
        
        total_pnl = sum(t / 100 * self.config.notional for t in trades)
        avg_pnl = total_pnl / len(trades)
        
        # Max drawdown
        peak = 0
        max_dd = 0
        for eq in equity_curve:
            if eq > peak:
                peak = eq
            dd = peak - eq
            if dd > max_dd:
                max_dd = dd
        
        # Profit factor
        gross_profit = sum(t for t in trades if t > 0)
        gross_loss = abs(sum(t for t in trades if t < 0))
        pf = gross_profit / gross_loss if gross_loss > 0 else 999
        
        # Sharpe-like (mean/std of trade returns)
        trade_pnls = [t / 100 * self.config.notional for t in trades]
        sharpe = np.mean(trade_pnls) / np.std(trade_pnls) if np.std(trade_pnls) > 0 else 0
        
        return TestResult(
            filter_name=name,
            trades=len(trades),
            wins=len(wins),
            losses=len(losses),
            win_rate=len(wins) / len(trades) * 100,
            total_pnl=total_pnl,
            avg_pnl=avg_pnl,
            max_drawdown=max_dd,
            profit_factor=min(pf, 99),
            sharpe=sharpe
        )


class FilterOrchestrator:
    def __init__(self):
        self.config = TradeConfig()
        self.data_dir = Path("c:/crypto_ml_cursor_pack/dataset")
        self.loader = DataLoader(self.data_dir)
        self.feature_gen = FeatureGenerator()
        self.engine = BacktestEngine(self.config)
        
        # Define filters
        self.filters = {
            "1_Baseline": lambda r: (
                r.get('base_signal', False) and 
                r.get('session') != Session.USA.value
            ),
            "2_Trend_SMA50": lambda r: (
                r.get('base_signal', False) and 
                r.get('session') != Session.USA.value and
                r.get('below_sma50', False)
            ),
            "3_Trend_SMA20": lambda r: (
                r.get('base_signal', False) and 
                r.get('session') != Session.USA.value and
                r.get('below_sma20', False)
            ),
            "4_Trend_SMA20_Slope": lambda r: (
                r.get('base_signal', False) and 
                r.get('session') != Session.USA.value and
                r.get('sma20_falling', False)
            ),
            "5_Volatility_ATR": lambda r: (
                r.get('base_signal', False) and 
                r.get('session') != Session.USA.value and
                r.get('atr_normal', False)
            ),
            "6_Strict_RSI80": lambda r: (
                r.get('strict_rsi_signal', False) and 
                r.get('session') != Session.USA.value
            ),
            "7_Strict_Momentum": lambda r: (
                r.get('strict_momentum_signal', False) and 
                r.get('session') != Session.USA.value
            ),
            "8_Europe_Only": lambda r: (
                r.get('base_signal', False) and 
                r.get('session') == Session.EUROPE.value
            ),
            "9_Combo_Best": lambda r: (
                r.get('base_signal', False) and 
                r.get('session') == Session.EUROPE.value and
                r.get('sma20_falling', False)
            ),
        }
        
        # Periods to test
        self.periods = [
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
    
    def run(self):
        print("=" * 80)
        print("FILTER ORCHESTRATOR")
        print("Testing 9 filter combinations across 12 months")
        print("=" * 80)
        print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Position: ${self.config.margin} margin, {self.config.leverage}x = ${self.config.notional}")
        print(f"TP: {self.config.tp_pct}%, SL: {self.config.sl_pct}%")
        
        # Load all data first
        print("\n" + "=" * 80)
        print("PHASE 1: Loading Data")
        print("=" * 80)
        
        all_dfs = {}
        for period_id, start, end in self.periods:
            print(f"\n  [{period_id}]", end="")
            df = self.loader.load("ETHUSDT", start, end)
            if len(df) > 0:
                df = self.feature_gen.generate(df)
                if 'open_time' in df.columns:
                    df = df.drop_duplicates(subset=['open_time'], keep='first')
                all_dfs[period_id] = df
                print(f" -> {len(df)} bars, {df['base_signal'].sum()} signals")
        
        # Run tests
        print("\n" + "=" * 80)
        print("PHASE 2: Running Filter Tests")
        print("=" * 80)
        
        results_by_filter = {name: [] for name in self.filters.keys()}
        
        for filter_name, filter_func in self.filters.items():
            print(f"\n  Testing: {filter_name}")
            
            for period_id, df in all_dfs.items():
                result = self.engine.run(df, filter_func)
                result.filter_name = filter_name
                results_by_filter[filter_name].append({
                    "period": period_id,
                    "result": result
                })
            
            # Aggregate
            all_results = results_by_filter[filter_name]
            total_trades = sum(r['result'].trades for r in all_results)
            total_wins = sum(r['result'].wins for r in all_results)
            total_pnl = sum(r['result'].total_pnl for r in all_results)
            
            wr = total_wins / total_trades * 100 if total_trades > 0 else 0
            print(f"    -> {total_trades} trades, WR {wr:.1f}%, PnL ${total_pnl:+.2f}")
        
        # Final comparison
        print("\n" + "=" * 80)
        print("PHASE 3: Results Comparison")
        print("=" * 80)
        
        summary = []
        for filter_name in self.filters.keys():
            all_results = results_by_filter[filter_name]
            
            total_trades = sum(r['result'].trades for r in all_results)
            total_wins = sum(r['result'].wins for r in all_results)
            total_pnl = sum(r['result'].total_pnl for r in all_results)
            max_dd = max(r['result'].max_drawdown for r in all_results) if all_results else 0
            
            # Collect all trade PnLs for sharpe
            all_avg_pnls = [r['result'].avg_pnl for r in all_results if r['result'].trades > 0]
            sharpe = np.mean(all_avg_pnls) / np.std(all_avg_pnls) if len(all_avg_pnls) > 1 and np.std(all_avg_pnls) > 0 else 0
            
            wr = total_wins / total_trades * 100 if total_trades > 0 else 0
            avg_pnl = total_pnl / total_trades if total_trades > 0 else 0
            
            # Profit factor
            winning_months = sum(1 for r in all_results if r['result'].total_pnl > 0)
            
            summary.append({
                "filter": filter_name,
                "trades": total_trades,
                "wins": total_wins,
                "wr": wr,
                "pnl": total_pnl,
                "avg_pnl": avg_pnl,
                "max_dd": max_dd,
                "sharpe": sharpe,
                "winning_months": winning_months
            })
        
        # Print comparison table
        print("\n" + "-" * 100)
        print(f"{'Filter':<25} {'Trades':>8} {'Wins':>6} {'WR%':>7} {'PnL':>12} {'Avg':>8} {'MaxDD':>8} {'WinMo':>6}")
        print("-" * 100)
        
        # Sort by PnL
        summary.sort(key=lambda x: -x['pnl'])
        
        for s in summary:
            pnl_str = f"${s['pnl']:+.2f}"
            avg_str = f"${s['avg_pnl']:+.2f}"
            dd_str = f"${s['max_dd']:.2f}"
            print(f"{s['filter']:<25} {s['trades']:>8} {s['wins']:>6} {s['wr']:>6.1f}% {pnl_str:>12} {avg_str:>8} {dd_str:>8} {s['winning_months']:>5}/12")
        
        print("-" * 100)
        
        # Winner
        winner = summary[0]
        print(f"\n{'='*80}")
        print("WINNER")
        print(f"{'='*80}")
        print(f"""
Filter:         {winner['filter']}
Total Trades:   {winner['trades']}
Win Rate:       {winner['wr']:.1f}%
Total PnL:      ${winner['pnl']:+.2f}
Avg PnL/Trade:  ${winner['avg_pnl']:+.2f}
Winning Months: {winner['winning_months']}/12
Max Drawdown:   ${winner['max_dd']:.2f}
""")
        
        # Monthly breakdown for winner
        print(f"\n{'='*80}")
        print(f"MONTHLY BREAKDOWN: {winner['filter']}")
        print(f"{'='*80}")
        print(f"\n{'Month':<10} {'Trades':>8} {'Wins':>6} {'WR%':>7} {'PnL':>12}")
        print("-" * 50)
        
        winner_results = results_by_filter[winner['filter']]
        cumulative = 0
        for r in winner_results:
            res = r['result']
            cumulative += res.total_pnl
            wr = res.wins / res.trades * 100 if res.trades > 0 else 0
            status = "[+]" if res.total_pnl > 0 else "[-]"
            print(f"{r['period']:<10} {res.trades:>8} {res.wins:>6} {wr:>6.1f}% ${res.total_pnl:>+10.2f} {status}")
        
        print("-" * 50)
        print(f"{'TOTAL':<10} {winner['trades']:>8} {winner['wins']:>6} {winner['wr']:>6.1f}% ${winner['pnl']:>+10.2f}")
        
        # Save results
        run_dir = Path("c:/crypto_ml_cursor_pack/runs") / f"orchestrator_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        run_dir.mkdir(parents=True, exist_ok=True)
        
        # Save summary
        pd.DataFrame(summary).to_csv(run_dir / "filter_comparison.csv", index=False)
        
        # Save detailed results
        detailed = []
        for filter_name, results in results_by_filter.items():
            for r in results:
                detailed.append({
                    "filter": filter_name,
                    "period": r['period'],
                    "trades": r['result'].trades,
                    "wins": r['result'].wins,
                    "win_rate": r['result'].win_rate,
                    "pnl": r['result'].total_pnl,
                    "avg_pnl": r['result'].avg_pnl,
                    "max_dd": r['result'].max_drawdown
                })
        
        pd.DataFrame(detailed).to_csv(run_dir / "detailed_results.csv", index=False)
        
        print(f"\nResults saved to: {run_dir}")
        print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        return summary


def main():
    orchestrator = FilterOrchestrator()
    orchestrator.run()


if __name__ == "__main__":
    main()
