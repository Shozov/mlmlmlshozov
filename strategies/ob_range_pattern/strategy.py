"""
OB Range Pattern Strategy
=========================
Шорт ETH при перекупленности в боковом рынке (range-bound).

Условия входа (SHORT):
- ATR(14)/ATR(50) < 0.85 (низкая волатильность)
- Close > BB Upper (1.5σ) (у верхней границы)
- RSI(14) > 70 (перекупленность)
- ADX(14) < 25 (слабый тренд)
- Сессия: 00:00-08:00 UTC (Asia)

Параметры:
- TP: 3.0%, SL: 1.0%
- Плечо: 50x, Маржа: $10

Результат: Win Rate 37-50%, PnL +$296, PF 1.99
ВНИМАНИЕ: Работает только в 50% периодов (в боковике)!
"""

import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import time
import requests
import json
import argparse
from typing import List, Optional
from dataclasses import dataclass, asdict


# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class StrategyConfig:
    """Параметры стратегии"""
    # Позиция
    margin: float = 10.0
    leverage: int = 50
    
    # Risk Management
    tp_pct: float = 3.0
    sl_pct: float = 1.0
    
    # Fees
    taker_fee: float = 0.0004
    slippage_bps: float = 5
    
    # Сигнал
    rsi_period: int = 14
    rsi_threshold: float = 70.0
    bb_period: int = 20
    bb_std: float = 1.5  # Стандартных отклонений для BB
    atr_fast: int = 14
    atr_slow: int = 50
    atr_ratio_max: float = 0.85  # Максимальный ATR ratio для боковика
    adx_period: int = 14
    adx_max: float = 25.0  # Максимальный ADX (слабый тренд)
    
    # Сессии (UTC hours)
    session_start: int = 0   # 00:00 UTC
    session_end: int = 8     # 08:00 UTC (Asia session)
    
    @property
    def notional(self) -> float:
        return self.margin * self.leverage
    
    @property
    def total_fee_pct(self) -> float:
        return (self.taker_fee * 2 + self.slippage_bps / 10000) * 100


@dataclass
class Trade:
    """Результат сделки"""
    entry_time: str
    entry_price: float
    exit_time: str
    exit_price: float
    pnl_usd: float
    pnl_pct: float
    exit_reason: str  # "TP" or "SL"
    rsi_at_entry: float
    atr_ratio: float  # ATR14/ATR50 при входе
    adx_at_entry: float
    
    @property
    def is_win(self) -> bool:
        return self.pnl_usd > 0


# ============================================================================
# DATA LOADER
# ============================================================================

class DataLoader:
    """Загрузка данных с Binance Futures"""
    
    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def load(self, symbol: str, start: str, end: str, 
             verbose: bool = True) -> pd.DataFrame:
        """Загрузить данные (из кэша или API)"""
        cache_file = self.cache_dir / f"{symbol}_1m_{start}_{end}.parquet"
        
        if cache_file.exists():
            if verbose:
                print(f"  [cache] {symbol} {start} to {end}")
            df = pd.read_parquet(cache_file)
            return self._normalize(df)
        
        if verbose:
            print(f"  [download] {symbol} {start} to {end}...", end=" ", flush=True)
        
        df = self._download(symbol, pd.Timestamp(start), pd.Timestamp(end))
        
        if len(df) > 0:
            df.to_parquet(cache_file)
            if verbose:
                print(f"{len(df)} bars")
        else:
            if verbose:
                print("FAILED")
        
        return df
    
    def _normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        """Нормализация колонок"""
        if 'timestamp' not in df.columns and isinstance(df.index, pd.DatetimeIndex):
            df = df.reset_index()
            df.rename(columns={'index': 'timestamp'}, inplace=True)
        return df
    
    def _download(self, symbol: str, start: pd.Timestamp, 
                  end: pd.Timestamp) -> pd.DataFrame:
        """Скачать с Binance API"""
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
                data = response.json()
                
                if not data or isinstance(data, dict):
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
        for col in ['open', 'high', 'low', 'close', 'volume']:
            df[col] = df[col].astype(float)
        
        return df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]


# ============================================================================
# FEATURE GENERATOR
# ============================================================================

class FeatureGenerator:
    """Генерация фичей для стратегии OB Range"""
    
    def __init__(self, config: StrategyConfig):
        self.config = config
    
    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Добавить все необходимые фичи"""
        df = df.copy()
        
        # Время
        df['datetime'] = pd.to_datetime(df['timestamp'], utc=True)
        df['hour'] = df['datetime'].dt.hour
        df['date'] = df['datetime'].dt.date.astype(str)
        
        # Фильтр сессии (Asia)
        df['valid_session'] = df['hour'].apply(
            lambda h: self.config.session_start <= h < self.config.session_end
        )
        
        # RSI
        df['rsi'] = self._calc_rsi(df['close'], self.config.rsi_period)
        
        # Bollinger Bands
        df['bb_mid'] = df['close'].rolling(self.config.bb_period).mean()
        df['bb_std'] = df['close'].rolling(self.config.bb_period).std()
        df['bb_upper'] = df['bb_mid'] + self.config.bb_std * df['bb_std']
        df['bb_lower'] = df['bb_mid'] - self.config.bb_std * df['bb_std']
        
        # ATR
        df['tr'] = self._calc_true_range(df)
        df['atr_fast'] = df['tr'].rolling(self.config.atr_fast).mean()
        df['atr_slow'] = df['tr'].rolling(self.config.atr_slow).mean()
        df['atr_ratio'] = df['atr_fast'] / df['atr_slow'].replace(0, np.nan)
        
        # ADX
        df['adx'] = self._calc_adx(df, self.config.adx_period)
        
        # Режим рынка
        df['is_range_market'] = (
            (df['atr_ratio'] < self.config.atr_ratio_max) &
            (df['adx'] < self.config.adx_max)
        )
        
        # Сигнал OB Range:
        # 1. Низкая волатильность (ATR ratio < 0.85)
        # 2. Цена у верхней границы (close > BB upper)
        # 3. Перекупленность (RSI > 70)
        # 4. Слабый тренд (ADX < 25)
        df['signal'] = (
            df['is_range_market'] &
            (df['close'] > df['bb_upper']) &
            (df['rsi'] > self.config.rsi_threshold) &
            df['valid_session']
        )
        
        return df
    
    def _calc_rsi(self, prices: pd.Series, period: int) -> pd.Series:
        """Расчёт RSI"""
        delta = prices.diff()
        gain = delta.where(delta > 0, 0).rolling(period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
        rs = gain / loss.replace(0, np.nan)
        return 100 - (100 / (1 + rs))
    
    def _calc_true_range(self, df: pd.DataFrame) -> pd.Series:
        """Расчёт True Range"""
        high_low = df['high'] - df['low']
        high_close = (df['high'] - df['close'].shift()).abs()
        low_close = (df['low'] - df['close'].shift()).abs()
        return pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    
    def _calc_adx(self, df: pd.DataFrame, period: int) -> pd.Series:
        """Расчёт ADX (Average Directional Index)"""
        # +DM и -DM
        plus_dm = df['high'].diff()
        minus_dm = -df['low'].diff()
        
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
        
        # TR
        tr = self._calc_true_range(df)
        
        # Smoothed indicators
        atr = tr.rolling(period).mean()
        plus_di = 100 * (plus_dm.rolling(period).mean() / atr.replace(0, np.nan))
        minus_di = 100 * (minus_dm.rolling(period).mean() / atr.replace(0, np.nan))
        
        # DX и ADX
        dx = 100 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
        adx = dx.rolling(period).mean()
        
        return adx


# ============================================================================
# BACKTESTER
# ============================================================================

class Backtester:
    """Бэктест стратегии"""
    
    def __init__(self, config: StrategyConfig):
        self.config = config
    
    def run(self, df: pd.DataFrame, verbose: bool = False) -> List[Trade]:
        """Запустить бэктест"""
        trades = []
        in_position = False
        entry_price = 0.0
        entry_time = ""
        entry_rsi = 0.0
        entry_atr_ratio = 0.0
        entry_adx = 0.0
        
        for i in range(len(df) - 1):
            row = df.iloc[i]
            next_row = df.iloc[i + 1]
            
            # Проверка выхода
            if in_position:
                sl_price = entry_price * (1 + self.config.sl_pct / 100)
                tp_price = entry_price * (1 - self.config.tp_pct / 100)
                
                exit_price = None
                exit_reason = None
                
                # SL проверяется первым (консервативно)
                if next_row['high'] >= sl_price:
                    exit_price = sl_price
                    exit_reason = "SL"
                elif next_row['low'] <= tp_price:
                    exit_price = tp_price
                    exit_reason = "TP"
                
                if exit_price is not None:
                    pnl_pct = (entry_price - exit_price) / entry_price * 100
                    pnl_pct -= self.config.total_fee_pct
                    pnl_usd = pnl_pct / 100 * self.config.notional
                    
                    trade = Trade(
                        entry_time=entry_time,
                        entry_price=entry_price,
                        exit_time=str(next_row['datetime'])[:19],
                        exit_price=exit_price,
                        pnl_usd=round(pnl_usd, 2),
                        pnl_pct=round(pnl_pct, 3),
                        exit_reason=exit_reason,
                        rsi_at_entry=round(entry_rsi, 1),
                        atr_ratio=round(entry_atr_ratio, 3),
                        adx_at_entry=round(entry_adx, 1)
                    )
                    trades.append(trade)
                    
                    if verbose:
                        status = "✅" if trade.is_win else "❌"
                        print(f"  {status} {trade.entry_time[:10]} | "
                              f"RSI:{trade.rsi_at_entry} | "
                              f"ATR:{trade.atr_ratio:.2f} | "
                              f"ADX:{trade.adx_at_entry:.0f} | "
                              f"{trade.exit_reason} | ${trade.pnl_usd:+.2f}")
                    
                    in_position = False
            
            # Проверка входа
            if not in_position and row.get('signal', False):
                entry_price = next_row['open']
                entry_time = str(next_row['datetime'])[:19]
                entry_rsi = row['rsi']
                entry_atr_ratio = row['atr_ratio']
                entry_adx = row['adx']
                in_position = True
        
        return trades


# ============================================================================
# REPORTING
# ============================================================================

class Reporter:
    """Генерация отчётов"""
    
    def __init__(self, config: StrategyConfig):
        self.config = config
    
    def summary(self, trades: List[Trade], period: str = "") -> dict:
        """Сводка по сделкам"""
        if not trades:
            return {
                "period": period,
                "trades": 0,
                "wins": 0,
                "win_rate": 0,
                "total_pnl": 0,
                "avg_pnl": 0,
                "max_win": 0,
                "max_loss": 0,
                "avg_atr_ratio": 0,
                "avg_adx": 0
            }
        
        wins = [t for t in trades if t.is_win]
        losses = [t for t in trades if not t.is_win]
        total_pnl = sum(t.pnl_usd for t in trades)
        avg_atr = sum(t.atr_ratio for t in trades) / len(trades)
        avg_adx = sum(t.adx_at_entry for t in trades) / len(trades)
        
        # Profit Factor
        gross_profit = sum(t.pnl_usd for t in wins) if wins else 0
        gross_loss = abs(sum(t.pnl_usd for t in losses)) if losses else 1
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0
        
        return {
            "period": period,
            "trades": len(trades),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate": round(len(wins) / len(trades) * 100, 1),
            "total_pnl": round(total_pnl, 2),
            "avg_pnl": round(total_pnl / len(trades), 2),
            "max_win": round(max(t.pnl_usd for t in trades), 2),
            "max_loss": round(min(t.pnl_usd for t in trades), 2),
            "profit_factor": round(profit_factor, 2),
            "avg_atr_ratio": round(avg_atr, 3),
            "avg_adx": round(avg_adx, 1)
        }
    
    def print_summary(self, trades: List[Trade], period: str = ""):
        """Вывести сводку в консоль"""
        s = self.summary(trades, period)
        
        print(f"""
{'='*60}
OB RANGE PATTERN RESULTS: {period}
{'='*60}
Trades:          {s['trades']}
Wins:            {s['wins']} ({s['win_rate']}%)
Losses:          {s['losses']}
{'─'*60}
Total PnL:       ${s['total_pnl']:+.2f}
Avg PnL:         ${s['avg_pnl']:+.2f}
Max Win:         ${s['max_win']:+.2f}
Max Loss:        ${s['max_loss']:.2f}
Profit Factor:   {s['profit_factor']}
{'─'*60}
Market Conditions:
  Avg ATR Ratio: {s['avg_atr_ratio']:.3f} (< 0.85 = range)
  Avg ADX:       {s['avg_adx']:.1f} (< 25 = weak trend)
{'='*60}
""")
    
    def save_trades(self, trades: List[Trade], filepath: Path):
        """Сохранить сделки в CSV"""
        rows = [asdict(t) for t in trades]
        df = pd.DataFrame(rows)
        df.to_csv(filepath, index=False)
        print(f"Trades saved to: {filepath}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='OB Range Pattern Strategy')
    parser.add_argument('--start', type=str, default='2024-01-01',
                        help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end', type=str, default='2024-01-31',
                        help='End date (YYYY-MM-DD)')
    parser.add_argument('--tp', type=float, default=3.0,
                        help='Take Profit percentage (default: 3.0)')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Show each trade')
    parser.add_argument('--save', type=str, default=None,
                        help='Save trades to CSV file')
    args = parser.parse_args()
    
    print("=" * 60)
    print("OB RANGE PATTERN STRATEGY")
    print("=" * 60)
    print(f"Period: {args.start} to {args.end}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Инициализация
    config = StrategyConfig()
    config.tp_pct = args.tp
    
    data_dir = Path(__file__).parent.parent.parent / "dataset"
    loader = DataLoader(data_dir)
    features = FeatureGenerator(config)
    backtester = Backtester(config)
    reporter = Reporter(config)
    
    # Вывод конфигурации
    print(f"""
Configuration:
  Margin:       ${config.margin}
  Leverage:     {config.leverage}x
  Position:     ${config.notional}
  TP/SL:        {config.tp_pct}% / {config.sl_pct}%
  
Signal Conditions:
  RSI:          > {config.rsi_threshold}
  ATR Ratio:    < {config.atr_ratio_max} (range market)
  ADX:          < {config.adx_max} (weak trend)
  BB Std:       {config.bb_std}σ
  Session:      {config.session_start}:00 - {config.session_end}:00 UTC (Asia)
  
⚠️  WARNING: This strategy works only in RANGE markets!
""")
    
    # Загрузка данных
    print("Loading data...")
    df = loader.load("ETHUSDT", args.start, args.end)
    
    if len(df) == 0:
        print("ERROR: No data loaded")
        return
    
    print(f"  Loaded {len(df)} bars")
    
    # Генерация фичей
    print("Generating features...")
    df = features.generate(df)
    df = df.drop_duplicates(subset=['timestamp'], keep='first')
    
    # Статистика по режиму рынка
    range_bars = df['is_range_market'].sum()
    total_bars = len(df)
    range_pct = range_bars / total_bars * 100
    print(f"  Range market: {range_bars}/{total_bars} bars ({range_pct:.1f}%)")
    
    signals_count = df['signal'].sum()
    print(f"  Found {signals_count} signals")
    
    if range_pct < 30:
        print(f"\n⚠️  WARNING: Low range market percentage ({range_pct:.1f}%)")
        print("    This period may not be suitable for OB Range strategy!")
    
    # Бэктест
    print("\nRunning backtest...")
    trades = backtester.run(df, verbose=args.verbose)
    
    # Результаты
    reporter.print_summary(trades, f"{args.start} to {args.end}")
    
    # Сохранение
    if args.save:
        reporter.save_trades(trades, Path(args.save))
    
    print(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    return trades


if __name__ == "__main__":
    main()
