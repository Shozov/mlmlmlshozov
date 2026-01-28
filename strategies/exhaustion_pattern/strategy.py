"""
Exhaustion Pattern Strategy
===========================
Шорт ETH при "истощении" восходящего движения.

Условия входа (SHORT):
- RSI(14) > 75 (экстремальная перекупленность)
- Momentum Score >= 0.5 (замедление импульса)
- Сессия: 00:00-08:00 UTC (Asia)

Признаки истощения:
- Тело свечи меньше среднего на 30%
- Тени больше среднего на 30%
- Объём ниже среднего на 20%

Параметры:
- TP: 2.0-3.0%, SL: 1.0%
- Плечо: 50x, Маржа: $10

Результат: Win Rate 46.7%, PnL +$405, 100% надёжность (4/4 периодов)
ЛУЧШАЯ СТРАТЕГИЯ ПО НАДЁЖНОСТИ!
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
    tp_pct: float = 2.0  # Лучший баланс для Exhaustion
    sl_pct: float = 1.0
    
    # Fees
    taker_fee: float = 0.0004
    slippage_bps: float = 5
    
    # Сигнал
    rsi_period: int = 14
    rsi_threshold: float = 75.0  # Экстремальная перекупленность
    momentum_threshold: float = 0.5  # Минимум 2 из 3 признаков истощения
    momentum_lookback: int = 20  # Период для средних значений
    
    # Коэффициенты истощения
    body_ratio: float = 0.7   # Тело < 70% от среднего
    shadow_ratio: float = 1.3  # Тени > 130% от среднего
    volume_ratio: float = 0.8  # Объём < 80% от среднего
    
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
    momentum_score: float
    exhaustion_factors: str  # Какие факторы сработали
    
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
    """Генерация фичей для стратегии Exhaustion"""
    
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
        
        # Компоненты свечи
        df['body'] = (df['close'] - df['open']).abs()
        df['shadow'] = (df['high'] - df['low']) - df['body']
        df['upper_shadow'] = df['high'] - df[['open', 'close']].max(axis=1)
        df['lower_shadow'] = df[['open', 'close']].min(axis=1) - df['low']
        
        # Средние значения
        lookback = self.config.momentum_lookback
        df['body_ma'] = df['body'].rolling(lookback).mean()
        df['shadow_ma'] = df['shadow'].rolling(lookback).mean()
        df['volume_ma'] = df['volume'].rolling(lookback).mean()
        
        # Факторы истощения
        df['small_body'] = df['body'] < (df['body_ma'] * self.config.body_ratio)
        df['large_shadow'] = df['shadow'] > (df['shadow_ma'] * self.config.shadow_ratio)
        df['low_volume'] = df['volume'] < (df['volume_ma'] * self.config.volume_ratio)
        
        # Momentum Score (взвешенная сумма факторов)
        df['momentum_score'] = (
            df['small_body'].astype(float) * 0.4 +
            df['large_shadow'].astype(float) * 0.3 +
            df['low_volume'].astype(float) * 0.3
        )
        
        # Строка с активными факторами
        df['exhaustion_factors'] = df.apply(
            lambda row: '+'.join([
                'B' if row['small_body'] else '',
                'S' if row['large_shadow'] else '',
                'V' if row['low_volume'] else ''
            ]).strip('+'),
            axis=1
        )
        
        # Сигнал Exhaustion:
        # 1. RSI > 75 (экстремальная перекупленность)
        # 2. Momentum Score >= 0.5 (минимум 2 из 3 факторов)
        df['signal'] = (
            (df['rsi'] > self.config.rsi_threshold) &
            (df['momentum_score'] >= self.config.momentum_threshold) &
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
        entry_momentum = 0.0
        entry_factors = ""
        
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
                        momentum_score=round(entry_momentum, 2),
                        exhaustion_factors=entry_factors
                    )
                    trades.append(trade)
                    
                    if verbose:
                        status = "✅" if trade.is_win else "❌"
                        print(f"  {status} {trade.entry_time[:10]} | "
                              f"RSI:{trade.rsi_at_entry} | "
                              f"Mom:{trade.momentum_score:.1f} | "
                              f"[{trade.exhaustion_factors}] | "
                              f"{trade.exit_reason} | ${trade.pnl_usd:+.2f}")
                    
                    in_position = False
            
            # Проверка входа
            if not in_position and row.get('signal', False):
                entry_price = next_row['open']
                entry_time = str(next_row['datetime'])[:19]
                entry_rsi = row['rsi']
                entry_momentum = row['momentum_score']
                entry_factors = row['exhaustion_factors']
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
                "profit_factor": 0,
                "avg_momentum": 0
            }
        
        wins = [t for t in trades if t.is_win]
        losses = [t for t in trades if not t.is_win]
        total_pnl = sum(t.pnl_usd for t in trades)
        avg_momentum = sum(t.momentum_score for t in trades) / len(trades)
        
        # Profit Factor
        gross_profit = sum(t.pnl_usd for t in wins) if wins else 0
        gross_loss = abs(sum(t.pnl_usd for t in losses)) if losses else 1
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0
        
        # Анализ факторов
        factor_counts = {'B': 0, 'S': 0, 'V': 0}
        for t in trades:
            if 'B' in t.exhaustion_factors:
                factor_counts['B'] += 1
            if 'S' in t.exhaustion_factors:
                factor_counts['S'] += 1
            if 'V' in t.exhaustion_factors:
                factor_counts['V'] += 1
        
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
            "avg_momentum": round(avg_momentum, 2),
            "factor_body": factor_counts['B'],
            "factor_shadow": factor_counts['S'],
            "factor_volume": factor_counts['V']
        }
    
    def print_summary(self, trades: List[Trade], period: str = ""):
        """Вывести сводку в консоль"""
        s = self.summary(trades, period)
        
        print(f"""
{'='*60}
EXHAUSTION PATTERN RESULTS: {period}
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
Exhaustion Analysis:
  Avg Momentum:  {s['avg_momentum']:.2f}
  Small Body:    {s['factor_body']} trades
  Large Shadow:  {s['factor_shadow']} trades
  Low Volume:    {s['factor_volume']} trades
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
    parser = argparse.ArgumentParser(description='Exhaustion Pattern Strategy')
    parser.add_argument('--start', type=str, default='2024-01-01',
                        help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end', type=str, default='2024-01-31',
                        help='End date (YYYY-MM-DD)')
    parser.add_argument('--tp', type=float, default=2.0,
                        help='Take Profit percentage (default: 2.0)')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Show each trade')
    parser.add_argument('--save', type=str, default=None,
                        help='Save trades to CSV file')
    args = parser.parse_args()
    
    print("=" * 60)
    print("EXHAUSTION PATTERN STRATEGY")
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
  RSI:          > {config.rsi_threshold} (extreme overbought)
  Momentum:     >= {config.momentum_threshold} (2+ exhaustion factors)
  Session:      {config.session_start}:00 - {config.session_end}:00 UTC (Asia)
  
Exhaustion Factors:
  [B] Small Body:   < {config.body_ratio*100:.0f}% of avg
  [S] Large Shadow: > {config.shadow_ratio*100:.0f}% of avg
  [V] Low Volume:   < {config.volume_ratio*100:.0f}% of avg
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
    
    signals_count = df['signal'].sum()
    print(f"  Found {signals_count} exhaustion signals")
    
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
