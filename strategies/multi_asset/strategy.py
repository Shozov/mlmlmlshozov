"""
Multi-Asset Strategy
====================
Диверсифицированная торговля ETH + BTC на основе Exhaustion Pattern.

Инструменты: ETHUSDT, BTCUSDT Perpetual

Условия входа (SHORT):
- RSI(14) > 75 (перекупленность)
- Close < SMA(50) (нисходящий тренд)
- Momentum Score >= 0.5 (замедление импульса)
- Сессия: 00:00-16:00 UTC (Asia + Europe)

Параметры:
- TP: 3.0%, SL: 1.0%
- Плечо: 50x, Маржа: $10 на актив

Результат: 83 сделки, Win Rate 31%, PnL +$51
СТАТУС: Экспериментальная — требует дополнительной валидации
"""

import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import time
import requests
import json
import argparse
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict


# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class StrategyConfig:
    """Параметры стратегии"""
    # Активы
    symbols: tuple = ("ETHUSDT", "BTCUSDT")
    
    # Позиция (на каждый актив)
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
    rsi_threshold: float = 75.0
    sma_period: int = 50
    momentum_threshold: float = 0.5
    
    # Направление
    short_only: bool = True  # Рекомендуется только SHORT
    
    # Сессии (UTC hours)
    session_start: int = 0   # 00:00 UTC
    session_end: int = 16    # 16:00 UTC
    
    @property
    def notional(self) -> float:
        return self.margin * self.leverage
    
    @property
    def total_fee_pct(self) -> float:
        return (self.taker_fee * 2 + self.slippage_bps / 10000) * 100


@dataclass
class Trade:
    """Результат сделки"""
    symbol: str
    direction: str  # "SHORT" or "LONG"
    entry_time: str
    entry_price: float
    exit_time: str
    exit_price: float
    pnl_usd: float
    pnl_pct: float
    exit_reason: str
    rsi_at_entry: float
    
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
    """Генерация фичей для стратегии"""
    
    def __init__(self, config: StrategyConfig):
        self.config = config
    
    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Добавить все необходимые фичи"""
        df = df.copy()
        
        # Время
        df['datetime'] = pd.to_datetime(df['timestamp'], utc=True)
        df['hour'] = df['datetime'].dt.hour
        
        # Фильтр сессии
        df['valid_session'] = df['hour'].apply(
            lambda h: self.config.session_start <= h < self.config.session_end
        )
        
        # RSI
        df['rsi'] = self._calc_rsi(df['close'], self.config.rsi_period)
        
        # SMA
        df['sma'] = df['close'].rolling(self.config.sma_period).mean()
        
        # Momentum Score
        df['momentum_score'] = self._calc_momentum_score(df)
        
        # Сигнал SHORT
        df['signal_short'] = (
            (df['rsi'] > self.config.rsi_threshold) &
            (df['close'] < df['sma']) &
            (df['momentum_score'] >= self.config.momentum_threshold) &
            (df['valid_session'])
        )
        
        # Сигнал LONG (RSI < 25 + uptrend) — слабый, но для полноты
        df['signal_long'] = (
            (df['rsi'] < 25) &
            (df['close'] > df['sma']) &
            (df['momentum_score'] >= self.config.momentum_threshold) &
            (df['valid_session'])
        )
        
        return df
    
    def _calc_rsi(self, prices: pd.Series, period: int) -> pd.Series:
        """Расчёт RSI"""
        delta = prices.diff()
        gain = delta.where(delta > 0, 0).rolling(period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
        rs = gain / loss.replace(0, np.nan)
        return 100 - (100 / (1 + rs))
    
    def _calc_momentum_score(self, df: pd.DataFrame) -> pd.Series:
        """Momentum Score"""
        body = (df['close'] - df['open']).abs()
        shadow = (df['high'] - df['low']) - body
        
        body_ma = body.rolling(20).mean()
        shadow_ma = shadow.rolling(20).mean()
        volume_ma = df['volume'].rolling(20).mean()
        
        score = (
            (body < body_ma * 0.7).astype(float) * 0.4 +
            (shadow > shadow_ma * 1.3).astype(float) * 0.3 +
            (df['volume'] < volume_ma * 0.8).astype(float) * 0.3
        )
        
        return score


# ============================================================================
# BACKTESTER
# ============================================================================

class Backtester:
    """Бэктест стратегии для одного актива"""
    
    def __init__(self, config: StrategyConfig):
        self.config = config
    
    def run(self, df: pd.DataFrame, symbol: str, 
            verbose: bool = False) -> List[Trade]:
        """Запустить бэктест"""
        trades = []
        
        # SHORT trades
        short_trades = self._run_direction(df, symbol, "SHORT", verbose)
        trades.extend(short_trades)
        
        # LONG trades (если не только SHORT)
        if not self.config.short_only:
            long_trades = self._run_direction(df, symbol, "LONG", verbose)
            trades.extend(long_trades)
        
        return trades
    
    def _run_direction(self, df: pd.DataFrame, symbol: str, 
                       direction: str, verbose: bool) -> List[Trade]:
        """Бэктест для одного направления"""
        trades = []
        in_position = False
        entry_price = 0.0
        entry_time = ""
        entry_rsi = 0.0
        
        signal_col = 'signal_short' if direction == "SHORT" else 'signal_long'
        
        for i in range(len(df) - 1):
            row = df.iloc[i]
            next_row = df.iloc[i + 1]
            
            # Проверка выхода
            if in_position:
                if direction == "SHORT":
                    sl_price = entry_price * (1 + self.config.sl_pct / 100)
                    tp_price = entry_price * (1 - self.config.tp_pct / 100)
                    
                    exit_price = None
                    exit_reason = None
                    
                    if next_row['high'] >= sl_price:
                        exit_price = sl_price
                        exit_reason = "SL"
                    elif next_row['low'] <= tp_price:
                        exit_price = tp_price
                        exit_reason = "TP"
                    
                    if exit_price:
                        pnl_pct = (entry_price - exit_price) / entry_price * 100
                else:  # LONG
                    sl_price = entry_price * (1 - self.config.sl_pct / 100)
                    tp_price = entry_price * (1 + self.config.tp_pct / 100)
                    
                    exit_price = None
                    exit_reason = None
                    
                    if next_row['low'] <= sl_price:
                        exit_price = sl_price
                        exit_reason = "SL"
                    elif next_row['high'] >= tp_price:
                        exit_price = tp_price
                        exit_reason = "TP"
                    
                    if exit_price:
                        pnl_pct = (exit_price - entry_price) / entry_price * 100
                
                if exit_price is not None:
                    pnl_pct -= self.config.total_fee_pct
                    pnl_usd = pnl_pct / 100 * self.config.notional
                    
                    trade = Trade(
                        symbol=symbol,
                        direction=direction,
                        entry_time=entry_time,
                        entry_price=entry_price,
                        exit_time=str(next_row['datetime'])[:19],
                        exit_price=exit_price,
                        pnl_usd=round(pnl_usd, 2),
                        pnl_pct=round(pnl_pct, 3),
                        exit_reason=exit_reason,
                        rsi_at_entry=round(entry_rsi, 1)
                    )
                    trades.append(trade)
                    
                    if verbose:
                        status = "✅" if trade.is_win else "❌"
                        print(f"  {status} {symbol[:3]} {direction} | "
                              f"{trade.entry_time[:10]} | "
                              f"RSI:{trade.rsi_at_entry} | "
                              f"{trade.exit_reason} | ${trade.pnl_usd:+.2f}")
                    
                    in_position = False
            
            # Проверка входа
            if not in_position and row.get(signal_col, False):
                entry_price = next_row['open']
                entry_time = str(next_row['datetime'])[:19]
                entry_rsi = row['rsi']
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
        """Сводка по всем сделкам"""
        if not trades:
            return {"period": period, "trades": 0}
        
        wins = [t for t in trades if t.is_win]
        total_pnl = sum(t.pnl_usd for t in trades)
        
        # По активам
        eth_trades = [t for t in trades if 'ETH' in t.symbol]
        btc_trades = [t for t in trades if 'BTC' in t.symbol]
        
        # По направлениям
        short_trades = [t for t in trades if t.direction == "SHORT"]
        long_trades = [t for t in trades if t.direction == "LONG"]
        
        return {
            "period": period,
            "trades": len(trades),
            "wins": len(wins),
            "win_rate": round(len(wins) / len(trades) * 100, 1),
            "total_pnl": round(total_pnl, 2),
            "avg_pnl": round(total_pnl / len(trades), 2),
            "eth_trades": len(eth_trades),
            "eth_pnl": round(sum(t.pnl_usd for t in eth_trades), 2),
            "btc_trades": len(btc_trades),
            "btc_pnl": round(sum(t.pnl_usd for t in btc_trades), 2),
            "short_trades": len(short_trades),
            "short_pnl": round(sum(t.pnl_usd for t in short_trades), 2),
            "long_trades": len(long_trades),
            "long_pnl": round(sum(t.pnl_usd for t in long_trades), 2),
        }
    
    def print_summary(self, trades: List[Trade], period: str = ""):
        """Вывести сводку"""
        s = self.summary(trades, period)
        
        print(f"""
{'='*60}
MULTI-ASSET STRATEGY RESULTS: {period}
{'='*60}
Total Trades:    {s['trades']}
Wins:            {s['wins']} ({s['win_rate']}%)
{'─'*60}
Total PnL:       ${s['total_pnl']:+.2f}
Avg PnL:         ${s['avg_pnl']:+.2f}
{'─'*60}
By Asset:
  ETH:           {s['eth_trades']} trades, ${s['eth_pnl']:+.2f}
  BTC:           {s['btc_trades']} trades, ${s['btc_pnl']:+.2f}
{'─'*60}
By Direction:
  SHORT:         {s['short_trades']} trades, ${s['short_pnl']:+.2f}
  LONG:          {s['long_trades']} trades, ${s['long_pnl']:+.2f}
{'='*60}
""")
    
    def save_trades(self, trades: List[Trade], filepath: Path):
        """Сохранить сделки"""
        rows = [asdict(t) for t in trades]
        df = pd.DataFrame(rows)
        df.to_csv(filepath, index=False)
        print(f"Trades saved to: {filepath}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Multi-Asset Strategy (ETH + BTC)')
    parser.add_argument('--start', type=str, default='2024-01-01',
                        help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end', type=str, default='2024-06-30',
                        help='End date (YYYY-MM-DD)')
    parser.add_argument('--short-only', action='store_true', default=True,
                        help='Only SHORT signals (recommended)')
    parser.add_argument('--both', action='store_true',
                        help='Both SHORT and LONG signals')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Show each trade')
    parser.add_argument('--save', type=str, default=None,
                        help='Save trades to CSV file')
    args = parser.parse_args()
    
    print("=" * 60)
    print("MULTI-ASSET STRATEGY (ETH + BTC)")
    print("=" * 60)
    print(f"Period: {args.start} to {args.end}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Инициализация
    config = StrategyConfig()
    if args.both:
        config.short_only = False
    
    data_dir = Path(__file__).parent.parent.parent / "dataset"
    loader = DataLoader(data_dir)
    features = FeatureGenerator(config)
    backtester = Backtester(config)
    reporter = Reporter(config)
    
    direction_str = "SHORT only" if config.short_only else "SHORT + LONG"
    
    # Вывод конфигурации
    print(f"""
Configuration:
  Assets:       {', '.join(config.symbols)}
  Direction:    {direction_str}
  Margin/asset: ${config.margin}
  Leverage:     {config.leverage}x
  TP/SL:        {config.tp_pct}% / {config.sl_pct}%
  Session:      {config.session_start}:00 - {config.session_end}:00 UTC
""")
    
    all_trades = []
    
    # Загрузка и обработка каждого актива
    for symbol in config.symbols:
        print(f"\n--- Processing {symbol} ---")
        
        # Загрузка данных
        print("Loading data...")
        df = loader.load(symbol, args.start, args.end)
        
        if len(df) == 0:
            print(f"ERROR: No data for {symbol}")
            continue
        
        print(f"  Loaded {len(df)} bars")
        
        # Генерация фичей
        print("Generating features...")
        df = features.generate(df)
        df = df.drop_duplicates(subset=['timestamp'], keep='first')
        
        short_signals = df['signal_short'].sum()
        long_signals = df['signal_long'].sum() if not config.short_only else 0
        print(f"  Signals: {short_signals} SHORT, {long_signals} LONG")
        
        # Бэктест
        print("Running backtest...")
        trades = backtester.run(df, symbol, verbose=args.verbose)
        all_trades.extend(trades)
        print(f"  Completed: {len(trades)} trades")
    
    # Итоговые результаты
    print("\n")
    reporter.print_summary(all_trades, f"{args.start} to {args.end}")
    
    # Сохранение
    if args.save:
        reporter.save_trades(all_trades, Path(args.save))
    
    print(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    return all_trades


if __name__ == "__main__":
    main()
