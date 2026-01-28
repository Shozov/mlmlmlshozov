"""
March 2025 Comprehensive Backtest
=================================
Objective analysis of "top" crypto strategies.

Conditions:
- Period: March 2025 (2025-03-01 to 2025-03-31)
- Margin: $10, Leverage: 50x
- BingX fees: Taker 0.05% (entry + exit)
- Liquidation considered
- One trade per strategy (no new entry while in position)

Author: AI Assistant
Date: 27.01.2026
"""

import sys
import io

# Fix Windows console encoding
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import argparse
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import time
import requests
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict, field
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class BacktestConfig:
    """Конфигурация бэктеста"""
    # Период
    start_date: str = "2025-03-01"
    end_date: str = "2025-03-31"
    
    # Позиция
    margin: float = 10.0           # $10 маржа
    leverage: int = 50              # 50x плечо
    
    # BingX комиссии (Perpetual Futures)
    maker_fee: float = 0.0002      # 0.02%
    taker_fee: float = 0.0005      # 0.05%
    slippage_bps: float = 5        # 5 basis points
    
    # Ликвидация
    maintenance_margin_rate: float = 0.004  # 0.4% MMR для BingX
    
    @property
    def notional(self) -> float:
        """Номинальный размер позиции"""
        return self.margin * self.leverage  # $500
    
    @property
    def total_fee_pct(self) -> float:
        """Общая комиссия за сделку (вход + выход)"""
        return (self.taker_fee * 2 + self.slippage_bps / 10000) * 100
    
    @property
    def liquidation_threshold_pct(self) -> float:
        """Порог ликвидации (% движения против позиции)"""
        # При 50x плече, ликвидация примерно при 2% движении против
        # Формула: (1 / leverage) * (1 - MMR) * 100
        return (1 / self.leverage) * (1 - self.maintenance_margin_rate) * 100


@dataclass
class StrategyOverrides:
    """Параметры стратегий для профиля запуска"""
    # Overbought / Multi-Asset
    overbought_rsi: float = 75.0
    overbought_momentum: float = 0.5
    overbought_session: str = "asia_europe"

    # Exhaustion
    exhaustion_rsi: float = 75.0
    exhaustion_momentum: float = 0.5
    exhaustion_session: str = "asia"

    # Divergence
    divergence_rsi_min: float = 65.0
    divergence_strength_min: float = 5.0
    divergence_session: str = "asia"

    # OB Range
    ob_range_rsi: float = 70.0
    ob_range_atr_max: float = 0.85
    ob_range_adx_max: float = 25.0
    ob_range_bb_std: float = 1.5
    ob_range_session: str = "asia"


@dataclass
class Trade:
    """Результат сделки"""
    strategy: str
    symbol: str
    direction: str           # "SHORT" or "LONG"
    entry_time: str
    entry_price: float
    exit_time: str
    exit_price: float
    pnl_usd: float
    pnl_pct: float
    exit_reason: str         # "TP", "SL", "LIQUIDATION"
    duration_minutes: int
    entry_rsi: float = 0.0
    extra_info: str = ""     # Дополнительная информация о сигнале
    
    @property
    def is_win(self) -> bool:
        return self.pnl_usd > 0
    
    @property
    def is_liquidation(self) -> bool:
        return self.exit_reason == "LIQUIDATION"


@dataclass
class StrategyResult:
    """Результат стратегии"""
    name: str
    trades: List[Trade] = field(default_factory=list)
    
    @property
    def total_trades(self) -> int:
        return len(self.trades)
    
    @property
    def wins(self) -> int:
        return sum(1 for t in self.trades if t.is_win)
    
    @property
    def losses(self) -> int:
        return sum(1 for t in self.trades if not t.is_win)
    
    @property
    def liquidations(self) -> int:
        return sum(1 for t in self.trades if t.is_liquidation)
    
    @property
    def win_rate(self) -> float:
        if not self.trades:
            return 0.0
        return self.wins / len(self.trades) * 100
    
    @property
    def total_pnl(self) -> float:
        return sum(t.pnl_usd for t in self.trades)
    
    @property
    def profit_factor(self) -> float:
        gross_profit = sum(t.pnl_usd for t in self.trades if t.is_win)
        gross_loss = abs(sum(t.pnl_usd for t in self.trades if not t.is_win))
        return gross_profit / gross_loss if gross_loss > 0 else 0.0
    
    @property
    def max_drawdown(self) -> float:
        """Максимальная просадка"""
        if not self.trades:
            return 0.0
        
        equity = [0.0]
        for t in sorted(self.trades, key=lambda x: x.entry_time):
            equity.append(equity[-1] + t.pnl_usd)
        
        peak = equity[0]
        max_dd = 0.0
        for e in equity:
            if e > peak:
                peak = e
            dd = peak - e
            if dd > max_dd:
                max_dd = dd
        return max_dd
    
    @property
    def avg_trade_duration(self) -> float:
        """Средняя длительность сделки в минутах"""
        if not self.trades:
            return 0.0
        return sum(t.duration_minutes for t in self.trades) / len(self.trades)


# ============================================================================
# DATA LOADER
# ============================================================================

class DataLoader:
    """Загрузка данных с Binance Futures"""
    
    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def load(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        """Загрузить данные (из кэша или API)"""
        cache_file = self.cache_dir / f"{symbol}_1m_{start}_{end}.parquet"
        
        if cache_file.exists():
            print(f"  [cache] {symbol} {start} to {end}")
            df = pd.read_parquet(cache_file)
            return self._normalize(df)
        
        print(f"  [download] {symbol} {start} to {end}...", end=" ", flush=True)
        
        df = self._download(symbol, pd.Timestamp(start), pd.Timestamp(end))
        
        if len(df) > 0:
            df.to_parquet(cache_file)
            print(f"{len(df)} bars")
        else:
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
        """Скачать с Binance API с retry и прогрессом"""
        all_data = []
        current = start
        total_minutes = int((end - start).total_seconds() / 60)
        downloaded = 0
        
        while current < end:
            url = "https://fapi.binance.com/fapi/v1/klines"
            params = {
                "symbol": symbol,
                "interval": "1m",
                "startTime": int(current.timestamp() * 1000),
                "endTime": int(end.timestamp() * 1000),
                "limit": 1000
            }
            
            # Retry с exponential backoff
            max_retries = 5
            for attempt in range(max_retries):
                try:
                    response = requests.get(url, params=params, timeout=30)
                    response.raise_for_status()
                    data = response.json()
                    
                    if not data or isinstance(data, dict):
                        if isinstance(data, dict) and 'msg' in data:
                            print(f"\n    API error: {data['msg']}")
                        break
                    
                    all_data.extend(data)
                    downloaded += len(data)
                    current = pd.Timestamp(data[-1][0], unit='ms') + pd.Timedelta(minutes=1)
                    
                    # Прогресс
                    pct = min(100, int(downloaded / total_minutes * 100))
                    print(f"\r    {symbol}: {downloaded}/{total_minutes} bars ({pct}%)", end="", flush=True)
                    
                    time.sleep(0.05)
                    break  # Успешно, выходим из retry loop
                    
                except requests.exceptions.RequestException as e:
                    wait_time = 2 ** attempt  # 1, 2, 4, 8, 16 секунд
                    if attempt < max_retries - 1:
                        print(f"\n    Network error: {e}. Retry {attempt+1}/{max_retries} in {wait_time}s...")
                        time.sleep(wait_time)
                    else:
                        print(f"\n    Failed after {max_retries} retries: {e}")
                        break
                except Exception as e:
                    print(f"\n    Unexpected error: {e}")
                    break
            else:
                # Все retry исчерпаны
                break
        
        print()  # Новая строка после прогресса
        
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
    """Генерация всех фичей для всех стратегий"""
    
    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Добавить все необходимые фичи"""
        df = df.copy()
        
        # Время
        df['datetime'] = pd.to_datetime(df['timestamp'], utc=True)
        df['hour'] = df['datetime'].dt.hour
        df['date'] = df['datetime'].dt.date.astype(str)
        
        # Сессии
        df['asia_session'] = df['hour'].apply(lambda h: 0 <= h < 8)
        df['europe_session'] = df['hour'].apply(lambda h: 8 <= h < 16)
        df['asia_europe'] = df['hour'].apply(lambda h: 0 <= h < 16)
        
        # RSI
        df['rsi'] = self._calc_rsi(df['close'], 14)
        
        # SMA
        df['sma_50'] = df['close'].rolling(50).mean()
        
        # Компоненты свечи
        df['body'] = (df['close'] - df['open']).abs()
        df['shadow'] = (df['high'] - df['low']) - df['body']
        df['upper_shadow'] = df['high'] - df[['open', 'close']].max(axis=1)
        df['lower_shadow'] = df[['open', 'close']].min(axis=1) - df['low']
        
        # Средние для momentum score
        df['body_ma'] = df['body'].rolling(20).mean()
        df['shadow_ma'] = df['shadow'].rolling(20).mean()
        df['volume_ma'] = df['volume'].rolling(20).mean()
        
        # Momentum Score
        df['small_body'] = df['body'] < (df['body_ma'] * 0.7)
        df['large_shadow'] = df['shadow'] > (df['shadow_ma'] * 1.3)
        df['low_volume'] = df['volume'] < (df['volume_ma'] * 0.8)
        
        df['momentum_score'] = (
            df['small_body'].astype(float) * 0.4 +
            df['large_shadow'].astype(float) * 0.3 +
            df['low_volume'].astype(float) * 0.3
        )
        
        # Bollinger Bands
        df['bb_mid'] = df['close'].rolling(20).mean()
        df['bb_std'] = df['close'].rolling(20).std()
        df['bb_upper'] = df['bb_mid'] + 1.5 * df['bb_std']
        df['bb_lower'] = df['bb_mid'] - 1.5 * df['bb_std']
        df['bb_upper_12'] = df['bb_mid'] + 1.2 * df['bb_std']
        df['bb_lower_12'] = df['bb_mid'] - 1.2 * df['bb_std']
        
        # ATR
        df['tr'] = self._calc_true_range(df)
        df['atr_14'] = df['tr'].rolling(14).mean()
        df['atr_50'] = df['tr'].rolling(50).mean()
        df['atr_ratio'] = df['atr_14'] / df['atr_50'].replace(0, np.nan)
        
        # ADX
        df['adx'] = self._calc_adx(df, 14)
        
        # Дивергенция
        lookback = 20
        df['price_high'] = df['close'].rolling(lookback).max()
        df['is_new_high'] = (df['close'] == df['price_high'])
        df['rsi_at_high'] = df['rsi'].where(df['is_new_high']).ffill()
        df['prev_rsi_at_high'] = df['rsi_at_high'].shift(1)
        df['divergence_strength'] = df['prev_rsi_at_high'] - df['rsi']
        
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
        """Расчёт ADX"""
        plus_dm = df['high'].diff()
        minus_dm = -df['low'].diff()
        
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
        
        tr = self._calc_true_range(df)
        atr = tr.rolling(period).mean()
        plus_di = 100 * (plus_dm.rolling(period).mean() / atr.replace(0, np.nan))
        minus_di = 100 * (minus_dm.rolling(period).mean() / atr.replace(0, np.nan))
        
        dx = 100 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
        adx = dx.rolling(period).mean()
        
        return adx


# ============================================================================
# STRATEGY IMPLEMENTATIONS
# ============================================================================

def session_ok(row: pd.Series, session_mode: str) -> bool:
    """Проверка допуска по сессии"""
    if session_mode == "asia":
        return bool(row.get('asia_session', False))
    if session_mode == "europe":
        return bool(row.get('europe_session', False))
    if session_mode == "asia_europe":
        return bool(row.get('asia_europe', False))
    if session_mode == "all":
        return True
    return bool(row.get(session_mode, False))


class BaseStrategy:
    """Базовый класс стратегии"""
    
    name: str = "Base"
    tp_pct: float = 3.0
    sl_pct: float = 1.0
    direction: str = "SHORT"
    
    def check_signal(self, row: pd.Series) -> Tuple[bool, str]:
        """Проверить сигнал входа. Возвращает (is_signal, extra_info)"""
        raise NotImplementedError


class ShortEthOverboughtV1(BaseStrategy):
    """Стратегия 1: SHORT ETH Overbought v1"""
    name = "SHORT_ETH_Overbought_v1"
    tp_pct = 3.0
    sl_pct = 1.0
    direction = "SHORT"
    
    def __init__(self, overrides: StrategyOverrides):
        self.ov = overrides
    
    def check_signal(self, row: pd.Series) -> Tuple[bool, str]:
        signal = (
            row['rsi'] > self.ov.overbought_rsi and
            row['close'] < row['sma_50'] and
            row['momentum_score'] >= self.ov.overbought_momentum and
            session_ok(row, self.ov.overbought_session)
        )
        info = f"RSI={row['rsi']:.1f}, Mom={row['momentum_score']:.2f}"
        return signal, info


class ExhaustionPattern(BaseStrategy):
    """Стратегия 2: Exhaustion Pattern"""
    name = "Exhaustion_Pattern"
    tp_pct = 2.0  # Лучший баланс для этой стратегии
    sl_pct = 1.0
    direction = "SHORT"
    
    def __init__(self, overrides: StrategyOverrides):
        self.ov = overrides
    
    def check_signal(self, row: pd.Series) -> Tuple[bool, str]:
        signal = (
            row['rsi'] > self.ov.exhaustion_rsi and
            row['momentum_score'] >= self.ov.exhaustion_momentum and
            session_ok(row, self.ov.exhaustion_session)
        )
        factors = []
        if row.get('small_body', False):
            factors.append('B')
        if row.get('large_shadow', False):
            factors.append('S')
        if row.get('low_volume', False):
            factors.append('V')
        info = f"RSI={row['rsi']:.1f}, Factors=[{'+'.join(factors)}]"
        return signal, info


class DivergencePattern(BaseStrategy):
    """Стратегия 3: Divergence Pattern"""
    name = "Divergence_Pattern"
    tp_pct = 3.0
    sl_pct = 1.0
    direction = "SHORT"
    
    def __init__(self, overrides: StrategyOverrides):
        self.ov = overrides
    
    def check_signal(self, row: pd.Series) -> Tuple[bool, str]:
        signal = (
            row['is_new_high'] and
            row['rsi'] < row.get('prev_rsi_at_high', 100) and
            row['rsi'] > self.ov.divergence_rsi_min and
            row.get('divergence_strength', 0) > self.ov.divergence_strength_min and
            session_ok(row, self.ov.divergence_session)
        )
        info = f"RSI={row['rsi']:.1f}, DivStr={row.get('divergence_strength', 0):.1f}"
        return signal, info


class OBRangePattern(BaseStrategy):
    """Стратегия 4: OB Range Pattern"""
    name = "OB_Range_Pattern"
    tp_pct = 3.0
    sl_pct = 1.0
    direction = "SHORT"
    
    def __init__(self, overrides: StrategyOverrides):
        self.ov = overrides
    
    def check_signal(self, row: pd.Series) -> Tuple[bool, str]:
        bb_upper = row['bb_upper_12'] if abs(self.ov.ob_range_bb_std - 1.2) < 1e-6 else row['bb_upper']
        is_range = (
            row.get('atr_ratio', 1.0) < self.ov.ob_range_atr_max and
            row.get('adx', 30) < self.ov.ob_range_adx_max
        )
        signal = (
            is_range and
            row['close'] > bb_upper and
            row['rsi'] > self.ov.ob_range_rsi and
            session_ok(row, self.ov.ob_range_session)
        )
        info = f"RSI={row['rsi']:.1f}, ATR_R={row.get('atr_ratio', 0):.2f}, ADX={row.get('adx', 0):.1f}"
        return signal, info


class MultiAssetETH(BaseStrategy):
    """Стратегия 5a: Multi-Asset (ETH часть)"""
    name = "Multi_Asset_ETH"
    tp_pct = 3.0
    sl_pct = 1.0
    direction = "SHORT"
    
    def __init__(self, overrides: StrategyOverrides):
        self.ov = overrides
    
    def check_signal(self, row: pd.Series) -> Tuple[bool, str]:
        signal = (
            row['rsi'] > self.ov.overbought_rsi and
            row['close'] < row['sma_50'] and
            row['momentum_score'] >= self.ov.overbought_momentum and
            session_ok(row, self.ov.overbought_session)
        )
        info = f"RSI={row['rsi']:.1f}"
        return signal, info


class MultiAssetBTC(BaseStrategy):
    """Стратегия 5b: Multi-Asset (BTC часть)"""
    name = "Multi_Asset_BTC"
    tp_pct = 3.0
    sl_pct = 1.0
    direction = "SHORT"
    
    def __init__(self, overrides: StrategyOverrides):
        self.ov = overrides
    
    def check_signal(self, row: pd.Series) -> Tuple[bool, str]:
        signal = (
            row['rsi'] > self.ov.overbought_rsi and
            row['close'] < row['sma_50'] and
            row['momentum_score'] >= self.ov.overbought_momentum and
            session_ok(row, self.ov.overbought_session)
        )
        info = f"RSI={row['rsi']:.1f}"
        return signal, info


# ============================================================================
# BACKTESTER
# ============================================================================

class Backtester:
    """Бэктестер с поддержкой ликвидации"""
    
    def __init__(self, config: BacktestConfig):
        self.config = config
    
    def run_strategy(self, df: pd.DataFrame, strategy: BaseStrategy, 
                     symbol: str = "ETHUSDT") -> StrategyResult:
        """Запустить бэктест для одной стратегии"""
        result = StrategyResult(name=strategy.name)
        
        in_position = False
        entry_price = 0.0
        entry_time = None
        entry_rsi = 0.0
        extra_info = ""
        
        liq_threshold = self.config.liquidation_threshold_pct
        
        for i in range(len(df) - 1):
            row = df.iloc[i]
            next_row = df.iloc[i + 1]
            
            # Проверка выхода из позиции
            if in_position:
                if strategy.direction == "SHORT":
                    sl_price = entry_price * (1 + strategy.sl_pct / 100)
                    tp_price = entry_price * (1 - strategy.tp_pct / 100)
                    liq_price = entry_price * (1 + liq_threshold / 100)
                    
                    exit_price = None
                    exit_reason = None
                    
                    # Проверка ликвидации первой (самый консервативный подход)
                    if next_row['high'] >= liq_price:
                        exit_price = liq_price
                        exit_reason = "LIQUIDATION"
                        pnl_pct = -liq_threshold
                    # Затем SL
                    elif next_row['high'] >= sl_price:
                        exit_price = sl_price
                        exit_reason = "SL"
                        pnl_pct = (entry_price - exit_price) / entry_price * 100
                    # Затем TP
                    elif next_row['low'] <= tp_price:
                        exit_price = tp_price
                        exit_reason = "TP"
                        pnl_pct = (entry_price - exit_price) / entry_price * 100
                    
                else:  # LONG
                    sl_price = entry_price * (1 - strategy.sl_pct / 100)
                    tp_price = entry_price * (1 + strategy.tp_pct / 100)
                    liq_price = entry_price * (1 - liq_threshold / 100)
                    
                    exit_price = None
                    exit_reason = None
                    
                    if next_row['low'] <= liq_price:
                        exit_price = liq_price
                        exit_reason = "LIQUIDATION"
                        pnl_pct = -liq_threshold
                    elif next_row['low'] <= sl_price:
                        exit_price = sl_price
                        exit_reason = "SL"
                        pnl_pct = (exit_price - entry_price) / entry_price * 100
                    elif next_row['high'] >= tp_price:
                        exit_price = tp_price
                        exit_reason = "TP"
                        pnl_pct = (exit_price - entry_price) / entry_price * 100
                
                if exit_price is not None:
                    # Вычитаем комиссии
                    pnl_pct -= self.config.total_fee_pct
                    pnl_usd = pnl_pct / 100 * self.config.notional
                    
                    # При ликвидации теряем всю маржу
                    if exit_reason == "LIQUIDATION":
                        pnl_usd = -self.config.margin
                    
                    # Длительность сделки
                    exit_time = next_row['datetime']
                    duration = int((exit_time - entry_time).total_seconds() / 60)
                    
                    trade = Trade(
                        strategy=strategy.name,
                        symbol=symbol,
                        direction=strategy.direction,
                        entry_time=str(entry_time)[:19],
                        entry_price=entry_price,
                        exit_time=str(exit_time)[:19],
                        exit_price=exit_price,
                        pnl_usd=round(pnl_usd, 2),
                        pnl_pct=round(pnl_pct, 3),
                        exit_reason=exit_reason,
                        duration_minutes=duration,
                        entry_rsi=round(entry_rsi, 1),
                        extra_info=extra_info
                    )
                    result.trades.append(trade)
                    in_position = False
            
            # Проверка входа (только если не в позиции)
            if not in_position:
                is_signal, info = strategy.check_signal(row)
                if is_signal:
                    entry_price = next_row['open']
                    entry_time = next_row['datetime']
                    entry_rsi = row['rsi']
                    extra_info = info
                    in_position = True
        
        return result


# ============================================================================
# LEVERAGE SAFETY
# ============================================================================

def find_safe_leverage(config: BacktestConfig,
                       strategies: List[Tuple[BaseStrategy, pd.DataFrame, str]],
                       max_leverage: int = 20,
                       min_leverage: int = 5,
                       step: int = 5) -> int:
    """Подобрать максимальное плечо без ликвидаций (по текущему периоду)."""
    for lev in range(max_leverage, min_leverage - 1, -step):
        config.leverage = lev
        backtester = Backtester(config)
        total_liq = 0
        for strategy, df, symbol in strategies:
            result = backtester.run_strategy(df, strategy, symbol)
            total_liq += result.liquidations
            if total_liq > 0:
                break
        if total_liq == 0:
            return lev
    return min_leverage


# ============================================================================
# REPORTER
# ============================================================================

class Reporter:
    """Генерация отчётов"""
    
    def __init__(self, config: BacktestConfig):
        self.config = config
    
    def print_header(self):
        """Вывести заголовок отчёта"""
        print("=" * 80)
        print("КОМПЛЕКСНЫЙ БЭКТЕСТ СТРАТЕГИЙ: МАРТ 2025")
        print("=" * 80)
        print(f"""
Период тестирования: {self.config.start_date} — {self.config.end_date}

Параметры позиции:
  Маржа:          ${self.config.margin}
  Плечо:          {self.config.leverage}x
  Размер позиции: ${self.config.notional}
  
Комиссии BingX:
  Taker fee:      {self.config.taker_fee*100:.3f}%
  Slippage:       {self.config.slippage_bps} bps
  Всего за сделку: {self.config.total_fee_pct:.3f}%

Ликвидация:
  Порог:          ~{self.config.liquidation_threshold_pct:.2f}% против позиции
  (при движении цены на {self.config.liquidation_threshold_pct:.2f}% против = полная потеря маржи)
""")
    
    def print_strategy_result(self, result: StrategyResult):
        """Вывести результат стратегии"""
        print(f"""
{'─'*80}
Стратегия: {result.name}
{'─'*80}
Всего сделок:     {result.total_trades}
Побед:            {result.wins} ({result.win_rate:.1f}%)
Поражений:        {result.losses}
Ликвидаций:       {result.liquidations} {'*** ВНИМАНИЕ! ***' if result.liquidations > 0 else ''}
{'─'*40}
PnL общий:        ${result.total_pnl:+.2f}
Profit Factor:    {result.profit_factor:.2f}
Max Drawdown:     ${result.max_drawdown:.2f}
Avg Duration:     {result.avg_trade_duration:.0f} мин
""")
        
        # Детали по сделкам
        if result.trades:
            print("\nДетали сделок:")
            print("-" * 80)
            for t in result.trades:
                icon = "[WIN]" if t.is_win else ("[LIQ]" if t.is_liquidation else "[LOSS]")
                print(f"  {icon} {t.entry_time} | {t.direction} | "
                      f"Entry: ${t.entry_price:.2f} → Exit: ${t.exit_price:.2f} | "
                      f"{t.exit_reason} | ${t.pnl_usd:+.2f} | {t.extra_info}")
    
    def print_comparison_table(self, results: List[StrategyResult]):
        """Вывести сравнительную таблицу"""
        print("\n")
        print("=" * 80)
        print("СРАВНИТЕЛЬНАЯ ТАБЛИЦА СТРАТЕГИЙ")
        print("=" * 80)
        
        # Сортируем по PnL
        sorted_results = sorted(results, key=lambda r: r.total_pnl, reverse=True)
        
        # Заголовок таблицы
        print(f"\n{'Место':<6} {'Стратегия':<25} {'Сделок':<8} {'Win%':<8} "
              f"{'PnL':<12} {'PF':<8} {'Liq':<6} {'Вердикт':<15}")
        print("-" * 90)
        
        for i, r in enumerate(sorted_results, 1):
            verdict = self._get_verdict(r)
            medal = ["#1", "#2", "#3", "#4", "#5", "#6"][min(i-1, 5)]
            
            print(f"{medal:<6} {r.name:<25} {r.total_trades:<8} {r.win_rate:>6.1f}% "
                  f"${r.total_pnl:>+9.2f} {r.profit_factor:>7.2f} {r.liquidations:<6} {verdict:<15}")
        
        print("-" * 90)
        
        # Итого
        total_pnl = sum(r.total_pnl for r in results)
        total_trades = sum(r.total_trades for r in results)
        total_liq = sum(r.liquidations for r in results)
        
        print(f"\n{'ИТОГО':<31} {total_trades:<8} {'':<8} "
              f"${total_pnl:>+9.2f} {'':<8} {total_liq:<6}")
    
    def _get_verdict(self, r: StrategyResult) -> str:
        """Оценка стратегии"""
        if r.liquidations > 0:
            return "[!] ОПАСНО"
        if r.total_trades == 0:
            return "[-] Нет сделок"
        if r.total_pnl > 0 and r.profit_factor > 1.2:
            return "[+] ПРИБЫЛЬНА"
        if r.total_pnl > 0:
            return "[~] Слабо +"
        if r.total_pnl < -20:
            return "[x] УБЫТОЧНА"
        return "[?] Маргинальна"
    
    def print_conclusions(self, results: List[StrategyResult]):
        """Вывести выводы"""
        print("\n")
        print("=" * 80)
        print("ВЫВОДЫ И РЕКОМЕНДАЦИИ")
        print("=" * 80)
        
        profitable = [r for r in results if r.total_pnl > 0 and r.liquidations == 0]
        dangerous = [r for r in results if r.liquidations > 0]
        unprofitable = [r for r in results if r.total_pnl <= 0 and r.liquidations == 0]
        
        if profitable:
            print("\n[+] РЕАЛЬНО ПРИБЫЛЬНЫЕ стратегии:")
            for r in sorted(profitable, key=lambda x: x.total_pnl, reverse=True):
                print(f"   - {r.name}: ${r.total_pnl:+.2f} (WR: {r.win_rate:.1f}%, PF: {r.profit_factor:.2f})")
        else:
            print("\n[!] НИ ОДНА стратегия не показала прибыль на марте 2025!")
        
        if dangerous:
            print("\n[!!!] ОПАСНЫЕ стратегии (были ликвидации!):")
            for r in dangerous:
                print(f"   - {r.name}: {r.liquidations} ликвидаций, потеря ${abs(r.total_pnl):.2f}")
        
        if unprofitable:
            print("\n[x] УБЫТОЧНЫЕ стратегии:")
            for r in sorted(unprofitable, key=lambda x: x.total_pnl):
                print(f"   - {r.name}: ${r.total_pnl:+.2f}")
        
        print(f"""
{'-'*80}
ОБЩИЙ ВЕРДИКТ:

Тестирование на марте 2025 показывает, насколько "топовые" стратегии 
реально работают в незнакомом периоде.

Важные выводы:
1. При плече 50x даже небольшое движение может привести к ликвидации
2. Комиссии BingX (~0.13% за сделку) съедают часть прибыли
3. Исторические результаты НЕ гарантируют будущую прибыль
4. Каждая стратегия имеет периоды когда она НЕ работает

[!] ВНИМАНИЕ: Это бэктест на исторических данных. Реальная торговля
    может отличаться из-за проскальзывания, задержек и других факторов.
{'-'*80}
""")
    
    def save_results(self, results: List[StrategyResult], output_dir: Path):
        """Сохранить результаты в файлы"""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Все сделки
        all_trades = []
        for r in results:
            all_trades.extend([asdict(t) for t in r.trades])
        
        if all_trades:
            trades_df = pd.DataFrame(all_trades)
            trades_df.to_csv(output_dir / "all_trades.csv", index=False)
        
        # Сводка по стратегиям
        summary_data = []
        for r in results:
            summary_data.append({
                "strategy": r.name,
                "trades": r.total_trades,
                "wins": r.wins,
                "losses": r.losses,
                "liquidations": r.liquidations,
                "win_rate": round(r.win_rate, 1),
                "total_pnl": round(r.total_pnl, 2),
                "profit_factor": round(r.profit_factor, 2),
                "max_drawdown": round(r.max_drawdown, 2),
                "avg_duration_min": round(r.avg_trade_duration, 0)
            })
        
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_csv(output_dir / "strategy_comparison.csv", index=False)
        
        print(f"\n[*] Результаты сохранены в: {output_dir}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n" + "=" * 80)
    print("   ОБЪЕКТИВНЫЙ ТЕСТ 'ТОПОВЫХ' КРИПТОСТРАТЕГИЙ")
    print("=" * 80)
    
    # Конфигурация
    config = BacktestConfig()
    
    # Пути
    project_dir = Path(__file__).parent.parent
    data_dir = project_dir / "dataset"
    output_dir = project_dir / "runs" / f"march_2025_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # Компоненты
    loader = DataLoader(data_dir)
    features = FeatureGenerator()
    backtester = Backtester(config)
    reporter = Reporter(config)
    
    reporter.print_header()
    
    # Загрузка данных ETH
    print("[>] Загрузка данных ETHUSDT...")
    df_eth = loader.load("ETHUSDT", config.start_date, config.end_date)
    
    if len(df_eth) == 0:
        print("[x] Ошибка: не удалось загрузить данные ETH")
        return
    
    print(f"   Загружено {len(df_eth)} баров ({len(df_eth)/1440:.1f} дней)")
    
    # Загрузка данных BTC (для Multi-Asset)
    print("\n[>] Загрузка данных BTCUSDT...")
    df_btc = loader.load("BTCUSDT", config.start_date, config.end_date)
    
    if len(df_btc) == 0:
        print("[x] Ошибка: не удалось загрузить данные BTC")
        return
    
    print(f"   Загружено {len(df_btc)} баров ({len(df_btc)/1440:.1f} дней)")
    
    # Генерация фичей
    print("\n[>] Генерация фичей...")
    df_eth = features.generate(df_eth)
    df_eth = df_eth.drop_duplicates(subset=['timestamp'], keep='first')
    
    df_btc = features.generate(df_btc)
    df_btc = df_btc.drop_duplicates(subset=['timestamp'], keep='first')
    
    print(f"   ETH: {len(df_eth)} баров с фичами")
    print(f"   BTC: {len(df_btc)} баров с фичами")
    
    # Статистика периода
    print("\n[i] Статистика периода (ETH):")
    eth_return = (df_eth['close'].iloc[-1] / df_eth['close'].iloc[0] - 1) * 100
    eth_volatility = df_eth['close'].pct_change().std() * np.sqrt(1440 * 31) * 100
    print(f"   Доходность:   {eth_return:+.2f}%")
    print(f"   Волатильность: {eth_volatility:.1f}% (месяц)")
    print(f"   Мин цена:     ${df_eth['close'].min():.2f}")
    print(f"   Макс цена:    ${df_eth['close'].max():.2f}")
    
    # Инициализация стратегий (дефолтные overrides)
    ov = StrategyOverrides()
    strategies = [
        (ShortEthOverboughtV1(ov), df_eth, "ETHUSDT"),
        (ExhaustionPattern(ov), df_eth, "ETHUSDT"),
        (DivergencePattern(ov), df_eth, "ETHUSDT"),
        (OBRangePattern(ov), df_eth, "ETHUSDT"),
        (MultiAssetETH(ov), df_eth, "ETHUSDT"),
        (MultiAssetBTC(ov), df_btc, "BTCUSDT"),
    ]
    
    # Запуск бэктестов
    print("\n[>] Запуск бэктестов...")
    results = []
    
    for strategy, df, symbol in strategies:
        print(f"\n   Тестирую: {strategy.name}...", end=" ")
        result = backtester.run_strategy(df, strategy, symbol)
        results.append(result)
        print(f"✓ {result.total_trades} сделок, ${result.total_pnl:+.2f}")
    
    # Объединяем Multi-Asset результаты
    multi_eth = [r for r in results if r.name == "Multi_Asset_ETH"][0]
    multi_btc = [r for r in results if r.name == "Multi_Asset_BTC"][0]
    
    multi_combined = StrategyResult(name="Multi_Asset_COMBINED")
    multi_combined.trades = multi_eth.trades + multi_btc.trades
    
    # Финальный список (без раздельных Multi-Asset)
    final_results = [r for r in results if "Multi_Asset" not in r.name]
    final_results.append(multi_combined)
    
    # Вывод результатов
    for result in final_results:
        reporter.print_strategy_result(result)
    
    reporter.print_comparison_table(final_results)
    reporter.print_conclusions(final_results)
    
    # Сохранение
    reporter.save_results(final_results, output_dir)
    
    print(f"\n[OK] Бэктест завершен: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
