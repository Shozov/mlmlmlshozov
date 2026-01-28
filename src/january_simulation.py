"""
January 2026 Trading Simulation
===============================
Simulates trading using discovered patterns across all sessions.

Patterns:
- Exhaustion (SHORT): RSI > 75 + momentum slowdown
- Exhaustion (LONG): RSI < 25 + momentum slowdown  
- Divergence (SHORT): Price HH + RSI/MACD LH
- Divergence (LONG): Price LL + RSI/MACD HL

Sessions:
- Asia: UTC 00:00-08:00
- Europe: UTC 08:00-16:00
- USA: UTC 16:00-24:00

Position: $10 margin, 50x leverage = $500 notional
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import json
import time
import requests
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field, asdict
from enum import Enum
import sys

# Add parent to path for imports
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
    """Trading configuration"""
    margin: float = 10.0          # $10 margin
    leverage: int = 50            # 50x leverage
    notional: float = 500.0       # $500 position size
    
    sl_pct: float = 1.0           # 1% stop loss
    tp_pct: float = 3.0           # 3% take profit
    
    taker_fee: float = 0.0004     # 0.04%
    slippage_bps: float = 5       # 5 bps
    
    @property
    def total_fee_pct(self) -> float:
        return (self.taker_fee * 2 + self.slippage_bps / 10000) * 100


@dataclass
class Trade:
    """Single trade record"""
    id: int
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
    
    # Signal details
    rsi_at_entry: float = 0.0
    signal_strength: float = 0.0


@dataclass
class DailySummary:
    """Daily trading summary"""
    date: str
    trades: int = 0
    wins: int = 0
    losses: int = 0
    pnl_pct: float = 0.0
    pnl_usd: float = 0.0
    
    asia_trades: int = 0
    asia_pnl: float = 0.0
    europe_trades: int = 0
    europe_pnl: float = 0.0
    usa_trades: int = 0
    usa_pnl: float = 0.0
    
    long_trades: int = 0
    long_pnl: float = 0.0
    short_trades: int = 0
    short_pnl: float = 0.0


class DataLoader:
    """Load/download data"""
    
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def load(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        """Load data for period"""
        cache_file = self.data_dir / f"{symbol}_1m_{start}_{end}.parquet"
        
        if cache_file.exists():
            print(f"  Loading cached {symbol}...")
            df = pd.read_parquet(cache_file)
            if 'timestamp' not in df.columns and isinstance(df.index, pd.DatetimeIndex):
                df = df.reset_index()
                df.rename(columns={'index': 'timestamp'}, inplace=True)
            if 'open_time' not in df.columns and 'timestamp' in df.columns:
                df['open_time'] = (df['timestamp'].astype('int64') // 10**6)
            return df
        
        print(f"  Downloading {symbol} from Binance...")
        df = self._download(symbol, pd.Timestamp(start), pd.Timestamp(end))
        
        if len(df) > 0:
            df.to_parquet(cache_file)
            print(f"  Saved to cache: {cache_file.name}")
        
        return df
    
    def _download(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Download from Binance Futures"""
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
                    print(f"    Downloaded {len(all_data)} bars...")
                
                time.sleep(0.1)
                
            except Exception as e:
                print(f"    Error: {e}")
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
        df = df[(df['timestamp'] >= start) & (df['timestamp'] <= end)]
        
        return df


class FeatureGenerator:
    """Generate trading features"""
    
    def __init__(self):
        self.rsi_period = 14
        self.macd_fast = 12
        self.macd_slow = 26
        self.macd_signal = 9
        self.atr_period = 14
        self.lookback = 20
    
    def generate(self, df: pd.DataFrame, btc_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Generate all features"""
        df = df.copy()
        
        # Basic datetime
        if 'timestamp' in df.columns:
            df['datetime'] = pd.to_datetime(df['timestamp'], utc=True)
        else:
            df['datetime'] = pd.to_datetime(df['open_time'], unit='ms', utc=True)
        df['hour'] = df['datetime'].dt.hour
        df['date'] = df['datetime'].dt.date.astype(str)
        
        # Sessions
        df['session'] = df['hour'].apply(self._get_session)
        
        # RSI
        df = self._add_rsi(df)
        
        # MACD
        df = self._add_macd(df)
        
        # ATR
        df = self._add_atr(df)
        
        # Momentum features
        df = self._add_momentum(df)
        
        # Price position
        df = self._add_price_position(df)
        
        # Divergence
        df = self._add_divergence(df)
        
        # Exhaustion signals
        df = self._add_exhaustion_signals(df)
        
        # BTC context if available
        if btc_df is not None and len(btc_df) > 0:
            df = self._add_btc_context(df, btc_df)
        
        return df
    
    def _get_session(self, hour: int) -> str:
        if 0 <= hour < 8:
            return Session.ASIA.value
        elif 8 <= hour < 16:
            return Session.EUROPE.value
        else:
            return Session.USA.value
    
    def _add_rsi(self, df: pd.DataFrame) -> pd.DataFrame:
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(self.rsi_period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(self.rsi_period).mean()
        rs = gain / loss.replace(0, np.nan)
        df['rsi'] = 100 - (100 / (1 + rs))
        
        df['rsi_overbought'] = df['rsi'] > 70
        df['rsi_oversold'] = df['rsi'] < 30
        df['rsi_extreme_high'] = df['rsi'] > 75
        df['rsi_extreme_low'] = df['rsi'] < 25
        
        return df
    
    def _add_macd(self, df: pd.DataFrame) -> pd.DataFrame:
        ema_fast = df['close'].ewm(span=self.macd_fast, adjust=False).mean()
        ema_slow = df['close'].ewm(span=self.macd_slow, adjust=False).mean()
        df['macd'] = ema_fast - ema_slow
        df['macd_signal'] = df['macd'].ewm(span=self.macd_signal, adjust=False).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']
        
        return df
    
    def _add_atr(self, df: pd.DataFrame) -> pd.DataFrame:
        high_low = df['high'] - df['low']
        high_close = (df['high'] - df['close'].shift()).abs()
        low_close = (df['low'] - df['close'].shift()).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df['atr'] = tr.rolling(self.atr_period).mean()
        
        return df
    
    def _add_momentum(self, df: pd.DataFrame) -> pd.DataFrame:
        # Body and shadow analysis
        df['body'] = (df['close'] - df['open']).abs()
        df['upper_shadow'] = df['high'] - df[['open', 'close']].max(axis=1)
        df['lower_shadow'] = df[['open', 'close']].min(axis=1) - df['low']
        df['total_shadow'] = df['upper_shadow'] + df['lower_shadow']
        
        # Moving averages of body/shadow
        df['body_ma'] = df['body'].rolling(20).mean()
        df['shadow_ma'] = df['total_shadow'].rolling(20).mean()
        
        # Momentum slowdown indicators
        df['body_shrinking'] = df['body'] < df['body_ma'] * 0.7
        df['shadows_growing'] = df['total_shadow'] > df['shadow_ma'] * 1.3
        
        # Volume analysis
        df['volume_ma'] = df['volume'].rolling(20).mean()
        df['volume_declining'] = df['volume'] < df['volume_ma'] * 0.8
        
        # Momentum slowdown score
        df['momentum_slowdown'] = (
            df['body_shrinking'].astype(float) * 0.4 +
            df['shadows_growing'].astype(float) * 0.3 +
            df['volume_declining'].astype(float) * 0.3
        )
        
        return df
    
    def _add_price_position(self, df: pd.DataFrame) -> pd.DataFrame:
        df['high_20'] = df['high'].rolling(20).max()
        df['low_20'] = df['low'].rolling(20).min()
        range_size = df['high_20'] - df['low_20']
        df['price_position'] = (df['close'] - df['low_20']) / range_size.replace(0, np.nan)
        
        df['price_at_top'] = df['price_position'] > 0.8
        df['price_at_bottom'] = df['price_position'] < 0.2
        
        return df
    
    def _add_divergence(self, df: pd.DataFrame) -> pd.DataFrame:
        lookback = self.lookback
        
        # Price higher high / lower low
        df['price_hh'] = df['high'] > df['high'].shift(1).rolling(lookback).max()
        df['price_ll'] = df['low'] < df['low'].shift(1).rolling(lookback).min()
        
        # RSI divergence
        df['rsi_lh'] = df['rsi'] < df['rsi'].shift(1).rolling(lookback).max() - 2
        df['rsi_hl'] = df['rsi'] > df['rsi'].shift(1).rolling(lookback).min() + 2
        
        # MACD divergence
        df['macd_lh'] = df['macd_hist'] < df['macd_hist'].shift(1).rolling(lookback).max()
        df['macd_hl'] = df['macd_hist'] > df['macd_hist'].shift(1).rolling(lookback).min()
        
        # Bearish divergence (SHORT signal)
        df['bearish_div'] = (
            df['price_hh'] & 
            (df['rsi_lh'] | df['macd_lh']) &
            df['rsi_overbought']
        )
        
        # Bullish divergence (LONG signal)
        df['bullish_div'] = (
            df['price_ll'] & 
            (df['rsi_hl'] | df['macd_hl']) &
            df['rsi_oversold']
        )
        
        return df
    
    def _add_exhaustion_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        # SHORT exhaustion: extreme RSI + momentum slowdown
        df['short_exhaustion'] = (
            df['rsi_extreme_high'] &
            (df['momentum_slowdown'] >= 0.5)
        )
        
        # LONG exhaustion: extreme low RSI + momentum slowdown
        df['long_exhaustion'] = (
            df['rsi_extreme_low'] &
            (df['momentum_slowdown'] >= 0.5)
        )
        
        return df
    
    def _add_btc_context(self, df: pd.DataFrame, btc_df: pd.DataFrame) -> pd.DataFrame:
        btc_df = btc_df.copy()
        
        btc_df['btc_return_5'] = btc_df['close'].pct_change(5) * 100
        btc_df['btc_weakening'] = btc_df['btc_return_5'] < -0.3
        btc_df['btc_strengthening'] = btc_df['btc_return_5'] > 0.3
        
        btc_features = btc_df[['open_time', 'btc_return_5', 'btc_weakening', 'btc_strengthening']].copy()
        df = df.merge(btc_features, on='open_time', how='left')
        
        # Fill NaN
        df['btc_weakening'] = df['btc_weakening'].fillna(False)
        df['btc_strengthening'] = df['btc_strengthening'].fillna(False)
        
        return df


class TradingSimulator:
    """Main trading simulator"""
    
    def __init__(self, config: TradeConfig):
        self.config = config
        self.trades: List[Trade] = []
        self.daily_summaries: List[DailySummary] = []
        self.trade_counter = 0
        
        # State
        self.in_position = False
        self.current_trade: Optional[Trade] = None
        self.entry_bar_idx: int = 0
    
    def run(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Run simulation"""
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Starting simulation...")
        print(f"  Total bars: {len(df)}")
        print(f"  Date range: {df['date'].iloc[0]} to {df['date'].iloc[-1]}")
        
        # Group by date
        dates = df['date'].unique()
        print(f"  Trading days: {len(dates)}")
        
        for date in dates:
            day_df = df[df['date'] == date].copy()
            self._simulate_day(day_df, date)
            
            if len(self.daily_summaries) % 5 == 0:
                print(f"  [{datetime.now().strftime('%H:%M:%S')}] Processed {len(self.daily_summaries)} days...")
        
        return self._compile_results()
    
    def _simulate_day(self, df: pd.DataFrame, date: str) -> None:
        """Simulate one trading day"""
        daily = DailySummary(date=date)
        
        for i in range(len(df) - 1):
            row = df.iloc[i]
            next_row = df.iloc[i + 1]
            
            # Check exit if in position
            if self.in_position and self.current_trade:
                exit_result = self._check_exit(row, next_row, i)
                if exit_result:
                    self._record_trade_to_daily(daily)
            
            # Check entry if not in position
            if not self.in_position:
                signal = self._check_entry_signal(row)
                if signal:
                    self._enter_position(signal, next_row, i)
        
        # Close any open position at end of day
        if self.in_position and self.current_trade:
            self._force_close(df.iloc[-1], len(df) - 1, "EOD")
            self._record_trade_to_daily(daily)
        
        # Calculate daily summary
        daily.trades = daily.asia_trades + daily.europe_trades + daily.usa_trades
        daily.pnl_usd = daily.asia_pnl + daily.europe_pnl + daily.usa_pnl
        daily.pnl_pct = daily.pnl_usd / self.config.notional * 100 if self.config.notional > 0 else 0
        
        self.daily_summaries.append(daily)
    
    def _check_entry_signal(self, row: pd.Series) -> Optional[Tuple[Direction, str, float]]:
        """Check for entry signals, return (direction, pattern, strength)"""
        
        # FILTER: Skip USA session (worst performance)
        session = row.get('session', '')
        if session == Session.USA.value:
            return None
        
        signals = []
        
        # FILTER: Only SHORT + Exhaustion (validated in research)
        if row.get('short_exhaustion', False):
            signals.append((Direction.SHORT, "Exhaustion", 0.8))
        
        # DISABLED: Divergence and LONG not validated
        # if row.get('bearish_div', False):
        #     signals.append((Direction.SHORT, "Divergence", 0.7))
        # if row.get('long_exhaustion', False):
        #     signals.append((Direction.LONG, "Exhaustion", 0.8))
        # if row.get('bullish_div', False):
        #     signals.append((Direction.LONG, "Divergence", 0.7))
        
        # Return strongest signal
        if signals:
            return max(signals, key=lambda x: x[2])
        
        return None
    
    def _enter_position(self, signal: Tuple[Direction, str, float], 
                        entry_row: pd.Series, bar_idx: int) -> None:
        """Enter a new position"""
        direction, pattern, strength = signal
        
        self.trade_counter += 1
        self.current_trade = Trade(
            id=self.trade_counter,
            date=str(entry_row.get('date', '')),
            session=str(entry_row.get('session', '')),
            direction=direction.value,
            pattern=pattern,
            entry_time=str(entry_row.get('datetime', entry_row.name))[:19],
            entry_price=float(entry_row['open']),
            rsi_at_entry=float(entry_row.get('rsi', 0)),
            signal_strength=strength
        )
        
        self.in_position = True
        self.entry_bar_idx = bar_idx
    
    def _check_exit(self, row: pd.Series, next_row: pd.Series, bar_idx: int) -> bool:
        """Check for exit conditions"""
        if not self.current_trade:
            return False
        
        entry = self.current_trade.entry_price
        direction = Direction(self.current_trade.direction)
        
        sl_price = entry * (1 + self.config.sl_pct / 100) if direction == Direction.SHORT else entry * (1 - self.config.sl_pct / 100)
        tp_price = entry * (1 - self.config.tp_pct / 100) if direction == Direction.SHORT else entry * (1 + self.config.tp_pct / 100)
        
        if direction == Direction.SHORT:
            # SL hit (price goes up)
            if next_row['high'] >= sl_price:
                self._close_position(sl_price, next_row, bar_idx, "SL")
                return True
            
            # TP hit (price goes down)
            if next_row['low'] <= tp_price:
                self._close_position(tp_price, next_row, bar_idx, "TP")
                return True
        
        else:  # LONG
            # SL hit (price goes down)
            if next_row['low'] <= sl_price:
                self._close_position(sl_price, next_row, bar_idx, "SL")
                return True
            
            # TP hit (price goes up)
            if next_row['high'] >= tp_price:
                self._close_position(tp_price, next_row, bar_idx, "TP")
                return True
        
        return False
    
    def _close_position(self, exit_price: float, exit_row: pd.Series, 
                        bar_idx: int, reason: str) -> None:
        """Close current position"""
        if not self.current_trade:
            return
        
        self.current_trade.exit_price = exit_price
        self.current_trade.exit_time = str(exit_row.get('datetime', exit_row.name))[:19]
        self.current_trade.exit_reason = reason
        self.current_trade.hold_bars = bar_idx - self.entry_bar_idx
        
        # Calculate PnL
        entry = self.current_trade.entry_price
        direction = Direction(self.current_trade.direction)
        
        if direction == Direction.SHORT:
            pnl_pct = (entry - exit_price) / entry * 100
        else:
            pnl_pct = (exit_price - entry) / entry * 100
        
        # Subtract fees
        pnl_pct -= self.config.total_fee_pct
        
        self.current_trade.pnl_pct = pnl_pct
        self.current_trade.pnl_usd = pnl_pct / 100 * self.config.notional
        
        self.trades.append(self.current_trade)
        self.in_position = False
        self.current_trade = None
    
    def _force_close(self, last_row: pd.Series, bar_idx: int, reason: str) -> None:
        """Force close position at market price"""
        if not self.current_trade:
            return
        
        self._close_position(float(last_row['close']), last_row, bar_idx, reason)
    
    def _record_trade_to_daily(self, daily: DailySummary) -> None:
        """Record last trade to daily summary"""
        if not self.trades:
            return
        
        trade = self.trades[-1]
        session = trade.session
        pnl = trade.pnl_usd
        
        if trade.pnl_usd > 0:
            daily.wins += 1
        else:
            daily.losses += 1
        
        if session == Session.ASIA.value:
            daily.asia_trades += 1
            daily.asia_pnl += pnl
        elif session == Session.EUROPE.value:
            daily.europe_trades += 1
            daily.europe_pnl += pnl
        else:
            daily.usa_trades += 1
            daily.usa_pnl += pnl
        
        if trade.direction == Direction.LONG.value:
            daily.long_trades += 1
            daily.long_pnl += pnl
        else:
            daily.short_trades += 1
            daily.short_pnl += pnl
    
    def _compile_results(self) -> Dict[str, Any]:
        """Compile all results"""
        total_pnl = sum(t.pnl_usd for t in self.trades)
        wins = [t for t in self.trades if t.pnl_usd > 0]
        losses = [t for t in self.trades if t.pnl_usd <= 0]
        
        return {
            "total_trades": len(self.trades),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate": len(wins) / len(self.trades) * 100 if self.trades else 0,
            "total_pnl_usd": total_pnl,
            "total_pnl_pct": total_pnl / self.config.notional * 100 if self.config.notional > 0 else 0,
            "avg_pnl_per_trade": total_pnl / len(self.trades) if self.trades else 0,
            "trades": self.trades,
            "daily_summaries": self.daily_summaries
        }


class ReportGenerator:
    """Generate detailed reports"""
    
    def __init__(self, run_dir: Path, config: TradeConfig):
        self.run_dir = run_dir
        self.config = config
        self.run_dir.mkdir(parents=True, exist_ok=True)
    
    def generate(self, results: Dict[str, Any]) -> None:
        """Generate all reports"""
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Generating reports...")
        
        self._generate_daily_log(results)
        self._generate_trades_csv(results)
        self._generate_summary(results)
        
        print(f"  Reports saved to: {self.run_dir}")
    
    def _generate_daily_log(self, results: Dict[str, Any]) -> None:
        """Generate detailed daily log"""
        trades = results['trades']
        dailies = results['daily_summaries']
        
        lines = []
        lines.append("=" * 80)
        lines.append("JANUARY 2026 TRADING LOG")
        lines.append("=" * 80)
        lines.append(f"Position: ${self.config.margin} margin, {self.config.leverage}x leverage = ${self.config.notional} notional")
        lines.append(f"TP: {self.config.tp_pct}%, SL: {self.config.sl_pct}%")
        lines.append("=" * 80)
        lines.append("")
        
        # Group trades by date
        trades_by_date = {}
        for t in trades:
            if t.date not in trades_by_date:
                trades_by_date[t.date] = []
            trades_by_date[t.date].append(t)
        
        for daily in dailies:
            lines.append(f"\n{'='*60}")
            lines.append(f"=== {daily.date} ===")
            lines.append(f"{'='*60}")
            
            day_trades = trades_by_date.get(daily.date, [])
            
            # Group by session
            for session in [Session.ASIA.value, Session.EUROPE.value, Session.USA.value]:
                session_trades = [t for t in day_trades if t.session == session]
                
                if session == Session.ASIA.value:
                    lines.append(f"\n--- {session} (00:00-08:00 UTC) ---")
                elif session == Session.EUROPE.value:
                    lines.append(f"\n--- {session} (08:00-16:00 UTC) ---")
                else:
                    lines.append(f"\n--- {session} (16:00-24:00 UTC) ---")
                
                if not session_trades:
                    lines.append("  No signals")
                else:
                    for t in session_trades:
                        entry_time = t.entry_time.split()[1] if ' ' in t.entry_time else t.entry_time
                        exit_time = t.exit_time.split()[1] if t.exit_time and ' ' in t.exit_time else t.exit_time
                        
                        pnl_sign = "+" if t.pnl_usd >= 0 else ""
                        result_mark = "[WIN]" if t.pnl_usd > 0 else "[LOSS]"
                        
                        lines.append(f"  [{entry_time[:5]}] {t.direction} entry @ ${t.entry_price:.2f}")
                        lines.append(f"          Pattern: {t.pattern}, RSI: {t.rsi_at_entry:.1f}")
                        exit_price_str = f"${t.exit_price:.2f}" if t.exit_price else "$?.??"
                        exit_time_str = exit_time[:5] if exit_time else "??:??"
                        lines.append(f"  [{exit_time_str}] EXIT @ {exit_price_str} -- {t.exit_reason}")
                        lines.append(f"          PnL: {pnl_sign}${t.pnl_usd:.2f} ({pnl_sign}{t.pnl_pct:.2f}%) {result_mark}")
                        lines.append(f"          Hold: {t.hold_bars} bars")
                        lines.append("")
            
            # Daily summary
            pnl_sign = "+" if daily.pnl_usd >= 0 else ""
            lines.append(f"\n>>> DAY SUMMARY: {daily.trades} trades, {daily.wins}W/{daily.losses}L, PnL: {pnl_sign}${daily.pnl_usd:.2f}")
            lines.append(f"    ASIA: {daily.asia_trades} trades, ${daily.asia_pnl:.2f}")
            lines.append(f"    EUROPE: {daily.europe_trades} trades, ${daily.europe_pnl:.2f}")
            lines.append(f"    USA: {daily.usa_trades} trades, ${daily.usa_pnl:.2f}")
        
        with open(self.run_dir / "daily_log.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
    
    def _generate_trades_csv(self, results: Dict[str, Any]) -> None:
        """Generate trades CSV"""
        trades = results['trades']
        
        rows = []
        for t in trades:
            rows.append({
                "id": t.id,
                "date": t.date,
                "session": t.session,
                "direction": t.direction,
                "pattern": t.pattern,
                "entry_time": t.entry_time,
                "entry_price": t.entry_price,
                "exit_time": t.exit_time,
                "exit_price": t.exit_price,
                "exit_reason": t.exit_reason,
                "pnl_pct": round(t.pnl_pct, 4),
                "pnl_usd": round(t.pnl_usd, 2),
                "hold_bars": t.hold_bars,
                "rsi_at_entry": round(t.rsi_at_entry, 2)
            })
        
        df = pd.DataFrame(rows)
        df.to_csv(self.run_dir / "trades.csv", index=False)
    
    def _generate_summary(self, results: Dict[str, Any]) -> None:
        """Generate markdown summary"""
        trades = results['trades']
        dailies = results['daily_summaries']
        
        # Calculate statistics
        total_pnl = sum(t.pnl_usd for t in trades)
        wins = [t for t in trades if t.pnl_usd > 0]
        losses = [t for t in trades if t.pnl_usd <= 0]
        
        # By session
        asia_trades = [t for t in trades if t.session == Session.ASIA.value]
        europe_trades = [t for t in trades if t.session == Session.EUROPE.value]
        usa_trades = [t for t in trades if t.session == Session.USA.value]
        
        # By direction
        long_trades = [t for t in trades if t.direction == Direction.LONG.value]
        short_trades = [t for t in trades if t.direction == Direction.SHORT.value]
        
        # By pattern
        exhaustion_trades = [t for t in trades if t.pattern == "Exhaustion"]
        divergence_trades = [t for t in trades if t.pattern == "Divergence"]
        
        def calc_stats(trade_list):
            if not trade_list:
                return {"count": 0, "wins": 0, "wr": 0, "pnl": 0, "avg": 0}
            pnl = sum(t.pnl_usd for t in trade_list)
            w = len([t for t in trade_list if t.pnl_usd > 0])
            return {
                "count": len(trade_list),
                "wins": w,
                "wr": w / len(trade_list) * 100,
                "pnl": pnl,
                "avg": pnl / len(trade_list)
            }
        
        summary = f"""# January 2026 Simulation Summary

**Run Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')}  
**Period:** January 1-27, 2026

---

## Configuration

| Parameter | Value |
|-----------|-------|
| Margin | ${self.config.margin} |
| Leverage | {self.config.leverage}x |
| Position Size | ${self.config.notional} |
| Take Profit | {self.config.tp_pct}% |
| Stop Loss | {self.config.sl_pct}% |
| Fees (round trip) | {self.config.total_fee_pct:.3f}% |

---

## Overall Performance

| Metric | Value |
|--------|-------|
| Total Trades | {len(trades)} |
| Wins | {len(wins)} |
| Losses | {len(losses)} |
| Win Rate | {len(wins)/len(trades)*100 if trades else 0:.1f}% |
| **Total PnL** | **${total_pnl:.2f}** |
| PnL % | {total_pnl/self.config.notional*100 if self.config.notional else 0:.2f}% |
| Avg PnL/Trade | ${total_pnl/len(trades) if trades else 0:.2f} |
| Return on Margin | {total_pnl/self.config.margin*100 if self.config.margin else 0:.1f}% |

---

## Performance by Session

| Session | Trades | Wins | Win Rate | PnL | Avg PnL |
|---------|--------|------|----------|-----|---------|
"""
        
        for name, tlist in [("ASIA", asia_trades), ("EUROPE", europe_trades), ("USA", usa_trades)]:
            s = calc_stats(tlist)
            pnl_sign = "+" if s["pnl"] >= 0 else ""
            summary += f"| {name} | {s['count']} | {s['wins']} | {s['wr']:.1f}% | {pnl_sign}${s['pnl']:.2f} | ${s['avg']:.2f} |\n"
        
        summary += """
---

## Performance by Direction

| Direction | Trades | Wins | Win Rate | PnL | Avg PnL |
|-----------|--------|------|----------|-----|---------|
"""
        
        for name, tlist in [("LONG", long_trades), ("SHORT", short_trades)]:
            s = calc_stats(tlist)
            pnl_sign = "+" if s["pnl"] >= 0 else ""
            summary += f"| {name} | {s['count']} | {s['wins']} | {s['wr']:.1f}% | {pnl_sign}${s['pnl']:.2f} | ${s['avg']:.2f} |\n"
        
        summary += """
---

## Performance by Pattern

| Pattern | Trades | Wins | Win Rate | PnL | Avg PnL |
|---------|--------|------|----------|-----|---------|
"""
        
        for name, tlist in [("Exhaustion", exhaustion_trades), ("Divergence", divergence_trades)]:
            s = calc_stats(tlist)
            pnl_sign = "+" if s["pnl"] >= 0 else ""
            summary += f"| {name} | {s['count']} | {s['wins']} | {s['wr']:.1f}% | {pnl_sign}${s['pnl']:.2f} | ${s['avg']:.2f} |\n"
        
        summary += """
---

## Daily Performance

| Date | Trades | W/L | PnL | Cumulative |
|------|--------|-----|-----|------------|
"""
        
        cumulative = 0
        for d in dailies:
            cumulative += d.pnl_usd
            pnl_sign = "+" if d.pnl_usd >= 0 else ""
            cum_sign = "+" if cumulative >= 0 else ""
            summary += f"| {d.date} | {d.trades} | {d.wins}/{d.losses} | {pnl_sign}${d.pnl_usd:.2f} | {cum_sign}${cumulative:.2f} |\n"
        
        # Best/worst days
        if dailies:
            best_day = max(dailies, key=lambda x: x.pnl_usd)
            worst_day = min(dailies, key=lambda x: x.pnl_usd)
            
            summary += f"""
---

## Notable Days

| | Date | PnL | Trades |
|---|------|-----|--------|
| **Best Day** | {best_day.date} | +${best_day.pnl_usd:.2f} | {best_day.trades} |
| **Worst Day** | {worst_day.date} | ${worst_day.pnl_usd:.2f} | {worst_day.trades} |

---

## Conclusion

"""
        
        if total_pnl > 0:
            summary += f"""**STATUS: PROFITABLE**

- Generated **${total_pnl:.2f}** profit on ${self.config.margin} margin
- Return on margin: **{total_pnl/self.config.margin*100:.1f}%**
- Average {len(trades)/len(dailies):.1f} trades per day
"""
        else:
            summary += f"""**STATUS: UNPROFITABLE**

- Lost **${abs(total_pnl):.2f}** on ${self.config.margin} margin
- Loss on margin: **{total_pnl/self.config.margin*100:.1f}%**
"""
        
        summary += f"""
---

*Simulation completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""
        
        with open(self.run_dir / "summary.md", "w", encoding="utf-8") as f:
            f.write(summary)


def main():
    """Main entry point"""
    print("=" * 60)
    print("JANUARY 2026 TRADING SIMULATION")
    print("=" * 60)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Config
    config = TradeConfig(
        margin=10.0,
        leverage=50,
        notional=500.0,
        tp_pct=3.0,
        sl_pct=1.0
    )
    
    print(f"\nConfiguration:")
    print(f"  Margin: ${config.margin}")
    print(f"  Leverage: {config.leverage}x")
    print(f"  Position: ${config.notional}")
    print(f"  TP: {config.tp_pct}%, SL: {config.sl_pct}%")
    
    # Load data
    data_dir = Path("c:/crypto_ml_cursor_pack/dataset")
    loader = DataLoader(data_dir)
    
    # Configurable period
    start_date = "2024-04-01"
    end_date = "2024-04-30"
    
    print(f"\n[1/4] Loading data ({start_date} to {end_date})...")
    eth_df = loader.load("ETHUSDT", start_date, end_date)
    btc_df = loader.load("BTCUSDT", start_date, end_date)
    
    print(f"  ETH bars: {len(eth_df)}")
    print(f"  BTC bars: {len(btc_df)}")
    
    # Generate features
    print("\n[2/4] Generating features...")
    feature_gen = FeatureGenerator()
    df = feature_gen.generate(eth_df, btc_df)
    print(f"  Features generated: {len([c for c in df.columns if c not in ['timestamp', 'open_time', 'open', 'high', 'low', 'close', 'volume']])}")
    
    # Run simulation
    print("\n[3/4] Running simulation...")
    simulator = TradingSimulator(config)
    results = simulator.run(df)
    
    # Generate reports
    print("\n[4/4] Generating reports...")
    run_dir = Path("c:/crypto_ml_cursor_pack/runs") / f"january_2026_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    reporter = ReportGenerator(run_dir, config)
    reporter.generate(results)
    
    # Print summary
    print("\n" + "=" * 60)
    print("SIMULATION COMPLETE")
    print("=" * 60)
    print(f"Total Trades: {results['total_trades']}")
    print(f"Win Rate: {results['win_rate']:.1f}%")
    print(f"Total PnL: ${results['total_pnl_usd']:.2f}")
    print(f"Return on Margin: {results['total_pnl_usd']/config.margin*100:.1f}%")
    print(f"\nReports: {run_dir}")


if __name__ == "__main__":
    main()
