"""
Backtest Engine for Crypto ML Futures Bot.

Features:
- Trade simulation: entry → SL/TP/liquidation
- Intrabar rules (conservative priority: SL first by default)
- One position at a time
- Fees and slippage accounting
- Liquidation modeling (isolated margin)
- Reports: equity curve, metrics, CSV trades

Risk:Reward = 1:3 (fixed)
"""

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import List, Dict, Any, Optional, Callable, Tuple
import math

import pandas as pd
import numpy as np

from src.logger import setup_logger, get_logger
from src.config import load_config, Config


class Direction(Enum):
    """Trade direction."""
    LONG = "LONG"
    SHORT = "SHORT"
    NONE = "NONE"


class ExitReason(Enum):
    """Reason for trade exit."""
    TP = "TP"           # Take profit hit
    SL = "SL"           # Stop loss hit
    LIQ = "LIQ"         # Liquidation
    SIGNAL = "SIGNAL"   # Opposite signal (optional)
    END = "END"         # End of backtest period


@dataclass
class Trade:
    """Represents a single trade."""
    trade_id: int
    direction: Direction
    entry_time: int          # ms timestamp
    entry_price: float       # Actual entry price (after slippage)
    entry_price_raw: float   # Signal price before slippage
    position_size: float     # In base currency (ETH)
    position_value: float    # In quote currency (USDT)
    leverage: int
    margin: float            # Required margin
    
    sl_price: float          # Stop loss price
    tp_price: float          # Take profit price
    liq_price: float         # Liquidation price
    
    exit_time: Optional[int] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[ExitReason] = None
    
    pnl_gross: float = 0.0   # PnL before fees
    pnl_net: float = 0.0     # PnL after fees
    fee_entry: float = 0.0
    fee_exit: float = 0.0
    
    bars_held: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "trade_id": self.trade_id,
            "direction": self.direction.value,
            "entry_time": self.entry_time,
            "entry_time_str": datetime.fromtimestamp(self.entry_time / 1000, tz=timezone.utc).isoformat(),
            "entry_price": self.entry_price,
            "entry_price_raw": self.entry_price_raw,
            "position_size": self.position_size,
            "position_value": self.position_value,
            "leverage": self.leverage,
            "margin": self.margin,
            "sl_price": self.sl_price,
            "tp_price": self.tp_price,
            "liq_price": self.liq_price,
            "exit_time": self.exit_time,
            "exit_time_str": datetime.fromtimestamp(self.exit_time / 1000, tz=timezone.utc).isoformat() if self.exit_time else None,
            "exit_price": self.exit_price,
            "exit_reason": self.exit_reason.value if self.exit_reason else None,
            "pnl_gross": self.pnl_gross,
            "pnl_net": self.pnl_net,
            "fee_entry": self.fee_entry,
            "fee_exit": self.fee_exit,
            "bars_held": self.bars_held
        }


@dataclass
class Signal:
    """Trading signal from strategy."""
    timestamp: int           # ms timestamp
    direction: Direction     # LONG, SHORT, or NONE
    sl_distance_pct: float   # SL distance in % from entry
    
    @property
    def tp_distance_pct(self) -> float:
        """TP distance = 3 × SL distance (RR = 1:3)."""
        return self.sl_distance_pct * 3.0


@dataclass
class BacktestConfig:
    """Backtest configuration."""
    # Capital
    initial_capital: float = 10000.0
    
    # Position sizing
    leverage: int = 10
    margin_per_trade_pct: float = 10.0  # % of capital per trade
    
    # Fees (in %)
    taker_fee_pct: float = 0.04
    maker_fee_pct: float = 0.02
    use_taker_fee: bool = True  # Conservative
    
    # Slippage (basis points)
    slippage_bps: int = 5
    
    # Intrabar priority
    intrabar_priority: str = "conservative"  # "conservative" (SL first) or "aggressive" (TP first)
    
    # Liquidation
    maintenance_margin_rate: float = 0.004  # 0.4% for Binance Futures
    
    # Frequency limits
    max_trades_per_hour: int = 30  # 0 = no limit
    cooldown_bars: int = 0         # Bars to wait after trade close
    
    @property
    def fee_pct(self) -> float:
        return self.taker_fee_pct if self.use_taker_fee else self.maker_fee_pct
    
    @property
    def slippage_pct(self) -> float:
        return self.slippage_bps / 10000.0


@dataclass
class BacktestResult:
    """Result of a backtest run."""
    # Config
    config: BacktestConfig
    start_time: int
    end_time: int
    
    # Trades
    trades: List[Trade]
    
    # Equity curve (list of (timestamp, equity) tuples)
    equity_curve: List[Tuple[int, float]]
    
    # Metrics
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    liquidations: int = 0
    
    total_pnl: float = 0.0
    total_fees: float = 0.0
    
    win_rate: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    profit_factor: float = 0.0
    expectancy: float = 0.0
    
    max_drawdown_pct: float = 0.0
    max_drawdown_abs: float = 0.0
    
    sharpe_ratio: float = 0.0
    
    trades_per_day: float = 0.0
    trades_per_hour: float = 0.0
    avg_bars_held: float = 0.0
    
    final_equity: float = 0.0
    return_pct: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "start_time": datetime.fromtimestamp(self.start_time / 1000, tz=timezone.utc).isoformat(),
            "end_time": datetime.fromtimestamp(self.end_time / 1000, tz=timezone.utc).isoformat(),
            "initial_capital": self.config.initial_capital,
            "final_equity": self.final_equity,
            "return_pct": self.return_pct,
            "total_trades": self.total_trades,
            "winning_trades": self.winning_trades,
            "losing_trades": self.losing_trades,
            "liquidations": self.liquidations,
            "win_rate": self.win_rate,
            "total_pnl": self.total_pnl,
            "total_fees": self.total_fees,
            "avg_win": self.avg_win,
            "avg_loss": self.avg_loss,
            "profit_factor": self.profit_factor,
            "expectancy": self.expectancy,
            "max_drawdown_pct": self.max_drawdown_pct,
            "max_drawdown_abs": self.max_drawdown_abs,
            "sharpe_ratio": self.sharpe_ratio,
            "trades_per_day": self.trades_per_day,
            "trades_per_hour": self.trades_per_hour,
            "avg_bars_held": self.avg_bars_held
        }


class BacktestEngine:
    """
    Backtest engine for futures trading.
    
    Key features:
    - One position at a time
    - RR = 1:3 fixed
    - Intrabar SL/TP/Liquidation checks
    - Fees and slippage
    """
    
    def __init__(self, config: Optional[BacktestConfig] = None):
        self.config = config or BacktestConfig()
        self.logger = get_logger("crypto_ml.backtest")
        
        # State
        self.equity = self.config.initial_capital
        self.current_trade: Optional[Trade] = None
        self.trades: List[Trade] = []
        self.equity_curve: List[Tuple[int, float]] = []
        self.trade_counter = 0
        
        # Cooldown tracking
        self.last_trade_close_bar = -self.config.cooldown_bars - 1
        self.hourly_trade_counts: Dict[int, int] = {}  # hour_timestamp -> count
        
    def reset(self):
        """Reset engine state for new backtest."""
        self.equity = self.config.initial_capital
        self.current_trade = None
        self.trades = []
        self.equity_curve = []
        self.trade_counter = 0
        self.last_trade_close_bar = -self.config.cooldown_bars - 1
        self.hourly_trade_counts = {}
    
    def _apply_slippage(self, price: float, direction: Direction, is_entry: bool) -> float:
        """
        Apply slippage to price (conservative: worse for trader).
        
        Entry LONG: price goes UP
        Entry SHORT: price goes DOWN
        Exit LONG: price goes DOWN
        Exit SHORT: price goes UP
        """
        slippage = price * self.config.slippage_pct
        
        if direction == Direction.LONG:
            if is_entry:
                return price + slippage  # Buy higher
            else:
                return price - slippage  # Sell lower
        else:  # SHORT
            if is_entry:
                return price - slippage  # Sell lower
            else:
                return price + slippage  # Buy higher
    
    def _calculate_liquidation_price(
        self,
        entry_price: float,
        direction: Direction,
        leverage: int
    ) -> float:
        """
        Calculate liquidation price for isolated margin.
        
        Simplified formula for Binance Futures (isolated):
        LONG: liq_price = entry_price * (1 - 1/leverage + maintenance_margin_rate)
        SHORT: liq_price = entry_price * (1 + 1/leverage - maintenance_margin_rate)
        """
        mmr = self.config.maintenance_margin_rate
        
        if direction == Direction.LONG:
            liq_price = entry_price * (1 - 1/leverage + mmr)
        else:  # SHORT
            liq_price = entry_price * (1 + 1/leverage - mmr)
        
        return liq_price
    
    def _calculate_sl_tp_prices(
        self,
        entry_price: float,
        direction: Direction,
        sl_distance_pct: float
    ) -> Tuple[float, float]:
        """
        Calculate SL and TP prices.
        RR = 1:3, so TP distance = 3 × SL distance.
        """
        tp_distance_pct = sl_distance_pct * 3.0
        
        if direction == Direction.LONG:
            sl_price = entry_price * (1 - sl_distance_pct / 100)
            tp_price = entry_price * (1 + tp_distance_pct / 100)
        else:  # SHORT
            sl_price = entry_price * (1 + sl_distance_pct / 100)
            tp_price = entry_price * (1 - tp_distance_pct / 100)
        
        return sl_price, tp_price
    
    def _can_open_trade(self, bar_idx: int, timestamp: int) -> bool:
        """Check if we can open a new trade (cooldown, frequency limits)."""
        # Already have a position
        if self.current_trade is not None:
            return False
        
        # Cooldown check
        if bar_idx - self.last_trade_close_bar < self.config.cooldown_bars:
            return False
        
        # Hourly limit check
        if self.config.max_trades_per_hour > 0:
            hour_ts = (timestamp // 3600000) * 3600000  # Round to hour
            hour_count = self.hourly_trade_counts.get(hour_ts, 0)
            if hour_count >= self.config.max_trades_per_hour:
                return False
        
        return True
    
    def _open_trade(
        self,
        signal: Signal,
        bar: pd.Series,
        bar_idx: int
    ) -> Trade:
        """Open a new trade based on signal."""
        # Entry price with slippage
        entry_price_raw = bar["close"]
        entry_price = self._apply_slippage(entry_price_raw, signal.direction, is_entry=True)
        
        # Position sizing
        margin = self.equity * (self.config.margin_per_trade_pct / 100)
        position_value = margin * self.config.leverage
        position_size = position_value / entry_price
        
        # Entry fee
        fee_entry = position_value * (self.config.fee_pct / 100)
        
        # SL/TP prices
        sl_price, tp_price = self._calculate_sl_tp_prices(
            entry_price, signal.direction, signal.sl_distance_pct
        )
        
        # Liquidation price
        liq_price = self._calculate_liquidation_price(
            entry_price, signal.direction, self.config.leverage
        )
        
        # Create trade
        self.trade_counter += 1
        trade = Trade(
            trade_id=self.trade_counter,
            direction=signal.direction,
            entry_time=signal.timestamp,
            entry_price=entry_price,
            entry_price_raw=entry_price_raw,
            position_size=position_size,
            position_value=position_value,
            leverage=self.config.leverage,
            margin=margin,
            sl_price=sl_price,
            tp_price=tp_price,
            liq_price=liq_price,
            fee_entry=fee_entry
        )
        
        # Deduct entry fee from equity
        self.equity -= fee_entry
        
        # Track hourly trades
        hour_ts = (signal.timestamp // 3600000) * 3600000
        self.hourly_trade_counts[hour_ts] = self.hourly_trade_counts.get(hour_ts, 0) + 1
        
        self.current_trade = trade
        return trade
    
    def _check_exit(
        self,
        trade: Trade,
        bar: pd.Series
    ) -> Optional[Tuple[ExitReason, float]]:
        """
        Check if trade should exit based on bar's high/low.
        
        Returns (exit_reason, exit_price) or None.
        """
        high = bar["high"]
        low = bar["low"]
        
        # Determine which prices to check based on direction
        if trade.direction == Direction.LONG:
            # LONG: SL and LIQ triggered by low, TP triggered by high
            sl_triggered = low <= trade.sl_price
            tp_triggered = high >= trade.tp_price
            liq_triggered = low <= trade.liq_price
        else:  # SHORT
            # SHORT: SL and LIQ triggered by high, TP triggered by low
            sl_triggered = high >= trade.sl_price
            tp_triggered = low <= trade.tp_price
            liq_triggered = high >= trade.liq_price
        
        # Determine exit based on priority
        if self.config.intrabar_priority == "conservative":
            # Check in order: LIQ -> SL -> TP
            if liq_triggered:
                return (ExitReason.LIQ, trade.liq_price)
            elif sl_triggered:
                return (ExitReason.SL, trade.sl_price)
            elif tp_triggered:
                return (ExitReason.TP, trade.tp_price)
        else:  # aggressive
            # Check in order: LIQ -> TP -> SL
            if liq_triggered:
                return (ExitReason.LIQ, trade.liq_price)
            elif tp_triggered:
                return (ExitReason.TP, trade.tp_price)
            elif sl_triggered:
                return (ExitReason.SL, trade.sl_price)
        
        return None
    
    def _close_trade(
        self,
        trade: Trade,
        exit_reason: ExitReason,
        exit_price: float,
        exit_time: int,
        bar_idx: int
    ):
        """Close the current trade and update equity."""
        # Apply slippage to exit price
        exit_price_slipped = self._apply_slippage(exit_price, trade.direction, is_entry=False)
        
        # For liquidation, use liquidation price exactly
        if exit_reason == ExitReason.LIQ:
            exit_price_slipped = trade.liq_price
        
        # Calculate PnL
        if trade.direction == Direction.LONG:
            price_change_pct = (exit_price_slipped - trade.entry_price) / trade.entry_price
        else:  # SHORT
            price_change_pct = (trade.entry_price - exit_price_slipped) / trade.entry_price
        
        pnl_gross = trade.position_value * price_change_pct
        
        # Exit fee
        exit_value = trade.position_value * (1 + price_change_pct)
        fee_exit = exit_value * (self.config.fee_pct / 100)
        
        # For liquidation, PnL = -margin (lose all margin)
        if exit_reason == ExitReason.LIQ:
            pnl_gross = -trade.margin
            fee_exit = 0  # No exit fee on liquidation
        
        pnl_net = pnl_gross - fee_exit
        
        # Update trade
        trade.exit_time = exit_time
        trade.exit_price = exit_price_slipped
        trade.exit_reason = exit_reason
        trade.pnl_gross = pnl_gross
        trade.pnl_net = pnl_net
        trade.fee_exit = fee_exit
        
        # Update equity
        self.equity += pnl_net
        
        # Record trade
        self.trades.append(trade)
        self.current_trade = None
        self.last_trade_close_bar = bar_idx
    
    def run(
        self,
        data: pd.DataFrame,
        signal_generator: Callable[[pd.DataFrame, int], Optional[Signal]]
    ) -> BacktestResult:
        """
        Run backtest on data.
        
        Args:
            data: DataFrame with OHLCV data (must have open_time, open, high, low, close, volume)
            signal_generator: Function that takes (data, bar_index) and returns Signal or None
            
        Returns:
            BacktestResult with all metrics
        """
        self.reset()
        
        # Ensure data is sorted
        data = data.sort_values("open_time").reset_index(drop=True)
        
        self.logger.info(f"Starting backtest on {len(data):,} bars")
        
        start_time = int(data["open_time"].iloc[0])
        end_time = int(data["open_time"].iloc[-1])
        
        # Record initial equity
        self.equity_curve.append((start_time, self.equity))
        
        # Main loop
        for bar_idx in range(len(data)):
            bar = data.iloc[bar_idx]
            timestamp = int(bar["open_time"])
            
            # Check for exit if we have a position
            if self.current_trade is not None:
                self.current_trade.bars_held += 1
                exit_result = self._check_exit(self.current_trade, bar)
                
                if exit_result:
                    exit_reason, exit_price = exit_result
                    self._close_trade(
                        self.current_trade,
                        exit_reason,
                        exit_price,
                        timestamp,
                        bar_idx
                    )
            
            # Generate signal and potentially open new trade
            if self._can_open_trade(bar_idx, timestamp):
                signal = signal_generator(data, bar_idx)
                
                if signal and signal.direction != Direction.NONE:
                    self._open_trade(signal, bar, bar_idx)
            
            # Record equity (including unrealized PnL)
            equity_snapshot = self.equity
            if self.current_trade:
                # Add unrealized PnL
                if self.current_trade.direction == Direction.LONG:
                    unrealized_pnl = self.current_trade.position_value * (
                        (bar["close"] - self.current_trade.entry_price) / self.current_trade.entry_price
                    )
                else:
                    unrealized_pnl = self.current_trade.position_value * (
                        (self.current_trade.entry_price - bar["close"]) / self.current_trade.entry_price
                    )
                equity_snapshot += unrealized_pnl
            
            self.equity_curve.append((timestamp, equity_snapshot))
        
        # Close any remaining position at end
        if self.current_trade:
            last_bar = data.iloc[-1]
            self._close_trade(
                self.current_trade,
                ExitReason.END,
                float(last_bar["close"]),
                int(last_bar["open_time"]),
                len(data) - 1
            )
        
        # Calculate metrics
        result = self._calculate_metrics(start_time, end_time)
        
        self.logger.info(
            f"Backtest complete: {result.total_trades} trades, "
            f"PnL: {result.total_pnl:.2f}, Win rate: {result.win_rate:.1%}"
        )
        
        return result
    
    def _calculate_metrics(self, start_time: int, end_time: int) -> BacktestResult:
        """Calculate backtest metrics."""
        result = BacktestResult(
            config=self.config,
            start_time=start_time,
            end_time=end_time,
            trades=self.trades,
            equity_curve=self.equity_curve
        )
        
        result.total_trades = len(self.trades)
        
        if result.total_trades == 0:
            result.final_equity = self.equity
            return result
        
        # Win/loss stats
        wins = [t for t in self.trades if t.pnl_net > 0]
        losses = [t for t in self.trades if t.pnl_net <= 0]
        
        result.winning_trades = len(wins)
        result.losing_trades = len(losses)
        result.liquidations = len([t for t in self.trades if t.exit_reason == ExitReason.LIQ])
        
        result.win_rate = result.winning_trades / result.total_trades if result.total_trades > 0 else 0
        
        # PnL stats
        result.total_pnl = sum(t.pnl_net for t in self.trades)
        result.total_fees = sum(t.fee_entry + t.fee_exit for t in self.trades)
        
        result.avg_win = sum(t.pnl_net for t in wins) / len(wins) if wins else 0
        result.avg_loss = sum(t.pnl_net for t in losses) / len(losses) if losses else 0
        
        total_wins = sum(t.pnl_net for t in wins)
        total_losses = abs(sum(t.pnl_net for t in losses))
        result.profit_factor = total_wins / total_losses if total_losses > 0 else float('inf')
        
        result.expectancy = result.total_pnl / result.total_trades
        
        # Drawdown
        equity_values = [e[1] for e in self.equity_curve]
        peak = equity_values[0]
        max_dd_abs = 0
        max_dd_pct = 0
        
        for eq in equity_values:
            if eq > peak:
                peak = eq
            dd = peak - eq
            dd_pct = dd / peak if peak > 0 else 0
            if dd > max_dd_abs:
                max_dd_abs = dd
            if dd_pct > max_dd_pct:
                max_dd_pct = dd_pct
        
        result.max_drawdown_abs = max_dd_abs
        result.max_drawdown_pct = max_dd_pct
        
        # Sharpe ratio (simplified, daily returns)
        if len(equity_values) > 1:
            returns = np.diff(equity_values) / equity_values[:-1]
            if len(returns) > 0 and np.std(returns) > 0:
                # Annualized (assuming 1m bars, ~525600 bars/year)
                result.sharpe_ratio = np.mean(returns) / np.std(returns) * np.sqrt(525600)
        
        # Trade frequency
        duration_hours = (end_time - start_time) / 3600000
        duration_days = duration_hours / 24
        
        result.trades_per_hour = result.total_trades / duration_hours if duration_hours > 0 else 0
        result.trades_per_day = result.total_trades / duration_days if duration_days > 0 else 0
        result.avg_bars_held = sum(t.bars_held for t in self.trades) / result.total_trades
        
        # Final
        result.final_equity = self.equity
        result.return_pct = (self.equity - self.config.initial_capital) / self.config.initial_capital
        
        return result
    
    def export_trades(self, output_path: str) -> str:
        """Export trades to CSV."""
        if not self.trades:
            self.logger.warning("No trades to export")
            return ""
        
        df = pd.DataFrame([t.to_dict() for t in self.trades])
        
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        df.to_csv(path, index=False)
        self.logger.info(f"Exported {len(self.trades)} trades to {output_path}")
        
        return str(path)
    
    def export_equity_curve(self, output_path: str) -> str:
        """Export equity curve to CSV."""
        df = pd.DataFrame(self.equity_curve, columns=["timestamp", "equity"])
        df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        df.to_csv(path, index=False)
        return str(path)


def print_backtest_report(result: BacktestResult) -> None:
    """Print formatted backtest report."""
    print("\n" + "=" * 70)
    print("BACKTEST REPORT")
    print("=" * 70)
    
    print(f"\n{'Period:':<25} {datetime.fromtimestamp(result.start_time/1000, tz=timezone.utc).date()} "
          f"to {datetime.fromtimestamp(result.end_time/1000, tz=timezone.utc).date()}")
    print(f"{'Initial Capital:':<25} ${result.config.initial_capital:,.2f}")
    print(f"{'Final Equity:':<25} ${result.final_equity:,.2f}")
    print(f"{'Return:':<25} {result.return_pct:+.2%}")
    
    print("\n" + "-" * 70)
    print("TRADE STATISTICS")
    print("-" * 70)
    
    print(f"{'Total Trades:':<25} {result.total_trades}")
    print(f"{'Winning Trades:':<25} {result.winning_trades} ({result.win_rate:.1%})")
    print(f"{'Losing Trades:':<25} {result.losing_trades}")
    print(f"{'Liquidations:':<25} {result.liquidations}")
    
    print(f"\n{'Total PnL:':<25} ${result.total_pnl:+,.2f}")
    print(f"{'Total Fees:':<25} ${result.total_fees:,.2f}")
    print(f"{'Average Win:':<25} ${result.avg_win:+,.2f}")
    print(f"{'Average Loss:':<25} ${result.avg_loss:+,.2f}")
    print(f"{'Profit Factor:':<25} {result.profit_factor:.2f}")
    print(f"{'Expectancy:':<25} ${result.expectancy:+,.2f}")
    
    print("\n" + "-" * 70)
    print("RISK METRICS")
    print("-" * 70)
    
    print(f"{'Max Drawdown:':<25} {result.max_drawdown_pct:.2%} (${result.max_drawdown_abs:,.2f})")
    print(f"{'Sharpe Ratio:':<25} {result.sharpe_ratio:.2f}")
    
    print("\n" + "-" * 70)
    print("FREQUENCY")
    print("-" * 70)
    
    print(f"{'Trades per Day:':<25} {result.trades_per_day:.1f}")
    print(f"{'Trades per Hour:':<25} {result.trades_per_hour:.2f}")
    print(f"{'Avg Bars Held:':<25} {result.avg_bars_held:.1f}")
    
    print("\n" + "=" * 70)


# Example signal generator (random for testing)
def random_signal_generator(data: pd.DataFrame, bar_idx: int, seed: int = 42) -> Optional[Signal]:
    """
    Random signal generator for testing.
    
    Generates LONG/SHORT/NONE with 5%/5%/90% probability.
    """
    import random
    random.seed(seed + bar_idx)
    
    # Skip first 100 bars for warmup
    if bar_idx < 100:
        return None
    
    r = random.random()
    
    if r < 0.005:  # 0.5% chance LONG
        return Signal(
            timestamp=int(data.iloc[bar_idx]["open_time"]),
            direction=Direction.LONG,
            sl_distance_pct=0.5  # 0.5% SL, 1.5% TP
        )
    elif r < 0.01:  # 0.5% chance SHORT
        return Signal(
            timestamp=int(data.iloc[bar_idx]["open_time"]),
            direction=Direction.SHORT,
            sl_distance_pct=0.5
        )
    
    return None


if __name__ == "__main__":
    import sys
    import glob
    
    # Setup logging
    config = load_config()
    setup_logger("crypto_ml", level="INFO", log_format="text")
    setup_logger("crypto_ml.backtest", level="INFO", log_format="text")
    
    # Find data file
    data_files = glob.glob("dataset/ETHUSDT_1m_*.parquet")
    if not data_files:
        print("ERROR: No data file found. Run: python -m src.downloader")
        sys.exit(1)
    
    # Load data
    print(f"Loading data from {data_files[0]}...")
    df = pd.read_parquet(data_files[0])
    
    # Use only first month for quick test
    df = df.head(44640)  # ~1 month
    print(f"Testing on {len(df):,} bars")
    
    # Create backtest config
    bt_config = BacktestConfig(
        initial_capital=10000.0,
        leverage=10,
        margin_per_trade_pct=10.0,
        taker_fee_pct=0.04,
        slippage_bps=5,
        intrabar_priority="conservative"
    )
    
    # Run backtest
    engine = BacktestEngine(bt_config)
    result = engine.run(df, random_signal_generator)
    
    # Print report
    print_backtest_report(result)
    
    # Export trades
    if result.total_trades > 0:
        engine.export_trades("reports/test_trades.csv")
        engine.export_equity_curve("reports/test_equity.csv")
        print("\nExported trades to reports/test_trades.csv")
        print("Exported equity curve to reports/test_equity.csv")
