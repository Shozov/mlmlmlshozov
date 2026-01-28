"""
Overbought Research for ETH Asia Session.

Research pipeline:
1. Download/load ETH + BTC data for specific periods
2. Generate overbought features
3. Run pattern-based backtest
4. Save results to runs/overbought_asia_<run_id>/

IMPORTANT: Prints status every 2-5 seconds as required.
"""

import os
import sys
import json
import time
import hashlib
from datetime import datetime, timezone, timedelta
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional, List, Dict, Any, Tuple
from enum import Enum

import pandas as pd
import numpy as np
import requests

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.overbought_features import OverboughtFeatureGenerator, OverboughtConfig


# === CONFIGURATION ===

@dataclass
class ResearchConfig:
    """Configuration for overbought research."""
    # Data periods
    train_start: str = "2025-12-01"
    train_end: str = "2025-12-31"
    test_start: str = "2025-02-01"
    test_end: str = "2025-02-07"  # Few days only
    
    # Trading
    sl_pct: float = 0.5  # Stop loss %
    tp_pcts: List[float] = None  # Take profit levels to test
    
    # Session filter
    asia_start_hour: int = 0
    asia_end_hour: int = 8
    
    # Costs
    taker_fee_pct: float = 0.04
    slippage_bps: int = 5
    
    # Capital
    initial_capital: float = 10000.0
    leverage: int = 10
    margin_pct: float = 10.0
    
    # Patterns to test
    min_overbought_score: int = 2
    
    def __post_init__(self):
        if self.tp_pcts is None:
            self.tp_pcts = [0.5, 1.0, 1.5]


class Direction(Enum):
    LONG = "LONG"
    SHORT = "SHORT"


@dataclass
class Trade:
    """Single trade record."""
    id: int
    direction: str
    pattern: str
    entry_time: str
    entry_price: float
    sl_price: float
    tp_price: float
    exit_time: Optional[str] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None
    pnl: float = 0.0
    pnl_pct: float = 0.0
    bars_held: int = 0


# === DATA LOADING ===

class DataLoader:
    """Load or download data for specific periods."""
    
    BINANCE_FUTURES_URL = "https://fapi.binance.com/fapi/v1/klines"
    MAX_KLINES = 1500
    
    def __init__(self, data_dir: str = "dataset"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        self.last_status_time = time.time()
    
    def _print_status(self, msg: str, force: bool = False):
        """Print status if 2+ seconds passed."""
        now = time.time()
        if force or (now - self.last_status_time) >= 2:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")
            self.last_status_time = now
    
    def load_or_download(
        self, 
        symbol: str, 
        start_date: str, 
        end_date: str,
        interval: str = "1m"
    ) -> pd.DataFrame:
        """Load data from cache or download from Binance."""
        
        cache_file = self.data_dir / f"{symbol}_{interval}_{start_date}_{end_date}.parquet"
        
        if cache_file.exists():
            self._print_status(f"Loading {symbol} from cache: {cache_file.name}", force=True)
            return pd.read_parquet(cache_file)
        
        self._print_status(f"Downloading {symbol} {start_date} to {end_date}...", force=True)
        
        # Parse dates
        start_dt = datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        end_dt = datetime.strptime(end_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        end_dt = end_dt + timedelta(days=1) - timedelta(minutes=1)  # End of day
        
        start_ms = int(start_dt.timestamp() * 1000)
        end_ms = int(end_dt.timestamp() * 1000)
        
        # Download in batches
        all_klines = []
        current_start = start_ms
        batch_count = 0
        total_minutes = int((end_ms - start_ms) / 60000)
        
        while current_start < end_ms:
            params = {
                "symbol": symbol,
                "interval": interval,
                "startTime": current_start,
                "endTime": end_ms,
                "limit": self.MAX_KLINES
            }
            
            try:
                response = requests.get(self.BINANCE_FUTURES_URL, params=params, timeout=30)
                response.raise_for_status()
                batch = response.json()
            except Exception as e:
                self._print_status(f"Error downloading: {e}", force=True)
                time.sleep(1)
                continue
            
            if not batch:
                break
            
            all_klines.extend(batch)
            batch_count += 1
            
            # Progress
            downloaded_minutes = len(all_klines)
            pct = min(100, downloaded_minutes / total_minutes * 100)
            self._print_status(f"Downloading {symbol}: {downloaded_minutes:,}/{total_minutes:,} bars ({pct:.1f}%)")
            
            current_start = batch[-1][0] + 60000
            time.sleep(0.1)  # Rate limit
        
        self._print_status(f"Downloaded {len(all_klines):,} bars for {symbol}", force=True)
        
        # Convert to DataFrame
        columns = [
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades_count",
            "taker_buy_base_volume", "taker_buy_quote_volume", "ignore"
        ]
        
        df = pd.DataFrame(all_klines, columns=columns)
        df = df.drop(columns=["ignore"])
        
        # Convert types
        df["open_time"] = df["open_time"].astype("int64")
        for col in ["open", "high", "low", "close", "volume", "quote_volume",
                    "taker_buy_base_volume", "taker_buy_quote_volume"]:
            df[col] = df[col].astype("float64")
        df["trades_count"] = df["trades_count"].astype("int64")
        df["symbol"] = symbol
        
        # Remove duplicates and sort
        df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
        
        # Save to cache
        df.to_parquet(cache_file, index=False)
        self._print_status(f"Saved to cache: {cache_file.name}", force=True)
        
        return df


# === PATTERN DETECTOR ===

class PatternDetector:
    """Detect overbought patterns for trading signals."""
    
    def __init__(self, config: ResearchConfig):
        self.config = config
        self.last_status_time = time.time()
    
    def _print_status(self, msg: str, force: bool = False):
        now = time.time()
        if force or (now - self.last_status_time) >= 2:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")
            self.last_status_time = now
    
    def detect_patterns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Detect all patterns and add signal columns."""
        df = df.copy()
        n = len(df)
        
        self._print_status(f"Detecting patterns on {n:,} bars...", force=True)
        
        # Pattern 1: Overbought in Range (SHORT signal)
        # RSI > 70 + price in top 20% of range + low volatility
        df["signal_ob_range"] = (
            (df["rsi_overbought"] == 1) &
            (df["price_top_50"] == 1) &
            (df["is_range"] == 1) &
            (df["is_asia"] == 1)
        ).astype(int)
        
        # Pattern 2: RSI Divergence (SHORT signal)
        # Bearish divergence detected
        df["signal_divergence"] = (
            (df["bearish_divergence"] >= 1) &
            (df["is_asia"] == 1)
        ).astype(int)
        
        # Pattern 3: Momentum Exhaustion (SHORT signal)
        # RSI > 75 + volume/body/shadow patterns
        df["signal_exhaustion"] = (
            (df["rsi_extreme"] == 1) &
            (df["momentum_slowdown"] >= 0.5) &
            (df["is_asia"] == 1)
        ).astype(int)
        
        # Pattern 4: BTC Context (SHORT signal)
        # ETH overbought + BTC weakening
        if "btc_weakening" in df.columns:
            df["signal_btc_context"] = (
                (df["rsi_overbought"] == 1) &
                (df["btc_weakening"] == 1) &
                (df["is_asia"] == 1)
            ).astype(int)
        else:
            df["signal_btc_context"] = 0
        
        # Combined signal (any pattern)
        df["signal_short"] = (
            (df["signal_ob_range"] == 1) |
            (df["signal_divergence"] == 1) |
            (df["signal_exhaustion"] == 1) |
            (df["signal_btc_context"] == 1)
        ).astype(int)
        
        # Count signals
        signals = df["signal_short"].sum()
        self._print_status(f"Found {signals:,} SHORT signals", force=True)
        
        # Signal details
        for pattern in ["signal_ob_range", "signal_divergence", "signal_exhaustion", "signal_btc_context"]:
            count = df[pattern].sum()
            self._print_status(f"  {pattern}: {count:,} signals")
        
        return df


# === BACKTESTER ===

class PatternBacktester:
    """Backtest pattern-based strategy."""
    
    def __init__(self, config: ResearchConfig):
        self.config = config
        self.last_status_time = time.time()
    
    def _print_status(self, msg: str, force: bool = False):
        now = time.time()
        if force or (now - self.last_status_time) >= 2:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")
            self.last_status_time = now
    
    def _apply_slippage(self, price: float, direction: Direction, is_entry: bool) -> float:
        """Apply slippage to price."""
        slippage_pct = self.config.slippage_bps / 10000
        slippage = price * slippage_pct
        
        if direction == Direction.SHORT:
            return price - slippage if is_entry else price + slippage
        else:  # LONG
            return price + slippage if is_entry else price - slippage
    
    def run_backtest(
        self, 
        df: pd.DataFrame, 
        signal_col: str,
        tp_pct: float,
        direction: Direction = Direction.SHORT,
        pattern_name: str = "unknown"
    ) -> Tuple[List[Trade], Dict[str, Any]]:
        """
        Run backtest for a specific signal and TP level.
        
        Returns:
            trades: List of Trade objects
            metrics: Dictionary with performance metrics
        """
        df = df.copy().reset_index(drop=True)
        n = len(df)
        
        trades = []
        trade_id = 0
        in_position = False
        current_trade = None
        
        # Ensure datetime column
        if "datetime" not in df.columns:
            df["datetime"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        
        self._print_status(f"Backtesting {pattern_name} with TP={tp_pct}%...", force=True)
        
        for i in range(n):
            bar = df.iloc[i]
            
            # Progress every 5%
            if i % max(1, n // 20) == 0:
                pct = i / n * 100
                self._print_status(f"Backtest progress: {i:,}/{n:,} ({pct:.0f}%)")
            
            # Check exit if in position
            if in_position and current_trade:
                current_trade.bars_held += 1
                
                high, low = bar["high"], bar["low"]
                exit_price = None
                exit_reason = None
                
                if direction == Direction.SHORT:
                    # SL hit (price goes up)
                    if high >= current_trade.sl_price:
                        exit_price = current_trade.sl_price
                        exit_reason = "SL"
                    # TP hit (price goes down)
                    elif low <= current_trade.tp_price:
                        exit_price = current_trade.tp_price
                        exit_reason = "TP"
                else:  # LONG
                    if low <= current_trade.sl_price:
                        exit_price = current_trade.sl_price
                        exit_reason = "SL"
                    elif high >= current_trade.tp_price:
                        exit_price = current_trade.tp_price
                        exit_reason = "TP"
                
                if exit_price:
                    # Apply slippage
                    exit_price = self._apply_slippage(exit_price, direction, is_entry=False)
                    
                    # Calculate PnL
                    if direction == Direction.SHORT:
                        pnl_pct = (current_trade.entry_price - exit_price) / current_trade.entry_price
                    else:
                        pnl_pct = (exit_price - current_trade.entry_price) / current_trade.entry_price
                    
                    # Subtract fees
                    fee_pct = self.config.taker_fee_pct / 100 * 2  # Entry + exit
                    pnl_pct -= fee_pct
                    
                    # Update trade
                    current_trade.exit_time = bar["datetime"].isoformat() if hasattr(bar["datetime"], 'isoformat') else str(bar["datetime"])
                    current_trade.exit_price = exit_price
                    current_trade.exit_reason = exit_reason
                    current_trade.pnl_pct = pnl_pct * 100
                    current_trade.pnl = pnl_pct * self.config.initial_capital * self.config.leverage * (self.config.margin_pct / 100)
                    
                    trades.append(current_trade)
                    in_position = False
                    current_trade = None
            
            # Check for new signal
            if not in_position and bar[signal_col] == 1:
                trade_id += 1
                entry_price = self._apply_slippage(bar["close"], direction, is_entry=True)
                
                if direction == Direction.SHORT:
                    sl_price = entry_price * (1 + self.config.sl_pct / 100)
                    tp_price = entry_price * (1 - tp_pct / 100)
                else:
                    sl_price = entry_price * (1 - self.config.sl_pct / 100)
                    tp_price = entry_price * (1 + tp_pct / 100)
                
                current_trade = Trade(
                    id=trade_id,
                    direction=direction.value,
                    pattern=pattern_name,
                    entry_time=bar["datetime"].isoformat() if hasattr(bar["datetime"], 'isoformat') else str(bar["datetime"]),
                    entry_price=entry_price,
                    sl_price=sl_price,
                    tp_price=tp_price
                )
                in_position = True
        
        # Close any open position at end
        if in_position and current_trade:
            last_bar = df.iloc[-1]
            exit_price = self._apply_slippage(last_bar["close"], direction, is_entry=False)
            
            if direction == Direction.SHORT:
                pnl_pct = (current_trade.entry_price - exit_price) / current_trade.entry_price
            else:
                pnl_pct = (exit_price - current_trade.entry_price) / current_trade.entry_price
            
            fee_pct = self.config.taker_fee_pct / 100 * 2
            pnl_pct -= fee_pct
            
            current_trade.exit_time = last_bar["datetime"].isoformat() if hasattr(last_bar["datetime"], 'isoformat') else str(last_bar["datetime"])
            current_trade.exit_price = exit_price
            current_trade.exit_reason = "END"
            current_trade.pnl_pct = pnl_pct * 100
            current_trade.pnl = pnl_pct * self.config.initial_capital * self.config.leverage * (self.config.margin_pct / 100)
            trades.append(current_trade)
        
        # Calculate metrics
        metrics = self._calculate_metrics(trades, pattern_name, tp_pct)
        
        return trades, metrics
    
    def _calculate_metrics(self, trades: List[Trade], pattern: str, tp_pct: float) -> Dict[str, Any]:
        """Calculate performance metrics."""
        if not trades:
            return {
                "pattern": pattern,
                "tp_pct": tp_pct,
                "total_trades": 0,
                "win_rate": 0,
                "total_pnl": 0,
                "avg_pnl": 0,
                "profit_factor": 0
            }
        
        n = len(trades)
        wins = [t for t in trades if t.pnl > 0]
        losses = [t for t in trades if t.pnl <= 0]
        
        total_pnl = sum(t.pnl for t in trades)
        total_wins = sum(t.pnl for t in wins)
        total_losses = abs(sum(t.pnl for t in losses))
        
        metrics = {
            "pattern": pattern,
            "tp_pct": tp_pct,
            "total_trades": n,
            "winning_trades": len(wins),
            "losing_trades": len(losses),
            "win_rate": len(wins) / n if n > 0 else 0,
            "total_pnl": total_pnl,
            "avg_pnl": total_pnl / n if n > 0 else 0,
            "avg_win": total_wins / len(wins) if wins else 0,
            "avg_loss": total_losses / len(losses) if losses else 0,
            "profit_factor": total_wins / total_losses if total_losses > 0 else float('inf'),
            "avg_bars_held": sum(t.bars_held for t in trades) / n if n > 0 else 0
        }
        
        self._print_status(
            f"{pattern} TP={tp_pct}%: {n} trades, WR={metrics['win_rate']:.1%}, "
            f"PnL=${total_pnl:.2f}, PF={metrics['profit_factor']:.2f}",
            force=True
        )
        
        return metrics


# === MAIN RESEARCH RUNNER ===

class OverboughtResearch:
    """Main research pipeline."""
    
    def __init__(self, config: Optional[ResearchConfig] = None):
        self.config = config or ResearchConfig()
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = Path("runs") / f"overbought_asia_{self.run_id}"
        self.last_status_time = time.time()
    
    def _print_status(self, msg: str, force: bool = False):
        now = time.time()
        if force or (now - self.last_status_time) >= 2:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")
            self.last_status_time = now
    
    def run(self) -> Dict[str, Any]:
        """Run complete research pipeline."""
        start_time = time.time()
        
        print("\n" + "=" * 60)
        print("OVERBOUGHT ASIA RESEARCH")
        print(f"Run ID: {self.run_id}")
        print("=" * 60)
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Step 1: Load data
        self._print_status("STEP 1: Loading data...", force=True)
        loader = DataLoader()
        
        # Load ETH train data
        eth_train = loader.load_or_download("ETHUSDT", self.config.train_start, self.config.train_end)
        self._print_status(f"ETH train: {len(eth_train):,} bars", force=True)
        
        # Load ETH test data
        eth_test = loader.load_or_download("ETHUSDT", self.config.test_start, self.config.test_end)
        self._print_status(f"ETH test: {len(eth_test):,} bars", force=True)
        
        # Load BTC data for context
        btc_train = loader.load_or_download("BTCUSDT", self.config.train_start, self.config.train_end)
        btc_test = loader.load_or_download("BTCUSDT", self.config.test_start, self.config.test_end)
        self._print_status(f"BTC train: {len(btc_train):,}, test: {len(btc_test):,} bars", force=True)
        
        # Step 2: Generate features
        self._print_status("STEP 2: Generating overbought features...", force=True)
        feature_gen = OverboughtFeatureGenerator()
        
        eth_train_feat = feature_gen.generate(eth_train, btc_train)
        eth_test_feat = feature_gen.generate(eth_test, btc_test)
        self._print_status(f"Generated {len(feature_gen.get_feature_names())} features", force=True)
        
        # Step 3: Detect patterns
        self._print_status("STEP 3: Detecting patterns...", force=True)
        detector = PatternDetector(self.config)
        
        eth_train_signals = detector.detect_patterns(eth_train_feat)
        eth_test_signals = detector.detect_patterns(eth_test_feat)
        
        # Step 4: Run backtests
        self._print_status("STEP 4: Running backtests...", force=True)
        backtester = PatternBacktester(self.config)
        
        all_results = []
        all_trades = []
        
        # Test each pattern with each TP level
        patterns = [
            ("signal_ob_range", "OB_Range"),
            ("signal_divergence", "Divergence"),
            ("signal_exhaustion", "Exhaustion"),
            ("signal_btc_context", "BTC_Context"),
            ("signal_short", "Combined")
        ]
        
        for signal_col, pattern_name in patterns:
            for tp_pct in self.config.tp_pcts:
                # Train results
                train_trades, train_metrics = backtester.run_backtest(
                    eth_train_signals, signal_col, tp_pct, 
                    Direction.SHORT, f"{pattern_name}_train"
                )
                train_metrics["dataset"] = "train"
                all_results.append(train_metrics)
                
                # Test results
                test_trades, test_metrics = backtester.run_backtest(
                    eth_test_signals, signal_col, tp_pct,
                    Direction.SHORT, f"{pattern_name}_test"
                )
                test_metrics["dataset"] = "test"
                all_results.append(test_metrics)
                
                # Collect trades
                for t in train_trades:
                    t.pattern = f"{pattern_name}_train_TP{tp_pct}"
                all_trades.extend(train_trades)
                
                for t in test_trades:
                    t.pattern = f"{pattern_name}_test_TP{tp_pct}"
                all_trades.extend(test_trades)
        
        # Step 5: Save results
        self._print_status("STEP 5: Saving results...", force=True)
        self._save_results(all_results, all_trades, feature_gen.get_feature_names())
        
        elapsed = time.time() - start_time
        self._print_status(f"Research complete in {elapsed:.1f}s", force=True)
        
        # Print summary
        self._print_summary(all_results)
        
        return {
            "run_id": self.run_id,
            "output_dir": str(self.output_dir),
            "results": all_results,
            "elapsed_seconds": elapsed
        }
    
    def _save_results(
        self, 
        results: List[Dict], 
        trades: List[Trade],
        feature_names: List[str]
    ):
        """Save all results to output directory."""
        
        # Config
        config_path = self.output_dir / "config.json"
        with open(config_path, "w") as f:
            json.dump(asdict(self.config), f, indent=2, default=str)
        
        # Pattern results
        results_df = pd.DataFrame(results)
        results_df.to_csv(self.output_dir / "pattern_results.csv", index=False)
        
        # Trades
        trades_df = pd.DataFrame([asdict(t) for t in trades])
        if not trades_df.empty:
            trades_df.to_csv(self.output_dir / "trades.csv", index=False)
        
        # Features used
        features_md = self.output_dir / "features_used.md"
        with open(features_md, "w", encoding="utf-8") as f:
            f.write("# Features Used\n\n")
            f.write(f"**Generated:** {datetime.now().isoformat()}\n\n")
            f.write("## Overbought Features\n\n")
            for feat in sorted(feature_names):
                f.write(f"- `{feat}`\n")
        
        # Summary
        self._generate_summary(results, trades)
    
    def _generate_summary(self, results: List[Dict], trades: List[Trade]):
        """Generate summary markdown."""
        summary_path = self.output_dir / "summary.md"
        
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write(f"# Overbought Asia Research Summary\n\n")
            f.write(f"**Run ID:** {self.run_id}\n")
            f.write(f"**Date:** {datetime.now().isoformat()}\n\n")
            
            f.write("## Configuration\n\n")
            f.write(f"- Train: {self.config.train_start} to {self.config.train_end}\n")
            f.write(f"- Test: {self.config.test_start} to {self.config.test_end}\n")
            f.write(f"- SL: {self.config.sl_pct}%\n")
            f.write(f"- TP levels: {self.config.tp_pcts}\n")
            f.write(f"- Session: Asia (UTC {self.config.asia_start_hour}:00-{self.config.asia_end_hour}:00)\n\n")
            
            f.write("## Results by Pattern\n\n")
            f.write("| Pattern | TP% | Dataset | Trades | WR | PnL | PF |\n")
            f.write("|---------|-----|---------|--------|-----|-----|----|\n")
            
            for r in results:
                wr = r.get("win_rate", 0) * 100
                pnl = r.get("total_pnl", 0)
                pf = r.get("profit_factor", 0)
                pf_str = f"{pf:.2f}" if pf < 100 else "∞"
                
                f.write(f"| {r['pattern']} | {r['tp_pct']} | {r['dataset']} | ")
                f.write(f"{r['total_trades']} | {wr:.1f}% | ${pnl:.2f} | {pf_str} |\n")
            
            # Analysis
            f.write("\n## Analysis\n\n")
            
            # Find best performing patterns
            train_results = [r for r in results if r["dataset"] == "train" and r["total_trades"] > 0]
            test_results = [r for r in results if r["dataset"] == "test" and r["total_trades"] > 0]
            
            # Patterns that survived (profitable on both train and test)
            f.write("### Patterns that Survived\n\n")
            
            survived = []
            for tr in train_results:
                pattern = tr["pattern"].replace("_train", "")
                tp = tr["tp_pct"]
                
                # Find matching test
                test_match = [t for t in test_results 
                             if t["pattern"].replace("_test", "") == pattern and t["tp_pct"] == tp]
                
                if test_match:
                    test_r = test_match[0]
                    if tr["total_pnl"] > 0 and test_r["total_pnl"] > 0:
                        survived.append({
                            "pattern": pattern,
                            "tp": tp,
                            "train_pnl": tr["total_pnl"],
                            "test_pnl": test_r["total_pnl"],
                            "train_wr": tr["win_rate"],
                            "test_wr": test_r["win_rate"]
                        })
            
            if survived:
                for s in survived:
                    f.write(f"- **{s['pattern']} TP={s['tp']}%**: ")
                    f.write(f"Train ${s['train_pnl']:.2f} ({s['train_wr']*100:.1f}% WR), ")
                    f.write(f"Test ${s['test_pnl']:.2f} ({s['test_wr']*100:.1f}% WR)\n")
            else:
                f.write("- None (no pattern profitable on both train and test)\n")
            
            # Patterns that failed
            f.write("\n### Patterns that Failed\n\n")
            
            failed = []
            for tr in train_results:
                pattern = tr["pattern"].replace("_train", "")
                tp = tr["tp_pct"]
                
                test_match = [t for t in test_results
                             if t["pattern"].replace("_test", "") == pattern and t["tp_pct"] == tp]
                
                if test_match:
                    test_r = test_match[0]
                    if tr["total_pnl"] > 0 and test_r["total_pnl"] <= 0:
                        failed.append(f"{pattern} TP={tp}% (overfitted)")
                    elif tr["total_pnl"] <= 0:
                        failed.append(f"{pattern} TP={tp}% (unprofitable)")
            
            if failed:
                for p in failed[:5]:  # Top 5
                    f.write(f"- {p}\n")
            else:
                f.write("- All tested patterns were unprofitable\n")
            
            # Recommendations
            f.write("\n## Next Steps\n\n")
            
            if survived:
                f.write("1. ✅ Found promising patterns - validate on more test data\n")
                f.write("2. Try combining surviving patterns\n")
                f.write("3. Test with different SL levels\n")
            else:
                f.write("1. ❌ No robust patterns found\n")
                f.write("2. Try adjusting feature thresholds (RSI 75 vs 70)\n")
                f.write("3. Try different TP/SL ratios\n")
                f.write("4. Consider longer holding period\n")
                f.write("5. Add more BTC context features\n")
    
    def _print_summary(self, results: List[Dict]):
        """Print summary to console."""
        print("\n" + "=" * 60)
        print("RESULTS SUMMARY")
        print("=" * 60)
        
        # Best by dataset
        for dataset in ["train", "test"]:
            dataset_results = [r for r in results if r["dataset"] == dataset and r["total_trades"] > 0]
            if dataset_results:
                best = max(dataset_results, key=lambda x: x.get("total_pnl", 0))
                print(f"\nBest {dataset}: {best['pattern']} TP={best['tp_pct']}%")
                print(f"  Trades: {best['total_trades']}, WR: {best['win_rate']*100:.1f}%")
                print(f"  PnL: ${best['total_pnl']:.2f}, PF: {best['profit_factor']:.2f}")
        
        print(f"\nResults saved to: {self.output_dir}")
        print("=" * 60)


# === MAIN ===

def main():
    """Run overbought research."""
    config = ResearchConfig(
        train_start="2025-12-01",
        train_end="2025-12-31",
        test_start="2025-02-01",
        test_end="2025-02-07",
        sl_pct=0.5,
        tp_pcts=[0.5, 1.0, 1.5]
    )
    
    research = OverboughtResearch(config)
    results = research.run()
    
    return results


if __name__ == "__main__":
    main()
