"""
Overbought Research V2 — with fixed OB_Range and larger TP/SL.

Changes from V1:
1. ATR threshold for range: 0.5 -> 0.85
2. Larger TP levels: 2%, 2.5%, 3%
3. Larger SL: 1%
4. Added ADX-based range detection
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

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.overbought_features import OverboughtFeatureGenerator, OverboughtConfig


@dataclass
class ResearchConfigV2:
    """Configuration for overbought research V2."""
    train_start: str = "2025-12-01"
    train_end: str = "2025-12-31"
    test_start: str = "2025-02-01"
    test_end: str = "2025-02-07"
    
    # Larger SL/TP
    sl_pct: float = 1.0  # Was 0.5%
    tp_pcts: List[float] = None
    
    # Session
    asia_start_hour: int = 0
    asia_end_hour: int = 8
    
    # Costs
    taker_fee_pct: float = 0.04
    slippage_bps: int = 5
    
    # Capital
    initial_capital: float = 10000.0
    leverage: int = 10
    margin_pct: float = 10.0
    
    def __post_init__(self):
        if self.tp_pcts is None:
            self.tp_pcts = [2.0, 2.5, 3.0]  # Larger TP


class Direction(Enum):
    LONG = "LONG"
    SHORT = "SHORT"


@dataclass
class Trade:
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


class DataLoaderV2:
    """Load data from cache."""
    
    def __init__(self, data_dir: str = "dataset"):
        self.data_dir = Path(data_dir)
        self.last_status = time.time()
    
    def _status(self, msg: str, force: bool = False):
        if force or (time.time() - self.last_status) >= 2:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")
            self.last_status = time.time()
    
    def load(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        cache = self.data_dir / f"{symbol}_1m_{start}_{end}.parquet"
        if cache.exists():
            self._status(f"Loading {symbol} from {cache.name}", force=True)
            return pd.read_parquet(cache)
        raise FileNotFoundError(f"No cached data: {cache}")


class PatternDetectorV2:
    """Pattern detector with relaxed conditions."""
    
    def __init__(self, config: ResearchConfigV2):
        self.config = config
        self.last_status = time.time()
    
    def _status(self, msg: str, force: bool = False):
        if force or (time.time() - self.last_status) >= 2:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")
            self.last_status = time.time()
    
    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        n = len(df)
        self._status(f"Detecting patterns (V2) on {n:,} bars...", force=True)
        
        # Pattern 1: OB in Range (FIXED - relaxed is_range)
        # Now uses ATR threshold 0.85 instead of 0.5
        df["signal_ob_range"] = (
            (df["rsi_overbought"] == 1) &
            (df["price_top_50"] == 1) &
            (df["is_range"] == 1) &
            (df["is_asia"] == 1)
        ).astype(int)
        
        # Pattern 1b: OB in Range Alternative (ADX based)
        # ADX < 25 = no trend = range
        if "adx_normalized" in df.columns:
            df["signal_ob_range_adx"] = (
                (df["rsi_overbought"] == 1) &
                (df["price_top_50"] == 1) &
                (df["adx_normalized"] < 0.25) &  # ADX < 25
                (df["is_asia"] == 1)
            ).astype(int)
        else:
            df["signal_ob_range_adx"] = 0
        
        # Pattern 2: Divergence (unchanged)
        df["signal_divergence"] = (
            (df["bearish_divergence"] >= 1) &
            (df["is_asia"] == 1)
        ).astype(int)
        
        # Pattern 3: Exhaustion (unchanged)
        df["signal_exhaustion"] = (
            (df["rsi_extreme"] == 1) &
            (df["momentum_slowdown"] >= 0.5) &
            (df["is_asia"] == 1)
        ).astype(int)
        
        # Pattern 4: BTC Context (unchanged)
        if "btc_weakening" in df.columns:
            df["signal_btc_context"] = (
                (df["rsi_overbought"] == 1) &
                (df["btc_weakening"] == 1) &
                (df["is_asia"] == 1)
            ).astype(int)
        else:
            df["signal_btc_context"] = 0
        
        # Pattern 5: Simple RSI OB in Asia (baseline)
        df["signal_rsi_asia"] = (
            (df["rsi_overbought"] == 1) &
            (df["is_asia"] == 1)
        ).astype(int)
        
        # Combined
        df["signal_short"] = (
            (df["signal_ob_range"] == 1) |
            (df["signal_divergence"] == 1) |
            (df["signal_exhaustion"] == 1) |
            (df["signal_btc_context"] == 1)
        ).astype(int)
        
        # Print stats
        patterns = ["signal_ob_range", "signal_ob_range_adx", "signal_divergence", 
                    "signal_exhaustion", "signal_btc_context", "signal_rsi_asia", "signal_short"]
        
        self._status(f"Pattern signals:", force=True)
        for p in patterns:
            cnt = df[p].sum()
            self._status(f"  {p}: {cnt:,}")
        
        return df


class PatternBacktesterV2:
    """Backtester with larger TP/SL."""
    
    def __init__(self, config: ResearchConfigV2):
        self.config = config
        self.last_status = time.time()
    
    def _status(self, msg: str, force: bool = False):
        if force or (time.time() - self.last_status) >= 2:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")
            self.last_status = time.time()
    
    def _slippage(self, price: float, direction: Direction, is_entry: bool) -> float:
        slip = price * self.config.slippage_bps / 10000
        if direction == Direction.SHORT:
            return price - slip if is_entry else price + slip
        return price + slip if is_entry else price - slip
    
    def run(self, df: pd.DataFrame, signal_col: str, tp_pct: float,
            direction: Direction = Direction.SHORT, name: str = "unknown") -> Tuple[List[Trade], Dict]:
        
        df = df.copy().reset_index(drop=True)
        n = len(df)
        
        if "datetime" not in df.columns:
            df["datetime"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        
        trades = []
        trade_id = 0
        in_pos = False
        current: Optional[Trade] = None
        
        self._status(f"Backtesting {name} TP={tp_pct}%...", force=True)
        
        for i in range(n):
            bar = df.iloc[i]
            
            if i % max(1, n // 10) == 0:
                self._status(f"Progress: {i:,}/{n:,} ({i/n*100:.0f}%)")
            
            # Check exit
            if in_pos and current:
                current.bars_held += 1
                h, l = bar["high"], bar["low"]
                
                exit_price = None
                exit_reason = None
                
                if direction == Direction.SHORT:
                    if h >= current.sl_price:
                        exit_price, exit_reason = current.sl_price, "SL"
                    elif l <= current.tp_price:
                        exit_price, exit_reason = current.tp_price, "TP"
                else:
                    if l <= current.sl_price:
                        exit_price, exit_reason = current.sl_price, "SL"
                    elif h >= current.tp_price:
                        exit_price, exit_reason = current.tp_price, "TP"
                
                if exit_price:
                    exit_price = self._slippage(exit_price, direction, False)
                    
                    if direction == Direction.SHORT:
                        pnl_pct = (current.entry_price - exit_price) / current.entry_price
                    else:
                        pnl_pct = (exit_price - current.entry_price) / current.entry_price
                    
                    pnl_pct -= self.config.taker_fee_pct / 100 * 2
                    
                    current.exit_time = str(bar["datetime"])
                    current.exit_price = exit_price
                    current.exit_reason = exit_reason
                    current.pnl_pct = pnl_pct * 100
                    current.pnl = pnl_pct * self.config.initial_capital * self.config.leverage * self.config.margin_pct / 100
                    
                    trades.append(current)
                    in_pos = False
                    current = None
            
            # New signal
            if not in_pos and bar[signal_col] == 1:
                trade_id += 1
                entry = self._slippage(bar["close"], direction, True)
                
                if direction == Direction.SHORT:
                    sl = entry * (1 + self.config.sl_pct / 100)
                    tp = entry * (1 - tp_pct / 100)
                else:
                    sl = entry * (1 - self.config.sl_pct / 100)
                    tp = entry * (1 + tp_pct / 100)
                
                current = Trade(
                    id=trade_id,
                    direction=direction.value,
                    pattern=name,
                    entry_time=str(bar["datetime"]),
                    entry_price=entry,
                    sl_price=sl,
                    tp_price=tp
                )
                in_pos = True
        
        # Close remaining
        if in_pos and current:
            last = df.iloc[-1]
            exit = self._slippage(last["close"], direction, False)
            
            if direction == Direction.SHORT:
                pnl_pct = (current.entry_price - exit) / current.entry_price
            else:
                pnl_pct = (exit - current.entry_price) / current.entry_price
            
            pnl_pct -= self.config.taker_fee_pct / 100 * 2
            
            current.exit_time = str(last["datetime"])
            current.exit_price = exit
            current.exit_reason = "END"
            current.pnl_pct = pnl_pct * 100
            current.pnl = pnl_pct * self.config.initial_capital * self.config.leverage * self.config.margin_pct / 100
            trades.append(current)
        
        # Metrics
        metrics = self._metrics(trades, name, tp_pct)
        return trades, metrics
    
    def _metrics(self, trades: List[Trade], pattern: str, tp: float) -> Dict:
        if not trades:
            return {"pattern": pattern, "tp_pct": tp, "total_trades": 0, 
                    "win_rate": 0, "total_pnl": 0, "profit_factor": 0}
        
        n = len(trades)
        wins = [t for t in trades if t.pnl > 0]
        losses = [t for t in trades if t.pnl <= 0]
        
        total_pnl = sum(t.pnl for t in trades)
        total_wins = sum(t.pnl for t in wins)
        total_losses = abs(sum(t.pnl for t in losses))
        
        metrics = {
            "pattern": pattern,
            "tp_pct": tp,
            "total_trades": n,
            "winning_trades": len(wins),
            "losing_trades": len(losses),
            "win_rate": len(wins) / n,
            "total_pnl": total_pnl,
            "avg_pnl": total_pnl / n,
            "avg_win": total_wins / len(wins) if wins else 0,
            "avg_loss": total_losses / len(losses) if losses else 0,
            "profit_factor": total_wins / total_losses if total_losses > 0 else float('inf'),
            "avg_bars": sum(t.bars_held for t in trades) / n
        }
        
        self._status(
            f"{pattern} TP={tp}%: {n} trades, WR={metrics['win_rate']*100:.1f}%, "
            f"PnL=${total_pnl:.2f}, PF={metrics['profit_factor']:.2f}",
            force=True
        )
        
        return metrics


class OverboughtResearchV2:
    """Main research V2 with fixes."""
    
    def __init__(self, config: Optional[ResearchConfigV2] = None):
        self.config = config or ResearchConfigV2()
        self.run_id = "v2_" + datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = Path("runs") / f"overbought_asia_{self.run_id}"
        self.last_status = time.time()
    
    def _status(self, msg: str, force: bool = False):
        if force or (time.time() - self.last_status) >= 2:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")
            self.last_status = time.time()
    
    def run(self) -> Dict:
        start = time.time()
        
        print("\n" + "=" * 60)
        print("OVERBOUGHT ASIA RESEARCH V2")
        print(f"Run ID: {self.run_id}")
        print("Changes: ATR threshold 0.85, SL=1%, TP=2-3%")
        print("=" * 60)
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load data
        self._status("STEP 1: Loading data...", force=True)
        loader = DataLoaderV2()
        
        eth_train = loader.load("ETHUSDT", self.config.train_start, self.config.train_end)
        eth_test = loader.load("ETHUSDT", self.config.test_start, self.config.test_end)
        btc_train = loader.load("BTCUSDT", self.config.train_start, self.config.train_end)
        btc_test = loader.load("BTCUSDT", self.config.test_start, self.config.test_end)
        
        self._status(f"ETH: train={len(eth_train):,}, test={len(eth_test):,}", force=True)
        
        # Generate features
        self._status("STEP 2: Generating features...", force=True)
        gen = OverboughtFeatureGenerator()  # Uses updated config
        
        eth_train_feat = gen.generate(eth_train, btc_train)
        eth_test_feat = gen.generate(eth_test, btc_test)
        
        # Check is_range now
        is_range_train = (eth_train_feat["is_range"] == 1).sum()
        self._status(f"is_range bars in train: {is_range_train:,} ({is_range_train/len(eth_train_feat)*100:.1f}%)", force=True)
        
        # Detect patterns
        self._status("STEP 3: Detecting patterns...", force=True)
        detector = PatternDetectorV2(self.config)
        
        train_signals = detector.detect(eth_train_feat)
        test_signals = detector.detect(eth_test_feat)
        
        # Backtest
        self._status("STEP 4: Running backtests...", force=True)
        bt = PatternBacktesterV2(self.config)
        
        results = []
        trades = []
        
        patterns = [
            ("signal_ob_range", "OB_Range"),
            ("signal_ob_range_adx", "OB_Range_ADX"),
            ("signal_divergence", "Divergence"),
            ("signal_exhaustion", "Exhaustion"),
            ("signal_btc_context", "BTC_Context"),
            ("signal_rsi_asia", "RSI_Asia"),
            ("signal_short", "Combined")
        ]
        
        for sig_col, name in patterns:
            for tp in self.config.tp_pcts:
                # Train
                tr_trades, tr_metrics = bt.run(train_signals, sig_col, tp, Direction.SHORT, f"{name}_train")
                tr_metrics["dataset"] = "train"
                results.append(tr_metrics)
                
                # Test
                te_trades, te_metrics = bt.run(test_signals, sig_col, tp, Direction.SHORT, f"{name}_test")
                te_metrics["dataset"] = "test"
                results.append(te_metrics)
                
                trades.extend(tr_trades)
                trades.extend(te_trades)
        
        # Save
        self._status("STEP 5: Saving results...", force=True)
        self._save(results, trades)
        
        elapsed = time.time() - start
        self._status(f"Complete in {elapsed:.1f}s", force=True)
        
        self._print_summary(results)
        
        return {"run_id": self.run_id, "output_dir": str(self.output_dir), "results": results}
    
    def _save(self, results: List[Dict], trades: List[Trade]):
        # Config
        with open(self.output_dir / "config.json", "w") as f:
            json.dump(asdict(self.config), f, indent=2, default=str)
        
        # Results
        pd.DataFrame(results).to_csv(self.output_dir / "pattern_results.csv", index=False)
        
        # Trades
        if trades:
            pd.DataFrame([asdict(t) for t in trades]).to_csv(self.output_dir / "trades.csv", index=False)
        
        # Summary
        self._summary(results)
    
    def _summary(self, results: List[Dict]):
        with open(self.output_dir / "summary.md", "w", encoding="utf-8") as f:
            f.write(f"# Overbought Asia Research V2 Summary\n\n")
            f.write(f"**Run ID:** {self.run_id}\n")
            f.write(f"**Changes:** ATR threshold 0.85, SL=1%, TP=2-3%\n\n")
            
            f.write("## Configuration\n\n")
            f.write(f"- Train: {self.config.train_start} to {self.config.train_end}\n")
            f.write(f"- Test: {self.config.test_start} to {self.config.test_end}\n")
            f.write(f"- SL: {self.config.sl_pct}%\n")
            f.write(f"- TP: {self.config.tp_pcts}\n\n")
            
            f.write("## Results\n\n")
            f.write("| Pattern | TP% | Dataset | Trades | WR | PnL | PF |\n")
            f.write("|---------|-----|---------|--------|-----|-----|----|\n")
            
            for r in results:
                wr = r.get("win_rate", 0) * 100
                pnl = r.get("total_pnl", 0)
                pf = r.get("profit_factor", 0)
                pf_s = f"{pf:.2f}" if pf < 100 else "∞"
                f.write(f"| {r['pattern']} | {r['tp_pct']} | {r['dataset']} | ")
                f.write(f"{r['total_trades']} | {wr:.1f}% | ${pnl:.2f} | {pf_s} |\n")
            
            # Find profitable
            f.write("\n## Analysis\n\n")
            
            profitable = []
            for r in results:
                if r["dataset"] == "test" and r["total_pnl"] > 0:
                    profitable.append(r)
            
            if profitable:
                f.write("### Profitable Patterns (Test)\n\n")
                for p in sorted(profitable, key=lambda x: -x["total_pnl"]):
                    f.write(f"- **{p['pattern']} TP={p['tp_pct']}%**: ")
                    f.write(f"${p['total_pnl']:.2f}, WR={p['win_rate']*100:.1f}%, PF={p['profit_factor']:.2f}\n")
            else:
                f.write("### No Profitable Patterns Yet\n\n")
                f.write("Best results (lowest loss):\n\n")
                
                test_results = [r for r in results if r["dataset"] == "test" and r["total_trades"] > 0]
                if test_results:
                    best = sorted(test_results, key=lambda x: x["total_pnl"], reverse=True)[:3]
                    for b in best:
                        f.write(f"- {b['pattern']} TP={b['tp_pct']}%: ${b['total_pnl']:.2f}, PF={b['profit_factor']:.2f}\n")
    
    def _print_summary(self, results: List[Dict]):
        print("\n" + "=" * 60)
        print("V2 RESULTS SUMMARY")
        print("=" * 60)
        
        # Best test results
        test_results = [r for r in results if r["dataset"] == "test" and r["total_trades"] > 0]
        if test_results:
            profitable = [r for r in test_results if r["total_pnl"] > 0]
            
            if profitable:
                print("\n*** PROFITABLE PATTERNS FOUND! ***")
                for p in sorted(profitable, key=lambda x: -x["total_pnl"]):
                    print(f"  {p['pattern']} TP={p['tp_pct']}%: ${p['total_pnl']:.2f}, PF={p['profit_factor']:.2f}")
            else:
                print("\nNo profitable patterns yet. Best results:")
                best = sorted(test_results, key=lambda x: x["total_pnl"], reverse=True)[:3]
                for b in best:
                    print(f"  {b['pattern']} TP={b['tp_pct']}%: ${b['total_pnl']:.2f}, PF={b['profit_factor']:.2f}")
        
        print(f"\nResults saved to: {self.output_dir}")
        print("=" * 60)


def main():
    config = ResearchConfigV2()
    research = OverboughtResearchV2(config)
    return research.run()


if __name__ == "__main__":
    main()
