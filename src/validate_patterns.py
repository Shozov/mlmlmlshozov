"""
Validation Script for Overbought Patterns
Tests top patterns from V2 on additional time periods: March 2025, November 2025

Patterns to validate:
1. Exhaustion (TP=2.0%, 3.0%)
2. OB_Range (TP=2.5%, 3.0%)
3. BTC_Context (TP=2.0%)
4. Divergence (TP=3.0%)
"""

import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import json
import time
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from enum import Enum

# Import our feature generator
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.overbought_features import OverboughtFeatureGenerator, OverboughtConfig


class Direction(Enum):
    LONG = "LONG"
    SHORT = "SHORT"


@dataclass
class Trade:
    entry_time: datetime
    entry_price: float
    direction: Direction
    exit_time: Optional[datetime] = None
    exit_price: Optional[float] = None
    pnl: float = 0.0
    exit_reason: str = ""
    hold_bars: int = 0


@dataclass
class ValidationConfig:
    """Configuration for validation"""
    # Periods to validate
    periods: Dict[str, Dict] = None
    
    # Trading params (same as V2)
    sl_pct: float = 1.0
    tp_pcts: List[float] = None
    
    # Fees
    taker_fee: float = 0.0004
    slippage_bps: float = 5
    
    def __post_init__(self):
        if self.periods is None:
            self.periods = {
                "mar_2025": {
                    "start": "2025-03-01",
                    "end": "2025-03-31",
                    "label": "March 2025"
                },
                "nov_2025": {
                    "start": "2025-11-01",
                    "end": "2025-11-30", 
                    "label": "November 2025"
                },
                # Include original periods for comparison
                "dec_2025_train": {
                    "start": "2025-12-01",
                    "end": "2025-12-31",
                    "label": "December 2025 (Train)"
                },
                "feb_2025_test": {
                    "start": "2025-02-01",
                    "end": "2025-02-07",
                    "label": "February 2025 (Test)"
                }
            }
        if self.tp_pcts is None:
            self.tp_pcts = [2.0, 2.5, 3.0]


class DataLoader:
    """Load/download data for validation periods"""
    
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def load_period(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        """Load data for a specific period, downloading if needed"""
        print(f"  Loading {symbol} data: {start} to {end}...")
        
        start_dt = pd.Timestamp(start)
        end_dt = pd.Timestamp(end)
        
        # Try to load from cache first
        cache_file = self.data_dir / f"{symbol}_1m_{start}_{end}.parquet"
        if cache_file.exists():
            print(f"    Found cached: {cache_file.name}")
            df = pd.read_parquet(cache_file)
            # Ensure timestamp is a column, not just index
            if 'timestamp' not in df.columns and isinstance(df.index, pd.DatetimeIndex):
                df = df.reset_index()
                df.rename(columns={'index': 'timestamp'}, inplace=True)
            # Ensure open_time column exists
            if 'open_time' not in df.columns and 'timestamp' in df.columns:
                df['open_time'] = (df['timestamp'].astype('int64') // 10**6)
            return df
        
        # Need to download
        print(f"    Downloading from Binance...")
        df = self._download_binance(symbol, start_dt, end_dt)
        
        if len(df) > 0:
            df.to_parquet(cache_file)
            print(f"    Saved to cache: {cache_file.name}")
        
        return df
    
    def _download_binance(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Download from Binance Futures API"""
        import requests
        
        all_data = []
        current = start
        batch_size = 1000
        
        while current < end:
            start_ms = int(current.timestamp() * 1000)
            end_ms = int(end.timestamp() * 1000)
            
            url = "https://fapi.binance.com/fapi/v1/klines"
            params = {
                "symbol": symbol,
                "interval": "1m",
                "startTime": start_ms,
                "endTime": end_ms,
                "limit": batch_size
            }
            
            try:
                response = requests.get(url, params=params, timeout=30)
                response.raise_for_status()
                data = response.json()
                
                if not data:
                    break
                
                all_data.extend(data)
                
                # Move to next batch
                last_time = data[-1][0]
                current = pd.Timestamp(last_time, unit='ms') + pd.Timedelta(minutes=1)
                
                # Rate limit
                time.sleep(0.1)
                
                if len(all_data) % 10000 == 0:
                    print(f"      Downloaded {len(all_data)} bars...")
                    
            except Exception as e:
                print(f"    Error downloading: {e}")
                break
        
        if not all_data:
            return pd.DataFrame()
        
        # Convert to DataFrame
        df = pd.DataFrame(all_data, columns=[
            'timestamp', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_volume', 'trades', 'taker_buy_base',
            'taker_buy_quote', 'ignore'
        ])
        
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df.set_index('timestamp', inplace=True)
        
        for col in ['open', 'high', 'low', 'close', 'volume']:
            df[col] = df[col].astype(float)
        
        df = df[['open', 'high', 'low', 'close', 'volume']]
        
        # Filter to exact period
        df = df[(df.index >= start) & (df.index <= end)]
        
        # Add open_time column for feature generator compatibility
        df = df.reset_index()
        df['open_time'] = (df['timestamp'].astype('int64') // 10**6)  # to milliseconds
        
        return df


class PatternBacktester:
    """Backtest patterns with same logic as V2"""
    
    def __init__(self, config: ValidationConfig):
        self.config = config
        self.total_fee_pct = (config.taker_fee * 2 + config.slippage_bps / 10000) * 100
    
    def run(self, df: pd.DataFrame, signal_col: str, direction: Direction,
            tp_pct: float) -> Dict[str, Any]:
        """Run backtest for specific pattern and TP"""
        
        trades = []
        in_position = False
        current_trade = None
        
        sl_pct = self.config.sl_pct
        
        for i in range(len(df) - 1):
            row = df.iloc[i]
            next_row = df.iloc[i + 1]
            
            # Check for exit if in position
            if in_position and current_trade:
                entry = current_trade.entry_price
                
                if direction == Direction.SHORT:
                    # Check SL (price goes up)
                    if next_row['high'] >= entry * (1 + sl_pct / 100):
                        current_trade.exit_price = entry * (1 + sl_pct / 100)
                        current_trade.exit_time = next_row.name
                        current_trade.exit_reason = "SL"
                        current_trade.pnl = -sl_pct - self.total_fee_pct
                        current_trade.hold_bars = i - trades[-1].hold_bars if trades else i
                        trades.append(current_trade)
                        in_position = False
                        current_trade = None
                        continue
                    
                    # Check TP (price goes down)
                    if next_row['low'] <= entry * (1 - tp_pct / 100):
                        current_trade.exit_price = entry * (1 - tp_pct / 100)
                        current_trade.exit_time = next_row.name
                        current_trade.exit_reason = "TP"
                        current_trade.pnl = tp_pct - self.total_fee_pct
                        current_trade.hold_bars = i - trades[-1].hold_bars if trades else i
                        trades.append(current_trade)
                        in_position = False
                        current_trade = None
                        continue
            
            # Check for entry if not in position
            if not in_position:
                if signal_col in df.columns and row.get(signal_col, False):
                    current_trade = Trade(
                        entry_time=next_row.name,
                        entry_price=next_row['open'],
                        direction=direction,
                        hold_bars=i
                    )
                    in_position = True
        
        # Close any open trade at end
        if in_position and current_trade:
            last_row = df.iloc[-1]
            current_trade.exit_price = last_row['close']
            current_trade.exit_time = last_row.name
            current_trade.exit_reason = "END"
            
            if direction == Direction.SHORT:
                pnl_pct = (current_trade.entry_price - current_trade.exit_price) / current_trade.entry_price * 100
            else:
                pnl_pct = (current_trade.exit_price - current_trade.entry_price) / current_trade.entry_price * 100
            
            current_trade.pnl = pnl_pct - self.total_fee_pct
            trades.append(current_trade)
        
        return self._calculate_metrics(trades)
    
    def _calculate_metrics(self, trades: List[Trade]) -> Dict[str, Any]:
        """Calculate performance metrics"""
        if not trades:
            return {
                "trades": 0,
                "win_rate": 0,
                "total_pnl": 0,
                "avg_pnl": 0,
                "profit_factor": 0,
                "avg_hold": 0
            }
        
        pnls = [t.pnl for t in trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        
        total_wins = sum(wins) if wins else 0
        total_losses = abs(sum(losses)) if losses else 0
        
        pf = total_wins / total_losses if total_losses > 0 else (999 if total_wins > 0 else 0)
        
        return {
            "trades": len(trades),
            "win_rate": len(wins) / len(trades) * 100 if trades else 0,
            "total_pnl": sum(pnls),
            "avg_pnl": np.mean(pnls) if pnls else 0,
            "profit_factor": min(pf, 999),
            "avg_hold": np.mean([t.hold_bars for t in trades]) if trades else 0,
            "wins": len(wins),
            "losses": len(losses)
        }


class PatternValidator:
    """Main validation runner"""
    
    def __init__(self, config: Optional[ValidationConfig] = None):
        self.config = config or ValidationConfig()
        self.data_dir = Path("c:/crypto_ml_cursor_pack/dataset")
        self.runs_dir = Path("c:/crypto_ml_cursor_pack/runs")
        
        # Patterns to validate (from V2 top results)
        # Column names in overbought_features.py are pattern_*, not signal_*
        self.patterns_to_test = [
            ("pattern_exhaustion", "Exhaustion"),
            ("pattern_ob_range", "OB_Range"),
            ("pattern_btc_context", "BTC_Context"),
            ("pattern_divergence", "Divergence"),
        ]
        
        # Feature generator config (same as V2)
        self.feature_config = OverboughtConfig(range_atr_threshold=0.85)
        self.feature_gen = OverboughtFeatureGenerator(self.feature_config)
        self.loader = DataLoader(self.data_dir)
    
    def run(self) -> Dict[str, Any]:
        """Run validation across all periods"""
        run_id = f"validation_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        run_dir = self.runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        
        print("=" * 60)
        print("PATTERN VALIDATION")
        print("=" * 60)
        print(f"Run ID: {run_id}")
        print(f"Periods: {list(self.config.periods.keys())}")
        print(f"Patterns: {[p[1] for p in self.patterns_to_test]}")
        print(f"TP levels: {self.config.tp_pcts}")
        print("=" * 60)
        
        all_results = []
        period_summaries = {}
        
        # Process each period
        for period_id, period_info in self.config.periods.items():
            print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Processing {period_info['label']}...")
            
            # Load data
            eth_df = self.loader.load_period("ETHUSDT", period_info["start"], period_info["end"])
            btc_df = self.loader.load_period("BTCUSDT", period_info["start"], period_info["end"])
            
            if len(eth_df) == 0:
                print(f"  WARNING: No ETH data for {period_id}")
                continue
            
            print(f"  ETH bars: {len(eth_df)}, BTC bars: {len(btc_df)}")
            
            # Generate features
            print(f"  Generating features...")
            df = self.feature_gen.generate(eth_df.copy(), btc_df if len(btc_df) > 0 else None)
            
            # Remove duplicate rows if any (from merge)
            if 'open_time' in df.columns:
                df = df.drop_duplicates(subset=['open_time'], keep='first')
            print(f"  After dedup: {len(df)} bars")
            
            # Filter to Asia session
            if 'is_asia' in df.columns:
                df_asia = df[df['is_asia'] == True].copy()
            else:
                df_asia = df.copy()
            print(f"  Asia session bars: {len(df_asia)}")
            
            # Run backtests
            backtester = PatternBacktester(self.config)
            period_results = []
            
            for signal_col, pattern_name in self.patterns_to_test:
                if signal_col not in df_asia.columns:
                    print(f"    WARNING: {signal_col} not found")
                    continue
                
                signal_count = df_asia[signal_col].sum() if signal_col in df_asia.columns else 0
                print(f"  [{datetime.now().strftime('%H:%M:%S')}] Testing {pattern_name} ({signal_count} signals)...")
                
                for tp in self.config.tp_pcts:
                    result = backtester.run(df_asia, signal_col, Direction.SHORT, tp)
                    
                    result_row = {
                        "period": period_id,
                        "period_label": period_info["label"],
                        "pattern": pattern_name,
                        "tp_pct": tp,
                        **result
                    }
                    period_results.append(result_row)
                    all_results.append(result_row)
                    
                    status = "[OK]" if result["profit_factor"] > 1.0 else "[--]"
                    print(f"    TP={tp}%: {result['trades']} trades, "
                          f"WR={result['win_rate']:.1f}%, "
                          f"PnL={result['total_pnl']:.2f}%, "
                          f"PF={result['profit_factor']:.2f} {status}")
            
            # Period summary
            profitable = [r for r in period_results if r["profit_factor"] > 1.0]
            period_summaries[period_id] = {
                "label": period_info["label"],
                "total_tests": len(period_results),
                "profitable": len(profitable),
                "best_pf": max([r["profit_factor"] for r in period_results]) if period_results else 0,
                "best_pnl": max([r["total_pnl"] for r in period_results]) if period_results else 0
            }
            
            time.sleep(1)  # Rate limit
        
        # Save results
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Saving results...")
        
        # Save CSV
        results_df = pd.DataFrame(all_results)
        results_df.to_csv(run_dir / "validation_results.csv", index=False)
        
        # Save config
        config_dict = {
            "run_id": run_id,
            "timestamp": datetime.now().isoformat(),
            "periods": self.config.periods,
            "patterns": [p[1] for p in self.patterns_to_test],
            "tp_pcts": self.config.tp_pcts,
            "sl_pct": self.config.sl_pct
        }
        with open(run_dir / "config.json", "w") as f:
            json.dump(config_dict, f, indent=2)
        
        # Generate summary
        self._generate_summary(run_dir, all_results, period_summaries)
        
        print(f"\n{'=' * 60}")
        print("VALIDATION COMPLETE")
        print(f"{'=' * 60}")
        print(f"Results saved to: {run_dir}")
        
        return {
            "run_id": run_id,
            "results": all_results,
            "period_summaries": period_summaries
        }
    
    def _generate_summary(self, run_dir: Path, results: List[Dict], 
                         period_summaries: Dict) -> None:
        """Generate markdown summary"""
        
        summary = f"""# Pattern Validation Summary

**Run ID:** {run_dir.name}  
**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')}

---

## Period Overview

| Period | Tests | Profitable | Best PF | Best PnL |
|--------|-------|------------|---------|----------|
"""
        for pid, ps in period_summaries.items():
            status = "[OK]" if ps["profitable"] > 0 else "[--]"
            summary += f"| {ps['label']} | {ps['total_tests']} | {ps['profitable']} {status} | {ps['best_pf']:.2f} | {ps['best_pnl']:.2f}% |\n"
        
        summary += """
---

## Pattern Performance Across Periods

"""
        # Group by pattern and TP
        df = pd.DataFrame(results)
        
        if len(df) > 0:
            for pattern in df['pattern'].unique():
                summary += f"\n### {pattern}\n\n"
                summary += "| Period | TP | Trades | WR | PnL | PF |\n"
                summary += "|--------|-----|--------|-----|-----|-----|\n"
                
                pattern_df = df[df['pattern'] == pattern]
                for _, row in pattern_df.iterrows():
                    status = "[OK]" if row['profit_factor'] > 1.0 else "[--]"
                    summary += f"| {row['period_label'][:15]} | {row['tp_pct']}% | {row['trades']} | {row['win_rate']:.1f}% | {row['total_pnl']:.2f}% | {row['profit_factor']:.2f} {status} |\n"
        
        # Cross-period analysis
        summary += """
---

## Cross-Period Analysis

### Patterns Profitable in ALL Periods

"""
        if len(df) > 0:
            # Find patterns profitable in all periods
            pattern_period_pf = df.pivot_table(
                index=['pattern', 'tp_pct'], 
                columns='period', 
                values='profit_factor'
            )
            
            always_profitable = []
            for (pattern, tp), row in pattern_period_pf.iterrows():
                if all(row > 1.0):
                    always_profitable.append((pattern, tp, row.mean()))
            
            if always_profitable:
                summary += "| Pattern | TP | Avg PF |\n"
                summary += "|---------|-----|--------|\n"
                for pattern, tp, avg_pf in sorted(always_profitable, key=lambda x: -x[2]):
                    summary += f"| {pattern} | {tp}% | {avg_pf:.2f} |\n"
            else:
                summary += "**None** - No patterns are profitable across ALL periods.\n"
        
        # Recommendations
        summary += """
---

## Recommendations

"""
        if len(df) > 0:
            # Count how many periods each pattern-TP combo is profitable
            combo_wins = {}
            for (pattern, tp), group in df.groupby(['pattern', 'tp_pct']):
                wins = (group['profit_factor'] > 1.0).sum()
                total = len(group)
                combo_wins[(pattern, tp)] = (wins, total)
            
            # Sort by win ratio
            sorted_combos = sorted(combo_wins.items(), key=lambda x: -x[1][0]/x[1][1])
            
            summary += "### Pattern Reliability (by periods profitable)\n\n"
            summary += "| Pattern | TP | Profitable Periods | Reliability |\n"
            summary += "|---------|-----|-------------------|-------------|\n"
            
            for (pattern, tp), (wins, total) in sorted_combos[:10]:
                reliability = wins / total * 100
                status = "HIGH" if reliability >= 75 else ("MEDIUM" if reliability >= 50 else "LOW")
                summary += f"| {pattern} | {tp}% | {wins}/{total} | {reliability:.0f}% ({status}) |\n"
        
        summary += f"""
---

## Conclusion

"""
        # Calculate overall statistics
        if len(df) > 0:
            total_tests = len(df)
            profitable_tests = (df['profit_factor'] > 1.0).sum()
            overall_rate = profitable_tests / total_tests * 100
            
            summary += f"- Total tests: {total_tests}\n"
            summary += f"- Profitable tests: {profitable_tests} ({overall_rate:.1f}%)\n"
            
            if overall_rate >= 50:
                summary += f"\n**Status:** PATTERNS SHOW ROBUSTNESS\n"
                summary += f"Multiple patterns are profitable across different periods.\n"
            else:
                summary += f"\n**Status:** PATTERNS MAY BE PERIOD-SPECIFIC\n"
                summary += f"Results vary significantly across periods - use with caution.\n"
        
        summary += f"\n---\n*Validation completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n"
        
        with open(run_dir / "summary.md", "w", encoding="utf-8") as f:
            f.write(summary)


def main():
    """Run validation"""
    print(f"Starting validation at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    validator = PatternValidator()
    results = validator.run()
    
    print("\n" + "=" * 60)
    print("PERIOD SUMMARIES:")
    print("=" * 60)
    for pid, ps in results["period_summaries"].items():
        status = "[GOOD]" if ps["profitable"] >= ps["total_tests"] / 2 else "[WEAK]"
        print(f"  {ps['label']}: {ps['profitable']}/{ps['total_tests']} profitable {status}")


if __name__ == "__main__":
    main()
