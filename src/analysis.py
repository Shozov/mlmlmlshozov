"""
Auto-Analysis Module for Crypto ML Futures Bot.

Generates diagnostics and improvement hypotheses:
1. Performance by hour of day
2. Performance by volatility regime (ATR)
3. Performance by trend/flat regime
4. Automatic hypothesis generation
5. Experiment suggestions

This module helps identify weaknesses and generate actionable improvements.
"""

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import pandas as pd

from src.logger import get_logger
from src.backtest import BacktestResult, Trade, ExitReason, Direction


@dataclass
class HourlyStats:
    """Statistics for a specific hour."""
    hour: int
    trades: int
    wins: int
    losses: int
    win_rate: float
    total_pnl: float
    avg_pnl: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "hour": self.hour,
            "trades": self.trades,
            "wins": self.wins,
            "losses": self.losses,
            "win_rate": self.win_rate,
            "total_pnl": self.total_pnl,
            "avg_pnl": self.avg_pnl
        }


@dataclass
class RegimeStats:
    """Statistics for a market regime."""
    regime: str
    trades: int
    wins: int
    losses: int
    win_rate: float
    total_pnl: float
    avg_pnl: float
    avg_bars_held: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "regime": self.regime,
            "trades": self.trades,
            "wins": self.wins,
            "losses": self.losses,
            "win_rate": self.win_rate,
            "total_pnl": self.total_pnl,
            "avg_pnl": self.avg_pnl,
            "avg_bars_held": self.avg_bars_held
        }


@dataclass
class Hypothesis:
    """An improvement hypothesis."""
    id: str
    category: str  # "filter", "feature", "threshold", "parameter"
    description: str
    rationale: str
    priority: str  # "high", "medium", "low"
    implementation: str
    expected_impact: str
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "description": self.description,
            "rationale": self.rationale,
            "priority": self.priority,
            "implementation": self.implementation,
            "expected_impact": self.expected_impact
        }


@dataclass
class DiagnosticReport:
    """Complete diagnostic report."""
    timestamp: str
    summary: Dict[str, Any]
    hourly_analysis: List[HourlyStats]
    volatility_analysis: List[RegimeStats]
    trend_analysis: List[RegimeStats]
    direction_analysis: Dict[str, Any]
    exit_analysis: Dict[str, Any]
    hypotheses: List[Hypothesis]
    next_experiments: List[Dict[str, Any]]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "summary": self.summary,
            "hourly_analysis": [h.to_dict() for h in self.hourly_analysis],
            "volatility_analysis": [v.to_dict() for v in self.volatility_analysis],
            "trend_analysis": [t.to_dict() for t in self.trend_analysis],
            "direction_analysis": self.direction_analysis,
            "exit_analysis": self.exit_analysis,
            "hypotheses": [h.to_dict() for h in self.hypotheses],
            "next_experiments": self.next_experiments
        }


class TradeAnalyzer:
    """
    Analyzes trade results and generates diagnostics.
    """
    
    def __init__(self):
        self.logger = get_logger("crypto_ml.analysis")
    
    def analyze_by_hour(self, trades: List[Trade]) -> List[HourlyStats]:
        """Analyze performance by hour of day."""
        hourly_data = {h: {"trades": [], "pnls": []} for h in range(24)}
        
        for trade in trades:
            hour = datetime.utcfromtimestamp(trade.entry_time / 1000).hour
            hourly_data[hour]["trades"].append(trade)
            hourly_data[hour]["pnls"].append(trade.pnl_net)
        
        stats = []
        for hour in range(24):
            data = hourly_data[hour]
            n = len(data["trades"])
            if n == 0:
                continue
            
            wins = sum(1 for t in data["trades"] if t.pnl_net > 0)
            total_pnl = sum(data["pnls"])
            
            stats.append(HourlyStats(
                hour=hour,
                trades=n,
                wins=wins,
                losses=n - wins,
                win_rate=wins / n if n > 0 else 0,
                total_pnl=total_pnl,
                avg_pnl=total_pnl / n if n > 0 else 0
            ))
        
        return stats
    
    def analyze_by_volatility(
        self,
        trades: List[Trade],
        data: pd.DataFrame
    ) -> List[RegimeStats]:
        """
        Analyze performance by volatility regime.
        
        Regimes: low, medium, high volatility based on ATR percentiles.
        """
        # Calculate ATR for data
        high_low = data["high"] - data["low"]
        high_close = (data["high"] - data["close"].shift(1)).abs()
        low_close = (data["low"] - data["close"].shift(1)).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = tr.rolling(14).mean()
        atr_pct = atr / data["close"]
        
        # Determine regime thresholds
        low_threshold = atr_pct.quantile(0.33)
        high_threshold = atr_pct.quantile(0.67)
        
        # Classify each trade
        regime_data = {"low": [], "medium": [], "high": []}
        
        for trade in trades:
            # Find ATR at trade entry
            entry_idx = data[data["open_time"] == trade.entry_time].index
            if len(entry_idx) == 0:
                continue
            
            idx = entry_idx[0]
            if idx >= len(atr_pct) or pd.isna(atr_pct.iloc[idx]):
                continue
            
            atr_val = atr_pct.iloc[idx]
            
            if atr_val <= low_threshold:
                regime_data["low"].append(trade)
            elif atr_val >= high_threshold:
                regime_data["high"].append(trade)
            else:
                regime_data["medium"].append(trade)
        
        # Calculate stats per regime
        stats = []
        for regime, regime_trades in regime_data.items():
            n = len(regime_trades)
            if n == 0:
                continue
            
            wins = sum(1 for t in regime_trades if t.pnl_net > 0)
            total_pnl = sum(t.pnl_net for t in regime_trades)
            avg_bars = sum(t.bars_held for t in regime_trades) / n
            
            stats.append(RegimeStats(
                regime=f"{regime}_volatility",
                trades=n,
                wins=wins,
                losses=n - wins,
                win_rate=wins / n if n > 0 else 0,
                total_pnl=total_pnl,
                avg_pnl=total_pnl / n if n > 0 else 0,
                avg_bars_held=avg_bars
            ))
        
        return stats
    
    def analyze_by_trend(
        self,
        trades: List[Trade],
        data: pd.DataFrame
    ) -> List[RegimeStats]:
        """
        Analyze performance by trend regime.
        
        Regimes: uptrend, downtrend, sideways based on MA slope.
        """
        # Calculate MA and slope
        ma_50 = data["close"].rolling(50).mean()
        ma_slope = (ma_50 - ma_50.shift(10)) / ma_50.shift(10)
        
        # Determine thresholds
        slope_threshold = 0.002  # 0.2% slope over 10 bars
        
        # Classify each trade
        regime_data = {"uptrend": [], "downtrend": [], "sideways": []}
        
        for trade in trades:
            entry_idx = data[data["open_time"] == trade.entry_time].index
            if len(entry_idx) == 0:
                continue
            
            idx = entry_idx[0]
            if idx >= len(ma_slope) or pd.isna(ma_slope.iloc[idx]):
                continue
            
            slope = ma_slope.iloc[idx]
            
            if slope > slope_threshold:
                regime_data["uptrend"].append(trade)
            elif slope < -slope_threshold:
                regime_data["downtrend"].append(trade)
            else:
                regime_data["sideways"].append(trade)
        
        # Calculate stats
        stats = []
        for regime, regime_trades in regime_data.items():
            n = len(regime_trades)
            if n == 0:
                continue
            
            wins = sum(1 for t in regime_trades if t.pnl_net > 0)
            total_pnl = sum(t.pnl_net for t in regime_trades)
            avg_bars = sum(t.bars_held for t in regime_trades) / n
            
            stats.append(RegimeStats(
                regime=regime,
                trades=n,
                wins=wins,
                losses=n - wins,
                win_rate=wins / n if n > 0 else 0,
                total_pnl=total_pnl,
                avg_pnl=total_pnl / n if n > 0 else 0,
                avg_bars_held=avg_bars
            ))
        
        return stats
    
    def analyze_by_direction(self, trades: List[Trade]) -> Dict[str, Any]:
        """Analyze performance by trade direction."""
        long_trades = [t for t in trades if t.direction == Direction.LONG]
        short_trades = [t for t in trades if t.direction == Direction.SHORT]
        
        def calc_stats(trade_list):
            n = len(trade_list)
            if n == 0:
                return {"trades": 0, "win_rate": 0, "total_pnl": 0, "avg_pnl": 0}
            wins = sum(1 for t in trade_list if t.pnl_net > 0)
            total_pnl = sum(t.pnl_net for t in trade_list)
            return {
                "trades": n,
                "win_rate": wins / n,
                "total_pnl": total_pnl,
                "avg_pnl": total_pnl / n
            }
        
        return {
            "long": calc_stats(long_trades),
            "short": calc_stats(short_trades)
        }
    
    def analyze_by_exit(self, trades: List[Trade]) -> Dict[str, Any]:
        """Analyze performance by exit reason."""
        exit_data = {}
        
        for trade in trades:
            reason = trade.exit_reason.value if trade.exit_reason else "unknown"
            if reason not in exit_data:
                exit_data[reason] = {"trades": [], "pnls": []}
            exit_data[reason]["trades"].append(trade)
            exit_data[reason]["pnls"].append(trade.pnl_net)
        
        stats = {}
        for reason, data in exit_data.items():
            n = len(data["trades"])
            stats[reason] = {
                "count": n,
                "total_pnl": sum(data["pnls"]),
                "avg_pnl": sum(data["pnls"]) / n if n > 0 else 0,
                "avg_bars_held": sum(t.bars_held for t in data["trades"]) / n if n > 0 else 0
            }
        
        return stats


class HypothesisGenerator:
    """
    Generates improvement hypotheses based on diagnostic analysis.
    """
    
    def __init__(self):
        self.logger = get_logger("crypto_ml.hypothesis")
        self.hypothesis_counter = 0
    
    def _next_id(self) -> str:
        self.hypothesis_counter += 1
        return f"H{self.hypothesis_counter:03d}"
    
    def generate_from_hourly(self, hourly_stats: List[HourlyStats]) -> List[Hypothesis]:
        """Generate hypotheses from hourly analysis."""
        hypotheses = []
        
        if not hourly_stats:
            return hypotheses
        
        # Find worst hours
        worst_hours = sorted(hourly_stats, key=lambda x: x.avg_pnl)[:3]
        best_hours = sorted(hourly_stats, key=lambda x: x.avg_pnl, reverse=True)[:3]
        
        # Worst hours with significant losses
        for stat in worst_hours:
            if stat.avg_pnl < -10 and stat.trades >= 5:
                hypotheses.append(Hypothesis(
                    id=self._next_id(),
                    category="filter",
                    description=f"Filter out trades during hour {stat.hour}:00 UTC",
                    rationale=f"Hour {stat.hour} has avg PnL of ${stat.avg_pnl:.2f} over {stat.trades} trades, win rate {stat.win_rate*100:.1f}%",
                    priority="high" if stat.total_pnl < -100 else "medium",
                    implementation=f"Add time filter: exclude_hours=[{stat.hour}]",
                    expected_impact=f"Avoid ~${abs(stat.total_pnl):.0f} in losses"
                ))
        
        # Best hours - increase exposure
        for stat in best_hours:
            if stat.avg_pnl > 10 and stat.trades >= 5 and stat.win_rate > 0.3:
                hypotheses.append(Hypothesis(
                    id=self._next_id(),
                    category="parameter",
                    description=f"Increase position size during hour {stat.hour}:00 UTC",
                    rationale=f"Hour {stat.hour} has avg PnL of ${stat.avg_pnl:.2f}, win rate {stat.win_rate*100:.1f}%",
                    priority="medium",
                    implementation=f"Add time-based position scaling: boost_hours=[{stat.hour}]",
                    expected_impact=f"Potentially increase gains from best hours"
                ))
        
        return hypotheses
    
    def generate_from_volatility(self, vol_stats: List[RegimeStats]) -> List[Hypothesis]:
        """Generate hypotheses from volatility analysis."""
        hypotheses = []
        
        if not vol_stats:
            return hypotheses
        
        # Find problematic regimes
        for stat in vol_stats:
            if stat.trades < 5:
                continue
            
            if stat.win_rate < 0.2 and stat.total_pnl < -50:
                hypotheses.append(Hypothesis(
                    id=self._next_id(),
                    category="filter",
                    description=f"Filter out trades in {stat.regime} conditions",
                    rationale=f"{stat.regime}: {stat.trades} trades, WR={stat.win_rate*100:.1f}%, PnL=${stat.total_pnl:.2f}",
                    priority="high",
                    implementation=f"Add volatility filter: min/max_atr based on regime",
                    expected_impact=f"Avoid ~${abs(stat.total_pnl):.0f} in losses"
                ))
            elif stat.win_rate > 0.35 and stat.total_pnl > 50:
                hypotheses.append(Hypothesis(
                    id=self._next_id(),
                    category="feature",
                    description=f"Increase signal weight in {stat.regime} conditions",
                    rationale=f"{stat.regime}: WR={stat.win_rate*100:.1f}%, profitable regime",
                    priority="medium",
                    implementation="Add volatility regime as feature or confidence multiplier",
                    expected_impact="Better capture profitable regimes"
                ))
        
        return hypotheses
    
    def generate_from_trend(self, trend_stats: List[RegimeStats]) -> List[Hypothesis]:
        """Generate hypotheses from trend analysis."""
        hypotheses = []
        
        if not trend_stats:
            return hypotheses
        
        # Analyze trend-direction alignment
        for stat in trend_stats:
            if stat.trades < 5:
                continue
            
            if stat.win_rate < 0.2:
                hypotheses.append(Hypothesis(
                    id=self._next_id(),
                    category="filter",
                    description=f"Avoid counter-trend trades in {stat.regime}",
                    rationale=f"{stat.regime}: WR={stat.win_rate*100:.1f}% suggests model trades against trend",
                    priority="high",
                    implementation="Add trend filter: only trade with trend or skip sideways",
                    expected_impact="Improve win rate by trend alignment"
                ))
        
        return hypotheses
    
    def generate_from_direction(self, dir_stats: Dict[str, Any]) -> List[Hypothesis]:
        """Generate hypotheses from direction analysis."""
        hypotheses = []
        
        long_stats = dir_stats.get("long", {})
        short_stats = dir_stats.get("short", {})
        
        # Compare long vs short performance
        if long_stats.get("trades", 0) > 5 and short_stats.get("trades", 0) > 5:
            long_wr = long_stats.get("win_rate", 0)
            short_wr = short_stats.get("win_rate", 0)
            
            if abs(long_wr - short_wr) > 0.1:
                better = "LONG" if long_wr > short_wr else "SHORT"
                worse = "SHORT" if long_wr > short_wr else "LONG"
                
                hypotheses.append(Hypothesis(
                    id=self._next_id(),
                    category="filter",
                    description=f"Focus on {better} trades, reduce {worse}",
                    rationale=f"LONG WR={long_wr*100:.1f}%, SHORT WR={short_wr*100:.1f}% - significant difference",
                    priority="high",
                    implementation=f"Set direction filter to '{better.lower()}' or increase {better} threshold",
                    expected_impact="Improve overall win rate"
                ))
        
        return hypotheses
    
    def generate_from_exit_analysis(self, exit_stats: Dict[str, Any]) -> List[Hypothesis]:
        """Generate hypotheses from exit reason analysis."""
        hypotheses = []
        
        sl_stats = exit_stats.get("SL", {})
        tp_stats = exit_stats.get("TP", {})
        liq_stats = exit_stats.get("LIQ", {})
        
        # High liquidation rate
        if liq_stats.get("count", 0) > 0:
            liq_count = liq_stats["count"]
            total_trades = sum(s.get("count", 0) for s in exit_stats.values())
            liq_rate = liq_count / total_trades if total_trades > 0 else 0
            
            if liq_rate > 0.05:
                hypotheses.append(Hypothesis(
                    id=self._next_id(),
                    category="parameter",
                    description="Reduce leverage to avoid liquidations",
                    rationale=f"Liquidation rate is {liq_rate*100:.1f}% ({liq_count} trades)",
                    priority="high",
                    implementation="Reduce leverage from 10x to 5x or 3x",
                    expected_impact="Eliminate liquidations, preserve capital"
                ))
        
        # SL much more frequent than TP
        sl_count = sl_stats.get("count", 0)
        tp_count = tp_stats.get("count", 0)
        
        if sl_count > 0 and tp_count > 0:
            sl_tp_ratio = sl_count / tp_count
            if sl_tp_ratio > 4:  # 4x more SL than TP (need 25% WR for RR=1:3)
                hypotheses.append(Hypothesis(
                    id=self._next_id(),
                    category="threshold",
                    description="Increase prediction threshold to be more selective",
                    rationale=f"SL:TP ratio is {sl_tp_ratio:.1f}:1, need better trade selection",
                    priority="high",
                    implementation="Increase threshold from 0.5 to 0.6-0.7",
                    expected_impact="Fewer trades but higher win rate"
                ))
        
        # Analyze bars held
        sl_bars = sl_stats.get("avg_bars_held", 0)
        tp_bars = tp_stats.get("avg_bars_held", 0)
        
        if sl_bars > 0 and tp_bars > 0 and sl_bars < tp_bars * 0.5:
            hypotheses.append(Hypothesis(
                id=self._next_id(),
                category="parameter",
                description="Adjust SL distance - currently hit too quickly",
                rationale=f"Avg SL hit in {sl_bars:.0f} bars vs TP in {tp_bars:.0f} bars",
                priority="medium",
                implementation="Increase sl_distance_pct from 0.5% to 0.7%",
                expected_impact="Give trades more room, improve win rate"
            ))
        
        return hypotheses
    
    def generate_general_hypotheses(
        self,
        result: BacktestResult
    ) -> List[Hypothesis]:
        """Generate general improvement hypotheses."""
        hypotheses = []
        
        # Low win rate
        if result.win_rate < 0.25:
            hypotheses.append(Hypothesis(
                id=self._next_id(),
                category="feature",
                description="Add more predictive features",
                rationale=f"Win rate {result.win_rate*100:.1f}% below 25% breakeven for RR=1:3",
                priority="high",
                implementation="Consider: order flow features, multi-timeframe, market regime detection",
                expected_impact="Improve prediction accuracy"
            ))
        
        # High fees relative to PnL
        if abs(result.total_fees) > abs(result.total_pnl) * 0.3:
            hypotheses.append(Hypothesis(
                id=self._next_id(),
                category="parameter",
                description="Reduce trading frequency to lower fee impact",
                rationale=f"Fees ${result.total_fees:.2f} are significant vs PnL ${result.total_pnl:.2f}",
                priority="medium",
                implementation="Increase min_bars_between_signals or raise threshold",
                expected_impact="Better net returns after fees"
            ))
        
        # Large drawdown
        if result.max_drawdown_pct > 0.3:
            hypotheses.append(Hypothesis(
                id=self._next_id(),
                category="parameter",
                description="Implement position sizing or max drawdown stop",
                rationale=f"Max drawdown {result.max_drawdown_pct*100:.1f}% is high",
                priority="high",
                implementation="Reduce margin_per_trade_pct or add daily loss limit",
                expected_impact="Preserve capital during losing streaks"
            ))
        
        return hypotheses


class ExperimentGenerator:
    """
    Generates concrete experiments from hypotheses.
    """
    
    def __init__(self):
        self.logger = get_logger("crypto_ml.experiments")
    
    def generate_experiments(
        self,
        hypotheses: List[Hypothesis],
        max_experiments: int = 5
    ) -> List[Dict[str, Any]]:
        """Generate concrete experiments from top hypotheses."""
        experiments = []
        
        # Sort by priority
        priority_order = {"high": 0, "medium": 1, "low": 2}
        sorted_hypotheses = sorted(
            hypotheses,
            key=lambda h: priority_order.get(h.priority, 2)
        )
        
        for i, hyp in enumerate(sorted_hypotheses[:max_experiments]):
            experiment = {
                "experiment_id": f"EXP{i+1:03d}",
                "hypothesis_id": hyp.id,
                "name": hyp.description,
                "category": hyp.category,
                "priority": hyp.priority,
                "changes": self._generate_changes(hyp),
                "metrics_to_track": ["win_rate", "total_pnl", "sharpe_ratio", "max_drawdown"],
                "success_criteria": self._generate_success_criteria(hyp)
            }
            experiments.append(experiment)
        
        return experiments
    
    def _generate_changes(self, hyp: Hypothesis) -> Dict[str, Any]:
        """Generate specific parameter changes for experiment."""
        changes = {"description": hyp.implementation}
        
        if hyp.category == "filter":
            if "hour" in hyp.description.lower():
                # Extract hour from description
                import re
                match = re.search(r"hour (\d+)", hyp.description.lower())
                if match:
                    hour = int(match.group(1))
                    changes["exclude_hours"] = [hour]
            elif "volatility" in hyp.description.lower():
                changes["volatility_filter"] = True
            elif "trend" in hyp.description.lower():
                changes["trend_filter"] = True
        
        elif hyp.category == "threshold":
            changes["threshold_adjustment"] = "+0.1"
        
        elif hyp.category == "parameter":
            if "leverage" in hyp.description.lower():
                changes["leverage"] = 5
            elif "position" in hyp.description.lower():
                changes["margin_per_trade_pct"] = 5.0
            elif "SL" in hyp.description or "sl_distance" in hyp.implementation:
                changes["sl_distance_pct"] = 0.7
        
        return changes
    
    def _generate_success_criteria(self, hyp: Hypothesis) -> Dict[str, str]:
        """Generate success criteria for experiment."""
        criteria = {}
        
        if "win rate" in hyp.expected_impact.lower():
            criteria["win_rate"] = ">= 0.25"
        if "losses" in hyp.expected_impact.lower() or "avoid" in hyp.expected_impact.lower():
            criteria["total_pnl"] = "> previous"
        if "drawdown" in hyp.expected_impact.lower():
            criteria["max_drawdown"] = "< 0.25"
        
        if not criteria:
            criteria["total_pnl"] = "> previous"
        
        return criteria


class AutoAnalyzer:
    """
    Main class for automated analysis and hypothesis generation.
    """
    
    def __init__(self):
        self.logger = get_logger("crypto_ml.auto_analysis")
        self.trade_analyzer = TradeAnalyzer()
        self.hypothesis_generator = HypothesisGenerator()
        self.experiment_generator = ExperimentGenerator()
    
    def analyze(
        self,
        result: BacktestResult,
        data: pd.DataFrame
    ) -> DiagnosticReport:
        """
        Run full analysis on backtest result.
        
        Args:
            result: BacktestResult from backtest engine
            data: Original OHLCV data
            
        Returns:
            Complete diagnostic report with hypotheses
        """
        self.logger.info(f"Analyzing {len(result.trades)} trades...")
        
        # Run analyses
        hourly_stats = self.trade_analyzer.analyze_by_hour(result.trades)
        vol_stats = self.trade_analyzer.analyze_by_volatility(result.trades, data)
        trend_stats = self.trade_analyzer.analyze_by_trend(result.trades, data)
        dir_stats = self.trade_analyzer.analyze_by_direction(result.trades)
        exit_stats = self.trade_analyzer.analyze_by_exit(result.trades)
        
        # Generate hypotheses
        hypotheses = []
        hypotheses.extend(self.hypothesis_generator.generate_from_hourly(hourly_stats))
        hypotheses.extend(self.hypothesis_generator.generate_from_volatility(vol_stats))
        hypotheses.extend(self.hypothesis_generator.generate_from_trend(trend_stats))
        hypotheses.extend(self.hypothesis_generator.generate_from_direction(dir_stats))
        hypotheses.extend(self.hypothesis_generator.generate_from_exit_analysis(exit_stats))
        hypotheses.extend(self.hypothesis_generator.generate_general_hypotheses(result))
        
        # Generate experiments
        experiments = self.experiment_generator.generate_experiments(hypotheses)
        
        # Create summary
        summary = {
            "total_trades": result.total_trades,
            "win_rate": result.win_rate,
            "total_pnl": result.total_pnl,
            "total_fees": result.total_fees,
            "max_drawdown_pct": result.max_drawdown_pct,
            "sharpe_ratio": result.sharpe_ratio,
            "profit_factor": result.profit_factor,
            "expectancy": result.expectancy
        }
        
        # Create report
        report = DiagnosticReport(
            timestamp=datetime.now().isoformat(),
            summary=summary,
            hourly_analysis=hourly_stats,
            volatility_analysis=vol_stats,
            trend_analysis=trend_stats,
            direction_analysis=dir_stats,
            exit_analysis=exit_stats,
            hypotheses=hypotheses,
            next_experiments=experiments
        )
        
        self.logger.info(f"Generated {len(hypotheses)} hypotheses, {len(experiments)} experiments")
        
        return report
    
    def print_report(self, report: DiagnosticReport) -> None:
        """Print formatted diagnostic report."""
        print("\n" + "=" * 70)
        print("AUTO-ANALYSIS DIAGNOSTIC REPORT")
        print("=" * 70)
        
        # Summary
        s = report.summary
        print(f"\nSUMMARY:")
        print(f"  Trades: {s['total_trades']}, Win Rate: {s['win_rate']*100:.1f}%")
        print(f"  Total PnL: ${s['total_pnl']:,.2f}, Fees: ${s['total_fees']:,.2f}")
        print(f"  Max DD: {s['max_drawdown_pct']*100:.1f}%, Sharpe: {s['sharpe_ratio']:.2f}")
        
        # Hourly analysis
        if report.hourly_analysis:
            print("\n" + "-" * 70)
            print("HOURLY PERFORMANCE (UTC):")
            print("-" * 70)
            print(f"{'Hour':<6} {'Trades':<8} {'WinRate':<10} {'AvgPnL':<12} {'TotalPnL':<12}")
            
            for h in sorted(report.hourly_analysis, key=lambda x: x.avg_pnl):
                print(f"{h.hour:02d}:00  {h.trades:<8} {h.win_rate*100:>6.1f}%   ${h.avg_pnl:>9.2f}  ${h.total_pnl:>9.2f}")
        
        # Volatility analysis
        if report.volatility_analysis:
            print("\n" + "-" * 70)
            print("VOLATILITY REGIME PERFORMANCE:")
            print("-" * 70)
            for v in report.volatility_analysis:
                print(f"  {v.regime:<20} Trades: {v.trades:<5} WR: {v.win_rate*100:>5.1f}%  PnL: ${v.total_pnl:>8.2f}")
        
        # Trend analysis
        if report.trend_analysis:
            print("\n" + "-" * 70)
            print("TREND REGIME PERFORMANCE:")
            print("-" * 70)
            for t in report.trend_analysis:
                print(f"  {t.regime:<20} Trades: {t.trades:<5} WR: {t.win_rate*100:>5.1f}%  PnL: ${t.total_pnl:>8.2f}")
        
        # Direction analysis
        print("\n" + "-" * 70)
        print("DIRECTION PERFORMANCE:")
        print("-" * 70)
        for direction, stats in report.direction_analysis.items():
            if stats["trades"] > 0:
                print(f"  {direction.upper():<10} Trades: {stats['trades']:<5} WR: {stats['win_rate']*100:>5.1f}%  PnL: ${stats['total_pnl']:>8.2f}")
        
        # Exit analysis
        print("\n" + "-" * 70)
        print("EXIT REASON ANALYSIS:")
        print("-" * 70)
        for reason, stats in report.exit_analysis.items():
            print(f"  {reason:<10} Count: {stats['count']:<5} Avg PnL: ${stats['avg_pnl']:>8.2f}  Avg Bars: {stats['avg_bars_held']:>6.1f}")
        
        # Hypotheses
        print("\n" + "=" * 70)
        print("IMPROVEMENT HYPOTHESES:")
        print("=" * 70)
        
        for h in sorted(report.hypotheses, key=lambda x: {"high": 0, "medium": 1, "low": 2}.get(x.priority, 2)):
            print(f"\n[{h.id}] {h.priority.upper()} - {h.category}")
            print(f"  Description: {h.description}")
            print(f"  Rationale: {h.rationale}")
            print(f"  Implementation: {h.implementation}")
            print(f"  Expected: {h.expected_impact}")
        
        # Next experiments
        print("\n" + "=" * 70)
        print("RECOMMENDED EXPERIMENTS:")
        print("=" * 70)
        
        for exp in report.next_experiments:
            print(f"\n[{exp['experiment_id']}] {exp['name']}")
            print(f"  Priority: {exp['priority']}")
            print(f"  Changes: {exp['changes']}")
            print(f"  Success criteria: {exp['success_criteria']}")
        
        print("\n" + "=" * 70)
    
    def export_report(self, report: DiagnosticReport, output_path: str) -> str:
        """Export report to JSON."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, "w") as f:
            json.dump(report.to_dict(), f, indent=2)
        
        self.logger.info(f"Report exported to {path}")
        return str(path)


def run_analysis(
    trades_path: str,
    data_path: str,
    output_dir: str = "reports"
) -> DiagnosticReport:
    """
    Run auto-analysis on backtest trades.
    
    Args:
        trades_path: Path to trades CSV
        data_path: Path to OHLCV data
        output_dir: Output directory for report
        
    Returns:
        Diagnostic report
    """
    from src.logger import setup_logger
    from src.backtest import BacktestConfig, ExitReason
    import logging
    
    # Setup logging
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    setup_logger("crypto_ml", level="INFO", log_format="text")
    
    logger = get_logger("crypto_ml")
    
    # Load trades
    logger.info(f"Loading trades from {trades_path}...")
    trades_df = pd.read_csv(trades_path)
    
    # Convert to Trade objects
    trades = []
    for _, row in trades_df.iterrows():
        trade = Trade(
            trade_id=row["trade_id"],
            direction=Direction(row["direction"]),
            entry_time=row["entry_time"],
            entry_price=row["entry_price"],
            entry_price_raw=row["entry_price_raw"],
            position_size=row["position_size"],
            position_value=row["position_value"],
            leverage=row["leverage"],
            margin=row["margin"],
            sl_price=row["sl_price"],
            tp_price=row["tp_price"],
            liq_price=row["liq_price"],
            exit_time=row["exit_time"],
            exit_price=row["exit_price"],
            exit_reason=ExitReason(row["exit_reason"]) if pd.notna(row["exit_reason"]) else None,
            pnl_gross=row["pnl_gross"],
            pnl_net=row["pnl_net"],
            fee_entry=row["fee_entry"],
            fee_exit=row["fee_exit"],
            bars_held=row["bars_held"]
        )
        trades.append(trade)
    
    logger.info(f"Loaded {len(trades)} trades")
    
    # Load data
    logger.info(f"Loading data from {data_path}...")
    data = pd.read_parquet(data_path)
    
    # Create mock BacktestResult
    wins = sum(1 for t in trades if t.pnl_net > 0)
    total_pnl = sum(t.pnl_net for t in trades)
    total_fees = sum(t.fee_entry + t.fee_exit for t in trades)
    
    result = BacktestResult(
        config=BacktestConfig(),
        start_time=trades[0].entry_time if trades else 0,
        end_time=trades[-1].exit_time if trades else 0,
        trades=trades,
        equity_curve=[],
        total_trades=len(trades),
        winning_trades=wins,
        losing_trades=len(trades) - wins,
        total_pnl=total_pnl,
        total_fees=total_fees,
        win_rate=wins / len(trades) if trades else 0,
        max_drawdown_pct=0.3,  # Placeholder
        sharpe_ratio=-5.0,  # Placeholder
        profit_factor=wins / (len(trades) - wins) if len(trades) > wins else 0
    )
    result.expectancy = total_pnl / len(trades) if trades else 0
    
    # Run analysis
    analyzer = AutoAnalyzer()
    report = analyzer.analyze(result, data)
    
    # Print and export
    analyzer.print_report(report)
    analyzer.export_report(report, f"{output_dir}/diagnostic_report.json")
    
    return report


if __name__ == "__main__":
    import sys
    import glob
    
    # Find trades file
    trades_files = glob.glob("reports/*trades*.csv")
    if not trades_files:
        print("ERROR: No trades file found. Run a backtest first.")
        sys.exit(1)
    
    # Find data file
    data_files = glob.glob("dataset/ETHUSDT_1m_2*.parquet")
    if not data_files:
        print("ERROR: No data file found.")
        sys.exit(1)
    
    trades_path = trades_files[0]
    data_path = data_files[0]
    
    print(f"Analyzing trades from: {trades_path}")
    print(f"Using data from: {data_path}")
    
    report = run_analysis(trades_path, data_path)
    
    print(f"\nDiagnostic report saved to: reports/diagnostic_report.json")
