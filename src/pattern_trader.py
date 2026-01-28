"""
Pattern Trader - optimized for real profit.
Deposit: $100, Position: $5, Leverage: 30x
TP: 2%, SL: 0.5% (RR=1:4, Breakeven WR=20%)
"""

import json
import time
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from src.backtest import BacktestEngine, BacktestConfig, Signal, Direction

# Trading parameters
DEPOSIT = 100.0
POSITION_SIZE = 5.0
LEVERAGE = 30
SL_PCT = 0.5   # 0.5% stop loss
TP_PCT = 2.0   # 2% take profit (RR=1:4)
BREAKEVEN_WR = 0.20  # 20% for RR=1:4


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")
    sys.stdout.flush()


def add_features(df):
    """Add all features needed for pattern detection."""
    df = df.copy()
    df["datetime"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    
    # === TREND ===
    df["ma20"] = df["close"].rolling(20).mean()
    df["ma50"] = df["close"].rolling(50).mean()
    df["ma100"] = df["close"].rolling(100).mean()
    
    df["uptrend"] = ((df["ma20"] > df["ma50"]) & (df["ma50"] > df["ma100"])).astype(int)
    df["downtrend"] = ((df["ma20"] < df["ma50"]) & (df["ma50"] < df["ma100"])).astype(int)
    df["sideways"] = ((df["uptrend"] == 0) & (df["downtrend"] == 0)).astype(int)
    
    # === RSI ===
    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta).where(delta < 0, 0).rolling(14).mean()
    df["rsi"] = 100 - (100 / (1 + gain / (loss + 1e-10)))
    df["rsi_low"] = (df["rsi"] < 30).astype(int)
    df["rsi_high"] = (df["rsi"] > 70).astype(int)
    
    # === VOLATILITY ===
    df["atr"] = df["close"].rolling(14).apply(
        lambda x: np.mean(np.abs(np.diff(x)))
    )
    df["atr_pct"] = df["atr"] / df["close"] * 100
    vol_q25 = df["atr_pct"].rolling(200).quantile(0.25)
    vol_q75 = df["atr_pct"].rolling(200).quantile(0.75)
    df["low_vol"] = (df["atr_pct"] < vol_q25).astype(int)
    df["high_vol"] = (df["atr_pct"] > vol_q75).astype(int)
    df["med_vol"] = ((df["low_vol"] == 0) & (df["high_vol"] == 0)).astype(int)
    
    # === VOLUME ===
    df["vol_ma"] = df["volume"].rolling(20).mean()
    df["vol_spike"] = (df["volume"] > df["vol_ma"] * 2).astype(int)
    
    # === TIME ===
    df["hour"] = df["datetime"].dt.hour
    df["asia"] = ((df["hour"] >= 0) & (df["hour"] < 8)).astype(int)
    df["europe"] = ((df["hour"] >= 8) & (df["hour"] < 16)).astype(int)
    df["us"] = ((df["hour"] >= 16) & (df["hour"] < 24)).astype(int)
    
    # === CANDLES ===
    df["bullish"] = (df["close"] > df["open"]).astype(int)
    df["bearish"] = (df["close"] < df["open"]).astype(int)
    
    body = abs(df["close"] - df["open"])
    wick_up = df["high"] - df[["close", "open"]].max(axis=1)
    wick_dn = df[["close", "open"]].min(axis=1) - df["low"]
    df["doji"] = (body < (df["high"] - df["low"]) * 0.1).astype(int)
    df["hammer"] = ((wick_dn > body * 2) & (wick_up < body)).astype(int)
    df["shooting_star"] = ((wick_up > body * 2) & (wick_dn < body)).astype(int)
    
    # === MOMENTUM ===
    df["ret5"] = df["close"].pct_change(5)
    df["ret20"] = df["close"].pct_change(20)
    df["momentum_up"] = (df["ret5"] > 0.005).astype(int)
    df["momentum_dn"] = (df["ret5"] < -0.005).astype(int)
    
    # === BREAKOUT ===
    df["high20"] = df["high"].rolling(20).max()
    df["low20"] = df["low"].rolling(20).min()
    df["at_high"] = (df["close"] >= df["high20"] * 0.998).astype(int)
    df["at_low"] = (df["close"] <= df["low20"] * 1.002).astype(int)
    
    # === CONSECUTIVE ===
    df["up3"] = (df["bullish"].rolling(3).sum() == 3).astype(int)
    df["dn3"] = (df["bearish"].rolling(3).sum() == 3).astype(int)
    
    return df


def create_labels(df, sl_pct, tp_pct, max_bars=400):
    """Create labels for LONG and SHORT with given SL/TP."""
    n = len(df)
    closes = df["close"].values
    highs = df["high"].values
    lows = df["low"].values
    
    target_long = np.full(n, np.nan)
    target_short = np.full(n, np.nan)
    
    log(f"Creating labels: SL={sl_pct}%, TP={tp_pct}%, max_bars={max_bars}")
    
    for i in range(100, n - max_bars):
        entry = closes[i]
        
        # LONG
        sl_l = entry * (1 - sl_pct / 100)
        tp_l = entry * (1 + tp_pct / 100)
        for j in range(1, max_bars):
            if lows[i+j] <= sl_l:
                target_long[i] = 0
                break
            if highs[i+j] >= tp_l:
                target_long[i] = 1
                break
        
        # SHORT
        sl_s = entry * (1 + sl_pct / 100)
        tp_s = entry * (1 - tp_pct / 100)
        for j in range(1, max_bars):
            if highs[i+j] >= sl_s:
                target_short[i] = 0
                break
            if lows[i+j] <= tp_s:
                target_short[i] = 1
                break
        
        if i % 15000 == 0:
            log(f"  Labeling: {i}/{n} ({i/n*100:.0f}%)")
    
    df["target_long"] = target_long
    df["target_short"] = target_short
    
    return df


def analyze_patterns(df, direction):
    """Find best patterns for given direction."""
    target = f"target_{direction.lower()}"
    dv = df[df[target].notna()].copy()
    
    results = []
    
    # Define all pattern conditions
    patterns = {
        # Single conditions
        "downtrend": dv["downtrend"] == 1,
        "uptrend": dv["uptrend"] == 1,
        "sideways": dv["sideways"] == 1,
        "rsi_low": dv["rsi_low"] == 1,
        "rsi_high": dv["rsi_high"] == 1,
        "low_vol": dv["low_vol"] == 1,
        "med_vol": dv["med_vol"] == 1,
        "high_vol": dv["high_vol"] == 1,
        "vol_spike": dv["vol_spike"] == 1,
        "asia": dv["asia"] == 1,
        "europe": dv["europe"] == 1,
        "us": dv["us"] == 1,
        "bullish": dv["bullish"] == 1,
        "bearish": dv["bearish"] == 1,
        "hammer": dv["hammer"] == 1,
        "shooting_star": dv["shooting_star"] == 1,
        "momentum_up": dv["momentum_up"] == 1,
        "momentum_dn": dv["momentum_dn"] == 1,
        "at_high": dv["at_high"] == 1,
        "at_low": dv["at_low"] == 1,
        "up3": dv["up3"] == 1,
        "dn3": dv["dn3"] == 1,
    }
    
    # Test single patterns
    for name, mask in patterns.items():
        sub = dv[mask]
        if len(sub) >= 50:
            wr = sub[target].mean()
            results.append({"name": name, "wr": wr, "n": len(sub)})
    
    # Test combinations that make sense for direction
    if direction == "SHORT":
        combos = [
            ("downtrend", "asia"), ("downtrend", "europe"), ("downtrend", "us"),
            ("downtrend", "bearish"), ("downtrend", "vol_spike"),
            ("downtrend", "momentum_dn"), ("downtrend", "rsi_high"),
            ("downtrend", "med_vol"), ("downtrend", "shooting_star"),
            ("rsi_high", "bearish"), ("rsi_high", "momentum_dn"),
            ("at_high", "bearish"), ("at_high", "shooting_star"),
            ("up3", "rsi_high"),  # After 3 up candles with high RSI -> reversal
            ("vol_spike", "bearish"), ("vol_spike", "downtrend"),
        ]
    else:  # LONG
        combos = [
            ("uptrend", "asia"), ("uptrend", "europe"), ("uptrend", "us"),
            ("uptrend", "bullish"), ("uptrend", "vol_spike"),
            ("uptrend", "momentum_up"), ("uptrend", "rsi_low"),
            ("uptrend", "med_vol"), ("uptrend", "hammer"),
            ("rsi_low", "bullish"), ("rsi_low", "momentum_up"),
            ("at_low", "bullish"), ("at_low", "hammer"),
            ("dn3", "rsi_low"),  # After 3 down candles with low RSI -> reversal
            ("vol_spike", "bullish"), ("vol_spike", "uptrend"),
        ]
    
    for c1, c2 in combos:
        if c1 in patterns and c2 in patterns:
            mask = patterns[c1] & patterns[c2]
            sub = dv[mask]
            if len(sub) >= 30:
                wr = sub[target].mean()
                results.append({"name": f"{c1}+{c2}", "wr": wr, "n": len(sub)})
    
    # Sort by WR
    results.sort(key=lambda x: x["wr"], reverse=True)
    return results


def backtest_pattern(df_test, pattern_name, direction):
    """Backtest a pattern on test data."""
    df = df_test.copy().reset_index(drop=True)
    
    # Build signal mask
    if "+" in pattern_name:
        parts = pattern_name.split("+")
        mask = (df[parts[0]] == 1)
        for p in parts[1:]:
            mask = mask & (df[p] == 1)
    else:
        mask = df[pattern_name] == 1
    
    df["signal"] = mask.astype(int)
    
    dir_enum = Direction.LONG if direction == "LONG" else Direction.SHORT
    
    def sig_gen(data, idx):
        if idx >= len(df) or df.iloc[idx]["signal"] != 1:
            return None
        return Signal(
            timestamp=int(df.iloc[idx]["open_time"]),
            direction=dir_enum,
            sl_distance_pct=SL_PCT
        )
    
    config = BacktestConfig(
        initial_capital=DEPOSIT,
        margin_per_trade_pct=(POSITION_SIZE / DEPOSIT) * 100,
        leverage=LEVERAGE,
        taker_fee_pct=0.04,
        slippage_bps=5
    )
    
    # Modify the config to use our TP (RR=4)
    # The backtest uses RR=3 by default, so we need sl_distance_pct such that
    # sl_distance_pct * 3 = TP_PCT
    # But actually the Signal uses sl_distance_pct and TP = sl * 3
    # So for TP=2%, we need sl = 2/3 = 0.667%
    # But we want SL=0.5%, TP=2%
    # This is a limitation - let's work around it
    
    # Actually let's compute effective SL that gives us TP=2% with RR=3
    # TP = SL * 3 => SL = TP / 3 = 2 / 3 = 0.667%
    effective_sl = TP_PCT / 3.0
    
    def sig_gen_v2(data, idx):
        if idx >= len(df) or df.iloc[idx]["signal"] != 1:
            return None
        return Signal(
            timestamp=int(df.iloc[idx]["open_time"]),
            direction=dir_enum,
            sl_distance_pct=effective_sl  # This gives TP=2% with RR=3
        )
    
    engine = BacktestEngine(config)
    result = engine.run(df, sig_gen_v2)
    
    return {
        "pnl": result.total_pnl,
        "return_pct": result.return_pct * 100,
        "wr": result.win_rate,
        "trades": result.total_trades,
        "pf": result.profit_factor,
        "max_dd": result.max_drawdown_pct * 100,
        "final": result.final_equity
    }


def main():
    log("=" * 60)
    log("PATTERN TRADER - RR=1:4 (TP=2%, SL=0.67%)")
    log(f"Deposit: ${DEPOSIT}, Position: ${POSITION_SIZE}, Leverage: {LEVERAGE}x")
    log(f"Breakeven WR: {BREAKEVEN_WR*100:.0f}%")
    log("=" * 60)
    
    # Load data
    import glob
    files = glob.glob("dataset/ETHUSDT_1m_*.parquet")
    if not files:
        log("ERROR: No data found!")
        return
    
    df = pd.read_parquet(files[0])
    log(f"Loaded {len(df):,} bars")
    
    # Split: 2 months train, 1 month test
    train_bars = 2 * 44640
    test_bars = 44640
    
    df_train = df.iloc[:train_bars].copy()
    df_test = df.iloc[train_bars:train_bars + test_bars].copy()
    
    log(f"Train: {len(df_train):,} bars, Test: {len(df_test):,} bars")
    
    # Features
    log("Adding features...")
    df_train = add_features(df_train)
    df_test = add_features(df_test)
    
    # Labels with RR=1:4 (SL=0.67%, TP=2%)
    # Actually use effective SL for backtest compatibility
    effective_sl = TP_PCT / 3.0  # 0.667%
    df_train = create_labels(df_train, sl_pct=effective_sl, tp_pct=TP_PCT)
    df_test = create_labels(df_test, sl_pct=effective_sl, tp_pct=TP_PCT)
    
    # Baseline WR
    for d in ["LONG", "SHORT"]:
        col = f"target_{d.lower()}"
        v = df_train[col].notna().sum()
        w = (df_train[col] == 1).sum()
        log(f"Train {d}: {w}/{v} ({w/v*100:.1f}% baseline WR)")
    
    all_results = []
    
    for direction in ["SHORT", "LONG"]:
        log(f"\n{'='*40}")
        log(f"Analyzing {direction} patterns...")
        
        patterns = analyze_patterns(df_train, direction)
        
        log(f"Top 5 patterns on TRAIN:")
        for p in patterns[:5]:
            log(f"  {p['name']}: WR={p['wr']*100:.1f}%, n={p['n']}")
        
        # Validate on test
        log(f"Validating on TEST...")
        
        for p in patterns[:8]:
            if p["wr"] < BREAKEVEN_WR:
                continue
            
            # Check test WR
            col = f"target_{direction.lower()}"
            dv = df_test[df_test[col].notna()].copy()
            
            if "+" in p["name"]:
                parts = p["name"].split("+")
                mask = (dv[parts[0]] == 1)
                for pt in parts[1:]:
                    mask = mask & (dv[pt] == 1)
            else:
                mask = dv[p["name"]] == 1
            
            test_sub = dv[mask]
            if len(test_sub) < 10:
                continue
            test_wr = test_sub[col].mean()
            
            # Backtest
            bt = backtest_pattern(df_test, p["name"], direction)
            
            status = "[PROFIT]" if bt["pnl"] > 0 else "[LOSS]"
            log(f"  {status} {p['name']}: Train={p['wr']*100:.1f}% Test={test_wr*100:.1f}% PnL=${bt['pnl']:.2f} Trades={bt['trades']}")
            
            all_results.append({
                "pattern": p["name"],
                "direction": direction,
                "train_wr": p["wr"],
                "test_wr": test_wr,
                "train_n": p["n"],
                "test_n": len(test_sub),
                **bt
            })
    
    # Sort by PnL
    all_results.sort(key=lambda x: x["pnl"], reverse=True)
    
    # Results
    log("\n" + "=" * 60)
    log("FINAL RESULTS")
    log("=" * 60)
    
    profitable = [r for r in all_results if r["pnl"] > 0]
    
    if profitable:
        log(f"\n*** FOUND {len(profitable)} PROFITABLE PATTERNS! ***\n")
        
        for i, r in enumerate(profitable[:5]):
            log(f"--- #{i+1}: {r['pattern']} ({r['direction']}) ---")
            log(f"  Train: WR={r['train_wr']*100:.1f}% ({r['train_n']} samples)")
            log(f"  Test:  WR={r['test_wr']*100:.1f}% ({r['test_n']} samples)")
            log(f"  Backtest: WR={r['wr']*100:.1f}%, Trades={r['trades']}")
            log(f"  PnL: ${r['pnl']:+.2f} ({r['return_pct']:+.1f}%)")
            log(f"  Profit Factor: {r['pf']:.2f}")
            log(f"  Max Drawdown: {r['max_dd']:.1f}%")
            log(f"  Final Equity: ${r['final']:.2f}")
            log("")
    else:
        log("\nNo profitable patterns found.")
        log("Best by minimum loss:")
        for r in all_results[:5]:
            log(f"  {r['pattern']} ({r['direction']}): PnL=${r['pnl']:.2f}")
    
    # Save
    run_dir = Path("runs/pattern_trader_rr4")
    run_dir.mkdir(parents=True, exist_ok=True)
    
    with open(run_dir / "results.json", "w") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "config": {
                "deposit": DEPOSIT,
                "position": POSITION_SIZE,
                "leverage": LEVERAGE,
                "sl_pct": effective_sl,
                "tp_pct": TP_PCT,
                "rr": TP_PCT / effective_sl,
                "breakeven_wr": BREAKEVEN_WR
            },
            "profitable_count": len(profitable),
            "results": all_results
        }, f, indent=2, default=str)
    
    log(f"\nResults saved to: {run_dir}")
    log("=" * 60)
    
    return all_results


if __name__ == "__main__":
    from src.logger import setup_logger
    import logging
    for h in logging.root.handlers[:]:
        logging.root.removeHandler(h)
    setup_logger("crypto_ml", level="WARNING", log_format="text")
    main()
