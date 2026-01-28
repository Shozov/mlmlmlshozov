"""
March 2025 Strategy Optimizer — Mini-Orchestrator
=================================================
Перебирает комбинации: плечо, TP/SL, параметры стратегий.
Цели: больше сделок, общая прибыль по каждой стратегии, минимум ликвидаций.

Условия:
- Маржа: $10
- Комиссия: taker 0.05% (BingX), slippage 5 bps
- Плечо: перебирается (10–30x для снижения ликвидаций)
- TP/SL и пороги стратегий: по сетке

Использование:
  python -m src.march_2025_optimizer              # полная сетка (~5000 комбинаций)
  python -m src.march_2025_optimizer --quick      # уменьшенная сетка
  python -m src.march_2025_optimizer --mini       # мини: 4 overrides x 2 lev x 2 tp/sl = 16

Продолжение после прерывания:
  python -m src.march_2025_optimizer --resume runs/optimizer_YYYYMMDD_HHMMSS/checkpoint.json

Опции:
  --quick              Уменьшенная сетка параметров
  --mini               Минимальная сетка для теста (16 комбинаций)
  --margin N           Маржа в $ (default: 10)
  --taker-fee N        Taker fee (default: 0.0005 = 0.05%)
  --resume PATH        Продолжить с checkpoint.json
  --checkpoint-every N Сохранять checkpoint каждые N комбинаций (default: 20)

Ctrl+C для прерывания — состояние сохранится автоматически.
"""

import sys
import argparse
import json
import signal
import pandas as pd
from datetime import datetime
from pathlib import Path
from itertools import product
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, asdict
import warnings
warnings.filterwarnings('ignore')

# Прогресс-бар (tqdm или fallback)
try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    
    class tqdm:
        """Fallback прогресс-бар если tqdm не установлен"""
        def __init__(self, iterable=None, total=None, desc="", **kwargs):
            self.iterable = iterable
            self.total = total or (len(iterable) if iterable else 0)
            self.desc = desc
            self.n = 0
            
        def __iter__(self):
            for item in self.iterable:
                yield item
                self.n += 1
                self._print()
            print()
                
        def _print(self):
            pct = int(self.n / self.total * 100) if self.total else 0
            bar = "=" * (pct // 5) + ">" + " " * (20 - pct // 5)
            print(f"\r{self.desc}: [{bar}] {self.n}/{self.total} ({pct}%)", end="", flush=True)
            
        def update(self, n=1):
            self.n += n
            self._print()
            
        def close(self):
            print()


# Глобальный флаг для graceful shutdown
INTERRUPTED = False

def signal_handler(signum, frame):
    global INTERRUPTED
    INTERRUPTED = True
    print("\n\n[!] Получен сигнал прерывания. Сохраняю checkpoint и завершаюсь...")
    
signal.signal(signal.SIGINT, signal_handler)
if hasattr(signal, 'SIGTERM'):
    signal.signal(signal.SIGTERM, signal_handler)

# Импорт из основного бэктеста (поддержка: python -m src.march_2025_optimizer и python march_2025_optimizer из src)
try:
    from march_2025_backtest import (
        BacktestConfig,
        StrategyOverrides,
        DataLoader,
        FeatureGenerator,
        Backtester,
        StrategyResult,
        ShortEthOverboughtV1,
        ExhaustionPattern,
        DivergencePattern,
        OBRangePattern,
        MultiAssetETH,
        MultiAssetBTC,
    )
except ImportError:
    from src.march_2025_backtest import (
        BacktestConfig,
        StrategyOverrides,
        DataLoader,
        FeatureGenerator,
        Backtester,
        StrategyResult,
        ShortEthOverboughtV1,
        ExhaustionPattern,
        DivergencePattern,
        OBRangePattern,
        MultiAssetETH,
        MultiAssetBTC,
    )


# =============================================================================
# СЕТКИ ПАРАМЕТРОВ
# =============================================================================

def build_overrides_grid(quick: bool, mini: bool = False) -> List[StrategyOverrides]:
    """Сетка StrategyOverrides. quick/mini — меньше точек."""
    if mini:
        return [
            StrategyOverrides(overbought_rsi=72, overbought_momentum=0.5, overbought_session="all",
                exhaustion_rsi=75, exhaustion_momentum=0.5, exhaustion_session="all",
                divergence_rsi_min=63, divergence_strength_min=5, divergence_session="all",
                ob_range_rsi=68, ob_range_atr_max=0.85, ob_range_adx_max=25.0, ob_range_bb_std=1.5, ob_range_session="all"),
            StrategyOverrides(overbought_rsi=78, overbought_momentum=0.5, overbought_session="asia_europe",
                exhaustion_rsi=78, exhaustion_momentum=0.5, exhaustion_session="asia_europe",
                divergence_rsi_min=65, divergence_strength_min=8, divergence_session="asia_europe",
                ob_range_rsi=70, ob_range_atr_max=0.85, ob_range_adx_max=25.0, ob_range_bb_std=1.5, ob_range_session="asia_europe"),
            StrategyOverrides(overbought_rsi=75, overbought_momentum=0.4, overbought_session="all",
                exhaustion_rsi=75, exhaustion_momentum=0.4, exhaustion_session="all",
                divergence_rsi_min=65, divergence_strength_min=5, divergence_session="all",
                ob_range_rsi=68, ob_range_atr_max=0.85, ob_range_adx_max=25.0, ob_range_bb_std=1.5, ob_range_session="all"),
            StrategyOverrides(overbought_rsi=75, overbought_momentum=0.6, overbought_session="asia_europe",
                exhaustion_rsi=78, exhaustion_momentum=0.6, exhaustion_session="asia_europe",
                divergence_rsi_min=63, divergence_strength_min=8, divergence_session="asia_europe",
                ob_range_rsi=70, ob_range_atr_max=0.85, ob_range_adx_max=25.0, ob_range_bb_std=1.5, ob_range_session="asia_europe"),
        ]
    if quick:
        overbought_rsi = [72, 78]
        overbought_momentum = [0.4, 0.6]
        overbought_session = ["asia_europe", "all"]
        exhaustion_rsi = [75, 78]
        exhaustion_momentum = [0.4, 0.6]
        exhaustion_session = ["asia_europe", "all"]
        divergence_rsi_min = [63, 65]
        divergence_strength_min = [5, 8]
        divergence_session = ["asia_europe", "all"]
        ob_range_rsi = [68, 70]
        ob_range_atr_max = [0.85]
        ob_range_adx_max = [25.0]
        ob_range_session = ["asia_europe", "all"]
        max_overrides = 16
    else:
        overbought_rsi = [70, 75, 78]
        overbought_momentum = [0.4, 0.55]
        overbought_session = ["asia_europe", "all"]
        exhaustion_rsi = [72, 75, 78]
        exhaustion_momentum = [0.4, 0.55]
        exhaustion_session = ["asia_europe", "all"]
        divergence_rsi_min = [62, 65, 68]
        divergence_strength_min = [5, 8]
        divergence_session = ["asia_europe", "all"]
        ob_range_rsi = [68, 70, 72]
        ob_range_atr_max = [0.8, 0.85]
        ob_range_adx_max = [22.0, 25.0]
        ob_range_session = ["asia_europe", "all"]
        max_overrides = 64

    out: List[StrategyOverrides] = []
    seen = set()
    for ob_r, ob_m, ob_s in product(overbought_rsi, overbought_momentum, overbought_session):
        for ex_r, ex_m, ex_s in product(exhaustion_rsi, exhaustion_momentum, exhaustion_session):
            for dv_r, dv_st, dv_s in product(divergence_rsi_min, divergence_strength_min, divergence_session):
                for obr_r, obr_atr, obr_adx, obr_s in product(
                    ob_range_rsi, ob_range_atr_max, ob_range_adx_max, ob_range_session
                ):
                    key = (ob_r, ob_m, ob_s, ex_r, ex_m, ex_s, dv_r, dv_st, dv_s, obr_r, obr_atr, obr_adx, obr_s)
                    if key in seen:
                        continue
                    seen.add(key)
                    out.append(StrategyOverrides(
                        overbought_rsi=ob_r,
                        overbought_momentum=ob_m,
                        overbought_session=ob_s,
                        exhaustion_rsi=ex_r,
                        exhaustion_momentum=ex_m,
                        exhaustion_session=ex_s,
                        divergence_rsi_min=dv_r,
                        divergence_strength_min=dv_st,
                        divergence_session=dv_s,
                        ob_range_rsi=obr_r,
                        ob_range_atr_max=obr_atr,
                        ob_range_adx_max=obr_adx,
                        ob_range_bb_std=1.5,
                        ob_range_session=obr_s,
                    ))
                    if len(out) >= max_overrides:
                        return out
    return out


def get_leverage_grid(quick: bool, mini: bool = False) -> List[int]:
    """Плечо: ниже = меньше ликвидаций, но меньше PnL на сделку."""
    if mini:
        return [10, 20]
    return [10, 20, 30] if quick else [8, 10, 12, 15, 20, 25, 30]


def get_tp_sl_grid(quick: bool, mini: bool = False) -> List[Tuple[float, float]]:
    """(tp_pct, sl_pct). Больше TP при том же SL — выше риск; уже SL — чаще выход по SL."""
    if mini:
        return [(2.5, 1.0), (3.0, 1.0)]
    if quick:
        return [(2.0, 1.0), (2.5, 1.0), (3.0, 1.0)]
    return [
        (2.0, 0.8), (2.0, 1.0), (2.0, 1.2),
        (2.5, 0.8), (2.5, 1.0), (2.5, 1.2),
        (3.0, 0.8), (3.0, 1.0), (3.0, 1.2),
        (3.5, 1.0), (3.5, 1.2),
    ]


# =============================================================================
# ОРКЕСТРАТОР
# =============================================================================

def run_single(
    config: BacktestConfig,
    overrides: StrategyOverrides,
    tp_pct: float,
    sl_pct: float,
    df_eth: pd.DataFrame,
    df_btc: pd.DataFrame,
    backtester: Backtester,
) -> Dict[str, StrategyResult]:
    """Один прогон: все 6 стратегий (Multi = ETH + BTC)."""
    strategies = [
        (ShortEthOverboughtV1(overrides), df_eth, "ETHUSDT"),
        (ExhaustionPattern(overrides), df_eth, "ETHUSDT"),
        (DivergencePattern(overrides), df_eth, "ETHUSDT"),
        (OBRangePattern(overrides), df_eth, "ETHUSDT"),
        (MultiAssetETH(overrides), df_eth, "ETHUSDT"),
        (MultiAssetBTC(overrides), df_btc, "BTCUSDT"),
    ]
    by_name: Dict[str, StrategyResult] = {}
    for st, df, sym in strategies:
        st.tp_pct = tp_pct
        st.sl_pct = sl_pct
        res = backtester.run_strategy(df, st, sym)
        by_name[res.name] = res

    multi = StrategyResult(name="Multi_Asset_COMBINED")
    multi.trades = by_name["Multi_Asset_ETH"].trades + by_name["Multi_Asset_BTC"].trades
    by_name["Multi_Asset_COMBINED"] = multi
    return by_name


def overrides_to_key(o: StrategyOverrides) -> str:
    return (
        f"ob{o.overbought_rsi}_{o.overbought_momentum}_{o.overbought_session}_"
        f"ex{o.exhaustion_rsi}_{o.exhaustion_momentum}_{o.exhaustion_session}_"
        f"dv{o.divergence_rsi_min}_{o.divergence_strength_min}_{o.divergence_session}_"
        f"obr{o.ob_range_rsi}_{o.ob_range_atr_max}_{o.ob_range_adx_max}_{o.ob_range_session}"
    )


def score_result(r: StrategyResult, want_more_trades: bool = True) -> float:
    """Чем выше — тем лучше. Приоритет: нет ликвидаций, прибыль, больше сделок."""
    if r.liquidations > 0:
        return -1000.0 - r.total_pnl
    if r.total_trades == 0:
        return -500.0
    # Бонус за количество сделок (небольшой), основной вес — PnL
    trade_bonus = 0.4 * r.total_trades if want_more_trades else 0.0
    return r.total_pnl + trade_bonus


# =============================================================================
# CHECKPOINT / RESUME
# =============================================================================

@dataclass
class CheckpointState:
    """Состояние для checkpoint/resume"""
    completed_indices: List[int]  # Индексы завершённых комбинаций
    rows: List[Dict[str, Any]]    # Накопленные результаты
    total: int                     # Общее число комбинаций
    out_dir: str                   # Папка выходных файлов
    
    
def save_checkpoint(state: CheckpointState, checkpoint_path: Path):
    """Сохранить checkpoint"""
    data = {
        "completed_indices": state.completed_indices,
        "rows": state.rows,
        "total": state.total,
        "out_dir": state.out_dir,
        "saved_at": datetime.now().isoformat(),
    }
    with open(checkpoint_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"[checkpoint] Сохранено: {len(state.completed_indices)}/{state.total} комбинаций")


def load_checkpoint(checkpoint_path: Path) -> Optional[CheckpointState]:
    """Загрузить checkpoint если есть"""
    if not checkpoint_path.exists():
        return None
    try:
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        state = CheckpointState(
            completed_indices=data["completed_indices"],
            rows=data["rows"],
            total=data["total"],
            out_dir=data["out_dir"],
        )
        print(f"[checkpoint] Загружено: {len(state.completed_indices)}/{state.total} комбинаций")
        print(f"             Сохранено: {data.get('saved_at', 'unknown')}")
        return state
    except Exception as e:
        print(f"[checkpoint] Ошибка загрузки: {e}")
        return None


def generate_results(df_all: pd.DataFrame, out_dir: Path):
    """Генерация итоговых отчётов"""
    # Лучшие по стратегии: без ликвидаций, PnL > 0, max score
    best_rows: List[Dict[str, Any]] = []
    for strat in df_all["strategy"].unique():
        sub = df_all[(df_all["strategy"] == strat) & (df_all["liquidations"] == 0) & (df_all["total_pnl"] > 0)]
        if sub.empty:
            sub = df_all[df_all["strategy"] == strat].nlargest(1, "score")
        else:
            sub = sub.nlargest(5, "score")
        for _, r in sub.iterrows():
            best_rows.append(r.to_dict())

    df_best = pd.DataFrame(best_rows)
    df_best.to_csv(out_dir / "best_configs.csv", index=False)
    print(f"[*] best_configs.csv: {len(df_best)} строк")

    # Сводка
    print("\n" + "=" * 80)
    print("ТОП КОНФИГУРАЦИИ ПО СТРАТЕГИЯМ (прибыльные, без ликвидаций)")
    print("=" * 80)
    for strat in df_all["strategy"].unique():
        sub = df_all[(df_all["strategy"] == strat) & (df_all["liquidations"] == 0) & (df_all["total_pnl"] > 0)]
        if sub.empty:
            print(f"\n  {strat}: прибыльных конфигов не найдено")
            continue
        top = sub.nlargest(1, "score").iloc[0]
        print(f"\n  {strat}:")
        print(f"    leverage={int(top['leverage'])}, tp={top['tp_pct']}, sl={top['sl_pct']}")
        print(f"    сделок={int(top['trades'])}, win_rate={top['win_rate']}%, PnL=${top['total_pnl']:+.2f}, PF={top['profit_factor']}")

    # Виртуальная прибыль
    virtual_total = 0.0
    print("\n" + "=" * 80)
    print("ВИРТУАЛЬНАЯ ПРИБЫЛЬ (лучший конфиг на стратегию)")
    print("=" * 80)
    for strat in df_all["strategy"].unique():
        sub = df_all[(df_all["strategy"] == strat) & (df_all["liquidations"] == 0) & (df_all["total_pnl"] > 0)]
        if sub.empty:
            continue
        top = sub.nlargest(1, "score").iloc[0]
        virtual_total += top["total_pnl"]
        print(f"  {strat}: ${top['total_pnl']:+.2f} ({int(top['trades'])} сделок)")
    print(f"\n  ИТОГО виртуальная прибыль: ${virtual_total:+.2f}")


def main():
    global INTERRUPTED
    
    ap = argparse.ArgumentParser(description="March 2025 Strategy Optimizer")
    ap.add_argument("--quick", action="store_true", help="Меньшая сетка для быстрого прогона")
    ap.add_argument("--mini", action="store_true", help="Минимальная сетка: 4 overrides x 2 lev x 2 tp/sl")
    ap.add_argument("--margin", type=float, default=10.0, help="Маржа в $ (default: 10)")
    ap.add_argument("--taker-fee", type=float, default=0.0005, help="Taker fee (default: 0.05%%)")
    ap.add_argument("--resume", type=str, default=None, help="Путь к checkpoint.json для продолжения")
    ap.add_argument("--checkpoint-every", type=int, default=20, help="Сохранять checkpoint каждые N комбинаций")
    args = ap.parse_args()

    project_dir = Path(__file__).parent.parent
    data_dir = project_dir / "dataset"
    
    # Проверка resume
    checkpoint_state: Optional[CheckpointState] = None
    if args.resume:
        checkpoint_path = Path(args.resume)
        checkpoint_state = load_checkpoint(checkpoint_path)
        if checkpoint_state:
            out_dir = Path(checkpoint_state.out_dir)
            print(f"[>] Продолжаем в: {out_dir}")
        else:
            print("[x] Не удалось загрузить checkpoint")
            return
    else:
        out_dir = project_dir / "runs" / f"optimizer_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        out_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint_path = out_dir / "checkpoint.json"

    # Загрузка данных
    print("[>] Загрузка данных...")
    loader = DataLoader(data_dir)
    feat = FeatureGenerator()
    df_eth = loader.load("ETHUSDT", "2025-03-01", "2025-03-31")
    df_btc = loader.load("BTCUSDT", "2025-03-01", "2025-03-31")
    if df_eth.empty or df_btc.empty:
        print("[x] Нет данных ETH/BTC")
        return
    df_eth = feat.generate(df_eth).drop_duplicates(subset=["timestamp"], keep="first")
    df_btc = feat.generate(df_btc).drop_duplicates(subset=["timestamp"], keep="first")
    print(f"    ETH: {len(df_eth)} баров, BTC: {len(df_btc)} баров")

    # Сетка параметров
    overrides_list = build_overrides_grid(args.quick, args.mini)
    lev_list = get_leverage_grid(args.quick, args.mini)
    tp_sl_list = get_tp_sl_grid(args.quick, args.mini)
    
    # Генерируем все комбинации с индексами
    all_combinations = []
    for ov_idx, overrides in enumerate(overrides_list):
        for lev in lev_list:
            for tp_pct, sl_pct in tp_sl_list:
                all_combinations.append((ov_idx, overrides, lev, tp_pct, sl_pct))
    
    total = len(all_combinations)
    print(f"[>] Сетка: {len(overrides_list)} overrides x {len(lev_list)} leverage x {len(tp_sl_list)} TP/SL = {total} комбинаций")

    # Восстановление из checkpoint или начало с нуля
    if checkpoint_state:
        completed_indices = set(checkpoint_state.completed_indices)
        rows = checkpoint_state.rows
        print(f"[>] Пропускаем {len(completed_indices)} уже выполненных комбинаций")
    else:
        completed_indices = set()
        rows: List[Dict[str, Any]] = []

    taker = args.taker_fee
    
    # Прогресс-бар
    remaining = [(i, c) for i, c in enumerate(all_combinations) if i not in completed_indices]
    print(f"[>] Осталось: {len(remaining)} комбинаций")
    print(f"[>] Checkpoint: {checkpoint_path}")
    print(f"[>] Для прерывания нажмите Ctrl+C (состояние сохранится)")
    print()
    
    pbar = tqdm(remaining, desc="Оптимизация", unit="combo", 
                initial=len(completed_indices), total=total)
    
    try:
        for combo_idx, (ov_idx, overrides, lev, tp_pct, sl_pct) in pbar:
            if INTERRUPTED:
                break
                
            ov_key = overrides_to_key(overrides)
            cfg = BacktestConfig(
                margin=args.margin,
                leverage=lev,
                taker_fee=taker,
                maker_fee=0.0002,
                slippage_bps=5.0,
            )
            bt = Backtester(cfg)
            
            res_map = run_single(cfg, overrides, tp_pct, sl_pct, df_eth, df_btc, bt)
            
            for name, r in res_map.items():
                if name == "Multi_Asset_ETH" or name == "Multi_Asset_BTC":
                    continue
                rows.append({
                    "strategy": name,
                    "leverage": lev,
                    "tp_pct": tp_pct,
                    "sl_pct": sl_pct,
                    "overrides_key": ov_key[:80],
                    "trades": r.total_trades,
                    "wins": r.wins,
                    "losses": r.losses,
                    "liquidations": r.liquidations,
                    "win_rate": round(r.win_rate, 1),
                    "total_pnl": round(r.total_pnl, 2),
                    "profit_factor": round(r.profit_factor, 2),
                    "max_drawdown": round(r.max_drawdown, 2),
                    "score": round(score_result(r), 2),
                })
            
            completed_indices.add(combo_idx)
            
            # Периодический checkpoint
            if len(completed_indices) % args.checkpoint_every == 0:
                state = CheckpointState(
                    completed_indices=list(completed_indices),
                    rows=rows,
                    total=total,
                    out_dir=str(out_dir),
                )
                save_checkpoint(state, checkpoint_path)
                
    except KeyboardInterrupt:
        INTERRUPTED = True
        print("\n[!] Прервано пользователем")
    
    finally:
        pbar.close()
        
        # Финальное сохранение
        state = CheckpointState(
            completed_indices=list(completed_indices),
            rows=rows,
            total=total,
            out_dir=str(out_dir),
        )
        save_checkpoint(state, checkpoint_path)
        
        # Сохраняем CSV
        df_all = pd.DataFrame(rows)
        df_all.to_csv(out_dir / "all_runs.csv", index=False)
        print(f"[*] all_runs.csv: {len(df_all)} строк")
        
        if INTERRUPTED:
            print(f"\n[!] Оптимизация прервана на {len(completed_indices)}/{total}")
            print(f"[!] Для продолжения запустите:")
            print(f"    python -m src.march_2025_optimizer --resume \"{checkpoint_path}\"")
        else:
            # Удаляем checkpoint при успешном завершении
            if checkpoint_path.exists():
                checkpoint_path.unlink()
            print(f"\n[*] Оптимизация завершена: {len(completed_indices)}/{total}")
        
        # Генерируем отчёты если есть данные
        if len(df_all) > 0:
            generate_results(df_all, out_dir)
            print(f"\n[*] Результаты в: {out_dir}")


if __name__ == "__main__":
    main()
