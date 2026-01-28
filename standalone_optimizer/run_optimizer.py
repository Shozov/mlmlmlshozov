#!/usr/bin/env python3
"""
March 2025 Strategy Optimizer — Multiprocessing Edition
=======================================================
Многопоточный оптимизатор для запуска на Linux-сервере (32 vCPU).

Использование:
  python run_optimizer.py --mini --workers 2       # тест
  python run_optimizer.py --quick --workers 8      # быстрый прогон
  python run_optimizer.py --workers 32             # полная сетка на сервере

Продолжение после прерывания:
  python run_optimizer.py --resume runs/optimizer_XXXXXX/checkpoint.json --workers 32

Ctrl+C для прерывания — состояние сохранится автоматически.
"""

import sys
import argparse
import json
import signal
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import pandas as pd
from datetime import datetime
from pathlib import Path
from itertools import product
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

from tqdm import tqdm

from backtest_core import (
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
# GLOBAL STATE
# =============================================================================

INTERRUPTED = False

def signal_handler(signum, frame):
    global INTERRUPTED
    INTERRUPTED = True
    print("\n\n[!] Получен сигнал прерывания. Завершаю текущие задачи...")

signal.signal(signal.SIGINT, signal_handler)
if hasattr(signal, 'SIGTERM'):
    signal.signal(signal.SIGTERM, signal_handler)


# =============================================================================
# PARAMETER GRIDS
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
    """(tp_pct, sl_pct)."""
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
# UTILITIES
# =============================================================================

def overrides_to_dict(o: StrategyOverrides) -> Dict[str, Any]:
    """Конвертация StrategyOverrides в dict для передачи воркеру."""
    return {
        'overbought_rsi': o.overbought_rsi,
        'overbought_momentum': o.overbought_momentum,
        'overbought_session': o.overbought_session,
        'exhaustion_rsi': o.exhaustion_rsi,
        'exhaustion_momentum': o.exhaustion_momentum,
        'exhaustion_session': o.exhaustion_session,
        'divergence_rsi_min': o.divergence_rsi_min,
        'divergence_strength_min': o.divergence_strength_min,
        'divergence_session': o.divergence_session,
        'ob_range_rsi': o.ob_range_rsi,
        'ob_range_atr_max': o.ob_range_atr_max,
        'ob_range_adx_max': o.ob_range_adx_max,
        'ob_range_bb_std': o.ob_range_bb_std,
        'ob_range_session': o.ob_range_session,
    }


def overrides_to_key(o: StrategyOverrides) -> str:
    """Ключ для идентификации overrides."""
    return (
        f"ob{o.overbought_rsi}_{o.overbought_momentum}_{o.overbought_session}_"
        f"ex{o.exhaustion_rsi}_{o.exhaustion_momentum}_{o.exhaustion_session}_"
        f"dv{o.divergence_rsi_min}_{o.divergence_strength_min}_{o.divergence_session}_"
        f"obr{o.ob_range_rsi}_{o.ob_range_atr_max}_{o.ob_range_adx_max}_{o.ob_range_session}"
    )


def score_result(total_trades: int, wins: int, losses: int, liquidations: int, 
                 total_pnl: float, want_more_trades: bool = True) -> float:
    """Чем выше — тем лучше. Приоритет: нет ликвидаций, прибыль, больше сделок."""
    if liquidations > 0:
        return -1000.0 - total_pnl
    if total_trades == 0:
        return -500.0
    trade_bonus = 0.4 * total_trades if want_more_trades else 0.0
    return total_pnl + trade_bonus


# =============================================================================
# WORKER FUNCTION
# =============================================================================

# Глобальный кэш данных в воркере (загружается один раз на процесс)
_worker_cache: Dict[str, pd.DataFrame] = {}


def _load_worker_data(eth_path: str, btc_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Загрузить данные в воркере (с кэшированием)."""
    global _worker_cache
    
    if 'df_eth' not in _worker_cache:
        _worker_cache['df_eth'] = pd.read_parquet(eth_path)
    if 'df_btc' not in _worker_cache:
        _worker_cache['df_btc'] = pd.read_parquet(btc_path)
    
    return _worker_cache['df_eth'], _worker_cache['df_btc']


def process_combination(args: Tuple) -> Tuple[int, List[Dict[str, Any]]]:
    """
    Обработка одной комбинации параметров (вызывается в отдельном процессе).
    
    Returns:
        (combo_idx, list_of_result_dicts)
    """
    (combo_idx, overrides_dict, lev, tp_pct, sl_pct, 
     eth_path, btc_path, margin, taker_fee) = args
    
    # Загрузка данных (кэшируется в процессе)
    df_eth, df_btc = _load_worker_data(eth_path, btc_path)
    
    # Восстанавливаем StrategyOverrides из dict
    overrides = StrategyOverrides(**overrides_dict)
    ov_key = overrides_to_key(overrides)[:80]
    
    # Конфиг бэктеста
    cfg = BacktestConfig(
        margin=margin,
        leverage=lev,
        taker_fee=taker_fee,
        maker_fee=0.0002,
        slippage_bps=5.0,
    )
    bt = Backtester(cfg)
    
    # Запуск всех стратегий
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
        res = bt.run_strategy(df, st, sym)
        by_name[res.name] = res
    
    # Объединяем Multi-Asset
    multi = StrategyResult(name="Multi_Asset_COMBINED")
    multi.trades = by_name["Multi_Asset_ETH"].trades + by_name["Multi_Asset_BTC"].trades
    by_name["Multi_Asset_COMBINED"] = multi
    
    # Формируем результаты
    results = []
    for name, r in by_name.items():
        if name in ("Multi_Asset_ETH", "Multi_Asset_BTC"):
            continue
        results.append({
            "strategy": name,
            "leverage": lev,
            "tp_pct": tp_pct,
            "sl_pct": sl_pct,
            "overrides_key": ov_key,
            "trades": r.total_trades,
            "wins": r.wins,
            "losses": r.losses,
            "liquidations": r.liquidations,
            "win_rate": round(r.win_rate, 1),
            "total_pnl": round(r.total_pnl, 2),
            "profit_factor": round(r.profit_factor, 2),
            "max_drawdown": round(r.max_drawdown, 2),
            "score": round(score_result(r.total_trades, r.wins, r.losses, 
                                        r.liquidations, r.total_pnl), 2),
        })
    
    return combo_idx, results


# =============================================================================
# CHECKPOINT
# =============================================================================

@dataclass
class CheckpointState:
    """Состояние для checkpoint/resume"""
    completed_indices: List[int]
    rows: List[Dict[str, Any]]
    total: int
    out_dir: str


def save_checkpoint(state: CheckpointState, checkpoint_path: Path):
    """Сохранить checkpoint"""
    data = {
        "completed_indices": state.completed_indices,
        "rows": state.rows,
        "total": state.total,
        "out_dir": state.out_dir,
        "saved_at": datetime.now().isoformat(),
    }
    # Атомарная запись через временный файл
    tmp_path = checkpoint_path.with_suffix('.tmp')
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    tmp_path.replace(checkpoint_path)
    print(f"\r[checkpoint] Сохранено: {len(state.completed_indices)}/{state.total} комбинаций", end="", flush=True)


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


# =============================================================================
# REPORTS
# =============================================================================

def generate_results(df_all: pd.DataFrame, out_dir: Path):
    """Генерация итоговых отчётов"""
    # Лучшие по стратегии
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


# =============================================================================
# MAIN
# =============================================================================

def main():
    global INTERRUPTED
    
    ap = argparse.ArgumentParser(description="March 2025 Strategy Optimizer (Multiprocessing)")
    ap.add_argument("--workers", type=int, default=4, help="Число параллельных процессов (default: 4)")
    ap.add_argument("--quick", action="store_true", help="Уменьшенная сетка")
    ap.add_argument("--mini", action="store_true", help="Минимальная сетка: 16 комбинаций")
    ap.add_argument("--margin", type=float, default=10.0, help="Маржа в $ (default: 10)")
    ap.add_argument("--taker-fee", type=float, default=0.0005, help="Taker fee (default: 0.05%%)")
    ap.add_argument("--resume", type=str, default=None, help="Путь к checkpoint.json для продолжения")
    ap.add_argument("--checkpoint-every", type=int, default=50, help="Сохранять checkpoint каждые N комбинаций")
    args = ap.parse_args()

    project_dir = Path(__file__).parent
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
    
    # Генерация фичей
    df_eth = feat.generate(df_eth).drop_duplicates(subset=["timestamp"], keep="first")
    df_btc = feat.generate(df_btc).drop_duplicates(subset=["timestamp"], keep="first")
    print(f"    ETH: {len(df_eth)} баров, BTC: {len(df_btc)} баров")
    
    # Сохраняем данные для воркеров
    eth_path = data_dir / "_worker_eth.parquet"
    btc_path = data_dir / "_worker_btc.parquet"
    df_eth.to_parquet(eth_path)
    df_btc.to_parquet(btc_path)

    # Сетка параметров
    overrides_list = build_overrides_grid(args.quick, args.mini)
    lev_list = get_leverage_grid(args.quick, args.mini)
    tp_sl_list = get_tp_sl_grid(args.quick, args.mini)
    
    # Генерируем все комбинации
    all_combinations = []
    for ov_idx, overrides in enumerate(overrides_list):
        ov_dict = overrides_to_dict(overrides)
        for lev in lev_list:
            for tp_pct, sl_pct in tp_sl_list:
                combo_idx = len(all_combinations)
                all_combinations.append((
                    combo_idx, ov_dict, lev, tp_pct, sl_pct,
                    str(eth_path), str(btc_path), args.margin, args.taker_fee
                ))
    
    total = len(all_combinations)
    print(f"[>] Сетка: {len(overrides_list)} overrides x {len(lev_list)} leverage x {len(tp_sl_list)} TP/SL = {total} комбинаций")
    print(f"[>] Воркеров: {args.workers}")

    # Восстановление из checkpoint или начало с нуля
    if checkpoint_state:
        completed_indices = set(checkpoint_state.completed_indices)
        rows = checkpoint_state.rows
        print(f"[>] Пропускаем {len(completed_indices)} уже выполненных комбинаций")
    else:
        completed_indices = set()
        rows: List[Dict[str, Any]] = []

    # Фильтруем оставшиеся комбинации
    remaining = [c for c in all_combinations if c[0] not in completed_indices]
    print(f"[>] Осталось: {len(remaining)} комбинаций")
    print(f"[>] Checkpoint: {checkpoint_path}")
    print(f"[>] Для прерывания нажмите Ctrl+C (состояние сохранится)")
    print()

    # Запуск многопоточной обработки
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(process_combination, combo): combo[0] for combo in remaining}
            
            pbar = tqdm(as_completed(futures), total=len(futures), 
                        desc="Оптимизация", unit="combo",
                        initial=len(completed_indices), 
                        dynamic_ncols=True)
            
            for future in pbar:
                if INTERRUPTED:
                    print("\n[!] Прерывание... ожидаем завершения текущих задач")
                    executor.shutdown(wait=False, cancel_futures=True)
                    break
                
                try:
                    combo_idx, results = future.result(timeout=300)  # 5 min timeout
                    rows.extend(results)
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
                        
                except Exception as e:
                    print(f"\n[!] Ошибка в воркере: {e}")
            
            pbar.close()
                
    except KeyboardInterrupt:
        INTERRUPTED = True
        print("\n[!] Прервано пользователем")
    
    finally:
        # Финальное сохранение
        print()
        state = CheckpointState(
            completed_indices=list(completed_indices),
            rows=rows,
            total=total,
            out_dir=str(out_dir),
        )
        save_checkpoint(state, checkpoint_path)
        print()
        
        # Сохраняем CSV
        df_all = pd.DataFrame(rows)
        df_all.to_csv(out_dir / "all_runs.csv", index=False)
        print(f"[*] all_runs.csv: {len(df_all)} строк")
        
        if INTERRUPTED or len(completed_indices) < total:
            print(f"\n[!] Оптимизация прервана на {len(completed_indices)}/{total}")
            print(f"[!] Для продолжения запустите:")
            print(f"    python run_optimizer.py --resume \"{checkpoint_path}\" --workers {args.workers}")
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
    # Для Windows: обязательно для multiprocessing
    mp.freeze_support()
    main()
