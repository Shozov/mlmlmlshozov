# ТЗ: run_optimizer.py

## Цель
Многопоточный оптимизатор стратегий для запуска на Linux-сервере (32 vCPU).
Основан на `src/march_2025_optimizer.py`, но с **multiprocessing**.

## Исходник
Базируется на: `src/march_2025_optimizer.py` (~550 строк)

## Ключевые отличия от оригинала

### 1. Многопоточность
- Использовать `multiprocessing.Pool` или `concurrent.futures.ProcessPoolExecutor`
- Данные ETH/BTC загружаются **один раз** в main процессе
- Передаются воркерам через shared memory или копирование
- Каждый воркер обрабатывает batch комбинаций

### 2. Новый аргумент
```
--workers N    Число параллельных процессов (default: 4)
```

### 3. Импорты из backtest_core.py (локальный)
```python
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
```

## Структура файла

### 1. Импорты (~30 строк)
```python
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

from tqdm import tqdm
from backtest_core import (...)
```

### 2. Глобальные переменные (~10 строк)
- `INTERRUPTED = False`
- `signal_handler()` для graceful shutdown

### 3. Сетки параметров (~100 строк)
Копировать из оригинала БЕЗ изменений:
- `build_overrides_grid(quick, mini)`
- `get_leverage_grid(quick, mini)`
- `get_tp_sl_grid(quick, mini)`

### 4. Worker функция (~50 строк) — НОВОЕ
```python
def process_combination(args: Tuple) -> List[Dict[str, Any]]:
    """
    Обработка одной комбинации параметров.
    Вызывается в отдельном процессе.
    
    Args:
        args: (combo_idx, overrides_dict, lev, tp_pct, sl_pct, 
               df_eth_path, df_btc_path, margin, taker_fee)
    
    Returns:
        List[Dict] — результаты для всех стратегий
    """
```

**Важно:** 
- DataFrame нельзя передавать напрямую между процессами (pickle overhead)
- Варианты:
  1. Передавать путь к parquet, каждый воркер читает сам (проще)
  2. Использовать shared memory (сложнее, но быстрее)
- Выбираем вариант 1 для простоты

### 5. Утилиты (~50 строк)
Копировать из оригинала:
- `overrides_to_key(o: StrategyOverrides) -> str`
- `score_result(r: StrategyResult) -> float`

### 6. Checkpoint (~60 строк)
Копировать из оригинала:
- `CheckpointState` dataclass
- `save_checkpoint()`
- `load_checkpoint()`

### 7. Генерация отчётов (~50 строк)
Копировать из оригинала:
- `generate_results(df_all, out_dir)`

### 8. Main функция (~150 строк)

```python
def main():
    # 1. Парсинг аргументов (+ --workers)
    # 2. Загрузка/resume checkpoint
    # 3. Загрузка данных ETH/BTC (один раз)
    # 4. Сохранение данных в parquet для воркеров
    # 5. Генерация всех комбинаций
    # 6. Фильтрация уже выполненных (из checkpoint)
    # 7. Запуск ProcessPoolExecutor с прогресс-баром
    # 8. Сбор результатов, периодический checkpoint
    # 9. Финальное сохранение и отчёты
```

## Аргументы командной строки

| Аргумент | Тип | Default | Описание |
|----------|-----|---------|----------|
| `--workers` | int | 4 | Число параллельных процессов |
| `--quick` | flag | - | Уменьшенная сетка |
| `--mini` | flag | - | Минимальная сетка (16 комбинаций) |
| `--margin` | float | 10.0 | Маржа в $ |
| `--taker-fee` | float | 0.0005 | Taker fee |
| `--resume` | str | - | Путь к checkpoint.json |
| `--checkpoint-every` | int | 50 | Сохранять checkpoint каждые N комбинаций |

## Логика многопоточности

### Подход: ProcessPoolExecutor + tqdm
```python
with ProcessPoolExecutor(max_workers=args.workers) as executor:
    futures = {
        executor.submit(process_combination, combo): combo_idx
        for combo_idx, combo in remaining_combinations
    }
    
    for future in tqdm(as_completed(futures), total=len(futures)):
        combo_idx = futures[future]
        results = future.result()
        rows.extend(results)
        completed_indices.add(combo_idx)
        
        # Периодический checkpoint
        if len(completed_indices) % checkpoint_every == 0:
            save_checkpoint(...)
```

### Worker изоляция
Каждый воркер:
1. Читает данные из parquet (кэшированы после первого чтения)
2. Создаёт свой Backtester
3. Запускает все 6 стратегий для одной комбинации
4. Возвращает List[Dict] с результатами

### Graceful shutdown
- `SIGINT` / `SIGTERM` → устанавливает `INTERRUPTED = True`
- Executor корректно завершает текущие задачи
- Сохраняется checkpoint

## Пути (относительные)

```python
project_dir = Path(__file__).parent  # standalone_optimizer/
data_dir = project_dir / "dataset"
out_dir = project_dir / "runs" / f"optimizer_{timestamp}"
```

## Вывод в консоль

```
[>] Загрузка данных...
    ETHUSDT: 44640/44640 bars (100%)
    BTCUSDT: 44640/44640 bars (100%)
    ETH: 44640 баров, BTC: 44640 баров
[>] Сетка: 64 overrides x 7 leverage x 11 TP/SL = 4928 комбинаций
[>] Воркеров: 32
[>] Осталось: 4928 комбинаций
[>] Checkpoint: runs/optimizer_20260128_120000/checkpoint.json

Оптимизация: 100%|████████████████| 4928/4928 [05:47<00:00, 14.2combo/s]

[checkpoint] Сохранено: 4928/4928 комбинаций
[*] all_runs.csv: 24640 строк
[*] best_configs.csv: 25 строк

================================================================================
ТОП КОНФИГУРАЦИИ ПО СТРАТЕГИЯМ
...
```

## Проверка готовности

1. `python run_optimizer.py --mini --workers 2` — тест на 2 воркерах
2. `python run_optimizer.py --quick --workers 4` — быстрый прогон
3. Ctrl+C → checkpoint сохраняется
4. `--resume` работает корректно

## Размер файла
~450-500 строк

## Зависимости
Только из requirements.txt + локальный backtest_core.py
