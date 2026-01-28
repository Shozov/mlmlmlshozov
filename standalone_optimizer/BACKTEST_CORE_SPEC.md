# ТЗ: backtest_core.py

## Цель
Создать standalone-версию бэктест-модуля для многопоточного оптимизатора.
Файл должен быть **полностью независимым** от основного проекта.

## Исходник
Копируем из: `src/march_2025_backtest.py` (полный файл ~1000 строк)

## Что включить (ВСЁ из оригинала)

### 1. Импорты
```python
import sys
import io
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import time
import requests
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict, field
import warnings
```

### 2. Dataclasses (без изменений)
- `BacktestConfig` — конфигурация бэктеста
- `StrategyOverrides` — параметры стратегий для оптимизатора
- `Trade` — результат одной сделки
- `StrategyResult` — результат стратегии

### 3. DataLoader (с retry логикой)
- Класс `DataLoader`
- Метод `load()` — загрузка из кэша или скачивание
- Метод `_normalize()` — нормализация колонок
- Метод `_download()` — скачивание с Binance API с retry и прогрессом

### 4. FeatureGenerator (без изменений)
- Класс `FeatureGenerator`
- Метод `generate()` — генерация всех фичей
- Приватные методы: `_calc_rsi`, `_calc_true_range`, `_calc_adx`

### 5. Стратегии (без изменений)
- Функция `session_ok()`
- `BaseStrategy` — базовый класс
- `ShortEthOverboughtV1`
- `ExhaustionPattern`
- `DivergencePattern`
- `OBRangePattern`
- `MultiAssetETH`
- `MultiAssetBTC`

### 6. Backtester (без изменений)
- Класс `Backtester`
- Метод `run_strategy()` — запуск бэктеста для одной стратегии

### 7. Утилиты
- Функция `find_safe_leverage()` — опционально, может пригодиться

## Что НЕ включать
- Класс `Reporter` — не нужен для оптимизатора
- Функция `main()` — заменяется на run_optimizer.py
- Любые print-ы в main

## Изменения относительно оригинала

### Пути
НЕТ изменений — DataLoader принимает `cache_dir` как параметр, пути задаются в run_optimizer.py

### Импорты
НЕТ изменений — все импорты стандартные

### Кодировка Windows
ОСТАВИТЬ блок:
```python
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
```

## Экспортируемые объекты (для run_optimizer.py)

```python
__all__ = [
    # Конфиги
    'BacktestConfig',
    'StrategyOverrides',
    
    # Результаты
    'Trade',
    'StrategyResult',
    
    # Загрузка и фичи
    'DataLoader',
    'FeatureGenerator',
    
    # Бэктестер
    'Backtester',
    
    # Стратегии
    'ShortEthOverboughtV1',
    'ExhaustionPattern',
    'DivergencePattern',
    'OBRangePattern',
    'MultiAssetETH',
    'MultiAssetBTC',
]
```

## Проверка
После создания файл должен:
1. Импортироваться без ошибок: `python -c "from backtest_core import *"`
2. Не иметь внешних зависимостей кроме requirements.txt
3. Работать на Linux и Windows

## Размер
~700-800 строк (без Reporter и main)
