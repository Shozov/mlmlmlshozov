# Crypto ML Futures Bot

ML-система для торговли ETHUSDT Perpetual Futures с соотношением риск/прибыль 1:3.

## Возможности

- Сбор исторических данных 1m свечей с Binance Futures
- Валидация данных (уникальность, пропуски, аномалии)
- Хранение в формате Parquet
- Структурированное логирование (JSON/текст)
- Конфигурация через YAML и .env

## Структура проекта

```
crypto_ml_cursor_pack/
├── configs/
│   └── config.yaml       # Основная конфигурация
├── dataset/              # Данные (parquet/csv)
├── docs/
│   ├── SPEC.md          # Техническое задание
│   ├── ROADMAP.md       # Дорожная карта
│   ├── STATUS.md        # Текущий статус
│   └── CURSOR_PROMPT.md # Промпт для Cursor
├── models/              # Обученные модели (будущие этапы)
├── reports/             # Отчёты бэктестов
├── src/
│   ├── __init__.py
│   ├── config.py        # Загрузка конфигурации
│   ├── logger.py        # Структурированное логирование
│   ├── downloader.py    # Загрузчик данных Binance
│   └── data_validator.py # Валидация данных
├── .env.example         # Пример переменных окружения
├── .gitignore
├── requirements.txt
└── README.md
```

## Установка

### Windows (VS Code / PowerShell)

```powershell
# 1. Создать виртуальное окружение (рекомендуется)
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Установить зависимости
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 3. Скопировать и настроить .env (опционально)
copy .env.example .env
```

## Использование

### Загрузка данных ETHUSDT 1m (12 месяцев)

```powershell
# Загрузить данные (по умолчанию 12 месяцев)
python -m src.downloader

# Или с указанием количества месяцев:
# Внутри скрипта измените параметр months
```

**Пример вывода:**

```
2025-01-26 12:00:00 | INFO     | crypto_ml.downloader | Downloading ETHUSDT 1m klines
2025-01-26 12:00:05 | INFO     | crypto_ml.downloader | Progress: 15,000 candles downloaded
...
2025-01-26 12:05:00 | INFO     | crypto_ml.downloader | Saved 525,600 candles to dataset/ETHUSDT_1m_20240126_20250126.parquet

==================================================
DOWNLOAD COMPLETE
==================================================
Symbol: ETHUSDT
Interval: 1m
Total candles: 525,600
Date range: 2024-01-26 to 2025-01-26
Gaps found: 0
Duplicates removed: 0
Output file: dataset/ETHUSDT_1m_20240126_20250126.parquet
```

### Валидация данных

```powershell
python -m src.data_validator dataset/ETHUSDT_1m_20240126_20250126.parquet
```

**Пример вывода:**

```
============================================================
DATA VALIDATION REPORT
============================================================
File: dataset/ETHUSDT_1m_20240126_20250126.parquet
Status: VALID
------------------------------------------------------------
Total rows: 525,600
Date range: 2024-01-26 to 2025-01-26
Unique timestamps: 525,600
Duplicates: 0
Gaps: 0 (0 minutes missing)
Price anomalies: 0
Zero volume candles: 5
============================================================
```

## Конфигурация

### config.yaml

Основные параметры в `configs/config.yaml`:

```yaml
data:
  symbol: "ETHUSDT"
  interval: "1m"
  months_to_download: 12

trading:
  risk_reward_ratio: 3.0    # Фиксированное 1:3
  leverage: 10
  max_open_positions: 1     # Одна позиция одновременно

costs:
  taker_fee_pct: 0.04       # Комиссия тейкер 0.04%
  slippage_bps: 5           # Проскальзывание 5 bps
```

### .env

Переменные окружения (опционально):

```env
LOG_LEVEL=INFO
LOG_FORMAT=json
RANDOM_SEED=42
```

## Документация

- [SPEC.md](docs/SPEC.md) — Техническое задание
- [ROADMAP.md](docs/ROADMAP.md) — Дорожная карта
- [STATUS.md](docs/STATUS.md) — Текущий статус разработки

## Следующие этапы

1. ~~Этап 0: Скелет проекта~~ ✓
2. ~~Этап 1: Загрузчик данных~~ ✓
3. Этап 2: Сплиты по месяцам
4. Этап 3: Backtest engine
5. Этап 4-9: ML, paper trading...

## Требования

- Python 3.10+
- Windows 11 / VS Code
- Интернет-соединение для загрузки данных с Binance
