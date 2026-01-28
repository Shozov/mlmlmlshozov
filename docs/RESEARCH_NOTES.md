# Research Notes — Crypto ML Futures Bot

**Дата исследования:** 26 января 2026  
**Инструмент:** ETHUSDT Perpetual Futures (Binance)  
**Таймфрейм:** 1 минута  
**Период данных:** 2025-01-01 — 2026-01-26 (562,401 свечей)  

---

## 1. Инфраструктура проекта

### 1.1 Созданные модули

| Модуль | Назначение |
|--------|------------|
| `src/downloader.py` | Загрузка 1m свечей с Binance Futures API |
| `src/data_validator.py` | Валидация данных (пропуски, дубли, аномалии) |
| `src/splits.py` | Генерация train/test сплитов по месяцам |
| `src/backtest.py` | Backtest engine (fees, slippage, liquidations) |
| `src/strategies.py` | Базовые стратегии (Breakout, MeanRev, Trend) |
| `src/features.py` | Feature engineering (103 фичи) |
| `src/labeling.py` | Target labeling (TP vs SL outcome) |
| `src/ml_model.py` | LightGBM + walk-forward валидация |
| `src/analysis.py` | Auto-analysis и генерация гипотез |
| `src/model_optimizer.py` | Оптимизация с регуляризацией |
| `src/advanced_optimizer.py` | Feature selection + trade filters |
| `src/optimized_strategy.py` | ML стратегия с фильтрами |
| `src/simple_ml_strategy.py` | Упрощённая ML стратегия |
| `src/bidirectional_strategy.py` | LONG + SHORT с trend alignment |

### 1.2 Конфигурация бэктеста

```yaml
Risk/Reward: 1:3 (SL=0.5%, TP=1.5%)
Leverage: 10x
Margin per trade: 10% от капитала
Taker fee: 0.04%
Slippage: 5 bps
Intrabar priority: conservative (SL проверяется первым)
One position at a time: да
```

---

## 2. Базовые стратегии (Этап 4)

### 2.1 Протестированные стратегии

| Стратегия | Описание | Win Rate | Avg PnL/месяц |
|-----------|----------|----------|---------------|
| **Random** | Случайные сигналы | ~20% | -$3,500 |
| **Breakout** | Пробой N-bar high/low | ~18% | -$4,200 |
| **Mean Reversion** | Bollinger Bands | ~21% | -$3,100 |
| **Trend Following** | MA crossover | ~22% | -$2,800 |

### 2.2 Вывод
Все базовые стратегии убыточны. Для breakeven при RR=1:3 нужен **Win Rate ≥ 25%**.

---

## 3. Feature Engineering (Этап 5)

### 3.1 Категории фичей (103 total)

| Категория | Кол-во | Примеры |
|-----------|--------|---------|
| Price | 26 | return_5, return_10, log_return, gap_pct |
| Volatility | 27 | atr_14, bb_width, realized_vol, range_pct |
| Trend | 25 | ma_slope, rsi_14, macd, adx, momentum |
| Volume | 16 | volume_ratio, obv, taker_buy_ratio |
| Time | 11 | hour_sin, hour_cos, dow_sin, session_* |

### 3.2 Топ фичи по Mutual Information

1. `obv_ma` — On-Balance Volume MA
2. `obv` — On-Balance Volume
3. `gap_pct` — Ценовой гэп
4. `volatility_100` — Историческая волатильность
5. `atr_pct_100` — ATR в процентах

### 3.3 Важное наблюдение
Volume-based фичи (OBV) показывают наибольшую корреляцию с target, но недостаточную для прибыльной торговли.

---

## 4. ML модели (Этап 6)

### 4.1 Исходная модель

```python
LightGBM:
- num_boost_round: 500
- num_leaves: 31
- learning_rate: 0.05
- min_child_samples: 100
```

**Результат: СИЛЬНЫЙ OVERFITTING**
- Train AUC: 0.99
- Test AUC: 0.49 (хуже рандома!)

### 4.2 Оптимизированные модели

| Модель | num_leaves | min_samples | L1/L2 | Test AUC |
|--------|------------|-------------|-------|----------|
| ultra_simple | 4 | 3000 | 20/20 | 0.51 |
| simple | 5 | 2000 | 10/10 | 0.52 |
| light | 7 | 1000 | 5/5 | 0.54 |
| medium | 10 | 500 | 2/2 | 0.56 |

### 4.3 Walk-Forward валидация (5 сплитов)

| Split | Train AUC | Test AUC | Test Precision | Win Rate | PnL |
|-------|-----------|----------|----------------|----------|-----|
| 0 | 0.74 | 0.56 | 27.5% | 19.9% | -$7,411 |
| 1 | 0.68 | 0.53 | 24.6% | 22.7% | -$5,677 |
| 2 | 0.74 | 0.52 | 20.7% | 23.0% | -$4,188 |
| 3 | 0.59 | 0.54 | 22.2% | 19.4% | -$4,904 |
| 4 | 0.61 | 0.53 | 22.8% | 25.4% | -$4,238 |

**Средний Test AUC: 0.54**  
**Средний Win Rate: 22%**  
**Средний PnL: -$5,283**

---

## 5. Диагностический анализ (Этап 7)

### 5.1 Анализ по часам (UTC)

| Час | Trades | Win Rate | Avg PnL | Рекомендация |
|-----|--------|----------|---------|--------------|
| 02:00 | 7 | **0%** | -$48.83 | ❌ Исключить |
| 07:00 | 4 | **0%** | -$50.60 | ❌ Исключить |
| 12:00 | 6 | **0%** | -$47.82 | ❌ Исключить |
| 17:00 | 10 | **0%** | -$47.29 | ❌ Исключить |
| 23:00 | 6 | **50%** | +$31.02 | ✅ Лучший час |
| 09:00 | 8 | **37.5%** | +$15.63 | ✅ Хороший час |

### 5.2 Анализ по волатильности

| Режим | Trades | Win Rate | PnL |
|-------|--------|----------|-----|
| Low volatility | 34 | 11.8% | -$974 |
| Medium volatility | 79 | 22.8% | -$712 |
| High volatility | 112 | 19.6% | -$1,837 |

**Вывод:** Средняя волатильность — лучший режим.

### 5.3 Анализ по тренду

| Режим | Trades | Win Rate | PnL |
|-------|--------|----------|-----|
| Uptrend | 20 | 15.0% | -$476 |
| Downtrend | 13 | **38.5%** | +$208 |
| Sideways | 192 | 18.8% | -$3,255 |

**Вывод:** SHORT в downtrend — единственный прибыльный сегмент!

### 5.4 Анализ по направлению

| Направление | Trades | Win Rate | PnL |
|-------------|--------|----------|-----|
| LONG | 119 | 18.5% | -$1,997 |
| SHORT | 106 | 20.8% | -$1,526 |

---

## 6. Bidirectional Strategy

### 6.1 Конфигурация

```python
- Отдельные модели для LONG и SHORT
- Trend alignment: LONG только в uptrend, SHORT только в downtrend
- Time filter: исключить часы 2, 7, 12, 17
- Threshold: адаптивный (топ 1% сигналов)
```

### 6.2 Результаты

| Split | LONG AUC | SHORT AUC | Win Rate | PnL |
|-------|----------|-----------|----------|-----|
| 0 | 0.55 | 0.51 | 19.6% | -$6,509 |
| 1 | 0.54 | 0.50 | 23.1% | -$5,394 |
| 2 | 0.55 | 0.51 | 22.1% | -$5,096 |
| 3 | 0.52 | 0.52 | 21.8% | -$6,045 |
| 4 | 0.53 | 0.51 | 23.7% | -$4,396 |

**Средний PnL: -$5,488**

### 6.3 Вывод
SHORT модель не работает (AUC ≈ 0.50). LONG немного лучше, но недостаточно.

---

## 7. Ключевые проблемы

### 7.1 Фундаментальные ограничения

1. **Слабый сигнал**: Test AUC 0.52-0.56 (чуть лучше рандома)
2. **Win Rate < 25%**: Не достигается breakeven для RR=1:3
3. **Высокие fees**: 0.08% за сделку съедает edge
4. **Шум на 1m**: На минутном таймфрейме сигнал/шум очень низкий

### 7.2 Математика проблемы

```
При RR = 1:3:
- Breakeven Win Rate = 25%
- С fees 0.08%: Breakeven ≈ 27-28%
- Наш Win Rate: 20-24%
- Дефицит: 3-8%
```

### 7.3 Overfitting

Модели легко достигают Train AUC > 0.95, но Test AUC падает до 0.50-0.55. Это указывает на:
- Недостаток устойчивых паттернов в данных
- Модель запоминает шум вместо сигнала

---

## 8. Гипотезы для улучшения

### 8.1 Высокий приоритет

| ID | Гипотеза | Обоснование |
|----|----------|-------------|
| H1 | **Перейти на 5m/15m таймфрейм** | Меньше шума, стабильнее паттерны |
| H2 | **Изменить RR на 1:2** | Требует WR 33%, но меньше fees per profit |
| H3 | **Order flow данные** | Funding rate, OI, liquidations |
| H4 | **Ensemble моделей** | Голосование нескольких слабых моделей |

### 8.2 Средний приоритет

| ID | Гипотеза | Обоснование |
|----|----------|-------------|
| H5 | Торговать только в определённые часы | 23:00, 09:00 показали лучшие результаты |
| H6 | Только SHORT в downtrend | Единственный прибыльный сегмент |
| H7 | Увеличить порог до топ-0.1% | Меньше сделок, выше качество |
| H8 | Multi-timeframe features | Использовать 5m/15m фичи для 1m входов |

### 8.3 Эксперименты для следующей итерации

1. **5-minute timeframe test**
   - Скачать 5m данные
   - Пересчитать фичи
   - Протестировать те же модели

2. **Higher timeframe signals, 1m entries**
   - Определять тренд на 15m
   - Входить на 1m подтверждение

3. **Funding rate integration**
   - Добавить funding rate как фичу
   - Торговать против экстремальных значений

4. **Reduced frequency test**
   - Только 10-20 сделок в день
   - Только при высокой уверенности модели

---

## 9. Файлы результатов

```
models/
├── validation_results.json      # Walk-forward результаты
├── simple_ml_results.json       # Simple ML strategy результаты
├── bidirectional_results.json   # LONG+SHORT результаты
└── crypto_ml_model.pkl          # Сохранённая модель

reports/
├── diagnostic_report.json       # Диагностический анализ
├── test_trades.csv              # История сделок
└── test_equity.csv              # Equity curve
```

---

## 10. Команды для воспроизведения

```powershell
# Установка зависимостей
pip install -r requirements.txt

# Загрузка данных (если нужно)
python -m src.downloader

# Генерация фичей
python -m src.features

# Создание разметки
python -m src.labeling

# Генерация сплитов
python -m src.splits 20 42

# Тест простой ML стратегии
python -m src.simple_ml_strategy 5

# Тест bidirectional стратегии
python -m src.bidirectional_strategy 5

# Диагностический анализ
python -m src.analysis
```

---

## 11. Выводы и рекомендации

### 11.1 Что работает

✅ Инфраструктура бэктеста корректна  
✅ Feature engineering генерирует релевантные фичи  
✅ Walk-forward валидация предотвращает lookahead bias  
✅ Anti-overfitting техники снижают разрыв train/test  

### 11.2 Что не работает

❌ ML на 1m таймфрейме не генерирует достаточный edge  
❌ Win Rate стабильно ниже breakeven 25%  
❌ SHORT модель не лучше рандома  
❌ Fees съедают любой потенциальный profit  

### 11.3 Рекомендуемый путь вперёд

1. **Переход на 5m/15m** — главная рекомендация
2. **Альтернативные данные** — funding, OI, liquidations
3. **Другой RR ratio** — 1:2 или динамический
4. **Hybrid approach** — ML для фильтрации, правила для входов

---

*Документ создан: 26.01.2026*  
*Последнее обновление: 26.01.2026*
