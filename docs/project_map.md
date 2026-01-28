# Project Map — Crypto ML Bot (ETH intraday)

**Создано:** 26.01.2026  
**Цель:** Поиск паттернов для +1-3% / -1-3% движений ETH и виртуальная торговля.

---

## 1. Данные

| Параметр | Значение |
|----------|----------|
| Инструмент | ETHUSDT Perpetual Futures (Binance) |
| Таймфрейм | 1m |
| Период | 2025-01-01 — 2026-01-26 (~562K свечей) |
| Формат | Parquet |
| Путь | `dataset/ETHUSDT_1m_*.parquet` |

**Дополнительные данные (пока НЕТ):**
- Funding Rate ❌
- Open Interest ❌
- Liquidations ❌

---

## 2. Реализованные модули

| Модуль | Статус | Назначение |
|--------|--------|------------|
| `src/downloader.py` | ✅ | Загрузка 1m свечей с Binance API |
| `src/data_validator.py` | ✅ | Валидация данных |
| `src/features.py` | ✅ | 103 фичи (returns, vol, trend, volume, time) |
| `src/labeling.py` | ✅ | Event-based labeling (TP/SL исход) |
| `src/splits.py` | ✅ | Train/test сплиты по месяцам |
| `src/backtest.py` | ✅ | Single-position engine, fees, slippage, liquidations |
| `src/strategies.py` | ✅ | Baseline стратегии (Breakout, MeanRev, Trend) |
| `src/ml_model.py` | ✅ | LightGBM + walk-forward |
| `src/simple_ml_strategy.py` | ✅ | Упрощённая ML стратегия |
| `src/bidirectional_strategy.py` | ✅ | LONG+SHORT с trend alignment |
| `src/analysis.py` | ✅ | Диагностический анализ |
| `src/model_optimizer.py` | ✅ | Оптимизация с регуляризацией |

---

## 3. Текущие результаты

### 3.1 Проблемы
- **Test AUC**: 0.49-0.56 (едва лучше рандома)
- **Win Rate**: 18-24% (нужно ≥25% для breakeven при RR=1:3)
- **Overfitting**: Train AUC ~0.99, Test AUC ~0.50

### 3.2 Лучшие находки
- **Downtrend + SHORT**: 38.5% WR, единственный прибыльный сегмент
- **Час 23:00 UTC**: 50% WR
- **Средняя волатильность**: лучший режим

---

## 4. Чего не хватает для MVP (по ТЗ)

| Пункт | Статус | Комментарий |
|-------|--------|-------------|
| Run-артефакты в `runs/<run_id>/` | ❌ | Нет папки runs, результаты в models/ |
| Progress-строки в скриптах | ⚠️ | Частично есть, нужно усилить |
| Сетки RM параметров | ⚠️ | Есть threshold grid, нужен RM grid |
| Альтернативные данные | ❌ | Funding/OI/Liquidations не собираются |
| 5m/15m таймфрейм | ❌ | Только 1m |
| Проверка на random months | ⚠️ | Есть splits, но нет систематической проверки |

---

## 5. Рекомендуемые следующие шаги

1. **Структурировать runs/** — создать формат run-артефактов
2. **Попробовать 5m таймфрейм** — меньше шума
3. **Другой RR** — попробовать 1:2 вместо 1:3
4. **Фокус на downtrend+SHORT** — единственный прибыльный сегмент
5. **Добавить funding rate** — как фичу

---

## 6. Конфигурация по умолчанию

```yaml
SL: 0.5%
TP: 1.5% (RR = 1:3)
Leverage: 10x
Margin per trade: 10%
Taker fee: 0.04%
Slippage: 5 bps
Intrabar: conservative (SL first)
```

---

*Документ обновлён: 26.01.2026*
