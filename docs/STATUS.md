# STATUS (обновляется Cursor)

## Current stage
- Stage: 6+ — ML Model Optimization
- State: **Blocked** (требуется изменение подхода)

## Результаты оптимизации

### Проблема
ML модель на 1m таймфрейме не может достичь breakeven Win Rate (25%) для RR=1:3.

### Метрики лучшей конфигурации
- Test AUC: 0.54 (слабый сигнал)
- Win Rate: 22% (ниже breakeven)
- Avg PnL: -$5,283 за 3 месяца теста
- Overfitting: снижен с 0.50 до 0.20 (train-test gap)

### Протестированные подходы
1. ✅ Simple ML (10 features, 100 rounds) — WR 22%
2. ✅ Bidirectional LONG+SHORT — WR 22%  
3. ✅ Time filters (exclude bad hours) — минимальное улучшение
4. ✅ Volatility filters — минимальное улучшение
5. ✅ Trend alignment — минимальное улучшение

## Done (Этапы 0-7)

- **Этап 0**: Скелет проекта
- **Этап 1**: Загрузчик данных (562K свечей)
- **Этап 2**: Сплиты по месяцам (20 сплитов)
- **Этап 3**: Backtest engine (fees, slippage, liq)
- **Этап 4**: Базовые стратегии
- **Этап 5**: Feature engineering (103 фичи)
- **Этап 6**: ML модель + walk-forward
- **Этап 7**: Auto-analysis + гипотезы

## Blockers / Questions

1. **1m таймфрейм слишком шумный** для ML prediction
2. **Fees (0.08% за сделку)** съедают любой edge
3. **SHORT модель = random** (AUC 0.50)

## Рекомендуемые следующие шаги

1. ⭐ **Перейти на 5m/15m таймфрейм**
2. Добавить альтернативные данные (funding rate, OI)
3. Изменить RR с 1:3 на 1:2
4. Hybrid: ML фильтр + rule-based входы

## Документация

📄 **docs/RESEARCH_NOTES.md** — полный отчёт о всех тестах, результатах и гипотезах

## Files created

```
src/
├── __init__.py
├── config.py
├── logger.py
├── downloader.py
├── data_validator.py
├── splits.py
├── backtest.py
├── strategies.py
├── strategy_runner.py
├── features.py
├── labeling.py
├── ml_model.py
├── ml_strategy.py
├── analysis.py
├── model_optimizer.py
├── advanced_optimizer.py
├── optimized_strategy.py
├── simple_ml_strategy.py
└── bidirectional_strategy.py

docs/
├── SPEC.md
├── ROADMAP.md
├── STATUS.md
└── RESEARCH_NOTES.md  ← НОВЫЙ: полный отчёт исследования

models/
├── validation_results.json
├── simple_ml_results.json
└── bidirectional_results.json

reports/
├── diagnostic_report.json
├── test_trades.csv
└── test_equity.csv
```

## Notes

- Цель +20% в день **не достижима** на 1m с текущими фичами
- Необходимо изменение фундаментального подхода
- Детали в docs/RESEARCH_NOTES.md
