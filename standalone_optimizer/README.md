# March 2025 Optimizer — Standalone (многопоточный)

Отдельный проект для запуска оптимизатора на Linux-сервере.
Многопоточность (multiprocessing) — ориентир на **32 vCPU / 16 GB RAM** (~6 часов на полную сетку).

## Что внутри

- `run_optimizer.py` — точка входа, многопоточный оптимизатор
- `backtest_core.py` — бэктест, стратегии, загрузка данных
- `dataset/` — кэш данных (скачиваются с Binance при первом запуске)
- `runs/` — результаты (all_runs.csv, best_configs.csv, checkpoint.json)

## Установка

```bash
cd standalone_optimizer
pip install -r requirements.txt
```

## Запуск

**Тест локально (мини-сетка, мало воркеров):**
```bash
python run_optimizer.py --mini --workers 2
```

**На сервере (полная сетка, 32 воркера):**
```bash
python run_optimizer.py --workers 32
```

**Продолжить после прерывания:**
```bash
python run_optimizer.py --resume runs/optimizer_YYYYMMDD_HHMMSS/checkpoint.json --workers 32
```

## Опции

| Опция | Описание | По умолчанию |
|-------|----------|--------------|
| `--workers N` | Число процессов | 4 |
| `--mini` | Минимальная сетка (16 комбинаций) | — |
| `--quick` | Уменьшенная сетка | — |
| `--resume PATH` | Продолжить с checkpoint | — |
| `--checkpoint-every N` | Сохранять checkpoint каждые N комбинаций | 50 |
| `--margin N` | Маржа в $ | 10 |
| `--taker-fee N` | Taker fee | 0.0005 |

## Упаковка для переноса

```bash
# из корня crypto_ml_cursor_pack:
zip -r standalone_optimizer.zip standalone_optimizer -x "standalone_optimizer/dataset/*" -x "standalone_optimizer/runs/*"
```

На сервере: распаковать, создать пустые `dataset/` и `runs/` (если нужно), установить зависимости и запустить.

## Рекомендуемый сервер

- **32 vCPU / 16 GB RAM / 20 GB SSD**
- Linux (Ubuntu 22.04 и т.п.)
- Оценка: ~6 часов на полную сетку, ~$3–6 за прогон

## Публикация в GitHub

В корне проекта и в `standalone_optimizer/` настроен `.gitignore`: в репозиторий не попадают `dataset/*.parquet`, `_worker_*`, `runs/optimizer_*/`.

**Команды из корня репозитория:**

```bash
git add standalone_optimizer/run_optimizer.py standalone_optimizer/backtest_core.py
git add standalone_optimizer/requirements.txt standalone_optimizer/README.md
git add standalone_optimizer/.gitignore
git add standalone_optimizer/dataset/.gitkeep standalone_optimizer/runs/.gitkeep
git add .gitignore
# опционально: git add standalone_optimizer/BACKTEST_CORE_SPEC.md standalone_optimizer/RUN_OPTIMIZER_SPEC.md
git commit -m "standalone_optimizer: многопоточный оптимизатор для Linux"
git push
```

Если `standalone_optimizer` ещё не в репо — можно добавить всё одной командой:

```bash
git add standalone_optimizer/
git status   # проверка: не должны быть dataset/*.parquet, runs/optimizer_*
git commit -m "standalone_optimizer: многопоточный оптимизатор"
git push
```
