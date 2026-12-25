# Прогнозирование расхода материалов на заводе

**Курсовая работа / Этап 3** — нейросетевые модели и гибридный ансамбль.

---

## Быстрый старт (PyCharm / терминал)

```bash
# 1. Создать окружение (рекомендуется)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# 2. Установить зависимости
pip install -r requirements.txt

# 3. Запустить все эксперименты (использует готовые веса нейросетей)
python run_all_experiments.py
```

Результаты появятся в папке `results/`.

### Отдельные сценарии

| Команда | Что делает |
|---|---|
| `python run_baseline.py` | Только LightGBM baseline |
| `python run_train_neural.py` | LSTM + Residual TCN (загрузка весов) |
| `python run_train_neural.py --retrain` | Полное переобучение нейросетей |
| `python run_ensemble.py` | Гибридный ансамбль с зафиксированными весами |
| `python run_ensemble.py --search` | Пересчёт весов на Validation |

---

## Структура проекта

```
material_forecast_project/
├── README.md
├── requirements.txt
├── configs/
│   └── experiment.yaml          # гиперпараметры
├── data/
│   ├── daily.csv                # синтетический расход (основной файл)
│   ├── materials.csv
│   ├── purchases.csv
│   └── kesp_factory_SYNTHETIC_3years_neural.xlsx
├── checkpoints/
│   ├── LSTM_validation.pt       # LSTM, обучена только на Train
│   ├── LSTM_final.pt            # LSTM, Train+Validation
│   ├── TCN_validation.pt
│   └── TCN_final.pt
├── src/
│   ├── models.py                # LSTMBase, ResidualTCN
│   ├── data_utils.py            # загрузка, сплит, тензоры
│   ├── baseline.py              # LightGBM
│   ├── train.py                 # обучение нейросетей
│   ├── ensemble.py              # гибридный ансамбль
│   └── metrics.py               # WAPE
├── run_baseline.py
├── run_train_neural.py
├── run_ensemble.py
├── run_all_experiments.py
├── docs/
│   ├── ARCHITECTURE.md          # обоснование архитектуры
│   └── EXPERIMENTS.md           # история экспериментов
└── results/                     # создаётся при запуске
```

---

## Постановка задачи

| Параметр | Значение |
|---|---|
| Цель | Прогноз **ежедневного расхода** 9 материалов на **1 день вперёд** |
| Метрика | **WAPE** = 100 × Σ\|y − ŷ\| / Σ\|y\| |
| Сплит | Строго хронологический 70% / 15% / 15% |
| Данные | Синтетика: 56-дневный производственный цикл + недельная сезонность |
| Период | 2023-10-29 → 2026-10-28 (1096 дней) |

**Train:** 2023-10-29 → 2025-12-03  
**Validation:** 2025-12-04 → 2026-05-16  
**Test:** 2026-05-17 → 2026-10-28  

---

## Модели

### 1. Baseline — LightGBM
- Признаки: день недели, месяц, лаги 1/7/14/28, rolling mean/std 7/14
- Все признаки со `shift(1)` — без утечки будущего
- Роль: контрольная модель, **не** входит в нейросетевой прогноз

### 2. Основная — LSTM
- Вход: 84 дня нормализованного расхода + календарь + embedding материала
- LSTM(40) + residual-связь к lag-56
- Сеть учится **корректировать** сезонный baseline, а не предсказывать «с нуля»

### 3. Улучшенная — Residual TCN
- Dilated convolutions (1, 2, 4, 8, 16) → большое рецептивное поле
- Десезонизация по дню недели (коэффициенты только с Train)
- Skip-связь lag56/7/14 + обучаемый residual

### 4. Гибридный ансамбль
```
Hybrid = 0.32375 × LSTM + 0.55125 × TCN + 0.125 × LightGBM
```
Веса подобраны **только на Validation**. На Test конфигурация зафиксирована.

---

## Результаты на Test

| Модель | Роль | Test WAPE |
|---|---|---:|
| LightGBM | baseline | ~6.29% |
| LSTM | основная | ~4.33% |
| Residual TCN | улучшенная | ~4.22% |
| LSTM + TCN | нейросетевой ансамбль | ~4.19% |
| **Hybrid** | **итоговый** | **~4.05%** |

Подробности и ограничения — в `docs/EXPERIMENTS.md` и `docs/ARCHITECTURE.md`.

---

## Воспроизводимость

- Фиксированный `seed=42`
- Чекпоинты нейросетей прилагаются — переобучение не обязательно
- LightGBM обучается заново при каждом запуске (детерминированно)
- Нормировка и сезонность считаются **строго по Train**
