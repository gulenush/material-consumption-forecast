#!/usr/bin/env python3
"""Обучение / загрузка LSTM и TCN, оценка на Test.

По умолчанию использует уже сохранённые чекпоинты.
Для полного переобучения: python run_train_neural.py --retrain
"""
from __future__ import annotations

import argparse

from src.train import run_training


def main():
    parser = argparse.ArgumentParser(description="Train or evaluate LSTM & TCN")
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Переобучить модели с нуля (иначе загружаются checkpoints/)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("НЕЙРОСЕТИ: LSTM + TCN  (выразительные, mean/std-нормализация)")
    print("=" * 60)
    if args.retrain:
        print("Режим: полное переобучение")
    else:
        print("Режим: загрузка готовых весов из checkpoints/")
        print("  (если весов нет или они от старой архитектуры — используй --retrain)")

    metrics = run_training(retrain=args.retrain)
    print("\nИтог:")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()