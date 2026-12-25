#!/usr/bin/env python3
"""Гибридный ансамбль LSTM + TCN + LightGBM."""
from __future__ import annotations

import argparse
import json

from src.ensemble import run_ensemble


def main():
    parser = argparse.ArgumentParser(description="Hybrid ensemble")
    parser.add_argument(
        "--search",
        action="store_true",
        help="Подобрать веса q и alpha на Validation",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("ГИБРИДНЫЙ АНСАМБЛЬ: LSTM + TCN + LightGBM")
    print("=" * 60)
    summary = run_ensemble(search=args.search)
    print("\nJSON:")
    print(json.dumps(summary["test_wape_by_model"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()