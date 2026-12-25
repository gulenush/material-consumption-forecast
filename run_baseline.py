#!/usr/bin/env python3
"""Baseline: LightGBM."""
from __future__ import annotations

from src.baseline import run_baseline


def main():
    print("=" * 60)
    print("BASELINE: LightGBM")
    print("=" * 60)
    out = run_baseline()
    print("\nИтог:")
    print(out)


if __name__ == "__main__":
    main()