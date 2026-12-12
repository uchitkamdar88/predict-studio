"""
src/train.py
============
CLI entry point to regenerate all compressed model artifacts, encoders, and
evaluation metrics from the canonical dataset.

Run from the project root:
    python -m src.train
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.model import train_model
from src.paths import get_default_data_path, get_default_models_dir


def main() -> None:
    """Parse optional CLI paths and execute the full training pipeline."""
    parser = argparse.ArgumentParser(description="Train and persist BMW Sales Prediction models.")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=get_default_data_path(),
        help="Path to the historical BMW sales CSV dataset.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=get_default_models_dir(),
        help="Directory where compressed model artifacts and metrics will be written.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    _, _, _, metrics, _, _, all_results, best_name = train_model(
        data_path=args.data_path,
        models_dir=args.models_dir,
    )

    print(f"\nBest model: {best_name} | Test R2={metrics['R2']:.4f} | MAE={metrics['MAE']:.3f}")
    print("\nSaved artifacts:")
    for path in sorted(Path(args.models_dir).iterdir()):
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"  {path.name:<30} {size_mb:>7.3f} MB")
    print(f"\nTrained {len(all_results)} models successfully.")


if __name__ == "__main__":
    main()
