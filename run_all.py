#!/usr/bin/env python3
"""
Run the full parking-v2 pipeline end to end:
  1. Generate simulation data  (200 days -> event_log.csv)
  2. Build feature matrix      (event_log.csv -> features.csv)
  3. Train LightGBM
  4. Train LSTM
  5. Train Transformer
  6. Evaluate all three models (verify.py)

Pass --skip-data to reuse existing data/features.csv.
Pass --skip-training to jump straight to evaluation.
"""
import argparse
import os
import subprocess
import sys

_BASE = os.path.dirname(os.path.abspath(__file__))


def run(label, *args):
    print(f"\n{'=' * 60}")
    print(f"  {label}")
    print(f"{'=' * 60}")
    result = subprocess.run([sys.executable, *args], cwd=_BASE)
    if result.returncode != 0:
        print(f"\nFailed: {label}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip-data',     action='store_true',
                        help='Skip data generation and feature engineering')
    parser.add_argument('--skip-training', action='store_true',
                        help='Skip model training (requires saved models)')
    args = parser.parse_args()

    if not args.skip_data:
        run("Generate simulation data (200 days)",
            os.path.join(_BASE, 'data', 'generate.py'), '200')
        run("Build feature matrix",
            os.path.join(_BASE, 'model', 'feature_engineer.py'))

    if not args.skip_training:
        run("Train LightGBM",
            os.path.join(_BASE, 'model', 'train_gbt.py'))
        run("Train LSTM",
            os.path.join(_BASE, 'model', 'train_lstm.py'))
        run("Train Transformer",
            os.path.join(_BASE, 'model', 'train_transformer.py'))

    run("Evaluate all models", os.path.join(_BASE, 'verify.py'))

    print(f"\n{'=' * 60}")
    print("  All steps completed.")
    print(f"{'=' * 60}\n")


if __name__ == '__main__':
    main()
