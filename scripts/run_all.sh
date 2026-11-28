#!/usr/bin/env bash
# Reproduce every number and figure in REPORT.md (CPU only, ~15 min after the download).
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/download_hagrid.py --out data/raw/hagrid            # ~0.6 GB, resumable
python scripts/tune_skin.py --raw data/raw/hagrid --out results     # HSV thresholds (train split only)
python src/train.py --raw data/raw/hagrid --out results             # all classifiers, baselines, ablations
python scripts/evaluate_robustness.py --out results/robustness      # FPV corruptions
python scripts/benchmark_latency.py --out results/latency.json      # CPU speed
python scripts/run_synthetic.py --out results/synthetic             # synthetic sanity check
python scripts/calibrate_camera.py --selftest --out results/calibration
python src/predict.py --model results/models/svm.joblib --hagrid-test 16 --out outputs/predictions \
    --grid docs/figures/demo_predictions.png
python scripts/make_figures.py
python -m pytest -q tests
