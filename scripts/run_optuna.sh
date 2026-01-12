#!/usr/bin/env bash
set -e

export MLFLOW_TRACKING_URI="http://localhost:5000"

echo "[run_optuna] Lancement de l'étude Optuna (n_trials=5)..."
python -m src.optuna_rf --n-trials 20 --exp-prefix optuna_rf
echo "[run_optuna] Étude Optuna terminée."
