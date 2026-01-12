#!/usr/bin/env bash
set -e

export MLFLOW_TRACKING_URI="http://localhost:5000"

runs=(
  "300 15 rf_ne300_md15"
  "300 25 rf_ne300_md25"
  "800 15 rf_ne800_md15"
  "800 25 rf_ne800_md25"
)

for r in "${runs[@]}"; do
  set -- $r
  n_estimators=$1
  max_depth=$2
  name=$3
  echo "[run_grid] n_estimators=$n_estimators max_depth=$max_depth exp_name=$name"
  python -m src.train_rf_cv --n-estimators "$n_estimators" --max-depth "$max_depth" --exp-name "$name"
done
