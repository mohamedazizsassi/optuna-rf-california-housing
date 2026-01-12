@echo off
set MLFLOW_TRACKING_URI=http://localhost:5000

echo [run_grid] n_estimators=300 max_depth=15 exp_name=rf_ne300_md15
python -m src.train_rf_cv --n-estimators 300 --max-depth 15 --exp-name rf_ne300_md15

echo [run_grid] n_estimators=300 max_depth=25 exp_name=rf_ne300_md25
python -m src.train_rf_cv --n-estimators 300 --max-depth 25 --exp-name rf_ne300_md25

echo [run_grid] n_estimators=800 max_depth=15 exp_name=rf_ne800_md15
python -m src.train_rf_cv --n-estimators 800 --max-depth 15 --exp-name rf_ne800_md15

echo [run_grid] n_estimators=800 max_depth=25 exp_name=rf_ne800_md25
python -m src.train_rf_cv --n-estimators 800 --max-depth 25 --exp-name rf_ne800_md25
