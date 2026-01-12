import argparse
import os
from pathlib import Path

import mlflow
import numpy as np
import optuna
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold


EXPERIMENT_NAME = "rf_california_housing_optuna"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Optuna HPO for RandomForestRegressor on California Housing (CV) with MLflow logging."
    )
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--exp-prefix", type=str, default="optuna_rf")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/california_housing",
        help="Directory containing local CSV splits (created by tools/prepare_california_housing_splits.py).",
    )
    parser.add_argument(
        "--target-col",
        type=str,
        default="MedHouseVal",
        help="Target column name in local CSV splits.",
    )
    return parser.parse_args()


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def main() -> None:
    args = parse_args()

    data_dir = Path(args.data_dir)
    train_path = data_dir / "splits" / "train.csv"
    if train_path.exists():
        train_df = pd.read_csv(train_path)
        if args.target_col not in train_df.columns:
            raise ValueError(f"Missing target column '{args.target_col}' in {train_path}")
        feature_names = [c for c in train_df.columns if c != args.target_col]
        X = train_df[feature_names].to_numpy()
        y = train_df[args.target_col].to_numpy()
        data_source = "local_csv_train_split"
    else:
        housing = fetch_california_housing()
        X = housing.data
        y = housing.target
        data_source = "sklearn_fetch_california_housing"

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment(EXPERIMENT_NAME)

    kf = KFold(n_splits=args.n_splits, shuffle=True, random_state=args.random_state)

    def objective(trial: optuna.Trial) -> float:
        active_run = mlflow.active_run()
        if active_run is not None:
            mlflow.end_run()

        n_estimators = trial.suggest_int("n_estimators", 200, 1200, step=100)
        max_depth = trial.suggest_int("max_depth", 5, 50)
        min_samples_split = trial.suggest_int("min_samples_split", 2, 20)
        min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 10)
        max_features = trial.suggest_float("max_features", 0.3, 1.0)

        exp_name = f"{args.exp_prefix}_trial{trial.number}_ne{n_estimators}_md{max_depth}"

        with mlflow.start_run(run_name=exp_name):
            mlflow.set_tag("optuna_study", EXPERIMENT_NAME)
            mlflow.set_tag("dataset", "california_housing")
            mlflow.log_param("optuna_trial_number", trial.number)
            mlflow.log_param("data_source", data_source)
            mlflow.log_param("data_dir", str(data_dir))
            mlflow.log_param("target_col", args.target_col)

            mlflow.log_param("n_estimators", n_estimators)
            mlflow.log_param("max_depth", max_depth)
            mlflow.log_param("min_samples_split", min_samples_split)
            mlflow.log_param("min_samples_leaf", min_samples_leaf)
            mlflow.log_param("max_features", max_features)
            mlflow.log_param("n_splits", args.n_splits)
            mlflow.log_param("random_state", args.random_state)
            mlflow.log_param("n_jobs", args.n_jobs)

            rmses: list[float] = []
            for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X), start=1):
                model = RandomForestRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_split=min_samples_split,
                    min_samples_leaf=min_samples_leaf,
                    max_features=max_features,
                    random_state=args.random_state,
                    n_jobs=args.n_jobs,
                )
                model.fit(X[train_idx], y[train_idx])
                preds = model.predict(X[val_idx])
                rmse = _rmse(y[val_idx], preds)
                rmses.append(rmse)
                mlflow.log_metric("cv/rmse", rmse, step=fold_idx)

            mean_rmse = float(np.mean(rmses))
            mlflow.log_metric("cv/mean_rmse", mean_rmse)

        # Minimize RMSE
        return mean_rmse

    study = optuna.create_study(direction="minimize", study_name=EXPERIMENT_NAME)
    study.optimize(objective, n_trials=args.n_trials)

    print("========== Optuna study finished ==========")
    print(f"Best mean RMSE: {study.best_value:.4f}")
    print("Best params:")
    for k, v in study.best_params.items():
        print(f"  - {k} = {v}")


if __name__ == "__main__":
    main()
