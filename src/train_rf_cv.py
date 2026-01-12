import argparse
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold


@dataclass(frozen=True)
class TrainConfig:
    n_estimators: int
    max_depth: int | None
    min_samples_split: int
    min_samples_leaf: int
    max_features: float
    n_splits: int
    random_state: int
    n_jobs: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train RandomForestRegressor on California Housing with CV + MLflow tracking."
    )
    parser.add_argument("--exp-name", type=str, default="rf_california_housing", help="MLflow run name")
    parser.add_argument("--experiment", type=str, default="rf_california_housing", help="MLflow experiment")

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

    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=20, help="Use 0 to mean None")
    parser.add_argument("--min-samples-split", type=int, default=2)
    parser.add_argument("--min-samples-leaf", type=int, default=1)
    parser.add_argument("--max-features", type=float, default=1.0)

    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)

    return parser.parse_args()


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _load_local_splits(
    data_dir: Path, *, target_col: str
) -> tuple[list[str], tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray] | None, tuple[np.ndarray, np.ndarray] | None] | None:
    split_dir = data_dir / "splits"
    train_path = split_dir / "train.csv"
    val_path = split_dir / "val.csv"
    test_path = split_dir / "test.csv"

    if not train_path.exists():
        return None

    train_df = pd.read_csv(train_path)
    if target_col not in train_df.columns:
        raise ValueError(f"Missing target column '{target_col}' in {train_path}")

    feature_names = [c for c in train_df.columns if c != target_col]
    X_train = train_df[feature_names].to_numpy()
    y_train = train_df[target_col].to_numpy()

    val_split: tuple[np.ndarray, np.ndarray] | None = None
    if val_path.exists():
        val_df = pd.read_csv(val_path)
        X_val = val_df[feature_names].to_numpy()
        y_val = val_df[target_col].to_numpy()
        val_split = (X_val, y_val)

    test_split: tuple[np.ndarray, np.ndarray] | None = None
    if test_path.exists():
        test_df = pd.read_csv(test_path)
        X_test = test_df[feature_names].to_numpy()
        y_test = test_df[target_col].to_numpy()
        test_split = (X_test, y_test)

    return feature_names, (X_train, y_train), val_split, test_split


def main() -> None:
    args = parse_args()

    max_depth = None if args.max_depth == 0 else int(args.max_depth)

    cfg = TrainConfig(
        n_estimators=int(args.n_estimators),
        max_depth=max_depth,
        min_samples_split=int(args.min_samples_split),
        min_samples_leaf=int(args.min_samples_leaf),
        max_features=float(args.max_features),
        n_splits=int(args.n_splits),
        random_state=int(args.random_state),
        n_jobs=int(args.n_jobs),
    )

    data_dir = Path(args.data_dir)

    local = _load_local_splits(data_dir, target_col=args.target_col)
    if local is not None:
        feature_names, (X_train, y_train), val_split, test_split = local
        data_source = "local_csv_splits"
        print(X_train.shape, y_train.shape)
        print(feature_names[0:6])
    else:
        housing = fetch_california_housing()
        feature_names = list(housing.feature_names)
        X_train = housing.data
        y_train = housing.target
        val_split = None
        test_split = None
        data_source = "sklearn_fetch_california_housing"
        print(X_train.shape, y_train.shape)
        print(housing.feature_names[0:6])

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment(args.experiment)

    with mlflow.start_run(run_name=args.exp_name):
        mlflow.log_params(asdict(cfg))
        mlflow.set_tag("dataset", "california_housing")
        mlflow.log_param("data_source", data_source)
        mlflow.log_param("data_dir", str(data_dir))
        mlflow.log_param("target_col", args.target_col)
        mlflow.log_param("n_features", len(feature_names))
        mlflow.log_param("feature_names", ",".join(feature_names))
        mlflow.log_metric("data/n_train", float(X_train.shape[0]))
        if val_split is not None:
            mlflow.log_metric("data/n_val", float(val_split[0].shape[0]))
        if test_split is not None:
            mlflow.log_metric("data/n_test", float(test_split[0].shape[0]))

        kf = KFold(n_splits=cfg.n_splits, shuffle=True, random_state=cfg.random_state)

        fold_metrics: list[dict[str, float]] = []

        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X_train), start=1):
            model = RandomForestRegressor(
                n_estimators=cfg.n_estimators,
                max_depth=cfg.max_depth,
                min_samples_split=cfg.min_samples_split,
                min_samples_leaf=cfg.min_samples_leaf,
                max_features=cfg.max_features,
                random_state=cfg.random_state,
                n_jobs=cfg.n_jobs,
            )

            model.fit(X_train[train_idx], y_train[train_idx])
            preds = model.predict(X_train[val_idx])

            rmse = _rmse(y_train[val_idx], preds)
            mae = float(mean_absolute_error(y_train[val_idx], preds))
            r2 = float(r2_score(y_train[val_idx], preds))

            fold_metrics.append({"rmse": rmse, "mae": mae, "r2": r2})

            mlflow.log_metric("cv/rmse", rmse, step=fold_idx)
            mlflow.log_metric("cv/mae", mae, step=fold_idx)
            mlflow.log_metric("cv/r2", r2, step=fold_idx)

        mean_rmse = float(np.mean([m["rmse"] for m in fold_metrics]))
        mean_mae = float(np.mean([m["mae"] for m in fold_metrics]))
        mean_r2 = float(np.mean([m["r2"] for m in fold_metrics]))

        mlflow.log_metric("cv/mean_rmse", mean_rmse)
        mlflow.log_metric("cv/mean_mae", mean_mae)
        mlflow.log_metric("cv/mean_r2", mean_r2)

        # Train a final model (train+val if available) for artifact logging
        if val_split is not None:
            X_fit = np.concatenate([X_train, val_split[0]], axis=0)
            y_fit = np.concatenate([y_train, val_split[1]], axis=0)
        else:
            X_fit = X_train
            y_fit = y_train

        final_model = RandomForestRegressor(
            n_estimators=cfg.n_estimators,
            max_depth=cfg.max_depth,
            min_samples_split=cfg.min_samples_split,
            min_samples_leaf=cfg.min_samples_leaf,
            max_features=cfg.max_features,
            random_state=cfg.random_state,
            n_jobs=cfg.n_jobs,
        )
        final_model.fit(X_fit, y_fit)

        # Optional evaluation on held-out test split
        if test_split is not None:
            test_preds = final_model.predict(test_split[0])
            mlflow.log_metric("test/rmse", _rmse(test_split[1], test_preds))
            mlflow.log_metric("test/mae", float(mean_absolute_error(test_split[1], test_preds)))
            mlflow.log_metric("test/r2", float(r2_score(test_split[1], test_preds)))

        # Log model via MLflow (falls back to artifact if sklearn flavor isn't available)
        try:
            import mlflow.sklearn

            mlflow.sklearn.log_model(final_model, artifact_path="model")
        except Exception:
            import joblib

            os.makedirs("artifacts", exist_ok=True)
            out_path = os.path.join("artifacts", "random_forest_regressor.joblib")
            joblib.dump(final_model, out_path)
            mlflow.log_artifact(out_path)

        print("CV done.")
        print(f"Mean RMSE: {mean_rmse:.4f} | Mean MAE: {mean_mae:.4f} | Mean R2: {mean_r2:.4f}")


if __name__ == "__main__":
    main()
